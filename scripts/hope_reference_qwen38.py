#!/usr/bin/env python
"""Upstream HOPE (awslabs/HOPE @ f335c52) reference run on Qwen3.8-Flash-Next-FP8.

Run with:
  PYTHONPATH=third-party/hope_upstream:third-party/hope_pylib:src \
  QWEN4_MODEL_PATH=... QWEN4_CALIBRATION_DATA=... QWEN4_MAX_SAMPLES=12228 \
  QWEN4_EXPERTS_IMPLEMENTATION=grouped_mm QWEN4_DISABLE_CUDNN_SDP=1 \
  .venv/calib/bin/python scripts/hope_reference_qwen38.py [--skip-calibrate]

ADAPTERS (everything else is upstream code, unmodified, imported from
third-party/hope_upstream):
  A1. Layer discovery: upstream HOExpertObserver looks for `model.model.layers`
      / `model.layers`; this model keeps them at `model.model.language_model.layers`.
      We pass a SimpleNamespace(layers=...) shim so upstream `_install_hooks`
      runs unchanged (same MoE-layer ordinal -> HDF5 `layer_{i}`).
  A2. FP8 experts: upstream's hook recomputes each active expert with
      F.linear(x, module.gate_up_proj[e]) / module.down_proj[e].  Here those
      are float8_e4m3fn tensors with block (128x128) `*_scale_inv` params
      (dequant = fp8 * scale_inv), which F.linear cannot consume.  We subclass
      HOExpertObserver and override ONLY `_make_hook`, wrapping upstream's own
      hook_fn so it receives a proxy whose `gate_up_proj[e]` / `down_proj[e]`
      return the bf16-dequantized expert matrix (and `act_fn`, `num_experts`
      forwarded).  All accumulation code is upstream's.  Consequence: the
      recompute uses bf16 activations with dequantized weights, whereas the
      real forward (grouped_mm FP8 kernel) quantizes activations to FP8
      dynamically; routing (top_k_index/top_k_weights) is the model's own.
      A sanity check compares the dequant recompute to the module's real
      output on the first example (recorded in run_record.json).
  A3. Model loading/kernel hack copied from experiments/qwen4_calibrate.py main()
      (lines ~800-850) and artifacts/qwen3.8_flash_next_rp_exp_fixed/run_calibration_wrapper.py
      (local finegrained-fp8 kernel); helpers (_keep_ngram_embedding_on_cpu,
      _bridge_qwen4_ple_layer, _assert_fp8_loaded, _qwen4_device_map,
      _patch_triton_kernel_compat) are imported from that module.
"""
import argparse, hashlib, json, os, pathlib, subprocess, sys, time
from types import SimpleNamespace

ROOT = pathlib.Path(__file__).resolve().parents[1]
os.chdir(ROOT)
OUT = ROOT / "artifacts/hope_validation/upstream"
UPSTREAM = ROOT / "third-party/hope_upstream"
SAMPLES = 128

ap = argparse.ArgumentParser()
ap.add_argument("--skip-calibrate", action="store_true")
args = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
record_path = OUT / "run_record.json"
record = json.load(open(record_path)) if args.skip_calibrate and record_path.exists() else {}

# ---------------------------------------------------------------- calibration
if not args.skip_calibrate:
    for k, v in {"QWEN4_MAX_SAMPLES": "12228", "QWEN4_EXPERTS_IMPLEMENTATION": "grouped_mm",
                 "QWEN4_DISABLE_CUDNN_SDP": "1", "QWEN4_EXPERT_PARALLEL": "0",
                 "QWEN4_LIMIT_SAMPLES": str(SAMPLES)}.items():
        os.environ.setdefault(k, v)
    sys.path.insert(0, str(ROOT / "experiments"))
    sys.path.insert(0, str(ROOT / "src"))
    import torch
    import torch.nn.functional as F
    # A3: local finegrained-fp8 kernel (from run_calibration_wrapper.py)
    import kernels.utils as _ku
    _ku._check_trust_remote_code = lambda *a, **k: None
    import transformers.integrations.hub_kernels as _hk, kernels as _k
    _orig = _hk.get_kernel
    def _local(repo_id, *a, **kw):
        if "finegrained-fp8" in repo_id:
            return _k.get_local_kernel(pathlib.Path(
                "/home/ubuntu/hf_cache/kernels--kernels-community--finegrained-fp8/snapshots/0e5764aa5c27d0f005117a92645156481540950a"))
        return _orig(repo_id, *a, **kw)
    _hk.get_kernel = _local

    import qwen4_calibrate as qc
    from transformers import AutoConfig, AutoModelForImageTextToText
    from hope.calibrate import HOExpertObserver
    import h5py

    qc._patch_triton_kernel_compat()
    t0 = time.perf_counter()
    config = AutoConfig.from_pretrained(qc.MODEL_PATH, local_files_only=True, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        pretrained_model_name_or_path=qc.MODEL_PATH, device_map=qc._qwen4_device_map(config),
        dtype=None, experts_implementation=qc.EXPERTS_IMPLEMENTATION, trust_remote_code=True,
        local_files_only=True, low_cpu_mem_usage=True, offload_state_dict=True, offload_buffers=True,
    ).eval()
    assert model.get_experts_implementation().get("", qc.EXPERTS_IMPLEMENTATION) == qc.EXPERTS_IMPLEMENTATION
    qc._assert_fp8_loaded(model)
    qc._keep_ngram_embedding_on_cpu(model)
    qc._bridge_qwen4_ple_layer(model)
    load_s = time.perf_counter() - t0
    print(f"model loaded in {load_s:.0f}s", flush=True)

    # ---- A2: FP8 dequant proxy + observer subclass
    BS = 128
    def deq(w, s):
        out, inn = w.shape
        want = (-(-out // BS), -(-inn // BS))
        if tuple(s.shape) != want:
            # loaded down_proj_scale_inv comes out transposed vs the allocation; verified by the sanity check
            assert tuple(s.T.shape) == want, (tuple(w.shape), tuple(s.shape))
            s = s.T
        sf = s.float().repeat_interleave(BS, 0)[:out].repeat_interleave(BS, 1)[:, :inn]
        return (w.float() * sf).to(torch.bfloat16)

    class _DeqProj:
        def __init__(self, w, s): self.w, self.s = w, s
        def __getitem__(self, e): return deq(self.w[e], self.s[e])

    class _ExpertsProxy:
        def __init__(self, m):
            self.num_experts = m.num_experts
            self.act_fn = m.act_fn
            self.gate_up_proj = _DeqProj(m.gate_up_proj, m.gate_up_proj_scale_inv)
            self.down_proj = _DeqProj(m.down_proj, m.down_proj_scale_inv)

    sanity = {}
    SANITY_LAYERS = {0, 11, 23, 47}
    state = {"first": True}

    class FP8Observer(HOExpertObserver):
        def _make_hook(self, layer_i):
            inner = super()._make_hook(layer_i)   # upstream hook_fn, untouched
            def hook(module, hargs, output):
                proxy = _ExpertsProxy(module)
                if state["first"] and layer_i in SANITY_LAYERS:
                    h, idx, w = hargs[0], hargs[1], hargs[2]
                    recon = torch.zeros_like(h, dtype=torch.float32)
                    for e in torch.unique(idx).tolist():
                        tok, pos = torch.where(idx == e)
                        g, u = F.linear(h[tok], proxy.gate_up_proj[e]).chunk(2, -1)
                        o = F.linear(proxy.act_fn(g) * u, proxy.down_proj[e]).float()
                        recon.index_add_(0, tok, o * w[tok, pos, None].float())
                    ref = output.float()
                    sanity[layer_i] = {
                        "rel_err_vs_real_output": ((recon - ref).norm() / ref.norm()).item(),
                        "tokens": int(h.shape[0]),
                    }
                    print("sanity layer", layer_i, sanity[layer_i], flush=True)
                    assert sanity[layer_i]["rel_err_vs_real_output"] < 0.1, "FP8 dequant recompute does not match real output"
                inner(proxy, hargs, output)
            return hook

    layers = model.model.language_model.layers
    shim = SimpleNamespace(layers=layers)           # A1
    observer = FP8Observer(shim, stats_on_gpu=True)
    n_moe = len(observer.hooks)
    assert n_moe == 48, n_moe

    examples = torch.load(os.environ["QWEN4_CALIBRATION_DATA"], map_location="cpu", weights_only=False)
    assert len(examples) == int(os.environ["QWEN4_MAX_SAMPLES"])
    examples = examples[:SAMPLES]
    in_dev = model.get_input_embeddings().weight.device
    tokens = 0
    t1 = time.perf_counter()
    with torch.inference_mode():
        for i, ex in enumerate(examples):
            ids = ex.reshape(1, -1).long().to(in_dev)
            model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
            state["first"] = False
            tokens += ids.numel()
            if i % 8 == 0:
                print(f"ex {i}/{SAMPLES} tokens={tokens} {time.perf_counter()-t1:.0f}s", flush=True)
    calib_s = time.perf_counter() - t1
    stats = observer.get_stats()
    expect = {s["total_tokens"] for s in stats.values()}
    assert expect == {tokens}, (expect, tokens)
    observer.close()
    with h5py.File(OUT / "obs.h5", "w") as f:   # same layout as upstream calibrate()
        for li, ls in stats.items():
            g = f.create_group("layer_%d" % li)
            for key, val in ls.items():
                g.create_dataset(key, data=val)
    record.update({
        "upstream_commit": subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip(),
        "adapter": "A1 layer shim; A2 FP8 block-dequant (fp8*scale_inv, 128x128) proxy for gate_up_proj/down_proj, "
                   "recompute in bf16 activations; upstream hook_fn and accumulation unmodified; see script header",
        "example_indices": "0..127",
        "num_examples": SAMPLES, "total_tokens": tokens, "moe_layers": n_moe,
        "env": {k: v for k, v in os.environ.items() if k.startswith("QWEN4_")},
        "timings": {"model_load_s": load_s, "calibration_forward_s": calib_s},
        "dequant_sanity": {str(k): v for k, v in sanity.items()},
        "gpus": torch.cuda.device_count(),
    })
    record["script_sha256"] = hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest()
    record_path.write_text(json.dumps(record, indent=2))
    del model
    torch.cuda.empty_cache()

# --------------------------------------------------------------------- solve
import scipy.optimize
from hope.cli import cli

scipy_calls = []
_min = scipy.optimize.minimize
def timed_minimize(*a, **kw):
    t = time.perf_counter()
    r = _min(*a, **kw)
    scipy_calls.append({"seconds": time.perf_counter() - t, "success": bool(r.success),
                        "status": int(r.status), "nit": int(r.nit), "message": str(r.message)})
    return r
scipy.optimize.minimize = timed_minimize   # timing/convergence capture only; result passthrough

solver = {}
for n in (128, 256):
    scipy_calls.clear()
    t = time.perf_counter()
    cli.main(["solve", "--obs-path", str(OUT / "obs.h5"), "--prune-num", str(n),
              "--out-path", str(OUT / f"pruneset_{n}.json")], standalone_mode=False)
    total = time.perf_counter() - t
    log = json.load(open(OUT / f"pruneset_{n}.json.log.json"))
    per_layer = []
    for li, call in enumerate(scipy_calls):
        L = log["layers"][str(li)]
        per_layer.append({"layer": li, **call, "obj_cont": L["cont_objective_val"], "obj_bin": L["bin_objective_val"]})
    solver[str(n)] = {"total_s": total, "per_layer": per_layer}
    cli.main(["baselines", "--obs-path", str(OUT / "obs.h5"), "--prune-num", str(n), "--method", "reap",
              "--out-path", str(OUT / f"pruneset_reap_{n}.json")], standalone_mode=False)
scipy.optimize.minimize = _min
record["solver"] = solver
record_path.write_text(json.dumps(record, indent=2))
print("done")
