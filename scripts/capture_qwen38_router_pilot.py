"""Capture native Qwen3.8-Flash-Next-FP8 routes for the CPU stability selector."""

import argparse
import hashlib
import inspect
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from select_router_stability import (
    CAPTURE_FORMAT,
    check_layer,
    rank_map,
    read_json,
    sample_positions,
    save_new,
    sha256_file,
)

MODEL = Path("/home/ubuntu/hf_cache/models--Qwen--Qwen3.8-Flash-Next-FP8/snapshots"
             "/236dfdf285828023ca3bcd3f37366c58a3469b13")
KERNEL = Path("/home/ubuntu/hf_cache/kernels--kernels-community--finegrained-fp8/snapshots"
              "/0e5764aa5c27d0f005117a92645156481540950a")
REPLAY_MULTIPLIERS = (0.02, 0.2, 2.0)
ROUTER_DIMENSIONS = (48, 512, 10, 2560)


def check_model_config(config):
    text = getattr(config, "text_config", None)
    dimensions = tuple(getattr(text, name, None) for name in (
        "num_hidden_layers", "num_experts", "num_experts_per_tok", "hidden_size"
    ))
    if config.model_type != "qwen4_exp" or dimensions != ROUTER_DIMENSIONS:
        raise ValueError(f"Unexpected router configuration for Qwen3.8-Flash-Next-FP8: {dimensions}")


def split_by_length(lengths, per_split, seed):
    if per_split < 2 or len(lengths) < 2 * per_split:
        raise ValueError("Need at least two disjoint sequences per split")
    ordered = sorted(range(len(lengths)), key=lengths.__getitem__)
    rng = random.Random(seed)
    fit, holdout = [], []
    for index in range(per_split):
        start = index * len(ordered) // per_split
        end = (index + 1) * len(ordered) // per_split
        left, right = rng.sample(ordered[start:end], 2)
        fit.append(left)
        holdout.append(right)
    return fit, holdout


def read_examples(inputs, manifest, model):
    metadata = read_json(manifest)
    examples = torch.load(inputs, map_location="cpu", weights_only=True)
    if (
        not isinstance(examples, list)
        or metadata["tokenized_examples_artifact"] != inputs.name
        or Path(metadata["tokenizer"]["name_or_path"]).resolve() != model.resolve()
        or metadata["packing"] or metadata["truncation"]
        or len(examples) != metadata["retained_count"]
        or len(examples) != len(metadata["retained_indices"])
        or len(examples) != len(metadata["token_lengths"])
        or len(examples) != len(metadata["tokenized_example_sha256"])
    ):
        raise ValueError("Prepared inputs do not match the unpacked calibration manifest")
    for position, tokens in enumerate(examples):
        if (
            not torch.is_tensor(tokens) or tokens.dtype != torch.long or tokens.ndim != 1
            or not 0 < tokens.numel() <= metadata["max_length"]
            or tokens.numel() != metadata["token_lengths"][position]
            or hashlib.sha256(tokens.numpy().tobytes()).hexdigest()
            != metadata["tokenized_example_sha256"][position]
        ):
            raise ValueError(f"Prepared input {position} does not match its manifest")
    return examples, metadata


def load_model(model_path, kernel_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments import qwen4_calibrate as calibration
    import kernels
    from transformers.integrations import hub_kernels

    calibration._patch_triton_kernel_compat()
    torch.backends.cuda.enable_cudnn_sdp(False)
    original_get_kernel = hub_kernels.get_kernel

    def get_local_fp8(kernel_name, *args, **kwargs):
        if kernel_name == "kernels-community/finegrained-fp8":
            return kernels.get_local_kernel(kernel_path)
        return original_get_kernel(kernel_name, *args, **kwargs)

    hub_kernels.get_kernel = get_local_fp8
    config = calibration.AutoConfig.from_pretrained(model_path, local_files_only=True)
    check_model_config(config)
    if torch.cuda.device_count() != 4:
        raise ValueError("The Qwen3.8-Flash-Next-FP8 device map needs four visible GPUs")
    model = calibration.AutoModelForImageTextToText.from_pretrained(
        model_path,
        device_map=calibration._qwen4_device_map(config),
        dtype=None,
        experts_implementation="grouped_mm",
        local_files_only=True,
        low_cpu_mem_usage=True,
        offload_state_dict=True,
        offload_buffers=True,
    ).eval()
    if model.get_experts_implementation().get("") != "grouped_mm":
        raise RuntimeError("The native model did not select grouped_mm")
    calibration._assert_fp8_loaded(model)
    calibration._keep_ngram_embedding_on_cpu(model)
    calibration._bridge_qwen4_ple_layer(model)
    return model


def stable_ranks(logits):
    return rank_map(logits.softmax(dim=1, dtype=torch.float32).argsort(
        dim=1, descending=True, stable=True
    ))


def replay_check(gate, row, weight, seed):
    """Compare matched-noise native GPU and selector CPU replay on sampled rows."""
    count = min(len(row["inputs"]), 32)
    positions = sample_positions(torch.ones(len(row["inputs"]), dtype=torch.bool), count)
    hidden = row["inputs"][positions]
    selected = row["selected_ids"][positions]
    direction = torch.randn(hidden.shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
    clean_ranks = stable_ranks(row["clean_logits"][positions]).gather(1, selected)
    historical_ranks = torch.arange(gate.top_k).expand_as(selected)
    native_hidden = hidden.to(gate.weight.device)
    native_direction = direction.to(gate.weight.device)
    results = {}
    for multiplier in REPLAY_MULTIPLIERS:
        def perturb(values, noise):
            variance = values.float().var(dim=1, unbiased=False, keepdim=True).clamp_min(
                torch.finfo(torch.float32).eps
            )
            return values + (noise * (variance * multiplier).sqrt()).to(values.dtype)

        native_perturbed = perturb(native_hidden, native_direction)
        cpu_perturbed = perturb(hidden, direction)
        native_logits, _, native_ids = gate(native_perturbed)
        native_logits = native_logits.cpu()
        native_ids = native_ids.cpu()
        cpu_logits = F.linear(cpu_perturbed, weight)
        native_ranks = stable_ranks(native_logits)
        cpu_ranks = stable_ranks(cpu_logits)
        cpu_ids = cpu_ranks.argsort(dim=1)[:, :gate.top_k]
        displacement_native = (native_ranks.gather(1, selected) - clean_ranks).abs()
        displacement_cpu = (cpu_ranks.gather(1, selected) - clean_ranks).abs()
        native_selected_ranks = native_ranks.gather(1, selected)
        cpu_selected_ranks = cpu_ranks.gather(1, selected)
        native_historical = (native_selected_ranks - historical_ranks).abs()
        cpu_historical = (cpu_selected_ranks - historical_ranks).abs()
        results[str(multiplier)] = {
            "rows": count,
            "routed_events": selected.numel(),
            "perturbed_entries_equal": int((native_perturbed.cpu() == cpu_perturbed).sum()),
            "perturbed_entries": hidden.numel(),
            "logit_entries_equal": int((native_logits == cpu_logits).sum()),
            "logit_entries": native_logits.numel(),
            "max_logit_abs_difference": float((native_logits.float() - cpu_logits.float()).abs().max()),
            "routed_displacements_equal": int((displacement_native == displacement_cpu).sum()),
            "historical_clean_routed_displacements_equal": int((native_historical == cpu_historical).sum()),
            "native_clean_convention_displacements_equal": int((native_historical == displacement_native).sum()),
            "native_clean_convention_max_displacement_difference": int((native_historical - displacement_native).abs().max()),
            "native_topk_set_rows_equal": int((
                native_ids.sort(dim=1).values == cpu_ids.sort(dim=1).values
            ).all(dim=1).sum()),
        }
    return results


def capture_sequence(model, gates, tokens, limit, ple):
    positions = sample_positions(torch.ones_like(tokens, dtype=torch.bool), limit)
    rows = {}
    ple_calls = []

    def record_gate(layer):
        def capture(gate, args, outputs):
            hidden = args[0].reshape(-1, gate.weight.shape[1])
            logits, _, selected = outputs
            if layer in rows or len(hidden) != len(tokens):
                raise RuntimeError(f"Unexpected native router call at layer {layer}")
            indices = positions.to(hidden.device)
            rows[layer] = {
                "inputs": hidden.index_select(0, indices).cpu(),
                "clean_logits": logits.index_select(0, indices).cpu(),
                "selected_ids": selected.index_select(0, indices).cpu(),
            }
        return capture

    def record_ple(module, args, result):
        ple_calls.append((args[0].device.type, module.weight.device.type, result.device.type))

    storage = ple.weight.untyped_storage().data_ptr()
    hooks = [gate.register_forward_hook(record_gate(layer)) for layer, gate in gates.items()]
    hooks.append(ple.register_forward_hook(record_ple))
    try:
        ids = tokens.unsqueeze(0).to(model.get_input_embeddings().weight.device)
        model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
    finally:
        for hook in hooks:
            hook.remove()
    if rows.keys() != gates.keys():
        raise RuntimeError("Did not capture all native router layers")
    if (
        len(ple_calls) != 1 or ple_calls[0][1] != "cpu" or ple_calls[0][0] != ple_calls[0][2]
        or storage != ple.weight.untyped_storage().data_ptr()
    ):
        raise RuntimeError(f"Full sequence did not use the resident CPU PLE table: {ple_calls}")
    return rows, positions.tolist()


@torch.inference_mode()
def run(args):
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Output must be a new file in an existing directory")
    if args.tokens_per_pack < 1 or args.cpu_threads < 1:
        raise ValueError("Tokens per pack and CPU threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    started = time.perf_counter()
    source = Path(__file__).resolve()
    calibration_source = source.parents[1] / "experiments/qwen4_calibrate.py"
    source_hash = sha256_file(source)
    calibration_source_hash = sha256_file(calibration_source)
    manifest = args.manifest or args.inputs.with_name("calibration_manifest.json")
    examples, data = read_examples(args.inputs, manifest, args.model)
    fit, holdout = split_by_length(data["token_lengths"], args.per_split, args.split_seed)
    print(f"Prespecified fit IDs: {fit}; holdout IDs: {holdout}", flush=True)
    model = load_model(args.model, args.kernel)
    loaded = time.perf_counter()
    layers = model.model.language_model.layers
    gates = {layer: block.mlp.gate for layer, block in enumerate(layers)}
    ple = layers[1].ple.ple_embedding.ngram_embedding
    weights = {layer: gate.weight.detach().cpu() for layer, gate in gates.items()}
    top_k = model.config.text_config.num_experts_per_tok
    expected_layers, experts, _, hidden_size = ROUTER_DIMENSIONS
    if len(gates) != expected_layers or any(
        gate.top_k != top_k or weights[layer].shape != (experts, hidden_size)
        for layer, gate in gates.items()
    ):
        raise RuntimeError("Loaded native gates do not match the Qwen3.8 router configuration")
    native_source = Path(inspect.getfile(type(gates[0])))
    packs, times, replay = {}, {}, {}
    clean_rank_diff = {"routed_events": 0, "different": 0, "max_absolute_rank_difference": 0}
    for pack in [*fit, *holdout]:
        pack_started = time.perf_counter()
        rows, positions = capture_sequence(model, gates, examples[pack], args.tokens_per_pack, ple)
        for layer, row in rows.items():
            _, logits, selected = check_layer(row, weights[layer], top_k)
            scores = logits.softmax(dim=1, dtype=torch.float32)
            cutoff = scores.topk(top_k, dim=1).values[:, -1:]
            if (scores.gather(1, selected) < cutoff).any():
                raise RuntimeError(f"Pack {pack} layer {layer} violates native top-k membership")
            clean_rank_shift = (stable_ranks(logits).gather(1, selected) - torch.arange(top_k)).abs()
            clean_rank_diff["routed_events"] += selected.numel()
            clean_rank_diff["different"] += int(clean_rank_shift.count_nonzero())
            clean_rank_diff["max_absolute_rank_difference"] = max(
                clean_rank_diff["max_absolute_rank_difference"], int(clean_rank_shift.max())
            )
            if pack == fit[0]:
                replay[layer] = replay_check(gates[layer], row, weights[layer], args.split_seed + layer)
        packs[pack] = {
            "layers": rows,
            "sequence_length": len(examples[pack]),
            "token_positions": positions,
            "source_dataset_row": data["retained_indices"][pack],
            "input_sha256": data["tokenized_example_sha256"][pack],
        }
        times[pack] = time.perf_counter() - pack_started
        print(f"Captured pack {pack}: {len(examples[pack])} tokens, {len(positions)} saved rows "
              f"per layer, {times[pack]:.2f}s", flush=True)
        if pack == fit[0]:
            print("Native capture smoke passed all router layers and the CPU PLE check", flush=True)

    import transformers

    capture = {
        "format": CAPTURE_FORMAT,
        "top_k": top_k,
        "gate_weights": weights,
        "packs": packs,
        "metadata": {
            "model": str(args.model.resolve()),
            "model_config_sha256": sha256_file(args.model / "config.json"),
            "checkpoint_index_sha256": sha256_file(args.model / "model.safetensors.index.json"),
            "fp8_kernel": str(args.kernel.resolve()),
            "transformers": transformers.__version__,
            "torch": str(torch.__version__),
            "native_router_source": str(native_source),
            "native_router_source_sha256": sha256_file(native_source),
            "capture_script_sha256": source_hash,
            "calibration_source_sha256": calibration_source_hash,
            "dataset": data["dataset"],
            "dataset_fingerprint": data["dataset_fingerprint"],
            "dataset_split": data["split"],
            "inputs": str(args.inputs.resolve()),
            "inputs_sha256": sha256_file(args.inputs),
            "inputs_manifest_sha256": sha256_file(manifest),
            "split_method": "seeded paired samples within equal-count sequence length strata",
            "split_seed": args.split_seed,
            "fit_pack_ids": fit,
            "holdout_pack_ids": holdout,
            "tokens_per_pack": args.tokens_per_pack,
            "noise_domain": "router-input hidden features",
            "ple": "resident CPU FP8 lookup using stock scaling; sampled scale check passed",
            "stable_vs_native_clean_ranks": clean_rank_diff,
            "matched_noise_validation": {"pack_id": fit[0], "layers": replay},
        },
        "timing_seconds": {
            "setup_and_load": loaded - started,
            "per_pack": times,
            "through_capture": time.perf_counter() - started,
        },
    }
    if source_hash != sha256_file(source) or calibration_source_hash != sha256_file(calibration_source):
        raise RuntimeError("Capture source changed during execution")
    save_new(args.output, lambda stream: torch.save(capture, stream))
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--kernel", type=Path, default=KERNEL)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-split", type=int, default=12)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--tokens-per-pack", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=8)
    run(parser.parse_args())
