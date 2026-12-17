"""Measure final-logit changes from a one-layer Qwen MoE-output perturbation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib
import time
from types import MethodType

import torch
from accelerate.utils import set_seed
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

import qwen4_calibrate as calibration


DEFAULT_MODEL_PATH = calibration.MODEL_PATH
OUTPUT_ROOT = pathlib.Path("artifacts/Qwen3.8-Flash-Next-FP8")


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output-dir", type=pathlib.Path)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument(
        "--batch-size", type=int, default=1,
        help="Examples per baseline/counterfactual forward (1 or 2).",
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--alpha", type=float, required=True,
        help="Noise amplitude fraction. Noise variance is alpha^2 * 2 * MoE-output variance.",
    )
    parser.add_argument("--layers", help="Optional comma-separated layer IDs for smoke runs.")
    parser.add_argument("--checkpoint-every-pairs", type=int, default=48)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.num_samples < 1 or args.max_length < 2:
        parser.error("--num-samples must be positive and --max-length must be at least 2")
    if args.batch_size not in (1, 2):
        parser.error("--batch-size must be 1 or 2")
    if not math.isfinite(args.alpha) or not 0 <= args.alpha < 1:
        parser.error("--alpha must be finite and in [0, 1)")
    if args.checkpoint_every_pairs < 1:
        parser.error("--checkpoint-every-pairs must be positive")
    if args.output_dir is None:
        layer_tag = "all-layers" if args.layers is None else "layers-" + args.layers.replace(",", "-")
        batch_tag = "" if args.batch_size == 1 else f"-batch{args.batch_size}"
        args.output_dir = OUTPUT_ROOT / (
            f"final-logit-sensitivity-{args.num_samples}-{args.max_length}-"
            f"seed{args.seed}{batch_tag}-{layer_tag}"
        )
    return args


def _parse_layers(value: str | None, count: int) -> list[int]:
    layers = list(range(count)) if value is None else [
        int(item.strip()) for item in value.split(",") if item.strip()
    ]
    if not layers or len(layers) != len(set(layers)):
        raise ValueError("Layer list must be non-empty and contain no duplicates")
    if min(layers) < 0 or max(layers) >= count:
        raise ValueError(f"Layer IDs must be in [0, {count})")
    return layers


def _collate_samples(samples: list[dict], indices: list[int], pad_token_id: int) -> dict:
    lengths = [int(samples[index]["input_ids"].shape[-1]) for index in indices]
    max_length = max(lengths)
    input_ids = torch.full((len(indices), max_length), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((len(indices), max_length), dtype=torch.long)
    for row, (sample_index, length) in enumerate(zip(indices, lengths)):
        input_ids[row, :length] = samples[sample_index]["input_ids"][0]
        attention_mask[row, :length] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def _load_model(model_path: str):
    calibration.MODEL_PATH = model_path
    calibration._patch_triton_kernel_compat()
    config = AutoConfig.from_pretrained(
        model_path, local_files_only=True, trust_remote_code=True
    )
    text_config = getattr(config, "text_config", config)
    if getattr(config, "model_type", None) != "qwen4_exp":
        raise RuntimeError(f"Expected qwen4_exp checkpoint, got {config.model_type!r}")
    device_map = _available_device_map(config)
    model = AutoModelForImageTextToText.from_pretrained(
        pretrained_model_name_or_path=model_path,
        device_map=device_map,
        dtype=None,
        experts_implementation="grouped_mm",
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
        offload_state_dict=True,
        offload_buffers=True,
    ).eval()
    implementation = model.get_experts_implementation().get("", "grouped_mm")
    if implementation != "grouped_mm":
        raise RuntimeError(f"Expected grouped_mm experts, got {implementation!r}")
    calibration._assert_fp8_loaded(model)
    calibration._keep_ngram_embedding_on_cpu(model)
    calibration._bridge_qwen4_ple_layer(model)
    calibration._patch_sensitivity_rotary_device(model)
    calibration._install_qwen4_capture_dispatch()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, config, text_config


def _available_device_map(config) -> dict[str, str]:
    """Use free GPUs for decoder weights and allow a lightly loaded head GPU."""
    if not torch.cuda.is_available() or torch.cuda.device_count() < 4:
        raise RuntimeError("Qwen3.8 logit calibration requires four visible CUDA devices")
    gib = 1024**3
    free_gib = [torch.cuda.mem_get_info(index)[0] / gib for index in range(4)]
    # The standard map uses all four GPUs for decoder blocks. If one GPU is
    # occupied, keep its use to the ~1.3 GB vocabulary head and place decoder
    # blocks on the other three GPUs. This avoids taking memory from another run.
    if min(free_gib[:3]) >= 66 and free_gib[3] >= 4 and free_gib[3] < 66:
        text = getattr(config, "text_config", config)
        layer_count = int(text.num_hidden_layers)
        if layer_count != 48:
            raise RuntimeError(f"Expected 48 decoder layers, found {layer_count}")
        mapping = {
            "model.visual": "cpu",
            "model.language_model.embed_tokens": "cuda:0",
            "model.language_model.hyper_connection_mixer": "cuda:2",
            "model.language_model.norm": "cuda:2",
            "lm_head": "cuda:3",
        }
        for layer in range(layer_count):
            mapping[f"model.language_model.layers.{layer}"] = (
                f"cuda:{min(layer // 16, 2)}"
            )
        layer_one = "model.language_model.layers.1"
        mapping.pop(layer_one)
        for child in (
            "linear_attn", "mlp", "attn_hyper_connection", "mlp_hyper_connection",
            "ple.key_proj", "ple.value_proj", "ple.norm_key", "ple.norm_query",
            "ple.norm_conv", "ple.conv1d",
        ):
            mapping[f"{layer_one}.{child}"] = "cuda:0"
        mapping[f"{layer_one}.ple.ple_embedding"] = "cpu"
        return mapping
    if min(free_gib) >= 66:
        return calibration._qwen4_device_map(config)
    raise RuntimeError(
        "Insufficient free GPU memory for the Qwen3.8 calibration device map. "
        f"Free memory by GPU: {[round(value, 1) for value in free_gib]} GiB; "
        "need about 66 GiB on GPUs 0-2 and 4 GiB on GPU 3, or about 66 GiB "
        "on every GPU."
    )


def _get_logits(output) -> torch.Tensor:
    logits = getattr(output, "logits", None)
    if logits is None and isinstance(output, dict):
        logits = output.get("logits")
    if not torch.is_tensor(logits) or logits.ndim != 3:
        raise RuntimeError("Expected final logits with shape [batch, sequence, vocabulary]")
    return logits


def _first_output(output):
    if torch.is_tensor(output):
        return output, lambda changed: changed
    if isinstance(output, tuple) and output and torch.is_tensor(output[0]):
        return output[0], lambda changed: (changed, *output[1:])
    if isinstance(output, list) and output and torch.is_tensor(output[0]):
        return output[0], lambda changed: [changed, *output[1:]]
    raise RuntimeError(f"Unsupported MoE module output type: {type(output).__name__}")


def _make_moe_hook(layer: int, context: dict, alpha: float, seed: int, layer_count: int):
    def hook(_module, _args, output):
        if context["target_layer"] != layer:
            return None
        value, rebuild = _first_output(output)
        if not value.is_floating_point():
            raise RuntimeError(f"Layer {layer} MoE output is not floating point")

        batch_size, sequence_length, hidden_size = value.shape
        flat = value.reshape(-1, hidden_size).float()
        variance = flat.var(dim=-1, unbiased=False, keepdim=True)
        noise = torch.empty_like(flat)
        for row, sample_index in enumerate(context["sample_indices"]):
            generator = torch.Generator(device=value.device)
            pair_seed = seed + sample_index * layer_count + layer
            generator.manual_seed(pair_seed % (2**63 - 1))
            row_start = row * sequence_length
            row_end = row_start + sequence_length
            noise[row_start:row_end] = torch.randn(
                (sequence_length, hidden_size),
                device=value.device,
                dtype=torch.float32,
                generator=generator,
            )
        requested = noise * torch.sqrt((2.0 * variance).clamp_min(0.0)) * alpha
        # Measure the noise that is actually added after the model dtype rounds it.
        changed = value + requested.reshape_as(value).to(value.dtype)
        actual_delta = changed.float() - value.float()
        rows = []
        row_valid = context["attention_mask"].to(value.device).bool()
        actual_by_row = actual_delta
        requested_by_row = requested.reshape(batch_size, sequence_length, hidden_size)
        variance_by_row = variance.reshape(batch_size, sequence_length, 1)
        for row in range(batch_size):
            selected = row_valid[row]
            actual_row = actual_by_row[row, selected]
            requested_row = requested_by_row[row, selected]
            variance_row = variance_by_row[row, selected]
            rows.append(torch.stack((
                actual_row.mean(),
                actual_row.var(unbiased=False),
                2.0 * alpha**2 * variance_row.mean(),
                variance_row.mean(),
                requested_row.var(unbiased=False),
                (actual_row != 0).float().mean(),
            )))
        context["noise_stats"] = torch.stack(rows).detach().cpu().tolist()
        context["hook_calls"] += 1
        return rebuild(changed)

    return hook


def _score(
    baseline: torch.Tensor,
    candidate: torch.Tensor,
    attention_mask: torch.Tensor,
    token_chunk_size: int = 32,
) -> list[tuple[float, float, float]]:
    if baseline.shape != candidate.shape:
        raise RuntimeError("Baseline and perturbed logits have different shapes")
    if baseline.device != candidate.device:
        raise RuntimeError("Baseline and perturbed logits must share a device")
    batch_size, token_count = baseline.shape[:2]
    mask = attention_mask.to(baseline.device, dtype=torch.float64)
    delta_rms_sum = torch.zeros(batch_size, dtype=torch.float64, device=baseline.device)
    baseline_rms_sum = torch.zeros(batch_size, dtype=torch.float64, device=baseline.device)
    valid_token_count = mask.sum(dim=-1).clamp_min(1)
    flip_count = torch.zeros(batch_size, dtype=torch.float64, device=baseline.device)
    for start in range(0, token_count, token_chunk_size):
        end = min(start + token_chunk_size, token_count)
        base = baseline[:, start:end].float()
        changed = candidate[:, start:end].float()
        chunk_mask = mask[:, start:end]
        delta_rms = (changed - base).square().mean(dim=-1).sqrt().double()
        base_rms = base.square().mean(dim=-1).sqrt().double()
        delta_rms_sum += (delta_rms * chunk_mask).sum(dim=-1)
        baseline_rms_sum += (base_rms * chunk_mask).sum(dim=-1)
        flip_count += ((changed.argmax(dim=-1) != base.argmax(dim=-1)).double() * chunk_mask).sum(dim=-1)
    delta_mean = delta_rms_sum / valid_token_count
    relative = delta_mean / (baseline_rms_sum / valid_token_count).clamp_min(1e-12)
    flips = flip_count / valid_token_count
    values = torch.stack((delta_mean, relative, flips), dim=-1).detach().cpu().tolist()
    return [tuple(float(value) for value in row) for row in values]


def _make_layer_replay_hook(layer: int, context: dict):
    """Capture detached baseline layer outputs for prefix replay."""
    def hook(_module, _args, output):
        if not torch.is_tensor(output):
            raise RuntimeError(f"Decoder layer {layer} did not return a tensor")
        if context["capture_layers"]:
            context["layer_outputs"][layer] = output.detach()
        return None

    return hook


def _enable_layer_prefix_replay(layers, context: dict):
    """Replace each layer's forward with a cached-output fast path for prefixes."""
    originals = []
    for layer, module in sorted(layers.items()):
        original_forward = module.forward

        def forward(self, *args, _original=original_forward, _layer=layer, **kwargs):
            target = context["target_layer"]
            if not context["capture_layers"] and target is not None and _layer < target:
                cached = context["layer_outputs"].get(_layer)
                if cached is None:
                    raise RuntimeError(f"Missing cached baseline output for decoder layer {_layer}")
                return cached
            return _original(*args, **kwargs)

        module.forward = MethodType(forward, module)
        originals.append((module, original_forward))
    return originals


def _sync_tensor_device(tensor: torch.Tensor) -> None:
    if tensor.is_cuda:
        torch.cuda.synchronize(tensor.device)


def _save_checkpoint(path: pathlib.Path, payload: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _write_results(
    out_dir: pathlib.Path, layers: list[int], arrays: dict, suffix: str = ""
) -> None:
    rows = []
    for col, layer in enumerate(layers):
        scores = arrays["scores"][:, col]
        valid = torch.isfinite(scores)
        if valid.any():
            chosen = scores[valid]
            rows.append({
                "layer": layer,
                "completed_examples": int(valid.sum()),
                "mean_logit_rms_delta": float(chosen.mean()),
                "std_logit_rms_delta": float(chosen.std(unbiased=False)),
                "mean_relative_logit_rms_delta": float(arrays["relative"][valid, col].mean()),
                "mean_top1_flip_rate": float(arrays["flip_rate"][valid, col].mean()),
            })
    stem = "layer_logit_sensitivity" + suffix
    with (out_dir / f"{stem}.csv").open("w", newline="") as handle:
        fields = list(rows[0]) if rows else ["layer"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    torch.save(
        {**arrays, "layer_ids": layers}, out_dir / f"{stem}.pt"
    )


def _completed_prefix_samples(arrays: dict) -> int:
    complete = torch.isfinite(arrays["scores"]).all(dim=1)
    count = 0
    for is_complete in complete.tolist():
        if not is_complete:
            break
        count += 1
    return count


def _write_convergence_trace(
    out_dir: pathlib.Path, layers: list[int], arrays: dict, completed_samples: int
) -> None:
    fields = (
        "sample_count", "layer", "sample_logit_rms_delta",
        "running_mean_logit_rms_delta", "running_std_logit_rms_delta",
        "change_from_previous_mean", "relative_change_percent",
    )
    path = out_dir / "layer_sensitivity_convergence.csv"
    previous_means = [None] * len(layers)
    counts = torch.arange(1, completed_samples + 1, dtype=torch.float64)
    rows = []
    for sample_count in range(1, completed_samples + 1):
        values = arrays["scores"][:sample_count]
        means = values.mean(dim=0)
        stds = values.std(dim=0, unbiased=False)
        current_scores = arrays["scores"][sample_count - 1]
        for col, layer in enumerate(layers):
            previous = previous_means[col]
            change = None if previous is None else float(means[col] - previous)
            relative_change = (
                None if previous is None
                else 100.0 * change / max(abs(float(previous)), 1e-12)
            )
            rows.append({
                "sample_count": sample_count,
                "layer": layer,
                "sample_logit_rms_delta": float(current_scores[col]),
                "running_mean_logit_rms_delta": float(means[col]),
                "running_std_logit_rms_delta": float(stds[col]),
                "change_from_previous_mean": change,
                "relative_change_percent": relative_change,
            })
            previous_means[col] = float(means[col])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    if completed_samples == 0:
        return
    landmark_counts = [count for count in (10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
                       if count <= completed_samples]
    summary_rows = []
    final_means = arrays["scores"][:completed_samples].mean(dim=0)
    previous_at_landmark = {}
    for sample_count in landmark_counts:
        means = arrays["scores"][:sample_count].mean(dim=0)
        for col, layer in enumerate(layers):
            previous = previous_at_landmark.get(layer)
            current = float(means[col])
            summary_rows.append({
                "sample_count": sample_count,
                "layer": layer,
                "running_mean_logit_rms_delta": current,
                "change_from_previous_landmark": (
                    None if previous is None else current - previous
                ),
                "relative_change_percent_from_previous_landmark": (
                    None if previous is None
                    else 100.0 * (current - previous) / max(abs(previous), 1e-12)
                ),
                "relative_deviation_from_current_final_percent": (
                    100.0 * (current - float(final_means[col]))
                    / max(abs(float(final_means[col])), 1e-12)
                ),
            })
            previous_at_landmark[layer] = current
    landmark_fields = [
        "sample_count",
        "layer",
        "running_mean_logit_rms_delta",
        "change_from_previous_landmark",
        "relative_change_percent_from_previous_landmark",
        "relative_deviation_from_current_final_percent",
    ]
    with (out_dir / "layer_sensitivity_convergence_landmarks.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(summary_rows[0]) if summary_rows else landmark_fields,
        )
        writer.writeheader()
        writer.writerows(summary_rows)


def _save_sample_snapshot(
    out_dir: pathlib.Path,
    sample_count: int,
    layers: list[int],
    arrays: dict,
    settings: dict,
    settings_hash: str,
    sample_set_sha256: str,
) -> None:
    suffix = f"_at_{sample_count}_samples"
    snapshot_arrays = {
        key: value[:sample_count].clone() for key, value in arrays.items()
    }
    snapshot = {
        **settings,
        "settings_sha256": settings_hash,
        "sample_set_sha256": sample_set_sha256,
        "completed_samples": sample_count,
        "completed_pairs": int(torch.isfinite(snapshot_arrays["scores"]).sum()),
        "status": "complete" if sample_count == settings["num_samples"] else "partial",
        "arrays": snapshot_arrays,
        "layer_ids": list(layers),
    }
    path = out_dir / f"calibration_state_{sample_count}_samples.pt"
    temporary = path.with_suffix(".tmp")
    torch.save(snapshot, temporary)
    temporary.replace(path)
    _write_results(out_dir, layers, snapshot_arrays, suffix=suffix)


def _save_reached_sample_snapshots(
    out_dir: pathlib.Path,
    completed_samples: int,
    num_samples: int,
    layers: list[int],
    arrays: dict,
    settings: dict,
    settings_hash: str,
    sample_set_sha256: str,
) -> None:
    for sample_count in (25, 50, 75, 100):
        path = out_dir / f"calibration_state_{sample_count}_samples.pt"
        if completed_samples >= sample_count and sample_count <= num_samples and not path.exists():
            _save_sample_snapshot(
                out_dir,
                sample_count,
                layers,
                arrays,
                settings,
                settings_hash,
                sample_set_sha256,
            )


def main() -> None:
    args = _args()
    checkpoint_path = args.output_dir / "logit_sensitivity_checkpoint.pt"
    if args.resume and not checkpoint_path.is_file():
        raise FileNotFoundError("No checkpoint exists for --resume")
    if not args.resume and args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output_dir}")

    set_seed(args.seed)
    calibration.MODEL_PATH = args.model_path
    calibration.DATASET_NAME = "theblackcat102/evol-codealpaca-v1"
    calibration.DATASET_SPLIT = "train"
    calibration.MODEL_MAX_LENGTH = args.max_length
    calibration.MAX_SAMPLES = args.num_samples
    calibration.SEED = args.seed
    model, config, text_config = _load_model(args.model_path)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path, local_files_only=True, trust_remote_code=True
    )
    samples, manifest = calibration._prepare_sensitivity_samples(tokenizer)

    layer_modules = {}
    for name, module in model.named_modules():
        if hasattr(module, "experts") and hasattr(module, "gate"):
            layer = calibration._layer_index(name)
            if layer is not None:
                layer_modules[layer] = module
    layer_count = int(getattr(text_config, "num_hidden_layers", 0))
    if layer_count != 48 or sorted(layer_modules) != list(range(layer_count)):
        raise RuntimeError(f"Expected 48 MoE layers, found {sorted(layer_modules)}")
    layers = _parse_layers(args.layers, layer_count)

    settings = {
        "model_path": args.model_path,
        "model_type": config.model_type,
        "dataset": calibration.DATASET_NAME,
        "split": calibration.DATASET_SPLIT,
        "num_samples": args.num_samples,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "seed": args.seed,
        "alpha": args.alpha,
        "variance_multiplier": 2.0,
        "variance_estimator": "population variance across each token's hidden dimensions",
        "pack_samples": False,
        "truncate": False,
        "layers": layers,
        "sample_set_sha256": manifest["sample_set_sha256"],
    }
    settings_hash = hashlib.sha256(
        json.dumps(settings, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume:
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved["settings_hash"] != settings_hash:
            raise RuntimeError("Checkpoint settings do not match this run")
        if saved["sample_set_sha256"] != manifest["sample_set_sha256"]:
            raise RuntimeError("Checkpoint sample set does not match this run")
        arrays = saved["arrays"]
    else:
        shape = (args.num_samples, len(layers))
        arrays = {
            "scores": torch.full(shape, float("nan"), dtype=torch.float64),
            "relative": torch.full(shape, float("nan"), dtype=torch.float64),
            "flip_rate": torch.full(shape, float("nan"), dtype=torch.float64),
        }
        (args.output_dir / "metadata.json").write_text(
            json.dumps({**settings, "settings_sha256": settings_hash, "status": "running"}, indent=2) + "\n"
        )
    (args.output_dir / "sample_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    context = {
        "target_layer": None,
        "sample_indices": [],
        "attention_mask": None,
        "hook_calls": 0,
        "noise_stats": None,
        "capture_layers": False,
        "layer_outputs": {},
    }
    decoder_layers = {
        layer: model.model.language_model.layers[layer] for layer in range(layer_count)
    }
    layer_forward_restores = _enable_layer_prefix_replay(decoder_layers, context)
    layer_handles = [
        module.register_forward_hook(_make_layer_replay_hook(layer, context))
        for layer, module in decoder_layers.items()
    ]
    moe_handles = [
        module.register_forward_hook(
            _make_moe_hook(layer, context, args.alpha, args.seed, layer_count)
        )
        for layer, module in layer_modules.items()
    ]
    input_device = model.get_input_embeddings().weight.device
    pair_times, baseline_times, noise_stats = [], [], []
    started = time.perf_counter()
    progress = tqdm(total=args.num_samples * len(layers), desc="Logit perturbations", unit="pair")
    progress.update(int(torch.isfinite(arrays["scores"]).sum()))
    pairs_since_save = 0
    try:
        # Preserve the deterministic random permutation from sample preparation.
        # This makes the convergence trace reflect the selected calibration order.
        sample_order = list(range(len(samples)))
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            eos_token_id = tokenizer.eos_token_id
            pad_token_id = eos_token_id[0] if isinstance(eos_token_id, list) else eos_token_id
        if pad_token_id is None:
            raise RuntimeError("Tokenizer must define a pad or EOS token for batched inputs")
        for offset in range(0, len(sample_order), args.batch_size):
            batch_indices = sample_order[offset : offset + args.batch_size]
            if all(torch.isfinite(arrays["scores"][index]).all() for index in batch_indices):
                continue
            context["sample_indices"] = batch_indices
            context["layer_outputs"].clear()
            inputs = {
                **_collate_samples(samples, batch_indices, int(pad_token_id)),
                "use_cache": False,
                "return_dict": True,
            }
            inputs["input_ids"] = inputs["input_ids"].to(input_device)
            inputs["attention_mask"] = inputs["attention_mask"].to(input_device)
            context["attention_mask"] = inputs["attention_mask"]
            context["target_layer"] = None
            context["capture_layers"] = True
            tic = time.perf_counter()
            with torch.inference_mode():
                baseline = _get_logits(model(**inputs))
            _sync_tensor_device(baseline)
            baseline_times.append(time.perf_counter() - tic)
            context["capture_layers"] = False
            if len(context["layer_outputs"]) != layer_count:
                raise RuntimeError(
                    f"Captured {len(context['layer_outputs'])}/{layer_count} baseline decoder outputs"
                )

            for col, layer in enumerate(layers):
                active_rows = [
                    row for row, sample_index in enumerate(batch_indices)
                    if not torch.isfinite(arrays["scores"][sample_index, col])
                ]
                if not active_rows:
                    continue
                context["target_layer"] = layer
                context["hook_calls"] = 0
                context["noise_stats"] = None
                tic = time.perf_counter()
                with torch.inference_mode():
                    candidate = _get_logits(model(**inputs))
                if context["hook_calls"] != 1:
                    raise RuntimeError(
                        f"Layer {layer} hook ran {context['hook_calls']} times; expected once"
                    )
                row_scores = _score(baseline, candidate, inputs["attention_mask"])
                pair_times.append(time.perf_counter() - tic)
                stat_names = (
                    "mean", "variance", "target_variance", "output_variance",
                    "requested_variance", "actual_nonzero_fraction",
                )
                for row in active_rows:
                    sample_index = batch_indices[row]
                    primary, relative, flips = row_scores[row]
                    arrays["scores"][sample_index, col] = primary
                    arrays["relative"][sample_index, col] = relative
                    arrays["flip_rate"][sample_index, col] = flips
                    noise_stats.append({
                        "layer": layer,
                        "sample": sample_index,
                        **dict(zip(stat_names, context["noise_stats"][row])),
                    })
                    progress.update(1)
                    pairs_since_save += 1
                    if pairs_since_save >= args.checkpoint_every_pairs:
                        _save_checkpoint(checkpoint_path, {
                            "arrays": arrays,
                            "settings_hash": settings_hash,
                            "sample_set_sha256": manifest["sample_set_sha256"],
                            "completed_pairs": int(torch.isfinite(arrays["scores"]).sum()),
                        })
                        pairs_since_save = 0
                del candidate
            context["target_layer"] = None
            context["layer_outputs"].clear()
            del baseline

            completed_samples = _completed_prefix_samples(arrays)
            if completed_samples:
                _write_convergence_trace(
                    args.output_dir, layers, arrays, completed_samples
                )
                _save_reached_sample_snapshots(
                    args.output_dir,
                    completed_samples,
                    args.num_samples,
                    layers,
                    arrays,
                    settings,
                    settings_hash,
                    manifest["sample_set_sha256"],
                )
    finally:
        progress.close()
        for handle in layer_handles + moe_handles:
            handle.remove()
        for module, original_forward in layer_forward_restores:
            module.forward = original_forward

    completed = int(torch.isfinite(arrays["scores"]).sum())
    expected = args.num_samples * len(layers)
    _save_checkpoint(checkpoint_path, {
        "arrays": arrays,
        "settings_hash": settings_hash,
        "sample_set_sha256": manifest["sample_set_sha256"],
        "completed_pairs": completed,
    })
    _write_results(args.output_dir, layers, arrays)
    completed_samples = _completed_prefix_samples(arrays)
    if completed_samples:
        _write_convergence_trace(args.output_dir, layers, arrays, completed_samples)
        _save_reached_sample_snapshots(
            args.output_dir,
            completed_samples,
            args.num_samples,
            layers,
            arrays,
            settings,
            settings_hash,
            manifest["sample_set_sha256"],
        )
    noise_means = [item["mean"] for item in noise_stats]
    variance_ratios = [
        item["variance"] / item["target_variance"]
        for item in noise_stats if item["target_variance"] > 0
    ]
    mean_baseline = sum(baseline_times) / max(len(baseline_times), 1)
    mean_perturbed = sum(pair_times) / max(len(pair_times), 1)
    projected_baseline_batches = math.ceil(100 / args.batch_size)
    projected_candidate_batches = projected_baseline_batches * layer_count
    projected_seconds = (
        projected_baseline_batches * mean_baseline
        + projected_candidate_batches * mean_perturbed
    )
    runtime = {
        "batch_size": args.batch_size,
        "measured_baseline_forward_mean_seconds": mean_baseline,
        "measured_perturbed_forward_mean_seconds": mean_perturbed,
        "projected_100_example_baseline_seconds": projected_baseline_batches * mean_baseline,
        "projected_100_example_perturbed_seconds": projected_candidate_batches * mean_perturbed,
        "projected_100_example_total_seconds": projected_seconds,
        "projected_100_example_total_hours": projected_seconds / 3600,
    }
    metadata = {
        **settings,
        "settings_sha256": settings_hash,
        "status": "complete" if completed == expected else "partial",
        "completed_pairs": completed,
        "expected_pairs": expected,
        "baseline_forward_count_this_run": len(baseline_times),
        "perturbed_forward_count_this_run": len(pair_times),
        "runtime": runtime,
        "noise_diagnostics": {
            "mean_noise_mean": sum(noise_means) / max(len(noise_means), 1),
            "mean_actual_to_target_variance_ratio": (
                sum(variance_ratios) / len(variance_ratios) if variance_ratios else None
            ),
            "mean_actual_nonzero_fraction": (
                sum(item["actual_nonzero_fraction"] for item in noise_stats) / max(len(noise_stats), 1)
            ),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (args.output_dir / "run_status.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    if completed != expected:
        raise RuntimeError(f"Only completed {completed}/{expected} sample-layer pairs")


if __name__ == "__main__":
    main()
