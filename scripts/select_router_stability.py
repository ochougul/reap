#!/usr/bin/env python3
"""Capture a few clean router inputs and propose stability noise and rank tolerance."""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
import statistics
import tempfile
import time
from hashlib import file_digest, sha256
from pathlib import Path

import torch
import torch.nn.functional as F


CAPTURE_FORMAT = "reap.router-stability-capture.v1"
MODEL_REPO = "Qwen/Qwen4-35B-A3B"
MODEL_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
GATE_KEY = "model.language_model.layers.{}.mlp.gate.weight"
PLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding."
PLE_SHAPE = (160003584, 128)
PLE_HASH = "e777baa9cd999d82c13ff4abefdf3ba2fe50be385ede6b959313bf99526536bd"
DEFAULT_MULTIPLIERS = (.005, .02, .05, .1, .2, .5, 1., 2., 5.)
DEFAULT_DELTAS = (0, 1, 2, 3, 4)


def read_json(path):
    return json.loads(path.read_text())


def sha256_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save_new(path, write):
    """Publish a complete output without replacing an existing result."""
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.close()
            path.hardlink_to(temporary)
        finally:
            temporary.unlink()


def load_packs(path, manifest_path):
    manifest = read_json(manifest_path)
    digest = sha256_file(path)
    if (
        manifest.get("model") != MODEL_REPO
        or manifest.get("model_revision") != MODEL_REVISION
        or manifest.get("artifacts", {}).get(path.name, {}).get("sha256") != digest
    ):
        raise ValueError("Calibration manifest does not match the packed input or Qwen4 revision")
    data = torch.load(path, map_location="cpu", weights_only=True)
    ids, mask = data["input_ids"], data["attention_mask"]
    if (
        ids.dtype != torch.long or mask.dtype != torch.long
        or ids.ndim != 2 or ids.shape != mask.shape
        or list(ids.shape) != [manifest.get("sequence_count"), manifest.get("sequence_width")]
        or (ids < 0).any() or ((mask != 0) & (mask != 1)).any()
    ):
        raise ValueError("Expected manifest-sized int64 input IDs and binary attention masks")
    counts = mask.sum(dim=1)
    if (
        (counts == 0).any()
        or counts.tolist() != manifest.get("valid_tokens_per_pack")
        or int(counts.sum()) != manifest.get("nonpadding_tokens")
    ):
        raise ValueError("Packed attention masks differ from the calibration manifest")
    return ids, mask, digest


def load_native_qwen4(model_dir, model_receipt, ple_proof):
    import transformers
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForConditionalGeneration

    model_dir = model_dir.resolve()
    model = read_json(model_receipt)
    if (
        model.get("status") != "verified"
        or model.get("repo") != MODEL_REPO
        or model.get("revision") != MODEL_REVISION
        or Path(model.get("path", "")).resolve() != model_dir
    ):
        raise ValueError("Model receipt does not verify the requested local Qwen4 checkpoint")
    proof = read_json(ple_proof)
    native_source = Path(inspect.getfile(Qwen4MoeForConditionalGeneration))
    if (
        proof.get("status") != "verified"
        or proof.get("shards") != 128
        or Path(proof.get("model", "")).resolve() != model_dir
        or proof.get("native_materialized_sha256") != PLE_HASH
        or proof.get("original_shards_concat_sha256") != PLE_HASH
        or proof.get("transformers_version") != transformers.__version__
        or proof.get("installed_model_source_sha256") != sha256_file(native_source)
    ):
        raise ValueError("PLE proof does not match the requested checkpoint and installed native Qwen4 source")

    replica, report = Qwen4MoeForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16, experts_implementation="eager",
        local_files_only=True, output_loading_info=True,
    )
    errors = ("missing_keys", "unexpected_keys", "mismatched_keys", "conversion_errors", "error_msgs")
    if any(report.get(key) for key in errors):
        raise RuntimeError(f"Native Qwen4 checkpoint did not load exactly: {report}")
    replica.eval()
    text = replica.model.language_model
    if (
        len(text.layers) != 40
        or text.config.hidden_size != 2048
        or text.config.num_experts != 256
        or text.config.num_experts_per_tok != 8
    ):
        raise ValueError("Unexpected Qwen4 text router configuration")
    ple_parent = text.layers[1].ple.ple_embedding
    embedding = ple_parent.ngram_embedding
    weight = embedding.weight
    if (
        tuple(weight.shape) != PLE_SHAPE or weight.dtype != torch.bfloat16
        or weight.device.type != "cpu" or not weight.is_contiguous()
    ):
        raise ValueError("Unexpected native Qwen4 CPU PLE table shape, dtype or layout")
    # The native PLE moves only lookup results to the text model device.
    ple_parent.ngram_embedding = None
    try:
        text.to("cuda:0")
    finally:
        ple_parent.ngram_embedding = embedding
    for name, parameter in replica.named_parameters():
        expected = "cuda" if name.startswith("model.language_model.") and parameter is not weight else "cpu"
        if parameter.device.type != expected:
            raise RuntimeError(f"Unexpected parameter placement for {name}: {parameter.device}")
    if any(hasattr(module, "_hf_hook") for module in replica.modules()):
        raise RuntimeError("Native Qwen4 placement installed Accelerate hooks")
    return text, ple_parent


def verify_ple(ple_parent, model_dir):
    from safetensors import safe_open

    embedding = ple_parent.ngram_embedding
    weight = embedding.weight.detach()
    digest = sha256()
    for rows in weight.split(1_250_028):
        digest.update(memoryview(rows.view(torch.uint8).numpy()))
    if digest.hexdigest() != PLE_HASH:
        raise ValueError("Native PLE table bytes differ from the pinned Qwen4 revision")
    indices = torch.linspace(0, weight.shape[0] - 1, steps=16, dtype=torch.float64).long()
    actual = embedding(indices)
    if actual.dtype != weight.dtype or not torch.equal(actual.view(torch.int16), weight[indices].view(torch.int16)):
        raise ValueError("Native PLE lookup differs from checkpoint BF16 rows")
    index = read_json(model_dir / "model.safetensors.index.json")["weight_map"]
    for field in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        key = PLE_PREFIX + field
        with safe_open(model_dir / index[key], framework="pt", device="cpu") as shard:
            expected = shard.get_tensor(key)
        actual = getattr(ple_parent, field).cpu()
        if actual.dtype != expected.dtype or not torch.equal(actual, expected):
            raise ValueError(f"Native PLE lookup buffer differs from checkpoint: {field}")


def sample_positions(mask, limit):
    """Take the center of equal-width bins over valid positions for the full pack."""
    valid = mask.nonzero().flatten()
    count = min(len(valid), limit)
    return valid[(torch.arange(count) * 2 + 1) * len(valid) // (2 * count)]


def capture_pack(text, embedding, input_ids, mask, positions):
    layers = {}
    lookup_devices = []

    def make_gate_hook(layer_id):
        def capture(gate, args, outputs):
            if layer_id in layers:
                raise RuntimeError(f"Router {layer_id} was called twice in one pack")
            logits, _, selected_ids = outputs
            hidden = args[0].reshape(-1, gate.weight.shape[1])
            if hidden.shape[0] != mask.numel():
                raise RuntimeError(f"Router {layer_id} did not receive every packed position")
            layers[layer_id] = {
                "inputs": hidden.index_select(0, positions),
                "clean_logits": logits.index_select(0, positions),
                "selected_ids": selected_ids.index_select(0, positions),
            }

        return capture

    def trace_lookup(module, inputs, output):
        lookup_devices.append((inputs[0].device.type, output.device.type))

    hooks = [
        layer.mlp.gate.register_forward_hook(make_gate_hook(layer_id))
        for layer_id, layer in enumerate(text.layers)
    ]
    hooks.append(embedding.register_forward_hook(trace_lookup))
    storage = embedding.weight.untyped_storage().data_ptr()
    try:
        text(input_ids=input_ids, attention_mask=mask, use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    if lookup_devices != [("cpu", "cpu")] or storage != embedding.weight.untyped_storage().data_ptr():
        raise RuntimeError(f"Native pack did not use the verified CPU PLE table: {lookup_devices}")
    if set(layers) != set(range(len(text.layers))):
        raise RuntimeError("Some native router layers were not captured")
    return {
        layer: {name: tensor.cpu() for name, tensor in row.items()}
        for layer, row in layers.items()
    }


@torch.inference_mode()
def capture_qwen4(args):
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    if args.tokens_per_pack < 1 or args.threads < 1 or args.seed < 0:
        raise ValueError("Token cap and thread count must be positive and seed nonnegative")
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        raise RuntimeError("Fresh Qwen4 capture requires a visible CUDA GPU")
    torch.use_deterministic_algorithms(True)
    ids, masks, input_digest = load_packs(
        args.inputs, args.inputs_manifest or args.inputs.with_name("calibration_manifest.json")
    )
    pack_ids = args.pack_ids
    if pack_ids is None:
        if not 1 <= args.pack_count <= len(ids):
            raise ValueError("Pack count must be between one and the input pack count")
        pack_ids = random.Random(args.seed).sample(range(len(ids)), args.pack_count)
    if len(pack_ids) != len(set(pack_ids)) or any(not 0 <= p < len(ids) for p in pack_ids):
        raise ValueError("Pack IDs must be unique zero-based row IDs in the input tensor")
    start_load = time.monotonic()
    print(f"Loading native Qwen4 on {torch.cuda.get_device_name(0)}", flush=True)
    text, ple_parent = load_native_qwen4(args.model, args.model_receipt, args.ple_proof)
    torch.cuda.synchronize()
    load_time = time.monotonic() - start_load
    start_ple = time.monotonic()
    print(f"Loaded in {load_time:.2f}s. Verifying the resident CPU PLE table.", flush=True)
    verify_ple(ple_parent, args.model)
    ple_time = time.monotonic() - start_ple
    print(f"Verified PLE in {ple_time:.2f}s. Capturing pack IDs {pack_ids}.", flush=True)
    pack_seconds = {}
    packs = {}
    for pack_id in pack_ids:
        start_pack = time.monotonic()
        positions = sample_positions(masks[pack_id], args.tokens_per_pack)
        packed_mask = masks[pack_id:pack_id + 1]
        layers = capture_pack(
            text, ple_parent.ngram_embedding, ids[pack_id:pack_id + 1].cuda(),
            packed_mask.cuda(), positions.cuda(),
        )
        packs[pack_id] = {"valid_tokens": int(packed_mask.sum()), "positions": positions, "layers": layers}
        pack_seconds[pack_id] = time.monotonic() - start_pack
        print(f"Pack {pack_id}: {len(positions)} router rows per layer in {pack_seconds[pack_id]:.2f}s", flush=True)
    gate_weights = {i: layer.mlp.gate.weight.detach().cpu() for i, layer in enumerate(text.layers)}
    result = {
        "format": CAPTURE_FORMAT,
        "top_k": text.config.num_experts_per_tok,
        "gate_weights": gate_weights,
        "packs": packs,
        "metadata": {
            "model": MODEL_REPO, "model_revision": MODEL_REVISION, "ple_sha256": PLE_HASH,
            "model_receipt_sha256": sha256_file(args.model_receipt),
            "ple_proof_sha256": sha256_file(args.ple_proof),
            "inputs_sha256": input_digest, "input_width": ids.shape[1],
            "pack_selection_seed": args.seed, "token_policy": "center of equal-width valid-position bins",
            "device": torch.cuda.get_device_name(0), "torch_version": str(torch.__version__),
        },
        "timing_seconds": {
            "load": load_time, "verify_ple": ple_time, "packs": pack_seconds,
            "before_write": time.monotonic() - started,
        },
    }
    save_new(args.output, lambda stream: torch.save(result, stream))
    print(f"Wrote {args.output} in {time.monotonic() - started:.2f}s total", flush=True)


def read_capture(path):
    result = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if result.get("format") != CAPTURE_FORMAT:
        raise ValueError(f"Expected capture format {CAPTURE_FORMAT}")
    return result


def read_legacy_audit(path, model, use_saved_noise):
    from safetensors import safe_open

    audit = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not audit:
        raise ValueError("Legacy audit contains no packs")
    layers = sorted(next(iter(audit.values())))
    index = read_json(model / "model.safetensors.index.json")["weight_map"]
    weights = {}
    for layer in layers:
        key = GATE_KEY.format(layer)
        with safe_open(model / index[key], framework="pt", device="cpu") as shard:
            weights[layer] = shard.get_tensor(key)
    packs = {}
    for pack_id, rows in audit.items():
        pack = {}
        for layer, row in rows.items():
            rank = row["rank"]
            if not rank["clean_eligible"].all():
                raise ValueError("Legacy replay requires every expert to be eligible")
            pack[layer] = {
                "inputs": rank["router_inputs"], "clean_logits": row["clean_logits"],
                "selected_ids": rank["selected_ids"],
            }
            if use_saved_noise:
                pack[layer]["noise"] = rank["gaussian_direction"]
        packs[pack_id] = {"layers": pack}
    return {
        "format": CAPTURE_FORMAT, "top_k": next(iter(packs.values()))["layers"][layers[0]]["selected_ids"].shape[-1],
        "gate_weights": weights, "packs": packs,
        "metadata": {
            "source": "legacy Qwen4 audit", "token_policy": "saved prefix of valid positions",
            "checkpoint_directory": str(model), "saved_noise": use_saved_noise,
        },
    }


def pack_split(pack_ids, fit_ids, holdout_ids, seed):
    if (fit_ids is None) != (holdout_ids is None):
        raise ValueError("Specify both fit and holdout pack IDs, or let the seed choose both")
    if fit_ids is None:
        order = sorted(pack_ids)
        random.Random(seed).shuffle(order)
        holdout_count = max(1, len(order) // 3)
        cut = max(1, len(order) - holdout_count)
        fit_ids, holdout_ids = order[:cut], order[cut:]
    if len(fit_ids + holdout_ids) != len(set(fit_ids + holdout_ids)):
        raise ValueError("Fit and holdout packs must be unique and disjoint")
    if set(fit_ids + holdout_ids) - set(pack_ids):
        raise ValueError("Fit or holdout pack ID is absent from the capture")
    return fit_ids, holdout_ids


def rank_map(order):
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(order.shape[1]).expand_as(order))
    return ranks


def check_layer(row, weight, top_k):
    hidden, logits, selected = (row[key] for key in ("inputs", "clean_logits", "selected_ids"))
    if hidden.ndim != 2 or hidden.shape[0] == 0 or hidden.shape[1] != weight.shape[1]:
        raise ValueError("Captured router inputs must be nonempty [tokens, hidden] tensors")
    if hidden.dtype != weight.dtype or logits.dtype != weight.dtype:
        raise ValueError("Captured inputs, clean logits and weights must share a floating dtype")
    if logits.shape != (len(hidden), len(weight)) or selected.shape != (len(hidden), top_k):
        raise ValueError("Captured clean logits or native selected IDs have the wrong shape")
    if (
        selected.dtype != torch.long or (selected < 0).any() or (selected >= len(weight)).any()
        or (selected.sort(dim=1).values.diff(dim=1) == 0).any()
        or not torch.isfinite(hidden).all() or not torch.isfinite(logits).all()
    ):
        raise ValueError("Nonfinite router capture or invalid native selected IDs")
    return hidden, logits, selected


def kernel_tables(experts, deltas):
    displacement = torch.arange(experts)
    distance = displacement[:, None] - torch.tensor(deltas)
    return distance.le(0).double(), (-distance.clamp_min(0).double()).exp()


def collect_layer(row, weight, top_k, multipliers, tables, noise_seed):
    """Replay a pack/layer with shared noise and reweight each displacement histogram."""
    hidden, logits, selected = check_layer(row, weight, top_k)
    scores = logits.softmax(dim=1, dtype=torch.float32)
    order = torch.argsort(scores, dim=1, descending=True, stable=True)
    cutoff = scores.gather(1, order[:, top_k - 1:top_k])
    if (scores.gather(1, selected) < cutoff).any():
        raise ValueError("Captured native selection disagrees with clean top-k, including cutoff ties")
    clean_ranks = rank_map(order).gather(1, selected)
    count = selected.flatten().bincount(minlength=len(weight))
    expert_offsets = selected * len(weight)
    noise = row.get("noise")
    if noise is None:
        generator = torch.Generator(device="cpu").manual_seed(noise_seed)
        noise = torch.randn(hidden.shape, generator=generator, dtype=torch.float32)
    elif noise.shape != hidden.shape or noise.dtype != torch.float32 or not torch.isfinite(noise).all():
        raise ValueError("Saved Gaussian direction must be finite FP32 and match the inputs")
    variance = hidden.float().var(dim=1, unbiased=False, keepdim=True).clamp_min(torch.finfo(torch.float32).eps)
    quartile = max(1, top_k // 4)
    anchors = torch.cat((order[:, :quartile], order[:, top_k-quartile:top_k+1]), dim=1)
    mid = order[:, max(1, top_k // 2) - 1:max(1, top_k // 2)]
    crossing = []
    plateau = []
    weighted_score = []
    cdf, kernel = tables
    for multiplier in multipliers:
        perturbed = hidden + (noise * (variance * multiplier).sqrt()).to(hidden.dtype)
        noisy_logits = F.linear(perturbed, weight)
        if not torch.isfinite(noisy_logits).all():
            raise ValueError(f"Nonfinite replay logits at multiplier {multiplier}")
        noisy_order = torch.argsort(
            noisy_logits.softmax(dim=1, dtype=torch.float32), dim=1, descending=True, stable=True,
        )
        ranks = rank_map(noisy_order)
        anchor_ranks = ranks.gather(1, anchors)
        overtakes = anchor_ranks[:, :-1] > anchor_ranks[:, -1:]
        crossing.append(torch.stack((
            overtakes[:, :quartile].double().mean(),
            overtakes[:, quartile:].double().mean(),
            overtakes[:, 0].double().mean(),
            (ranks.gather(1, mid) > anchor_ranks[:, -1:]).double().mean(),
        )))
        shift = (ranks.gather(1, selected) - clean_ranks).abs()
        histogram = (expert_offsets + shift).flatten().bincount(minlength=len(weight) ** 2)
        histogram = histogram.reshape(len(weight), len(weight)).double()
        plateau.append(histogram @ cdf)
        weighted_score.append(histogram @ kernel)
    return count, torch.stack(crossing), torch.stack(plateau), torch.stack(weighted_score), hidden


def standardized_margins(hidden, weight, top_k):
    """Measure ideal pairwise logit margins at the middle and strongest routed ranks."""
    hidden, weight = hidden.float(), weight.float()
    logits = F.linear(hidden, weight)
    order = torch.argsort(logits, dim=1, descending=True, stable=True)
    challenger = order[:, top_k:top_k+1]
    selected = order[:, [max(1, top_k // 2) - 1, 0]]
    gaps = logits.gather(1, selected) - logits.gather(1, challenger)
    variance = hidden.var(dim=1, unbiased=False, keepdim=True).clamp_min(torch.finfo(torch.float32).eps)
    sigma = (weight[selected] - weight[challenger]).norm(dim=-1) * variance.sqrt()
    return torch.where(sigma > 0, gaps / sigma, torch.inf).double()


def margin_diagnostic(margins, top_k):
    target = 0.10
    q = torch.cat(margins)
    weights = torch.cat([torch.full((len(item),), 1 / (len(margins) * len(item)), dtype=torch.float64)
                         for item in margins])
    mid = q[:, 0]
    minimum = 0.5 * weights[mid == 0].sum()
    maximum = 0.5 * weights[torch.isfinite(mid)].sum()
    estimate = None
    strong_rate = None
    if minimum < target < maximum:
        lo, hi = -100.0, 100.0
        for _ in range(48):
            middle = (lo + hi) / 2
            rate = (0.5 * torch.erfc(mid / math.exp(middle / 2) / math.sqrt(2)) * weights).sum()
            if rate < target:
                lo = middle
            else:
                hi = middle
        estimate = math.exp((lo + hi) / 2)
        strong_rate = float((0.5 * torch.erfc(q[:, 1] / math.sqrt(2 * estimate)) * weights).sum())
    return {
        "ranks": [max(1, top_k // 2), top_k + 1], "target_overtake": target,
        "ideal_multiplier": estimate, "ideal_rank1_overtake_at_multiplier": strong_rate,
    }


def plateau_stats(count, plateau):
    event = plateau.sum(dim=1) / count.sum()
    observed = count > 0
    equal_expert = (plateau[:, observed] / count[None, observed, None]).mean(dim=1)
    return event, equal_expert


def mask_diagnostics(splits, candidate, keep_fractions, min_events):
    result = {}
    m, delta_index = candidate
    for fraction in keep_fractions:
        layers = []
        for layer in sorted(splits[0]):
            fit_count, _, _, fit_score = splits[0][layer]
            holdout_count, _, _, holdout_score = splits[1][layer]
            expert_count = len(fit_count)
            keep = min(expert_count - 1, max(1, int(fraction * expert_count)))
            scores = [s[m, :, delta_index] / c.clamp_min(1)
                      for c, s in ((fit_count, fit_score), (holdout_count, holdout_score))]
            orders = [s.argsort(stable=True) for s in scores]
            fit_keep, holdout_keep = (order[-keep:] for order in orders)
            fit_cutoff = orders[0][-(keep + 1):][:2]
            holdout_cutoff = orders[1][-(keep + 1):][:2]
            layers.append({
                "layer": layer, "keep_count": keep,
                "fit_holdout_slot_overlap": float(torch.isin(fit_keep, holdout_keep).double().mean()),
                "fit_min_cutoff_support": int(fit_count[fit_cutoff].min()),
                "holdout_min_cutoff_support": int(holdout_count[holdout_cutoff].min()),
                "fit_observed_experts": int((fit_count > 0).sum()),
                "holdout_observed_experts": int((holdout_count > 0).sum()),
                "fit_keep_ids": fit_keep.sort().values.tolist(),
                "holdout_keep_ids": holdout_keep.sort().values.tolist(),
            })
        result[str(fraction)] = {
            "mean_layer_slot_overlap": statistics.mean(row["fit_holdout_slot_overlap"] for row in layers),
            "layers_with_cutoff_support_in_both_splits": sum(
                min(row["fit_min_cutoff_support"], row["holdout_min_cutoff_support"]) >= min_events for row in layers
            ),
            "min_events": min_events, "layers": layers,
        }
    return result


def add_layer_stats(aggregate, layer, stats):
    if layer not in aggregate:
        aggregate[layer] = tuple(value.clone() for value in stats)
    else:
        for accumulated, value in zip(aggregate[layer], stats, strict=True):
            accumulated.add_(value)


def split_summary(split_stats, pack_scores):
    event, expert, crossing = [], [], []
    for count, crossings, plateau, _ in split_stats.values():
        event_plateau, expert_plateau = plateau_stats(count, plateau)
        event.append(event_plateau)
        expert.append(expert_plateau)
        crossing.append(crossings / count.sum())
    scores = torch.stack(pack_scores)
    return {
        "scores": scores.mean(dim=0),
        "pack_standard_error": scores.std(dim=0, unbiased=True) / math.sqrt(len(pack_scores))
        if len(pack_scores) > 1 else None,
        "event_plateau": torch.stack(event).mean(dim=0),
        "expert_plateau": torch.stack(expert).mean(dim=0),
        "expert_plateau_min": torch.stack(expert).amin(dim=0),
        "expert_plateau_max": torch.stack(expert).amax(dim=0),
        "crossing": torch.stack(crossing).mean(dim=0),
    }


@torch.inference_mode()
def choose_parameters(capture, fit_ids, holdout_ids, multipliers, deltas, seed, keep_fractions, min_events):
    weights = capture["gate_weights"]
    packs = capture["packs"]
    fit_ids, holdout_ids = pack_split(packs, fit_ids, holdout_ids, seed)
    top_k = capture["top_k"]
    if not weights or type(top_k) is not int or top_k < 1:
        raise ValueError("Capture must contain gate weights and a positive top_k")
    if len(fit_ids) < 2 or not holdout_ids:
        return {"status": "insufficient_evidence", "reason": "Need at least two fit packs and one disjoint holdout pack"}
    if any(set(packs[pack]["layers"]) != set(weights) for pack in fit_ids + holdout_ids):
        raise ValueError("Every selected pack must contain exactly the captured gate layers")
    aggregates = ({}, {})
    pack_objectives = ({}, {})
    margins = []
    captured_rows = {}
    for layer_index, layer in enumerate(sorted(weights)):
        weight = weights[layer]
        if weight.ndim != 2 or not 0 < top_k < len(weight) or not weight.is_floating_point() or not torch.isfinite(weight).all():
            raise ValueError("Gate weights must be finite [experts, hidden] with at least one rival")
        tables = kernel_tables(len(weight), deltas)
        for split, pack_ids in enumerate((fit_ids, holdout_ids)):
            for pack_id in pack_ids:
                noise_seed = (seed + pack_id * len(weights) + layer_index) % (2**64)
                count, crossings, plateau, weighted_score, hidden = collect_layer(
                    packs[pack_id]["layers"][layer], weight, top_k, multipliers, tables, noise_seed,
                )
                contrast = (crossings[:, 1] - crossings[:, 0]).clamp_min(0)[:, None]
                frequency = plateau.sum(dim=1) / count.sum()
                objective = contrast * 4 * frequency * (1 - frequency)
                captured_rows.setdefault(pack_id, {})[layer] = len(hidden)
                add_layer_stats(aggregates[split], layer, (count, crossings * count.sum(), plateau, weighted_score))
                pack_objectives[split].setdefault(pack_id, []).append(objective)
                if split == 0:
                    margins.append(standardized_margins(hidden, weight, top_k))

    pack_scores = [{pack: torch.stack(rows).mean(dim=0) for pack, rows in values.items()}
                   for values in pack_objectives]
    summaries = [split_summary(a, list(scores.values())) for a, scores in zip(aggregates, pack_scores, strict=True)]
    fit, holdout = summaries
    def best(scores):
        return divmod(int(scores.argmax()), len(deltas))

    def identify(index):
        m, d = index
        return {"multiplier": multipliers[m], "delta": deltas[d]}

    candidate = best(fit["scores"])
    holdout_best = best(holdout["scores"])
    fit_score = float(fit["scores"][candidate])
    heldout_score = float(holdout["scores"][candidate])
    runner_up = None
    if fit["scores"].numel() > 1:
        alternatives = fit["scores"].clone()
        alternatives[candidate] = -torch.inf
        next_best = best(alternatives)
        paired_gaps = torch.stack([s[candidate] - s[next_best] for s in pack_scores[0].values()])
        runner_up = {
            **identify(next_best),
            "fit_paired_objective_gap": float(paired_gaps.mean()),
            "fit_paired_gap_standard_error": float(paired_gaps.std(unbiased=True) / math.sqrt(len(paired_gaps))),
        }
    loo = {}
    fit_total = sum(pack_scores[0].values())
    for pack, scores in pack_scores[0].items():
        loo[pack] = best(fit_total - scores)
    disagreements = []
    if any(index != candidate for index in loo.values()):
        disagreements.append("fit winner changed when omitting one whole pack")
    holdout_best_score = float(holdout["scores"][holdout_best])
    if holdout_best_score <= 0 or int((holdout["scores"] == holdout_best_score).sum()) > 1:
        disagreements.append("holdout grid has no unique positive objective maximum")
    elif holdout_best != candidate:
        disagreements.append("holdout favored a different pair")
    if len(holdout_ids) == 1:
        disagreements.append("only one holdout pack")
    if runner_up and runner_up["fit_paired_objective_gap"] <= 2 * runner_up["fit_paired_gap_standard_error"]:
        disagreements.append("fit gap to runner-up is no larger than twice its paired pack standard error")
    if fit_score <= 0 or int((fit["scores"] == fit_score).sum()) > 1:
        status = "insufficient_evidence"
        disagreements.append("fit grid has no unique positive objective maximum")
    else:
        status = "tentative" if disagreements else "proposed"

    def diagnostics(summary, m, d):
        standard_error = summary["pack_standard_error"]
        return {
            "objective": float(summary["scores"][m, d]),
            "pack_standard_error": float(standard_error[m, d]) if standard_error is not None else None,
            "event_plateau": float(summary["event_plateau"][m, d]),
            "equal_expert_plateau": float(summary["expert_plateau"][m, d]),
            "layer_equal_expert_plateau_min": float(summary["expert_plateau_min"][m, d]),
            "layer_equal_expert_plateau_max": float(summary["expert_plateau_max"][m, d]),
            **dict(zip(
                ("strong_quartile_overtake", "weak_quartile_overtake", "rank1_overtake", "middle_rank_overtake"),
                summary["crossing"][m].tolist(), strict=True,
            )),
        }

    candidates = [
        {"multiplier": multiplier, "delta": delta,
         "fit": diagnostics(fit, m, d), "holdout": diagnostics(holdout, m, d)}
        for m, multiplier in enumerate(multipliers) for d, delta in enumerate(deltas)
    ]
    return {
        "status": status, "reasons": disagreements,
        "proposal": identify(candidate) if status != "insufficient_evidence" else None,
        "fit_winner": identify(candidate), "holdout_winner": identify(holdout_best),
        "fit_runner_up": runner_up,
        "holdout_regret": holdout_best_score - heldout_score,
        "grid_edge": {
            "multiplier": candidate[0] in {0, len(multipliers) - 1},
            "delta": candidate[1] in {0, len(deltas) - 1},
        },
        "pack_scores_at_fit_winner": {p: float(s[candidate]) for subset in pack_scores for p, s in subset.items()},
        "fit_leave_one_pack_out_winners": {p: identify(index) for p, index in loo.items()},
        "fit_leave_one_pack_out_agreement": sum(i == candidate for i in loo.values()) / len(loo),
        "router_rows_per_pack_layer": captured_rows,
        "ideal_margin_diagnostic": margin_diagnostic(margins, top_k),
        "candidates": candidates,
        "mask_diagnostics": mask_diagnostics(aggregates, candidate, keep_fractions, min_events)
        if status != "insufficient_evidence" else {},
    }


def run_select(args):
    if args.output.exists():
        raise ValueError(f"Output already exists: {args.output}")
    if args.threads < 1 or args.seed < 0 or args.min_expert_events < 1:
        raise ValueError("Thread/count parameters must be positive and seed nonnegative")
    multipliers = sorted(set(args.multipliers))
    deltas = sorted(set(args.deltas))
    fractions = sorted(set(args.keep_fractions), reverse=True)
    if any(not math.isfinite(m) or m <= 0 or m > torch.finfo(torch.float32).max for m in multipliers):
        raise ValueError("Multipliers must be finite positive FP32 values")
    if any(d < 0 for d in deltas) or any(not 0 < f < 1 for f in fractions):
        raise ValueError("Deltas must be nonnegative and keep fractions strictly between 0 and 1")
    if args.capture is not None and (args.model is not None or args.use_saved_noise):
        raise ValueError("--model and --use-saved-noise apply only to --legacy-audit")
    if args.legacy_audit is not None and args.model is None:
        raise ValueError("--legacy-audit requires the checkpoint directory via --model")

    started = time.monotonic()
    torch.set_num_threads(args.threads)
    if args.capture is not None:
        capture = read_capture(args.capture)
        source = args.capture
    else:
        capture = read_legacy_audit(args.legacy_audit, args.model.resolve(), args.use_saved_noise)
        source = args.legacy_audit
    fit, holdout = pack_split(capture["packs"], args.fit_pack_ids, args.holdout_pack_ids, args.seed)
    loading_seconds = time.monotonic() - started
    start_sweep = time.monotonic()
    report = choose_parameters(capture, fit, holdout, multipliers, deltas, args.seed, fractions, args.min_expert_events)
    report.update({
        "format": "reap.router-stability-selection.v1",
        "source_path": str(source),
        "capture_metadata": capture.get("metadata", {}),
        "capture_timing_seconds": capture.get("timing_seconds", {}),
        "fit_pack_ids": fit, "holdout_pack_ids": holdout, "seed": args.seed,
        "multipliers": multipliers, "deltas": deltas, "keep_fractions": fractions,
        "top_k": capture["top_k"], "layer_count": len(capture["gate_weights"]),
        "torch_version": str(torch.__version__), "cpu_threads": args.threads,
        "replay": "CPU linear gate at captured dtype with FP32 softmax and stable descending ranks",
        "noise_source": "saved legacy CUDA Gaussian direction" if args.use_saved_noise else "seeded CPU Gaussian direction",
        "objective": "mean over packs and layers of max(weak - strong, 0) * 4F(1-F)",
        "timing_seconds": {"load_capture": loading_seconds, "sweep": time.monotonic() - start_sweep},
    })
    encoded = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    save_new(args.output, lambda stream: stream.write(encoded))
    print(f"{report['status']}: {report.get('proposal')}  ({time.monotonic() - started:.2f}s)  {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture-qwen4", help="forward each chosen Qwen4 pack once and save the gate inputs")
    for name in ("model", "model-receipt", "ple-proof", "inputs", "output"):
        capture.add_argument(f"--{name}", type=Path, required=True)
    capture.add_argument("--inputs-manifest", type=Path)
    pack_choice = capture.add_mutually_exclusive_group()
    pack_choice.add_argument("--pack-count", type=int, default=6)
    pack_choice.add_argument("--pack-ids", type=int, nargs="+")
    capture.add_argument("--tokens-per-pack", type=int, default=256)
    capture.add_argument("--seed", type=int, default=42)
    capture.add_argument("--threads", type=int, default=8)
    capture.set_defaults(run=capture_qwen4)
    select = commands.add_parser("select", help="sweep paired noise on captured clean router inputs on CPU")
    source = select.add_mutually_exclusive_group(required=True)
    source.add_argument("--capture", type=Path)
    source.add_argument("--legacy-audit", type=Path)
    select.add_argument("--model", type=Path, help="Qwen4 checkpoint supplying gate weights for a legacy audit")
    select.add_argument("--use-saved-noise", action="store_true", help="use the legacy audit's saved GPU Gaussian values")
    select.add_argument("--output", type=Path, required=True)
    select.add_argument("--fit-pack-ids", type=int, nargs="+")
    select.add_argument("--holdout-pack-ids", type=int, nargs="+")
    select.add_argument("--multipliers", type=float, nargs="+", default=DEFAULT_MULTIPLIERS)
    select.add_argument("--deltas", type=int, nargs="+", default=DEFAULT_DELTAS)
    select.add_argument("--keep-fractions", type=float, nargs="+", default=(.75, .5))
    select.add_argument("--min-expert-events", type=int, default=10)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument("--threads", type=int, default=8)
    select.set_defaults(run=run_select)
    args = parser.parse_args()
    try:
        args.run(args)
    except (KeyError, RuntimeError, ValueError, OSError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
