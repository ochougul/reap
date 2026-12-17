#!/usr/bin/env python3
"""Build a capped inverse-relative-logit-sensitivity expert allocation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch


TOTAL_EXPERTS = 48 * 512
NUM_LAYERS = 48
EXPERTS_PER_LAYER = 512


def allocate_inverse_capped(
    scores: np.ndarray, target: int, cap: int
) -> tuple[np.ndarray, np.ndarray]:
    """Allocate exact integer quotas proportional to inverse positive scores."""
    if scores.shape != (NUM_LAYERS,) or not np.isfinite(scores).all() or np.any(scores <= 0):
        raise ValueError("Expected 48 finite, positive layer sensitivity ratios")
    if target > NUM_LAYERS * cap:
        raise ValueError("Per-layer cap cannot fit the requested pruning budget")

    weights = 1.0 / scores
    quotas = np.zeros(NUM_LAYERS, dtype=np.float64)
    active = set(range(NUM_LAYERS))
    remaining = target
    while active:
        weight_sum = sum(weights[layer] for layer in active)
        saturated = [
            layer
            for layer in active
            if remaining * weights[layer] / weight_sum >= cap
        ]
        if not saturated:
            for layer in active:
                quotas[layer] = remaining * weights[layer] / weight_sum
            break
        for layer in saturated:
            quotas[layer] = cap
            remaining -= cap
            active.remove(layer)

    allocation = np.minimum(np.floor(quotas).astype(np.int64), cap)
    remainder = target - int(allocation.sum())
    # Largest fractional remainder; deterministic ties favor the lower score,
    # then the lower layer ID.
    order = sorted(
        range(NUM_LAYERS),
        key=lambda layer: (
            -(quotas[layer] - allocation[layer]),
            scores[layer],
            layer,
        ),
    )
    for layer in order:
        if remainder == 0:
            break
        if allocation[layer] < cap:
            allocation[layer] += 1
            remainder -= 1
    if remainder:
        raise RuntimeError(f"Could not place {remainder} remaining removals")
    return quotas, allocation


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sensitivity-csv", type=Path, required=True)
    parser.add_argument("--sensitivity-metadata", type=Path, required=True)
    parser.add_argument("--reap-state", type=Path, required=True)
    parser.add_argument("--reap-metadata", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pruning-fraction", type=float, default=0.25)
    parser.add_argument("--max-pruned-per-layer", type=int, default=502)
    args = parser.parse_args()

    if not 0.0 < args.pruning_fraction < 1.0:
        raise ValueError("Pruning fraction must be between 0 and 1")
    if not 0 < args.max_pruned_per_layer <= EXPERTS_PER_LAYER - 10:
        raise ValueError("Per-layer cap must retain at least the top-k 10 experts")
    target = round(TOTAL_EXPERTS * args.pruning_fraction)
    if target != TOTAL_EXPERTS * args.pruning_fraction:
        raise ValueError("Pruning fraction must produce an integer expert count")

    with args.sensitivity_csv.open(newline="") as stream:
        sensitivity_rows = list(csv.DictReader(stream))
    if len(sensitivity_rows) != NUM_LAYERS:
        raise ValueError(f"Expected {NUM_LAYERS} sensitivity rows")
    layers = np.asarray([int(row["layer"]) for row in sensitivity_rows])
    completed = np.asarray([int(row["completed_examples"]) for row in sensitivity_rows])
    scores = np.asarray(
        [float(row["mean_relative_logit_rms_delta"]) for row in sensitivity_rows],
        dtype=np.float64,
    )
    if not np.array_equal(layers, np.arange(NUM_LAYERS)):
        raise ValueError("Sensitivity CSV must contain layers 0..47 in order")
    if not np.all(completed == 100):
        raise ValueError("Every layer must have 100 completed calibration examples")
    quotas, allocation = allocate_inverse_capped(
        scores, target, args.max_pruned_per_layer
    )

    sensitivity_metadata: dict[str, Any] = json.loads(
        args.sensitivity_metadata.read_text()
    )
    reap_metadata: dict[str, Any] = json.loads(args.reap_metadata.read_text())
    if sensitivity_metadata.get("status") != "complete":
        raise ValueError("Logit-sensitivity calibration is not marked complete")
    if int(sensitivity_metadata.get("completed_pairs", -1)) != 100 * NUM_LAYERS:
        raise ValueError("Logit-sensitivity calibration does not contain all 4,800 pairs")
    if reap_metadata.get("num_layers") != NUM_LAYERS or reap_metadata.get("num_experts") != EXPERTS_PER_LAYER:
        raise ValueError("REAP calibration metadata has unexpected model dimensions")
    if sensitivity_metadata.get("model_path") != reap_metadata.get("model_path"):
        raise ValueError("Logit-sensitivity and REAP calibrations use different models")

    reap_state = torch.load(args.reap_state, map_location="cpu", weights_only=False)
    if sorted(int(layer) for layer in reap_state) != list(range(NUM_LAYERS)):
        raise ValueError("REAP state must contain all layers 0..47")

    root = args.output_root
    allocation_name = "logit-relative-sensitivity-inverse-p25-cap502"
    allocation_dir = root / "allocations" / allocation_name
    allocation_dir.mkdir(parents=True, exist_ok=False)
    removed: dict[str, list[int]] = {}
    retained: dict[str, list[int]] = {}
    for layer in range(NUM_LAYERS):
        layer_state = reap_state[layer] if layer in reap_state else reap_state[str(layer)]
        order = torch.as_tensor(
            layer_state["local_output_sensitivity_removal_order_ascending_reap"]
        ).long().tolist()
        if len(order) != EXPERTS_PER_LAYER or len(set(order)) != EXPERTS_PER_LAYER:
            raise ValueError(f"Layer {layer} has invalid ascending-REAP expert order")
        ids = [int(expert_id) for expert_id in order[: int(allocation[layer])]]
        removed[str(layer)] = ids
        removed_set = set(ids)
        retained[str(layer)] = [
            expert_id for expert_id in range(EXPERTS_PER_LAYER)
            if expert_id not in removed_set
        ]

    allocation_csv = allocation_dir / "layer_allocation.csv"
    with allocation_csv.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "layer", "mean_relative_logit_rms_delta", "std_logit_rms_delta",
            "inverse_sensitivity_weight", "continuous_quota", "experts_pruned", "experts_kept",
        ))
        writer.writerows(
            (
                int(layer),
                f"{scores[layer]:.12g}",
                sensitivity_rows[layer]["std_logit_rms_delta"],
                f"{1.0 / scores[layer]:.12g}",
                f"{quotas[layer]:.12g}",
                int(allocation[layer]),
                EXPERTS_PER_LAYER - int(allocation[layer]),
            )
            for layer in range(NUM_LAYERS)
        )

    plot_path = allocation_dir / "inverse_relative_logit_sensitivity_allocation.png"
    fig, ax = plt.subplots(figsize=(14, 6.5), constrained_layout=True)
    bars = ax.bar(layers, allocation, color="#2673b8", width=0.82,
                  label="Experts pruned")
    ax.axhline(target / NUM_LAYERS, color="#d1495b", linestyle="--", linewidth=1.4,
               label=f"Uniform reference = {target / NUM_LAYERS:.0f}/layer")
    ax.set_xlim(-0.6, NUM_LAYERS - 0.4)
    ax.set_xticks(range(0, NUM_LAYERS, 2))
    ax.set_xlabel("MoE layer")
    ax.set_ylabel("Experts pruned")
    ax.set_title(
        "25% expert allocation inversely proportional to relative final-logit sensitivity\n"
        "100 Evol-CodeAlpaca samples · REAP-ranked expert identities · cap 502/layer"
    )
    ax.grid(True, axis="y", alpha=0.25)
    ax2 = ax.twinx()
    ax2.plot(layers, scores, color="#e07a22", marker="o", markersize=2.8,
             linewidth=1.35, label="Mean relative logits RMS change")
    ax2.set_ylabel("Mean relative logits RMS change (ΔRMS / baseline RMS)")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", framealpha=0.95)
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)

    manifest = {
        "schema_version": 1,
        "variant": allocation_name,
        "allocation": (
            "prune layer quotas inversely proportional to mean relative final-logit "
            "RMS sensitivity; ascending-REAP prefix within each layer"
        ),
        "objective_name": "inverse mean relative final-logit RMS sensitivity",
        "sensitivity_metric": "mean_relative_logit_rms_delta",
        "sensitivity_calibration_metadata": str(args.sensitivity_metadata.resolve()),
        "sensitivity_calibration_csv": str(args.sensitivity_csv.resolve()),
        "reap_calibration_state": str(args.reap_state.resolve()),
        "reap_calibration_metadata": str(args.reap_metadata.resolve()),
        "calibration_state": str(args.reap_state.resolve()),
        "calibration_metadata": str(args.reap_metadata.resolve()),
        "sample_set_sha256": sensitivity_metadata["sample_set_sha256"],
        "calibration_examples": 100,
        "num_layers": NUM_LAYERS,
        "num_experts": EXPERTS_PER_LAYER,
        "original_experts": EXPERTS_PER_LAYER,
        "top_k": 10,
        "total_removed": int(allocation.sum()),
        "total_retained": TOTAL_EXPERTS - int(allocation.sum()),
        "actual_pruning_fraction": float(allocation.sum() / TOTAL_EXPERTS),
        "minimum_retained_experts": 10,
        "maximum_removals_per_layer": args.max_pruned_per_layer,
        "per_layer_removal_counts": {
            str(layer): int(allocation[layer]) for layer in range(NUM_LAYERS)
        },
        "retained_counts": {
            str(layer): EXPERTS_PER_LAYER - int(allocation[layer])
            for layer in range(NUM_LAYERS)
        },
        "removed_expert_ids_original": removed,
        "retained_expert_ids_original": retained,
        "layer_sensitivity_scores": {
            str(layer): float(scores[layer]) for layer in range(NUM_LAYERS)
        },
        "layer_continuous_quotas": {
            str(layer): float(quotas[layer]) for layer in range(NUM_LAYERS)
        },
        "reap_ranking": "ascending REAP score, with stable original expert ID tie-breaking",
        "interpretation": (
            "Lower mean relative final-logit RMS sensitivity receives a larger layer quota. "
            "The sensitivity ratio is a pruning-allocation proxy, not a direct multi-expert "
            "removal effect or benchmark accuracy estimate."
        ),
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    manifest["manifest_sha256"] = sha256_bytes(manifest_bytes)
    manifest_path = allocation_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    experiment_manifest = {
        "model": sensitivity_metadata["model_path"],
        "calibration_metadata": sensitivity_metadata,
        "allocation_manifest": str(manifest_path.resolve()),
        "allocation_plot": str(plot_path.resolve()),
        "allocation_csv": str(allocation_csv.resolve()),
    }
    (root / "experiment_manifest.json").write_text(
        json.dumps(experiment_manifest, indent=2) + "\n"
    )
    print(json.dumps({
        "manifest": str(manifest_path),
        "plot": str(plot_path),
        "allocation_csv": str(allocation_csv),
        "total_removed": int(allocation.sum()),
        "min_per_layer": int(allocation.min()),
        "max_per_layer": int(allocation.max()),
        "most_pruned_layers": np.argsort(-allocation)[:8].tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
