#!/usr/bin/env python3
"""Extract compact REAP and sensitivity tensors from a calibration state."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


COMPACT_KEYS = (
    "total_tokens",
    "expert_frequency",
    "ean_sum",
    "weighted_ean_sum",
    "ean_mean",
    "reap",
    "weighted_expert_frequency_sum",
    "max_activations",
    "moe_residual_contribution",
    "local_output_sensitivity_rms_l2",
    "local_output_sensitivity_occurrence_count",
    "local_output_sensitivity_removal_order_ascending_reap",
    "local_output_sensitivity_cumulative_rms_l2_ascending_reap",
    "local_output_sensitivity_normalized_rms_l2",
    "local_output_sensitivity_cumulative_normalized_rms_l2_ascending_reap",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Full calibration_state.pt")
    parser.add_argument("output", type=Path, help="Compact output .pt")
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Optional metadata.json to embed and reference",
    )
    args = parser.parse_args()

    state = torch.load(args.source, map_location="cpu", weights_only=False)
    if not isinstance(state, dict) or not state:
        raise RuntimeError("Expected a non-empty layer-indexed calibration state")

    compact_layers: dict[int, dict[str, torch.Tensor]] = {}
    for raw_layer, layer_state in sorted(state.items()):
        layer = int(raw_layer)
        if not isinstance(layer_state, dict):
            raise RuntimeError(f"Layer {layer} is not a dictionary")
        missing = {
            "reap",
            "local_output_sensitivity_rms_l2",
            "local_output_sensitivity_occurrence_count",
        } - set(layer_state)
        if missing:
            raise RuntimeError(f"Layer {layer} is missing required fields: {sorted(missing)}")
        compact_layers[layer] = {
            key: value.detach().cpu().clone()
            for key in COMPACT_KEYS
            if (value := layer_state.get(key)) is not None and torch.is_tensor(value)
        }

    metadata = None
    if args.metadata is not None:
        metadata = json.loads(args.metadata.read_text())

    payload = {
        "format": "reap_compact_sensitivity_calibration_state",
        "format_version": 1,
        "source_file": args.source.name,
        "source_sha256": _sha256(args.source),
        "excluded_fields": [
            "pairwise_expert_frequency",
            "model weights",
            "router event records",
            "checkpoint resume accumulators",
        ],
        "metadata": metadata,
        "layers": compact_layers,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)

    output_summary = {
        "format": payload["format"],
        "format_version": payload["format_version"],
        "source_file": payload["source_file"],
        "source_sha256": payload["source_sha256"],
        "output_file": args.output.name,
        "output_sha256": _sha256(args.output),
        "output_bytes": args.output.stat().st_size,
        "layer_count": len(compact_layers),
        "fields": sorted({key for values in compact_layers.values() for key in values}),
        "normalized_sensitivity_present": all(
            "local_output_sensitivity_normalized_rms_l2" in values
            for values in compact_layers.values()
        ),
    }
    summary_path = args.output.with_suffix(".json")
    summary_path.write_text(json.dumps(output_summary, indent=2) + "\n")
    print(json.dumps(output_summary, indent=2))


if __name__ == "__main__":
    main()
