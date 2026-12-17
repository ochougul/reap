"""Validate a materialized Qwen3.8 uniform expert-pruned checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from safetensors import safe_open
from transformers import AutoConfig


INDIVIDUAL_EXPERT = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.(\d+)\.(.+)$"
)
PACKED_EXPERT = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.experts\.(.+)$"
)
ROUTER = re.compile(
    r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.mlp\.gate\.weight$"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_weight_map(checkpoint: Path) -> tuple[dict[str, str], Path | None]:
    index_candidates = sorted(checkpoint.glob("*.safetensors.index.json"))
    if len(index_candidates) > 1:
        raise RuntimeError(f"Multiple safetensors indexes found: {index_candidates}")
    if index_candidates:
        index_path = index_candidates[0]
        payload = json.loads(index_path.read_text())
        weight_map = payload.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise RuntimeError(f"Invalid weight map in {index_path}")
        return weight_map, index_path
    tensor_files = sorted(checkpoint.glob("*.safetensors"))
    if len(tensor_files) != 1:
        raise RuntimeError(
            f"Expected one unsharded safetensors file or one index; found {tensor_files}"
        )
    with safe_open(tensor_files[0], framework="pt", device="cpu") as handle:
        return {key: tensor_files[0].name for key in handle.keys()}, None


def get_shape(checkpoint: Path, weight_map: dict[str, str], key: str) -> tuple[int, ...]:
    shard = checkpoint / weight_map[key]
    with safe_open(shard, framework="pt", device="cpu") as handle:
        return tuple(handle.get_slice(key).get_shape())


def validate(checkpoint: Path, expected_experts: int) -> dict:
    checkpoint = checkpoint.resolve()
    config = AutoConfig.from_pretrained(
        checkpoint, trust_remote_code=True, local_files_only=True
    )
    text_config = getattr(config, "text_config", config)
    if int(text_config.num_hidden_layers) != 48:
        raise RuntimeError(f"Expected 48 layers, got {text_config.num_hidden_layers}")
    if int(text_config.num_experts) != expected_experts:
        raise RuntimeError(
            f"Config num_experts={text_config.num_experts}; expected {expected_experts}"
        )
    if int(text_config.num_experts_per_tok) > expected_experts:
        raise RuntimeError(
            f"Top-k {text_config.num_experts_per_tok} exceeds {expected_experts} experts"
        )

    weight_map, index_path = load_weight_map(checkpoint)
    shards = sorted(set(weight_map.values()))
    missing_shards = [name for name in shards if not (checkpoint / name).is_file()]
    if missing_shards:
        raise RuntimeError(f"Missing checkpoint shards: {missing_shards}")

    individual: dict[int, dict[int, set[str]]] = {layer: {} for layer in range(48)}
    packed: dict[int, set[str]] = {layer: set() for layer in range(48)}
    router_keys: dict[int, str] = {}
    for key in weight_map:
        match = INDIVIDUAL_EXPERT.match(key)
        if match:
            layer, expert, suffix = int(match.group(1)), int(match.group(2)), match.group(3)
            if layer < 48:
                individual[layer].setdefault(expert, set()).add(suffix)
            continue
        match = PACKED_EXPERT.match(key)
        if match:
            layer, suffix = int(match.group(1)), match.group(2)
            if layer < 48:
                packed[layer].add(suffix)
            continue
        match = ROUTER.match(key)
        if match and int(match.group(1)) < 48:
            router_keys[int(match.group(1))] = key

    expected_suffixes = {
        "gate_proj.weight",
        "gate_proj.weight_scale_inv",
        "up_proj.weight",
        "up_proj.weight_scale_inv",
        "down_proj.weight",
        "down_proj.weight_scale_inv",
    }
    layout = None
    layer_records = {}
    for layer in range(48):
        if individual[layer]:
            if layout not in {None, "individual"}:
                raise RuntimeError("Checkpoint mixes individual and packed expert layouts")
            layout = "individual"
            experts = sorted(individual[layer])
            if experts != list(range(expected_experts)):
                raise RuntimeError(
                    f"Layer {layer} expert ids are not contiguous 0..{expected_experts - 1}: "
                    f"count={len(experts)}, first={experts[:3]}, last={experts[-3:]}"
                )
            for expert, suffixes in individual[layer].items():
                if suffixes != expected_suffixes:
                    raise RuntimeError(
                        f"Layer {layer} expert {expert} tensor set mismatch: "
                        f"missing={sorted(expected_suffixes - suffixes)}, "
                        f"extra={sorted(suffixes - expected_suffixes)}"
                    )
            layer_records[layer] = {"experts": len(experts), "layout": "individual"}
        elif packed[layer]:
            if layout not in {None, "packed"}:
                raise RuntimeError("Checkpoint mixes individual and packed expert layouts")
            layout = "packed"
            required_packed = {
                "gate_up_proj",
                "gate_up_proj_scale_inv",
                "down_proj",
                "down_proj_scale_inv",
            }
            if not required_packed.issubset(packed[layer]):
                raise RuntimeError(
                    f"Layer {layer} packed expert tensors incomplete: {sorted(packed[layer])}"
                )
            packed_keys = [
                key
                for key in weight_map
                if PACKED_EXPERT.match(key)
                and int(PACKED_EXPERT.match(key).group(1)) == layer
                and PACKED_EXPERT.match(key).group(2) in required_packed
            ]
            for key in packed_keys:
                shape = get_shape(checkpoint, weight_map, key)
                if not shape or shape[0] != expected_experts:
                    raise RuntimeError(
                        f"Layer {layer} packed tensor {key} has shape {shape}; "
                        f"expected first dimension {expected_experts}"
                    )
            layer_records[layer] = {"experts": expected_experts, "layout": "packed"}
        else:
            raise RuntimeError(f"Layer {layer} has no expert tensors")

        router_key = router_keys.get(layer)
        if router_key is None:
            raise RuntimeError(f"Layer {layer} router weight is missing")
        router_shape = get_shape(checkpoint, weight_map, router_key)
        if not router_shape or router_shape[0] != expected_experts:
            raise RuntimeError(
                f"Layer {layer} router shape {router_shape}; expected first dimension "
                f"{expected_experts}"
            )
        layer_records[layer]["router_shape"] = list(router_shape)

    tokenizer_files = ["tokenizer.json", "tokenizer_config.json"]
    missing_tokenizer = [name for name in tokenizer_files if not (checkpoint / name).is_file()]
    if missing_tokenizer:
        raise RuntimeError(f"Missing tokenizer artifacts: {missing_tokenizer}")
    total_bytes = sum((checkpoint / shard).stat().st_size for shard in shards)
    result = {
        "checkpoint": str(checkpoint),
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "num_layers": 48,
        "experts_per_layer": expected_experts,
        "num_experts_per_tok": int(text_config.num_experts_per_tok),
        "expert_layout": layout,
        "tensor_count": len(weight_map),
        "shard_count": len(shards),
        "checkpoint_tensor_bytes": total_bytes,
        "index": index_path.name if index_path else None,
        "index_sha256": sha256(index_path) if index_path else None,
        "layers": layer_records,
        "status": "validated",
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--expected-experts", type=int, required=True, choices=(256, 384))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = validate(args.checkpoint, args.expected_experts)
    encoded = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded)
    print(encoded, end="")


if __name__ == "__main__":
    main()
