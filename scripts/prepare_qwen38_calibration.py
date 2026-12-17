"""Prepare the immutable Qwen3.8 calibration population and manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import random

import torch
from datasets import load_dataset
from transformers import AutoTokenizer


DEFAULT_MODEL = (
    "/home/ubuntu/hf_cache/models--Qwen--Qwen3.8-Flash-Next-FP8/snapshots/"
    "236dfdf285828023ca3bcd3f37366c58a3469b13"
)


def _sha256_tokens(token_ids: list[int]) -> str:
    tensor = torch.tensor(token_ids, dtype=torch.int64)
    return hashlib.sha256(tensor.numpy().tobytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=pathlib.Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--dataset", default="theblackcat102/evol-codealpaca-v1")
    parser.add_argument("--split", default="train")
    parser.add_argument("--source-rows", type=int, default=12_228)
    parser.add_argument("--expected-retained", type=int, default=12_000)
    parser.add_argument("--max-length", type=int, default=16_384)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "calibration_manifest.json"
    token_path = args.output_dir / "tokenized_examples.pt"
    if manifest_path.exists() or token_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite immutable calibration artifacts in {args.output_dir}"
        )

    dataset = load_dataset(args.dataset, split=args.split)
    if args.source_rows > len(dataset):
        raise ValueError(f"Requested {args.source_rows} rows from a dataset of {len(dataset)}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=True
    )
    selected_indices = random.Random(args.seed).sample(
        range(len(dataset)), args.source_rows
    )

    retained_indices: list[int] = []
    filtered_indices: list[int] = []
    tokenized_examples: list[torch.Tensor] = []
    token_hashes: list[str] = []
    token_lengths: list[int] = []
    for position, source_index in enumerate(selected_indices, start=1):
        row = dataset[source_index]
        messages = [
            {"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["output"]},
        ]
        rendered = tokenizer.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=False
        )
        token_ids = tokenizer(rendered, truncation=False)["input_ids"]
        if len(token_ids) > args.max_length:
            filtered_indices.append(source_index)
            continue
        retained_indices.append(source_index)
        tokenized_examples.append(torch.tensor(token_ids, dtype=torch.long))
        token_hashes.append(_sha256_tokens(token_ids))
        token_lengths.append(len(token_ids))
        if position % 500 == 0:
            print(
                f"tokenized={position}/{len(selected_indices)} "
                f"retained={len(retained_indices)}",
                flush=True,
            )

    tokenizer_identity = {
        "name_or_path": tokenizer.name_or_path,
        "class": type(tokenizer).__name__,
        "vocab_size": len(tokenizer),
        "chat_template_sha256": hashlib.sha256(
            (tokenizer.chat_template or "").encode("utf-8")
        ).hexdigest(),
        "special_tokens_map": tokenizer.special_tokens_map,
    }
    manifest = {
        "schema_version": 1,
        "dataset": args.dataset,
        "split": args.split,
        "dataset_fingerprint": getattr(dataset, "_fingerprint", None),
        "dataset_rows": len(dataset),
        "sampling": "python_random_sample_without_replacement",
        "seed": args.seed,
        "source_row_count": args.source_rows,
        "selected_indices": selected_indices,
        "retained_count": len(retained_indices),
        "retained_indices": retained_indices,
        "filtered_count": len(filtered_indices),
        "filtered_indices": filtered_indices,
        "max_length": args.max_length,
        "packing": False,
        "truncation": False,
        "tokenizer": tokenizer_identity,
        "token_lengths": token_lengths,
        "tokenized_example_sha256": token_hashes,
        "tokenized_examples_artifact": token_path.name,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    torch.save(tokenized_examples, token_path)
    print(json.dumps({
        "manifest": str(manifest_path),
        "tokens": str(token_path),
        "selected": len(selected_indices),
        "retained": len(retained_indices),
        "filtered": len(filtered_indices),
    }, indent=2))
    if len(retained_indices) != args.expected_retained:
        raise RuntimeError(
            f"Expected exactly {args.expected_retained} retained examples, got "
            f"{len(retained_indices)}; calibration must not start"
        )


if __name__ == "__main__":
    main()
