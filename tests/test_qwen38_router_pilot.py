"""Checks for the Qwen3.8 pilot's split and capture provenance."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    from capture_qwen38_router_pilot import capture_sequence, check_model_config, read_examples, split_by_length
finally:
    sys.path.pop(0)


def test_length_stratified_split_is_fixed_and_disjoint():
    lengths = [3, 8, 9, 1, 6, 4, 2, 5, 7]
    fit, holdout = split_by_length(lengths, per_split=3, seed=42)
    assert (fit, holdout) == split_by_length(lengths, per_split=3, seed=42)
    assert len(set(fit + holdout)) == 6
    for low, high, left, right in zip([1, 4, 7], [3, 6, 9], fit, holdout):
        assert low <= lengths[left] <= high
        assert low <= lengths[right] <= high
    with pytest.raises(ValueError, match="disjoint"):
        split_by_length(lengths, per_split=5, seed=42)


def test_read_examples_checks_token_hash(tmp_path):
    inputs = tmp_path / "tokenized_examples.pt"
    manifest = tmp_path / "calibration_manifest.json"
    tokens = torch.tensor([1, 2, 3])
    torch.save([tokens], inputs)
    data = {
        "tokenized_examples_artifact": inputs.name,
        "tokenizer": {"name_or_path": str(tmp_path)},
        "packing": False,
        "truncation": False,
        "retained_count": 1,
        "retained_indices": [42],
        "token_lengths": [3],
        "max_length": 3,
        "tokenized_example_sha256": [hashlib.sha256(tokens.numpy().tobytes()).hexdigest()],
    }
    manifest.write_text(json.dumps(data))
    examples, _ = read_examples(inputs, manifest, tmp_path)
    torch.testing.assert_close(examples[0], tokens)

    torch.save([torch.tensor([1, 2, 4])], inputs)
    with pytest.raises(ValueError, match="Prepared input 0"):
        read_examples(inputs, manifest, tmp_path)


def test_model_config_rejects_different_number_of_experts():
    config = SimpleNamespace(
        model_type="qwen4_exp",
        text_config=SimpleNamespace(
            num_hidden_layers=48, num_experts=512, num_experts_per_tok=10, hidden_size=2560
        ),
    )
    check_model_config(config)
    config.text_config.num_experts = 256
    with pytest.raises(ValueError, match="Unexpected router configuration"):
        check_model_config(config)


def test_capture_forwards_complete_sequence_and_keeps_native_rows():
    class Gate(torch.nn.Linear):
        def forward(self, hidden):
            logits = super().forward(hidden)
            weights, selected = logits.softmax(dim=-1).topk(2)
            return logits, weights, selected

    embedding = torch.nn.Embedding(12, 4)
    gate = Gate(4, 8, bias=False)
    tokens = torch.arange(12)

    class Model:
        def get_input_embeddings(self):
            return embedding

        def model(self, *, input_ids, attention_mask, use_cache, return_dict):
            torch.testing.assert_close(input_ids, tokens.unsqueeze(0))
            assert attention_mask.all() and not use_cache and return_dict
            return gate(embedding(input_ids).reshape(12, 4))

    with torch.inference_mode():
        rows, positions = capture_sequence(Model(), {0: gate}, tokens, 3, embedding)
        expected = embedding(tokens)[positions]
        logits, _, ids = gate(expected)
    assert positions == [2, 6, 10]
    torch.testing.assert_close(rows[0]["inputs"], expected)
    torch.testing.assert_close(rows[0]["clean_logits"], logits)
    torch.testing.assert_close(rows[0]["selected_ids"], ids)
