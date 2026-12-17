import torch
import pytest

import experiments.qwen4_calibrate as qwen4_calibrate
from experiments.qwen4_calibrate import (
    _local_output_rms,
    _top11_local_output_delta_squares,
)


def _direct_counterfactuals(ids, probs, outputs, scales, eta=None):
    squared_sum = torch.zeros(int(ids.max()) + 1, dtype=torch.float64)
    normalized_squared_sum = torch.zeros_like(squared_sum) if eta is not None else None
    counts = torch.zeros(int(ids.max()) + 1, dtype=torch.long)
    for token in range(ids.shape[0]):
        base_weights = probs[token, :10] / probs[token, :10].sum()
        baseline = scales[token] * (base_weights[:, None] * outputs[token, :10]).sum(0)
        for slot in range(10):
            replacement_weights = probs[token].clone()
            replacement_weights[slot] = 0
            replacement_weights /= replacement_weights.sum()
            counterfactual = scales[token] * (
                replacement_weights[:, None] * outputs[token]
            ).sum(0)
            delta_square = (counterfactual - baseline).square().sum()
            expert = int(ids[token, slot])
            squared_sum[expert] += delta_square.double()
            if normalized_squared_sum is not None:
                normalized_squared_sum[expert] += (
                    delta_square.sqrt() / (baseline.norm() + eta)
                ).square().double()
            counts[expert] += 1
    return squared_sum, counts, normalized_squared_sum


def test_top11_local_output_deltas_match_direct_counterfactuals_and_slot_mapping():
    selected_ids = torch.tensor(
        [list(range(10)), list(range(2, 12))], dtype=torch.long
    )
    candidate_ids = torch.cat(
        [selected_ids, torch.tensor([[10], [12]], dtype=torch.long)], dim=-1
    )
    logits = torch.tensor(
        [
            [2.1, 1.9, 1.7, 1.5, 1.3, 1.1, 0.9, 0.7, 0.5, 0.3, 0.1],
            [2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.8, 0.6, 0.4, 0.2, 0.0],
        ],
        dtype=torch.float64,
    )
    probs = logits.softmax(dim=-1)
    scales = torch.tensor([1.3, 0.7], dtype=torch.float64)
    selected_weights = scales[:, None] * probs[:, :10] / probs[:, :10].sum(-1, keepdim=True)
    all_outputs = torch.tensor(
        [
            [[i * 0.2 - 0.5, i * -0.1 + 0.3, (i % 3) * 0.4] for i in range(11)],
            [[i * -0.15 + 0.7, i * 0.25 - 0.2, (i % 4) * -0.3] for i in range(11)],
        ],
        dtype=torch.float64,
    )

    # Simulate the expert dispatcher: rows are sorted by expert ID, and each
    # permutation value maps back to flattened (token, top-k slot) order.
    original_rows = torch.arange(selected_ids.numel())
    flat_ids = selected_ids.reshape(-1)
    sort_order = torch.argsort(flat_ids, stable=True)
    permutation = original_rows[sort_order]
    sorted_experts = flat_ids[sort_order]
    flattened_outputs = all_outputs[:, :10].reshape(-1, all_outputs.shape[-1])
    sorted_outputs = flattened_outputs[sort_order]

    eta = 1e-6
    actual_sum, actual_count, actual_normalized_sum = (
        _top11_local_output_delta_squares(
            candidate_probs=probs.float(),
            selected_ids=selected_ids,
            selected_weights=selected_weights.float(),
            routed_scale=scales,
            eleventh_output=all_outputs[:, 10].float(),
            expert_ids=sorted_experts,
            expert_outputs=sorted_outputs.float(),
            route_permutation=permutation,
            num_experts=13,
            chunk_tokens=1,
            normalized_eta=eta,
        )
    )
    expected_sum, expected_count, expected_normalized_sum = _direct_counterfactuals(
        selected_ids, probs, all_outputs, scales, eta
    )

    torch.testing.assert_close(
        actual_sum[: expected_sum.numel()], expected_sum, rtol=2e-5, atol=2e-6
    )
    torch.testing.assert_close(actual_count[: expected_count.numel()], expected_count)
    torch.testing.assert_close(
        actual_normalized_sum[: expected_normalized_sum.numel()],
        expected_normalized_sum,
        rtol=2e-5,
        atol=2e-6,
    )
    assert actual_sum[12] == 0
    assert actual_count[12] == 0


def _run_toy_normalized(outputs, *, eta=1e-6, chunk_tokens=512):
    selected_ids = torch.arange(10, dtype=torch.long).reshape(1, 10)
    probs = torch.full((1, 11), 1 / 11, dtype=torch.float32)
    scales = torch.ones(1)
    selected_weights = torch.full((1, 10), 0.1, dtype=torch.float32)
    permutation = torch.arange(10)
    return _top11_local_output_delta_squares(
        candidate_probs=probs,
        selected_ids=selected_ids,
        selected_weights=selected_weights,
        routed_scale=scales,
        eleventh_output=outputs[:, 10],
        expert_ids=selected_ids.reshape(-1),
        expert_outputs=outputs[:, :10].reshape(-1, outputs.shape[-1]),
        route_permutation=permutation,
        num_experts=10,
        chunk_tokens=chunk_tokens,
        normalized_eta=eta,
    )


def test_normalized_sensitivity_is_scale_invariant_above_eta():
    outputs = torch.arange(33, dtype=torch.float32).reshape(1, 11, 3) + 1
    absolute, counts, normalized = _run_toy_normalized(outputs)
    scaled_absolute, scaled_counts, scaled_normalized = _run_toy_normalized(
        outputs * 100
    )

    torch.testing.assert_close(scaled_counts, counts)
    torch.testing.assert_close(
        scaled_absolute, absolute * 10000, rtol=2e-5, atol=2e-5
    )
    torch.testing.assert_close(scaled_normalized, normalized, rtol=2e-5, atol=2e-6)


def test_normalized_sensitivity_zero_baseline_is_finite_and_uses_eta_after_norm():
    outputs = torch.zeros((1, 11, 2), dtype=torch.float32)
    outputs[:, 10] = torch.tensor([3.0, 4.0])
    eta = 2.0

    _, _, normalized = _run_toy_normalized(outputs, eta=eta)

    assert torch.isfinite(normalized).all()
    # With uniform top-11 probabilities, replacing a zero expert produces
    # (candidate / 10), whose norm is 0.5; denominator is 0 + eta.
    torch.testing.assert_close(
        normalized,
        torch.full((10,), (0.5 / eta) ** 2, dtype=torch.float64),
    )


def test_normalized_and_absolute_accumulators_are_chunk_size_independent():
    outputs = torch.arange(33, dtype=torch.float32).reshape(1, 11, 3) + 1
    one = _run_toy_normalized(outputs, chunk_tokens=1)
    many = _run_toy_normalized(outputs, chunk_tokens=512)

    for left, right in zip(one, many):
        torch.testing.assert_close(left, right)


def test_normalized_run_rejects_absolute_only_checkpoint(tmp_path, monkeypatch):
    torch.save(
        {
            "state": {0: {}},
            "sample_set_sha256": "same-samples",
        },
        tmp_path / "local_output_sensitivity_checkpoint_000000001.pt",
    )
    monkeypatch.setattr(qwen4_calibrate, "NORMALIZED_SENSITIVITY", True)
    monkeypatch.setattr(qwen4_calibrate, "NORMALIZED_SENSITIVITY_ETA", 1e-6)

    with pytest.raises(RuntimeError, match="normalized-sensitivity schema"):
        qwen4_calibrate._restore_sensitivity_checkpoint(
            tmp_path,
            {0: {}},
            None,
            {"sample_set_sha256": "same-samples"},
        )


def test_local_output_rms_is_aggregated_over_expert_occurrences():
    squared_sum = torch.tensor([20.0, 18.0, 0.0, 7.0], dtype=torch.float64)
    occurrences = torch.tensor([5, 2, 0, 1], dtype=torch.long)

    scores = _local_output_rms(squared_sum, occurrences)

    torch.testing.assert_close(
        scores,
        torch.tensor([2.0, 3.0, 0.0, 7.0**0.5], dtype=torch.float64),
    )
