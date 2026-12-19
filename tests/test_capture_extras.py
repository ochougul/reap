import math
from types import SimpleNamespace

import pytest
import torch

from reap.capture_extras import CaptureExtras, compact_valid_routes, segment_sum_rows
from reap.pruning_metrics import initialize_pruning_state, update_pruning_state_from_routed_outputs
from reap.router_stability import collect_router_observation, rank_of_selected
from reap.seap import DISPLACEMENT_HIST_BINS, RankDisplacementCollector


class _QwenLikeRouter(torch.nn.Module):
    """Same routing semantics as Qwen4ExpTextTopKRouter (softmax -> topk)."""

    def __init__(self, num_experts=16, hidden=8, top_k=4, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.weight = torch.nn.Parameter(torch.randn(num_experts, hidden, generator=generator))
        self.top_k = top_k
        self.num_experts = num_experts
        self.hidden_dim = hidden
        self.norm_topk_prob = True

    def forward(self, hidden_states):
        logits = torch.nn.functional.linear(hidden_states.reshape(-1, self.hidden_dim), self.weight)
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        values, indices = torch.topk(probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            values = values / values.sum(-1, keepdim=True)
        return logits, values.to(logits.dtype), indices


# ---------------------------------------------------------------- ranks


def test_rank_of_selected_matches_stable_descending_sort():
    torch.manual_seed(0)
    values = torch.randn(37, 20)
    # Force ties so the lower-id-first rule is exercised.
    values[:, 5] = values[:, 3]
    values[::2, 11] = values[::2, 3]
    selected = torch.stack([torch.randperm(20)[:6] for _ in range(37)])
    order = torch.sort(values, dim=-1, descending=True, stable=True).indices
    expected = torch.empty_like(order)
    expected.scatter_(1, order, torch.arange(1, 21).expand_as(order).contiguous())
    got = rank_of_selected(values, selected, chunk_tokens=8)
    assert torch.equal(got, expected.gather(1, selected))


def test_rank_of_selected_agrees_with_topk_when_no_ties():
    values = torch.randn(11, 32)
    top = values.topk(32, dim=-1).indices
    selected = top[:, [0, 3, 9]]
    assert torch.equal(rank_of_selected(values, selected), torch.tensor([1, 4, 10]).expand(11, 3))


def test_rank_of_selected_ineligible_gets_sentinel():
    values = torch.tensor([[1.0, -torch.inf, 0.5]])
    ranks = rank_of_selected(values, torch.tensor([[1, 0]]))
    assert ranks.tolist() == [[4, 1]]  # num_experts + 1 for -inf


def test_perturbed_ranks_use_model_routing_and_noise_free_case_is_unmoved():
    router = _QwenLikeRouter()
    hidden = torch.randn(9, 8)
    # Multiplier 0 draws noise but scales it to zero: perturbed == original.
    observation = collect_router_observation(
        router, hidden, [0.0, 1.0, 2.0], torch.Generator().manual_seed(1),
        top_k=4, boundary=0, compute_ranks=True,
    )
    ranks = observation.perturbed_selected_ranks
    assert ranks.shape == (3, 9, 4)
    assert torch.equal(ranks[0], torch.arange(1, 5).expand(9, 4))
    # Independent check of the noisy conditions against a full sort.
    generator = torch.Generator().manual_seed(1)
    variance = hidden.float().var(dim=-1, unbiased=False, keepdim=True)
    for index, multiplier in enumerate([0.0, 1.0, 2.0]):
        noise = torch.randn(hidden.shape, generator=generator) * torch.sqrt(
            variance.clamp_min(torch.finfo(torch.float32).eps) * multiplier
        )
        logits, _, _ = router(hidden + noise)
        probs = torch.softmax(logits.float(), dim=-1)
        order = probs.argsort(dim=-1, descending=True, stable=True)
        full = torch.empty_like(order).scatter_(
            1, order, torch.arange(1, 17).expand_as(order).contiguous()
        )
        assert torch.equal(ranks[index], full.gather(1, observation.original_selected))


def test_real_qwen4_router_semantics_if_available():
    modeling = pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    config = SimpleNamespace(
        num_experts_per_tok=4, num_experts=16, norm_topk_prob=True, hidden_size=8
    )
    router = modeling.Qwen4ExpTextTopKRouter(config)
    torch.nn.init.normal_(router.weight, generator=torch.Generator().manual_seed(2))
    hidden = torch.randn(7, 8)
    logits, weights, selected = router(hidden)
    observation = collect_router_observation(
        router, hidden, [0.0], torch.Generator().manual_seed(0), top_k=4, boundary=0,
        original_route=(
            logits, logits.float(), selected, logits.float().gather(1, selected),
            selected, weights.float(),
        ),
        compute_ranks=True,
    )
    assert torch.equal(observation.perturbed_selected_ranks[0], torch.arange(1, 5).expand(7, 4))


# ------------------------------------------------- rank-displacement scores


def _collector(deltas=(1.0, 2.0, 4.0), multipliers=(1.0, 2.0)):
    return RankDisplacementCollector(multipliers, deltas)


def _scores(collector, layer=0):
    counts = collector.original_selected_count[layer].double()
    return collector.stability_sum[layer] / counts.clamp_min(1)


def test_rank_stability_is_one_without_movement():
    collector = _collector()
    selected = torch.tensor([[3, 1, 2], [3, 0, 2]])
    perturbed = torch.tensor([[1, 2, 3], [1, 2, 3]]).expand(2, 2, 3)
    collector.observe(0, selected, perturbed, num_experts=5)
    scores = _scores(collector)
    assert collector.original_selected_count[0].tolist() == [1, 1, 2, 2, 0]
    assert torch.all(scores[:, :, :4] == 1.0)
    assert torch.all(scores[:, :, 4] == 0.0)  # never selected: defined fallback, no NaN


def test_rank_stability_displacement_three_is_exp_minus_one_at_delta_two():
    collector = _collector()
    selected = torch.tensor([[0, 1, 2]])
    # expert 2: rank 3 -> 6 (|dx| = 3); expert 1: rank 2 -> 1 (|dx| = 1)
    perturbed = torch.tensor([[[3, 1, 6]]])  # [M=1 broadcast below]
    collector.observe(0, selected, perturbed.expand(2, 1, 3), num_experts=3)
    scores = _scores(collector)  # [M, D, N]
    assert scores[0, 1, 2] == pytest.approx(math.exp(-1))      # delta = 2
    assert scores[0, 2, 2] == pytest.approx(1.0)               # delta = 4
    assert scores[0, 0, 2] == pytest.approx(math.exp(-2))      # delta = 1
    assert scores[0, 0, 0] == pytest.approx(math.exp(-1))      # expert 0: 1 -> 3, |dx| = 2, delta 1
    assert scores[0, 1, 0] == pytest.approx(1.0)               # delta 2
    assert torch.all(scores[:, 2] >= scores[:, 1]) and torch.all(scores[:, 1] >= scores[:, 0])
    assert torch.all((scores >= 0) & (scores <= 1))
    # top-k retention (k = 3): expert 2's perturbed rank 6 is outside, 0 and 1 inside.
    assert collector.topk_retained_count[0][0].tolist() == [1, 1, 0]


def test_rank_stability_demotion_to_sentinel_and_promotion_are_symmetric():
    collector = _collector(deltas=(2.0,), multipliers=(1.0,))
    selected = torch.tensor([[0, 1]])
    collector.observe(0, selected, torch.tensor([[[1, 513]]]), num_experts=2)
    assert _scores(collector)[0, 0, 1] == pytest.approx(math.exp(-(511 - 2)))
    other = _collector(deltas=(2.0,), multipliers=(1.0,))
    # rank 2 -> 5 (demotion by 3) vs rank 5 -> 2 (promotion by 3) via the |.| in the definition
    other.observe(0, torch.tensor([[0, 1]]), torch.tensor([[[1, 5]]]), num_experts=2)
    assert _scores(other)[0, 0, 1] == pytest.approx(math.exp(-1))


def test_rank_displacement_histogram_reproduces_scores_for_any_delta():
    torch.manual_seed(3)
    collector = _collector()
    selected = torch.stack([torch.randperm(9)[:3] for _ in range(50)])
    ranks = torch.randint(1, 10, (2, 50, 3))
    collector.observe(0, selected, ranks, num_experts=9)
    hist = collector.displacement_hist[0].double()  # [M, N, bins]
    x = torch.arange(DISPLACEMENT_HIST_BINS + 1).double()
    for index, delta in enumerate(collector.deltas):
        derived = (hist * torch.exp(-torch.clamp(x - delta, min=0))).sum(-1)
        assert torch.allclose(derived, collector.stability_sum[0][:, index])


def test_rank_collector_state_round_trip():
    collector = _collector()
    selected = torch.tensor([[0, 1, 2]])
    collector.observe(0, selected, torch.tensor([[[1, 2, 9]]]).expand(2, 1, 3), num_experts=4)
    clone = _collector()
    clone.load_state_dict(collector.state_dict())
    clone.observe(0, selected, torch.tensor([[[1, 2, 9]]]).expand(2, 1, 3), num_experts=4)
    collector.observe(0, selected, torch.tensor([[[1, 2, 9]]]).expand(2, 1, 3), num_experts=4)
    assert torch.equal(clone.stability_sum[0], collector.stability_sum[0])
    assert torch.equal(clone.displacement_hist[0], collector.displacement_hist[0])
    with pytest.raises(ValueError):
        RankDisplacementCollector((1.0,), (2.0,)).load_state_dict(collector.state_dict())


# ------------------------------------------------------- extras + padding


def _routed_fixture(seed=0, num_tokens=7, num_experts=5, top_k=2, hidden=3):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(num_tokens, num_experts, generator=generator)
    selected = logits.topk(top_k, dim=-1).indices
    flat = selected.reshape(-1)
    expert_ids, perm = torch.sort(flat)
    outputs = torch.randn(flat.numel(), hidden, generator=generator)
    return logits, selected, expert_ids, perm, outputs


def _run_update(valid, fixture, extras=None, example_ids=None, seq_len=None, num_experts=5):
    logits, selected, expert_ids, perm, outputs = fixture
    layer_state = initialize_pruning_state(num_experts)
    keep, token_indices, valid_token_ids, _ = compact_valid_routes(
        valid, expert_ids, perm, selected.shape[-1], num_experts
    )
    hook = None
    if extras is not None:
        token_rows = valid_token_ids // seq_len
        hook = lambda **kw: extras.observe(  # noqa: E731
            0, num_experts=num_experts, example_ids=example_ids, token_rows=token_rows, **kw
        )
    update_pruning_state_from_routed_outputs(
        layer_state,
        expert_ids=expert_ids[keep],
        expert_outputs=outputs[keep],
        token_indices=token_indices,
        selected_experts=selected[valid],
        router_logits=logits[valid],
        num_experts=num_experts,
        renormalize_router_weights=True,
        extras_hook=hook,
    )
    return layer_state, keep


def test_padding_tokens_are_masked_everywhere():
    fixture = _routed_fixture()
    # Two rows of length 4 and 3 tokens; the 8-token grid has one pad (rows: 4 + 3 valid of 2x4=8,
    # but fixture has 7 tokens => rows of 4 and 3, second row's last slot absent).
    valid = torch.tensor([1, 1, 1, 1, 1, 1, 0], dtype=torch.bool)  # token 6 is padding
    extras = CaptureExtras(4, merge_outputs=True, per_example=True)
    state, keep = _run_update(
        valid, fixture, extras, example_ids=torch.tensor([2, 0]), seq_len=4
    )
    assert state["total_tokens"].item() == 6
    assert state["expert_frequency"].sum().item() == 6 * 2
    assert keep.sum().item() == 12
    layer = extras.layers[0]
    assert layer["router_token_count"].item() == 6
    # Row 0 -> example 2 (tokens 0..3), row 1 -> example 0 (tokens 4,5; token 6 is padding).
    counts = extras.example_count[0]
    assert counts[2].sum().item() == 4 * 2 and counts[0].sum().item() == 2 * 2
    assert counts[1].sum().item() == 0 and counts[3].sum().item() == 0
    assert torch.equal(counts.sum(0).long(), state["expert_frequency"])
    # No padded-token output leaks into the merge sums.
    _, _, expert_ids, perm, outputs = fixture
    mask_rows = valid[perm // 2]
    assert torch.allclose(
        layer["output_sum"].sum(0), outputs[mask_rows].sum(0), atol=1e-5
    )


def test_extras_match_naive_hand_computation():
    fixture = _routed_fixture(seed=4)
    logits, selected, expert_ids, perm, outputs = fixture
    valid = torch.ones(7, dtype=torch.bool)
    extras = CaptureExtras(2, merge_outputs=True, per_example=True)
    state, _ = _run_update(valid, fixture, extras, example_ids=torch.tensor([1]), seq_len=7)
    probs = torch.softmax(logits, -1)
    top = probs.gather(1, selected)
    gate = probs / top.sum(-1, keepdim=True)  # REAP renormalisation
    layer = extras.layers[0]
    for expert in range(5):
        rows = expert_ids == expert
        tokens = perm[rows] // 2
        g = gate[tokens, expert]
        out = outputs[rows]
        assert torch.allclose(layer["output_sum"][expert], out.sum(0), atol=1e-5)
        assert torch.allclose(layer["weighted_output_sum"][expert], (g[:, None] * out).sum(0), atol=1e-5)
        assert layer["ean_sq_sum"][expert].item() == pytest.approx(
            out.norm(dim=-1).square().sum().item(), rel=1e-5
        )
        assert layer["reap_sq_sum"][expert].item() == pytest.approx(
            (g * out.norm(dim=-1)).square().sum().item(), rel=1e-5
        )
        # per-example numerators reproduce REAP exactly (single example holds everything)
        count = extras.example_count[0][1, expert].item()
        assert count == rows.sum().item()
        if count:
            reap = extras.example_reap_numerator[0][1, expert].item() / count
            assert reap == pytest.approx(state["reap"].mean[expert].item(), rel=1e-5)
    assert layer["router_prob_sum"].sum().item() == pytest.approx(7.0, rel=1e-6)
    assert layer["router_logit_sum"].tolist() == pytest.approx(logits.sum(0).tolist(), rel=1e-5)
    entropy = -(probs * probs.log()).sum(-1).sum().item()
    assert layer["router_entropy_sum"].item() == pytest.approx(entropy, rel=1e-5)
    assert layer["router_topk_mass_sum"].item() == pytest.approx(top.sum().item(), rel=1e-5)


def test_single_expert_toy():
    # One expert, one token, k = 1: gate renormalises to 1, output sums are the output.
    extras = CaptureExtras(1, merge_outputs=True, per_example=True)
    layer_state = initialize_pruning_state(1)
    output = torch.tensor([[3.0, 4.0]])  # norm 5
    update_pruning_state_from_routed_outputs(
        layer_state,
        expert_ids=torch.tensor([0]),
        expert_outputs=output,
        token_indices=torch.tensor([0]),
        selected_experts=torch.tensor([[0]]),
        router_logits=torch.tensor([[0.7]]),
        num_experts=1,
        renormalize_router_weights=True,
        extras_hook=lambda **kw: extras.observe(
            0, num_experts=1, example_ids=torch.tensor([0]),
            token_rows=torch.tensor([0]), **kw,
        ),
    )
    layer = extras.layers[0]
    assert layer["output_sum"].tolist() == [[3.0, 4.0]]
    assert layer["weighted_output_sum"].tolist() == [[3.0, 4.0]]
    assert layer["ean_sq_sum"].item() == pytest.approx(25.0)
    assert layer["reap_sq_sum"].item() == pytest.approx(25.0)
    assert layer["router_entropy_sum"].item() == pytest.approx(0.0, abs=1e-9)
    assert extras.example_reap_numerator[0].item() == pytest.approx(5.0)


def test_extras_state_round_trip_and_segment_sum():
    fixture = _routed_fixture(seed=5)
    valid = torch.ones(7, dtype=torch.bool)
    extras = CaptureExtras(3, merge_outputs=True, per_example=True)
    _run_update(valid, fixture, extras, example_ids=torch.tensor([1]), seq_len=7)
    clone = CaptureExtras(3, merge_outputs=True, per_example=True)
    clone.load_state_dict(extras.state_dict())
    assert torch.equal(clone.example_count[0], extras.example_count[0])
    assert torch.equal(clone.layers[0]["output_sum"], extras.layers[0]["output_sum"])
    _, _, expert_ids, _, outputs = fixture
    plain, _ = segment_sum_rows(outputs, expert_ids, 5)
    expected = torch.zeros(5, 3).index_add_(0, expert_ids, outputs)
    assert torch.allclose(plain, expected, atol=1e-6)
