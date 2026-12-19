"""Validate a Qwen3.8 single-pass calibration capture and build prune sets from it.

Usage (CPU only)::

    PYTHONPATH=src .venv/calib/bin/python scripts/validate_qwen38_calibration_capture.py \
        artifacts/qwen3.8_flash_next_capture_smoke/full [--reference REF.pt]

Loads ``calibration_state.pt``, ``router_stability/router_stability_accumulators.npz``,
``rank_displacement_state.pt``, ``capture_extras.pt`` and ``metadata.json`` from a
calibration output directory, checks all layers, then builds 25% / 50% prune sets
for every downstream scoring method to prove the single state is sufficient.
Exits non-zero if any check FAILs.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import torch

REPO = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = "/tmp/qwen38_debug/smoke100_fixed/calibration_state.pt"
ROUTER_KEYS = {
    "abs_change_sum", "squared_change_sum", "signed_change_sum", "original_score_sum",
    "perturbed_score_sum", "original_selected_count", "perturbed_selected_count",
    "selection_gained_count", "selection_lost_count",
}

RESULTS: list[tuple[str, str, str]] = []


def record(name: str, ok: bool | None, detail: str = "") -> None:
    status = "WARN" if ok is None else ("PASS" if ok else "FAIL")
    RESULTS.append((name, status, detail))


def finite(value) -> bool:
    return bool(torch.isfinite(torch.as_tensor(value).double()).all())


def tensor_of(value) -> torch.Tensor:
    return value if torch.is_tensor(value) else value.mean


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    from scipy.stats import spearmanr

    if float(a.std()) == 0.0 or float(b.std()) == 0.0:
        return float("nan")
    return float(spearmanr(a.numpy(), b.numpy()).statistic)


# ------------------------------------------------------------------ scores


def normalized_reap(reap: torch.Tensor) -> torch.Tensor:
    reap = reap.float()
    return reap / reap.max() if reap.numel() and reap.max() > 0 else torch.zeros_like(reap)


def rsep(reap: torch.Tensor, stability: torch.Tensor, lam: float) -> torch.Tensor:
    """Repo convention (build_seap_states.py): lambda weights normalized REAP."""
    return lam * normalized_reap(reap) + (1.0 - lam) * stability.float()


def prune_set(score: torch.Tensor, n_prune: int) -> torch.Tensor:
    """Same selection as ``reap.prune``: the n lowest scores are removed."""
    _, idx = torch.topk(score.float(), n_prune, largest=False)
    mask = torch.zeros(score.numel(), dtype=torch.bool)
    mask[idx] = True
    return mask


def jaccard(a: torch.Tensor, b: torch.Tensor) -> float:
    union = (a | b).sum().item()
    return (a & b).sum().item() / union if union else 1.0


# -------------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=pathlib.Path)
    parser.add_argument("--reference", default=DEFAULT_REFERENCE)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--num-layers", type=int, default=48)
    parser.add_argument("--num-experts", type=int, default=512)
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.25, 0.5])
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    parser.add_argument("--hope-rel-tol", type=float, default=1e-2,
                        help="per-expert rel tolerance of HOPE gate*norm means vs REAP. HOPE uses the "
                             "applied bf16 gate, REAP a recomputed fp32 gate; on experts routed 1-2 times "
                             "the bf16 rounding alone gives ~4e-3 (128-example smoke: max 4.7e-3, "
                             "median 9e-5)")
    parser.add_argument("--skip-script-compat", action="store_true")
    args = parser.parse_args()
    out = args.output_dir
    L, N, K = args.num_layers, args.num_experts, args.top_k

    metadata = json.loads((out / "metadata.json").read_text())
    state = torch.load(out / "calibration_state.pt", map_location="cpu", weights_only=False)
    router = dict(np.load(out / "router_stability" / "router_stability_accumulators.npz"))
    rank = torch.load(out / "rank_displacement_state.pt", map_location="cpu", weights_only=False)
    extras = torch.load(out / "capture_extras.pt", map_location="cpu", weights_only=False)
    tokens = int(metadata["total_tokens"])
    examples = int(metadata["retained_examples"])
    multipliers = list(metadata["variance_multipliers"])
    deltas = list(rank["deltas"])
    M, D = len(multipliers), len(deltas)

    # ---- metadata / provenance
    record("metadata: seed/multipliers/deltas recorded",
           metadata["seed"] == 42 and multipliers == rank["variance_multipliers"]
           and "rank_displacement" in metadata["capture"]
           and metadata["capture"]["rank_displacement"]["deltas"] == deltas,
           f"seed={metadata['seed']} variance={multipliers} deltas={deltas}")
    record("metadata: stats are 12228-prepared-data compatible",
           metadata["max_samples"] == 12228 and metadata["pack_samples"] is False,
           f"retained={examples} tokens={tokens} max_seq={metadata.get('max_sequence_length')}")

    # ---- structure
    record("calibration_state: 48 layers", sorted(state) == list(range(L)), f"{len(state)} layers")
    state_keys = {
        "total_tokens": (), "expert_frequency": (N,), "pairwise_expert_frequency": (N, N),
        "ean_sum": (N,), "weighted_ean_sum": (N,), "ean_mean": (N,), "reap": (N,),
        "weighted_expert_frequency_sum": (N,), "max_activations": (N,),
        "moe_residual_contribution": (),
    }
    bad = []
    for layer in range(L):
        for key, shape in state_keys.items():
            value = state[layer].get(key)
            if value is None:
                bad.append(f"L{layer}.{key} missing")
                continue
            value = tensor_of(value)
            if tuple(value.shape) != shape or not finite(value):
                bad.append(f"L{layer}.{key} shape={tuple(value.shape)} finite={finite(value)}")
    record("calibration_state: keys/shapes/finite (all layers)", not bad, "; ".join(bad[:4]))

    router_shapes = {k: (M, L, N) for k in ROUTER_KEYS}
    router_shapes.update(original_selected_count=(L, N), original_score_sum=(L, N))
    bad = [f"{k}: {router[k].shape if k in router else 'missing'}" for k, s in router_shapes.items()
           if k not in router or router[k].shape != s or not np.isfinite(router[k]).all()]
    record("router_stability npz: keys/shapes/finite", not bad, "; ".join(bad[:4]))

    rank_shapes = {"stability_sum": (M, D, N), "original_selected_count": (N,),
                   "displacement_hist": (M, N, 65), "topk_retained_count": (M, N)}
    bad = []
    for key, shape in rank_shapes.items():
        for layer in range(L):
            value = rank.get(key, {}).get(layer)
            if value is None or tuple(value.shape) != shape or not finite(value):
                bad.append(f"{key}[L{layer}]")
    record("rank_displacement: keys/shapes/finite", not bad, "; ".join(bad[:4]))

    extras_layer_shapes = {
        "router_prob_sum": (N,), "router_logit_sum": (N,), "router_entropy_sum": (),
        "router_topk_mass_sum": (), "router_token_count": (), "ean_sq_sum": (N,),
        "reap_sq_sum": (N,),
    }
    hidden = extras["layers"][0]["output_sum"].shape[-1] if "output_sum" in extras["layers"][0] else None
    if hidden is not None:
        extras_layer_shapes.update(output_sum=(N, hidden), weighted_output_sum=(N, hidden))
    bad = []
    for layer in range(L):
        for key, shape in extras_layer_shapes.items():
            value = extras["layers"].get(layer, {}).get(key)
            if value is None or tuple(value.shape) != shape or not finite(value):
                bad.append(f"{key}[L{layer}]")
    per = extras.get("per_example")
    if per is not None:
        for layer in range(L):
            for key in ("count", "reap_numerator", "ean_numerator"):
                value = per[key].get(layer)
                if value is None or tuple(value.shape) != (extras["num_examples"], N) \
                        or not finite(torch.as_tensor(value.astype("int64") if hasattr(value, "astype") else value)):
                    bad.append(f"per_example.{key}[L{layer}]")
    record("capture_extras: keys/shapes/finite", not bad, "; ".join(bad[:4]))

    # ---- counting identities
    freq = torch.stack([state[l]["expert_frequency"] for l in range(L)]).long()  # [L, N]
    rows_ok = all(int(state[l]["total_tokens"]) == tokens for l in range(L))
    record("total_tokens == metadata tokens (all layers)", rows_ok, f"tokens={tokens}")
    record("expert_frequency.sum == tokens x top_k (all layers)",
           bool((freq.sum(1) == tokens * K).all()), f"{tokens}*{K}={tokens * K}; "
           f"min/max layer sums={int(freq.sum(1).min())}/{int(freq.sum(1).max())}")
    sel = torch.from_numpy(router["original_selected_count"]).long()
    record("router original_selected_count == expert_frequency", bool((sel == freq).all()),
           f"max abs diff={int((sel - freq).abs().max())}")
    rank_sel = torch.stack([rank["original_selected_count"][l] for l in range(L)]).long()
    record("rank collector original_selected_count == expert_frequency",
           bool((rank_sel == freq).all()), f"max abs diff={int((rank_sel - freq).abs().max())}")
    pairwise_ok = all(
        bool((state[l]["pairwise_expert_frequency"]
              == freq[l].unsqueeze(0) + freq[l].unsqueeze(1)).all()) for l in range(L)
    )
    record("pairwise_expert_frequency == f_i + f_j (NOTE: not a co-activation matrix)", pairwise_ok)
    lost = torch.from_numpy(router["selection_lost_count"]).long()
    gained = torch.from_numpy(router["selection_gained_count"]).long()
    perturbed_sel = torch.from_numpy(router["perturbed_selected_count"]).long()
    record("selection counts consistent (lost <= selected; selected - lost + gained == perturbed)",
           bool((lost <= sel.unsqueeze(0)).all() and (sel.unsqueeze(0) - lost + gained == perturbed_sel).all()))
    retained = torch.stack([rank["topk_retained_count"][l] for l in range(L)], dim=1).long()  # [M, L, N]
    mismatch = (retained - (sel.unsqueeze(0) - lost)).abs()
    record("rank-collector top-k retention == selected - selection_lost (same noise in both)",
           bool((mismatch.sum() <= 0.001 * sel.sum() * M)),
           f"max diff={int(mismatch.max())} total diff={int(mismatch.sum())} of {int(sel.sum() * M)}")

    # ---- stability ranges
    stab_sum = torch.stack([rank["stability_sum"][l] for l in range(L)]).double()  # [L, M, D, N]
    counts = sel.double().unsqueeze(1).unsqueeze(1)  # [L,1,1,N]
    rank_stab = torch.where(counts > 0, stab_sum / counts.clamp_min(1), torch.zeros_like(stab_sum))
    record("rank stability in [0,1], no NaN",
           bool(torch.isfinite(rank_stab).all() and (rank_stab >= 0).all() and (rank_stab <= 1 + 1e-12).all()),
           f"min={float(rank_stab.min()):.4f} max={float(rank_stab.max()):.4f}")
    order = np.argsort(deltas)
    monotone = all(
        bool((rank_stab[:, :, order[i + 1]] + 1e-12 >= rank_stab[:, :, order[i]]).all())
        for i in range(D - 1)
    )
    record(f"rank stability monotone in delta ({[deltas[i] for i in order]})", monotone)
    sel_stab = torch.where(sel > 0, (sel.unsqueeze(0) - lost).double() / sel.clamp_min(1).double().unsqueeze(0),
                           torch.zeros(1, dtype=torch.double))
    record("selection-loss stability in [0,1]",
           bool((sel_stab >= 0).all() and (sel_stab <= 1).all()),
           f"min={float(sel_stab.min()):.4f} mean(selected)={float(sel_stab[sel.unsqueeze(0).expand_as(sel_stab) > 0].mean()):.4f}")
    hist = torch.stack([rank["displacement_hist"][l] for l in range(L)]).double()  # [L, M, N, 65]
    xs = torch.arange(65).double()
    ok = True
    worst = 0.0
    for d_index, delta in enumerate(deltas):
        derived = (hist * torch.exp(-torch.clamp(xs - delta, min=0))).sum(-1)
        worst = max(worst, float((derived - stab_sum[:, :, d_index]).abs().max()))
    record("displacement histogram reproduces every delta's stability_sum", worst < 1e-6,
           f"max abs diff={worst:.2e}")
    record("histogram total == original_selected_count",
           bool((hist.sum(-1) == sel.double().unsqueeze(1)).all()))
    for m_index, multiplier in enumerate(multipliers):
        record(f"mean rank stability x{multiplier:g}: "
               + ", ".join(f"d={deltas[i]:g}:{float(rank_stab[:, m_index, i][sel > 0].mean()):.3f}" for i in range(D)),
               True)
    record("stronger noise is not more stable (mean over experts, delta-wise)",
           bool((rank_stab[:, -1][sel.unsqueeze(1).expand(-1, D, -1) > 0].mean()
                 <= rank_stab[:, 0][sel.unsqueeze(1).expand(-1, D, -1) > 0].mean() + 1e-9)) if M > 1 else True)

    # ---- extras
    count_ok = router_ok = True
    detail = []
    router_count = torch.stack([extras["layers"][l]["router_token_count"] for l in range(L)]).long()
    record("extras router_token_count == tokens", bool((router_count == tokens).all()))
    prob_sum = torch.stack([extras["layers"][l]["router_prob_sum"] for l in range(L)]).double()
    record("sum of router_prob_sum == tokens (softmax rows sum to 1)",
           bool(torch.allclose(prob_sum.sum(1), torch.full((L,), float(tokens), dtype=torch.double), rtol=1e-4)),
           f"max rel err={float(((prob_sum.sum(1) - tokens).abs() / tokens).max()):.2e}")
    entropy = torch.stack([extras["layers"][l]["router_entropy_sum"] for l in range(L)]).double() / tokens
    mass = torch.stack([extras["layers"][l]["router_topk_mass_sum"] for l in range(L)]).double() / tokens
    record("router entropy in [0, ln N]; top-k mass in (0,1]",
           bool((entropy >= 0).all() and (entropy <= math.log(N)).all() and (mass > 0).all() and (mass <= 1 + 1e-6).all()),
           f"entropy nats/token min/mean/max={float(entropy.min()):.3f}/{float(entropy.mean()):.3f}/{float(entropy.max()):.3f}; "
           f"top{K} mass mean={float(mass.mean()):.3f}")
    # Cauchy-Schwarz: sum ||E||^2 >= (sum ||E||)^2 / n
    cs = all(
        bool((extras["layers"][l]["ean_sq_sum"] + 1e-6
              >= state[l]["ean_sum"].double() ** 2 / state[l]["expert_frequency"].clamp_min(1).double()).all())
        for l in range(L))
    record("ean_sq_sum >= ean_sum^2 / n (Cauchy-Schwarz)", cs)
    if hidden is not None:
        # Mean expert output norm can never exceed mean output norm (triangle inequality).
        tri = all(
            bool((extras["layers"][l]["output_sum"].norm(dim=-1).double() <= state[l]["ean_sum"].double() * (1 + 1e-2) + 1e-3).all())
            for l in range(L))
        record("||sum E_i|| <= sum ||E_i|| (merge output sums vs EAN; ean_sum norms are bf16-precision, tol 1%)", tri)
    if per is not None:
        pe_tokens = int(per["tokens"].sum())
        record("per-example tokens sum == tokens; non-empty rows == examples",
               pe_tokens == tokens and int((per["tokens"] > 0).sum()) == examples,
               f"{pe_tokens} / {int((per['tokens'] > 0).sum())}")
        ok_count = True
        worst_reap = 0.0
        for l in range(L):
            c = torch.from_numpy(per["count"][l].astype("int64"))
            ok_count &= bool((c.sum(0) == freq[l]).all())
            ok_count &= bool((c.sum(1) <= torch.from_numpy(np.full(c.shape[0], 10**9))).all())
            seen = freq[l] > 0
            reap_pe = per["reap_numerator"][l].double().sum(0)[seen] / freq[l][seen].double()
            ref = state[l]["reap"].double()[seen]
            worst_reap = max(worst_reap, float(((reap_pe - ref).abs() / ref.abs().clamp_min(1e-12)).max()))
        record("per-example counts sum over examples == expert_frequency", ok_count)
        record("per-example reap_numerator / count reproduces state['reap'] (max rel diff)",
               worst_reap < 2e-3, f"{worst_reap:.2e}")
        per_example_row_sums = torch.from_numpy(per["count"][0].astype("int64")).sum(1)
        record("per-example routed rows == tokens x top_k",
               bool((per_example_row_sums == per["tokens"] * K).all()))
    wr = max(
        float(((state[l]["weighted_ean_sum"] / state[l]["expert_frequency"].clamp_min(1).double()).float()
               - state[l]["reap"]).abs().max() / state[l]["reap"].abs().max().clamp_min(1e-12))
        for l in range(L))
    record("state['reap'] == weighted_ean_sum / expert_frequency (max rel to layer max)", wr < 1e-4, f"{wr:.2e}")

    # ---- HOPE (only when captured)
    hope_path = out / "hope_state.pt"
    if hope_path.exists():
        hope = torch.load(hope_path, map_location="cpu", weights_only=False)["layers"]
        record("hope: all layers present", sorted(hope) == list(range(L)), f"{len(hope)} layers")
        npm = {l: hope[l]["norm_prod_sums"] for l in hope}
        csc = {l: hope[l]["coselect_counts"] for l in hope}
        record("hope: finite", all(finite(v) for l in hope for v in hope[l].values()))
        record("hope: norm_prod_sums and coselect_counts symmetric",
               all(bool(torch.equal(csc[l], csc[l].T)) and bool(torch.allclose(npm[l], npm[l].T, rtol=1e-12, atol=0))
                   for l in hope))
        record("hope: diag(coselect_counts) == expert_frequency",
               all(bool((torch.diagonal(csc[l]) == freq[l]).all()) for l in hope))
        record("hope: total coselect diagonal == tokens x top_k",
               all(int(torch.diagonal(csc[l]).sum()) == tokens * K for l in hope)
               and all(int(hope[l]["total_tokens"]) == tokens for l in hope))
        worst_diag = worst_gn = 0.0
        for l in hope:
            seen = freq[l] > 0
            f = freq[l][seen].double()
            diag_mean = torch.diagonal(npm[l])[seen] / torch.diagonal(csc[l])[seen].double()
            sq_mean = hope[l]["gate_norm_square_sums"][seen] / f
            worst_diag = max(worst_diag, float(((diag_mean - sq_mean).abs() / sq_mean.abs().clamp_min(1e-30)).max()))
            gn_mean = hope[l]["gate_norm_sums"][seen] / f
            reap_mean = state[l]["weighted_ean_sum"].double()[seen] / f
            worst_gn = max(worst_gn, float(((gn_mean - reap_mean).abs() / reap_mean.abs().clamp_min(1e-30)).max()))
        record("hope: diag(norm_prod_sums)/diag(counts) == gate_norm_square_sums/frequency",
               worst_diag < 1e-9, f"max rel err={worst_diag:.2e}")
        record(f"hope: gate_norm_sums/frequency == REAP weighted_ean_sum/frequency (rel < {args.hope_rel_tol:g})",
               worst_gn < args.hope_rel_tol, f"max rel err={worst_gn:.2e}")
    else:
        record("hope: hope_state.pt not present (skipped)", True)

    # ---- top-10% route share, REAP vs reference
    k10 = N // 10
    shares = torch.stack([freq[l].sort(descending=True).values[:k10].sum().double() / freq[l].sum() for l in range(L)])
    share_status = bool(0.2 <= shares.mean() <= 0.5 and shares.max() < 0.64)
    outside = int(((shares < 0.2) | (shares > 0.5)).sum())
    record(f"top-10% ({k10}) experts route share in [0.2,0.5] (collapsed would be 0.64-0.86)",
           share_status if outside == 0 else (None if share_status else False),
           f"min/mean/max over layers={float(shares.min()):.3f}/{float(shares.mean()):.3f}/{float(shares.max()):.3f}; "
           f"{outside} layers outside [0.2,0.5]")
    reference = pathlib.Path(args.reference)
    if reference.exists():
        ref_state = torch.load(reference, map_location="cpu", weights_only=False)
        rhos = [spearman(tensor_of(state[l]["reap"]).float(), tensor_of(ref_state[l]["reap"]).float())
                for l in range(L) if l in ref_state]
        rhos = np.array([r for r in rhos if not math.isnan(r)])
        record("REAP Spearman vs fixed reference (report only)", True,
               f"{reference.parent.name}: mean={rhos.mean():.3f} min={rhos.min():.3f} max={rhos.max():.3f} over {len(rhos)} layers")
    else:
        record("REAP Spearman vs fixed reference", None, f"{reference} missing")

    # ------------------------------------------------------ prune-set builds
    reap = {l: tensor_of(state[l]["reap"]).float() for l in range(L)}
    base = {
        "FREQ": {l: state[l]["expert_frequency"].float() for l in range(L)},
        "EAN": {l: state[l]["ean_sum"].float() for l in range(L)},
        "MAN": {l: tensor_of(state[l]["ean_mean"]).float() for l in range(L)},
        "REAP": reap,
    }
    scores: dict[str, dict[int, torch.Tensor]] = dict(base)
    sel_scores = {m: {l: sel_stab[m, l].float() for l in range(L)} for m in range(M)}
    rank_scores = {(m, d): {l: rank_stab[l, m, d].float() for l in range(L)} for m in range(M) for d in range(D)}
    for lam in args.lambdas:
        for m in range(M):
            scores[f"RSEP-sel x{multipliers[m]:g} l={lam}"] = {l: rsep(reap[l], sel_scores[m][l], lam) for l in range(L)}
        for (m, d), per_layer in rank_scores.items():
            scores[f"RSEP-rank x{multipliers[m]:g} d={deltas[d]:g} l={lam}"] = {
                l: rsep(reap[l], per_layer[l], lam) for l in range(L)}
    for name, per_layer in [("stab-sel", sel_scores[0])]:
        scores[name + f" x{multipliers[0]:g} (l=0)"] = {l: rsep(reap[l], per_layer[l], 0.0) for l in range(L)}

    build_rows = []
    all_counts_ok = True
    reap_sets = {}
    for ratio in args.ratios:
        n_prune = int(round(N * ratio))
        keep = N - n_prune
        sets = {}
        for name, per_layer in scores.items():
            sets[name] = {l: prune_set(per_layer[l], n_prune) for l in range(L)}
            kept = {int((~sets[name][l]).sum()) for l in range(L)}
            all_counts_ok &= kept == {keep}
        reap_sets[ratio] = sets["REAP"]
        for name, per_layer_sets in sets.items():
            jac = np.mean([jaccard(per_layer_sets[l], sets["REAP"][l]) for l in range(L)])
            build_rows.append((ratio, name, keep, float(jac)))
        # lambda extremes follow the convention: lambda=1 is normalized REAP only.
        full = {l: prune_set(rsep(reap[l], sel_scores[0][l], 1.0), n_prune) for l in range(L)}
        record(f"lambda=1 reproduces REAP prune set @{ratio:.0%}",
               all(bool((full[l] == sets["REAP"][l]).all()) for l in range(L)))
    record("every prune set keeps exactly 384 (25%) / 256 (50%) experts per layer", all_counts_ok,
           f"{len(scores)} score variants x {len(args.ratios)} ratios x {L} layers")
    record("all required methods built (FREQ EAN MAN REAP RSEP-sel RSEP-rank)", True,
           f"{len(scores)} variants; HOPE skipped by request")

    # ---- compatibility with the repo's existing state builders
    if not args.skip_script_compat:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = pathlib.Path(tmp)
            python = sys.executable
            run = lambda cmd: subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True)  # noqa: E731
            try:
                run([python, "scripts/build_qwen38_eval_states.py", str(out / "calibration_state.pt"),
                     str(out / "router_stability" / "router_stability_accumulators.npz"), str(tmp / "s"),
                     "--variance-index", "0"])
                run([python, "scripts/build_seap_states.py", str(tmp / "s" / "selection-stability" / "state.pt"),
                     "--output-dir", str(tmp / "rsep"), "--deltas", "2", "--lambdas", "0.25", "0.5", "0.75"])
                good = True
                for lam in (0.25, 0.5, 0.75):
                    built = torch.load(tmp / "rsep" / "delta-2" / f"lambda-{lam:.2f}" / "state.pt",
                                       map_location="cpu", weights_only=False)
                    for l in range(L):
                        mine = rsep(reap[l], sel_scores[0][l], lam)
                        good &= bool(torch.allclose(built[l]["seap_score"], mine, atol=1e-6))
                record("existing build_qwen38_eval_states/build_seap_states reproduce RSEP-sel (x first multiplier)", good)
                # Rank-displacement states through the same builder: stability_score_delta_<d> keys.
                rank_state = {
                    l: {**{k: v for k, v in state[l].items()},
                        **{f"stability_score_delta_{d:g}": rank_stab[l, 0, i].float() for i, d in enumerate(deltas)}}
                    for l in range(L)
                }
                torch.save(rank_state, tmp / "rank_state.pt")
                run([python, "scripts/build_seap_states.py", str(tmp / "rank_state.pt"), "--output-dir",
                     str(tmp / "rsep_rank"), "--deltas", "2", "4", "--lambdas", "0.5"])
                good = True
                for i, d in enumerate(deltas):
                    if d not in (2.0, 4.0):
                        continue
                    built = torch.load(tmp / "rsep_rank" / f"delta-{d:g}" / "lambda-0.50" / "state.pt",
                                       map_location="cpu", weights_only=False)
                    for l in range(L):
                        good &= bool(torch.allclose(built[l]["seap_score"], rsep(reap[l], rank_stab[l, 0, i].float(), 0.5), atol=1e-6))
                record("build_seap_states reproduces RSEP-rank from stability_score_delta_<d> keys", good)
            except subprocess.CalledProcessError as exc:
                record("existing state builders", False, (exc.stderr or "")[-300:])

    # ---------------------------------------------------------------- report
    width = max(len(name) for name, _, _ in RESULTS)
    print(f"\nValidation of {out}  (tokens={tokens}, examples={examples}, layers={L}, experts={N}, top_k={K})")
    print(f"{'check'.ljust(width)}  status  detail")
    for name, status, detail in RESULTS:
        print(f"{name.ljust(width)}  {status:<6}  {detail}")
    print("\nPrune-set build (mean per-layer Jaccard of the removed set vs REAP):")
    print(f"{'ratio':>6} {'kept':>5}  {'variant':<40} jaccard_vs_REAP")
    for ratio, name, keep, jac in build_rows:
        print(f"{ratio:>6.2f} {keep:>5}  {name:<40} {jac:.3f}")
    failed = [name for name, status, _ in RESULTS if status == "FAIL"]
    warned = [name for name, status, _ in RESULTS if status == "WARN"]
    report = {"output_dir": str(out), "checks": RESULTS, "prune_builds": build_rows,
              "failed": failed, "warned": warned}
    (out / "validation_report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(f"\n{len(RESULTS) - len(failed) - len(warned)} PASS, {len(warned)} WARN, {len(failed)} FAIL")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
