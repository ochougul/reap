# RSEP definition (frozen for the Q38-E1-s42 campaign, 2026-12-18)

score_e = λ · REAP_e / max_e'(REAP_e') + (1 − λ) · S_e,   λ ∈ {0.25, 0.50, 0.75}

S_e (rank-displacement stability): for every calibration token where expert e is in
the clean top-10, add Gaussian noise to the router's hidden-state input and
recompute the router scores. The noise variance per feature is **2.0** times the
per-token population variance across hidden features, floored at FP32 epsilon
before scaling. Record exp(−max(0, |Δrank_e| − **δ=2**)).
S_e = Σ over those tokens / number of tokens where e was selected (0 if never selected).

Source: `artifacts/qwen3.8_flash_next_calibration_v2/output/rank_displacement_state.pt`
(`stability_sum[layer][var_idx=1, delta_idx=1] / original_selected_count[layer]`).
Builder: `scripts/build_qwen38_v2_method_states.py` (seap_score key, materialize with `--method seap`).
Experts with the lowest score are pruned (uniform per layer: 25% → 384 kept, 50% → 256 kept).
