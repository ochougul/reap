# Qwen3.8 router stability refinement

For the quick selector on Qwen3.8-Flash-Next-FP8, use **variance multiplier 0.475 and rank tolerance δ=1** to maximize the measured clean-router objective among the two settings tested in the independent replication. On 240 new examples, it improved the objective by **0.000272** over `(0.5, 1)` (95% interval 0.000193–0.000350). The entire interval falls below the prespecified 0.001 practical threshold, so 0.5 remains a reasonable calibration setting. The experiment did not measure pruned model quality.

The [tracked evidence summary](reports/qwen38_router_refinement_20261220.json) contains the fitted rankings, held-out contrasts and intervals, and artifact hashes. The [comparison figure](reports/qwen38_router_refinement_20261220.svg) shows the fit curve and results from both holdout samples.

## What the experiment tested

The [original pilot](ROUTER_STABILITY_QWEN38_PILOT.md) recommended a hidden-input noise variance multiplier of 0.5 and a rank tolerance of 1. This follow-up explored the local shape of the objective and tested whether a refined pair was materially better on new examples.

The exploratory run replayed the entire original 24-example capture using 18 multipliers and five integer deltas, for 90 pairs under each of five noise seed assignments (450 pair and seed combinations). Both original splits are exploratory here. The fresh fit replay used the same 90 pairs and three prescribed seed assignments (42, 197 and 359). The objective first averages layers within each example, then seeds within each example, and gives the 48 examples equal weight. Replays share Gaussian directions across candidate pairs. The selector code from merge `ed5e324` remained unchanged.

The fresh fit winner, prior coarse-grid runner-up `(1, 2)`, and historical campaign pair `(2, 2)` were frozen and hashed before the independent reviewer opened holdout. An [amendment frozen before any holdout read or score](artifacts/qwen3.8_router_refinement_20261220_1558/validation/ENLARGEMENT.md) added two draws per length stratum for a single confirmation on **144 examples across 48 strata**. Routed events, layers and alternate Gaussian draws are measurements within examples. The [original protocol](artifacts/qwen3.8_router_refinement_20261220_1558/protocol/PROTOCOL.md) calls for changing the pilot pair only if a fit-nominated challenger clears a one-sided 95% bootstrap bound above 0.001 objective units and has positive mean gain under each seed. Because the pilot pair won fresh fit, the primary decision retains it and the control results are descriptive.

The reviewer froze the [highest ranked alternative](artifacts/qwen3.8_router_refinement_20261220_1558/validation/SECONDARY.md), `(0.45, 1)`, before holdout scoring and the [fixed midpoint](artifacts/qwen3.8_router_refinement_20261220_1558/validation/MIDPOINT.md), `(0.475, 1)`, before inspecting any holdout outcomes. These two supplementary comparisons estimate the size of the near-tie. They use two-sided 97.5% Bonferroni intervals for nominal 95% family coverage and remain exploratory.

The grid was `m ∈ {0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1, 1.2, 1.5, 2}` and `δ ∈ {0, 1, 2, 3, 4}`.

## Exploratory results

Pooling the two original splits and averaging five seed assignments put `(0.5, 1)` first at 0.386924 and `(0.45, 1)` second at 0.386781, a difference of 0.000142. On the original fit examples alone the order reversed by 0.000022. The leading options are close enough that the highest score on this grid should not be read as an exact optimal multiplier. See the [exploratory summary](artifacts/qwen3.8_router_refinement_20261220_1558/discovery/summary.json).

## Fresh fit and holdout

Fresh fit chose `(0.5, 1)` at 0.386801, ahead of `(0.45, 1)` at 0.386642 by 0.000159 (paired SE 0.000189). The next value, `(0.55, 1)`, scored 0.385736, a gap of 0.001065 (paired SE 0.000161). The leading fit points are practically close at the pilot's 0.001 decision scale. See the [fresh fit freeze](artifacts/qwen3.8_router_refinement_20261220_1558/protocol/fit_freeze.json).

A separate fit-only midpoint check scored `(0.475, 1)` at 0.386930, above `(0.5, 1)` by 0.000129 (paired SE 0.000104). The gain was positive for each seed assignment and on 27 of 48 examples after averaging seeds. The midpoint was outside the primary grid. This post-freeze fit check provides context on practical differences near the leading pair. See the [midpoint fit summary](artifacts/qwen3.8_router_refinement_20261220_1558/midpoint/summary.json).

The final holdout scored all five frozen pairs. Each gain below is relative to `(0.5, 1)`, averaged over seed assignments within each example and paired by example. The two nominal family intervals are 97.5% for each supplementary comparison.

| Pair | Role | Mean objective | Paired gain | Stratified 95% interval | Supplementary adjusted interval |
| --- | --- | ---: | ---: | --- | --- |
| (0.5, 1) | Retained fit winner | 0.385790 | 0 | — | — |
| (0.45, 1) | Highest ranked alternative on primary grid | 0.385755 | −0.000035 | [−0.000250, 0.000182] | [−0.000282, 0.000212] |
| (0.475, 1) | Fixed midpoint | 0.385887 | +0.000097 | [−0.000028, 0.000222] | [−0.000045, 0.000240] |
| (1, 2) | Prior coarse-grid runner-up | 0.380282 | −0.005508 | [−0.005935, −0.005080] | — |
| (2, 2) | Historical campaign control | 0.325861 | −0.059929 | [−0.061461, −0.058392] | — |

The midpoint gain was positive at all three seeds, with a one-sided 95% lower bound of −0.000008. The `(0.45, 1)` gain was positive at one seed. Both adjusted upper bounds fall below 0.001, making a gain of that size implausible for either measured alternative under this analysis. The two more distant controls score lower on the same proxy by larger margins. The [full holdout report](artifacts/qwen3.8_router_refinement_20261220_1558/validation/holdout_144_analysis.json) includes stratified standard errors, seed means, unstratified sensitivity and leave-one-stratum-out ranges.

For downstream evaluation, use fresh full calibration with `QWEN4_VARIANCE_MULTIPLIERS=0.5` and `QWEN4_RANK_DELTAS=1`. The existing full aggregate lacks the 0.5 noise condition. The [pilot report](ROUTER_STABILITY_QWEN38_PILOT.md) gives the capture and state-builder prerequisites for comparing pruned checkpoints against the historical and REAP-only controls at a fixed budget.

## Native capture and replay checks

The four-H100 capture used the same [checkpoint, code calibration pool and FP8 PLE implementation](ROUTER_STABILITY_QWEN38_PILOT.md) as the original pilot. It used the hardened adapter from `b1bc031` and separate fit and holdout files. With split seed `20261220`, the driver sampled a disjoint pair within each of 48 equal-count length strata, one per split. The extension used seed `20261221` to sample two more per original stratum after excluding all pilot, fit and first holdout identities. All 216 sampled examples have different prepared IDs, source rows and token digests. The [initial design](artifacts/qwen3.8_router_refinement_20261220_1558/frozen_capture_design.json) and [extension design](artifacts/qwen3.8_router_refinement_20261220_1558/frozen_extension_design.json) record IDs and hashes.

| Fresh split | Examples | Full tokens | Sampled rows per layer | Sequence length |
| --- | ---: | ---: | ---: | ---: |
| Fit | 48 | 31,085 | 12,153 | 181–3,342 |
| Initial holdout | 48 | 29,787 | 12,119 | 131–2,982 |
| Holdout extension | 96 | 62,611 | 24,264 | 124–4,550 |
| Final holdout | 144 | 92,398 | 36,383 | 124–4,550 |

The native model processed each full sequence, capturing up to 256 evenly spaced valid rows per layer. The adapter checked native clean top-10 membership for every retained row and the resident CPU PLE lookup on every sequence. Native model setup took 146.5 seconds and fit capture took a further 144.7 seconds. Both files published separately and atomically. See the [capture log](artifacts/qwen3.8_router_refinement_20261220_1558/capture.log) and [fit capture manifest](artifacts/qwen3.8_router_refinement_20261220_1558/fit_capture_manifest.json).

A matched CPU/GPU replay checked the grid on three prespecified fit packs, with 32 sampled rows per layer and pack and 46,080 routed events per multiplier. It reproduced 99.911–99.972% of routed displacements exactly. The worst individual pack/layer agreement was 98.75%. Across the grid, the largest absolute pooled change in plateau coverage was 0.00651 percentage points and the largest absolute mean objective change across pack/layer cells was 0.0002172, at `(0.2, 1)`. The sampled CPU-minus-GPU objective differences were `−0.00000446` for `(0.5, 1)` and `−0.00002375` for `(0.45, 1)`. The corresponding change in their paired gap, about 0.0000193, was smaller than their observed fit gap of 0.000159. The midpoint matched 46,066/46,080 displacements, with no pooled change in plateau coverage at δ=1 and a shift of `−0.00000736` in its gap to `(0.5, 1)`. These checks sample fit rows and do not bound rounding differences on other sequences. See the [grid parity results](artifacts/qwen3.8_router_refinement_20261220_1558/verify_grid_replay.json) and [midpoint parity results](artifacts/qwen3.8_router_refinement_20261220_1558/verify_midpoint_replay.json).

## Independent midpoint replication

The small midpoint gain on the first holdout motivated one fixed replication on 240 additional examples. Its [protocol](artifacts/qwen3.8_router_refinement_20261220_1558/replication/PROTOCOL.md) froze exactly two pairs, `(0.475, 1)` and `(0.5, 1)`, before native capture. Split seed `20261222` drew five examples per original length stratum after excluding all 216 previously used prepared IDs, source rows and token digests. The [frozen design](artifacts/qwen3.8_router_refinement_20261220_1558/frozen_final_design.json) records the order and exclusions. The full sequences span 132–4,471 tokens, totaling 155,449 forwarded tokens and 60,719 sampled rows per layer.

The analysis averages the same three Gaussian assignments within each example and pairs the objective across settings. The bootstrap resamples five example pairs within each of 48 fixed strata and reports nominal intervals for this single contrast. The protocol records a separate 0.001 practical threshold and excludes pooling with the 144 earlier holdout examples.

The mean proxy objective was 0.385569 at `(0.475, 1)` and 0.385297 at `(0.5, 1)`. The paired gain was 0.000272, or 0.0705% relative to the baseline objective, with a stratified paired SE of 0.000040. The two-sided 95% bootstrap interval was [0.000193, 0.000350] and the one-sided 95% lower bound was 0.000206. The gain was positive under all three noise assignments and on 144 of 240 examples after averaging those assignments. Leaving out any one length stratum yielded a mean gain between 0.000196 and 0.000289.

This independent sample supports a small positive proxy gain at 0.475. The interval falls below 0.001, so the earlier practical decision to keep 0.5 still stands under that threshold. The 144-example result motivated the replication and the two samples were analyzed separately. The nominal intervals apply to the fixed contrast on the 240-example sample. They do not establish error control across the sequence of studies. See the [full replication analysis](artifacts/qwen3.8_router_refinement_20261220_1558/replication/replication_analysis.json).

## Reproduce

The artifact directory holds the exact commands and hashes. From the repository root, with the local calibration environment and snapshots available, the capture steps are:

```bash
d=artifacts/qwen3.8_router_refinement_20261220_1558
PYTHONPATH=src .venv/calib/bin/python "$d/capture_fresh.py" --freeze
PYTHONPATH=src .venv/calib/bin/python "$d/capture_fresh.py"
PYTHONPATH=src .venv/calib/bin/python "$d/verify_capture_split.py" \
  "$d/fit.pt" "$d/fit_capture_manifest.json"
PYTHONPATH=src .venv/calib/bin/python "$d/capture_extension.py" --freeze
PYTHONPATH=src .venv/calib/bin/python "$d/capture_extension.py"
```

To reproduce without overwriting evidence, use a fresh checkout with the local artifact scripts and configs copied into the same paths, or move the completed outputs aside. Run the recorded [discovery](artifacts/qwen3.8_router_refinement_20261220_1558/discovery/run.sh) and [fresh fit](artifacts/qwen3.8_router_refinement_20261220_1558/protocol/run_fresh_fit.sh) commands. Verify the fit freeze and blinded amendments before opening either holdout artifact. Score the original 48 at the first four pairs and then at the fixed midpoint with the [midpoint configuration](artifacts/qwen3.8_router_refinement_20261220_1558/validation/midpoint_config.json). With these two outputs and the [expanded configuration](artifacts/qwen3.8_router_refinement_20261220_1558/validation/expanded_confirmation_config.json), the five-pair runner scores the 96 extension examples and combines the 144 results.

```bash
bash "$d/validation/run_holdout.sh"
.venv/calib/bin/python "$d/protocol/score_examples.py" \
  "$d/holdout.pt" "$d/validation/midpoint_config.json" \
  "$d/validation/holdout_midpoint_scores.json" --split holdout --threads 8
bash "$d/validation/run_enlarged_five.sh"
```

For the independent replication, use the frozen protocol and the two dedicated capture and scoring drivers.

```bash
cp "$d/replication/PROTOCOL.md" "$d/validation/STAGE3.md"
PYTHONPATH=src .venv/calib/bin/python "$d/capture_final.py" --freeze
PYTHONPATH=src .venv/calib/bin/python "$d/capture_final.py"
.venv/calib/bin/python "$d/replication/run_replication.py"
```

| Evidence | SHA-256 |
| --- | --- |
| Frozen capture design | `7d24f385514ad0d990c52f5bf05a859d59a726e61f44e718055aabceb16ba086` |
| Frozen extension design | `c3332f9e576c93e855cbcc749c404ebd9c4d56d35b5db2ab300dc7b579fd621e` |
| Fit capture | `0990c11b6b43533c0c84163fcd93846b8a46327b4bcb48c85c8aa85d6c11e8cf` |
| Initial holdout capture | `81d924e04520f59c5eb90705fce721fb34c863422d45925454865e2112a86220` |
| Holdout extension capture | `f8a7e8ecb79600c97c54caab043407e3b99f9a65bd4750365a0684f8dd3d7184` |
| Final holdout analysis | `7fd8a85c4da952783f0ea9feed47dfe69c9350885cc424512370275ddd5836ad` |
| Grid replay checks | `722c6ad11a06f055fa3721ab8855c153a4511592175ec05921706b3ec4f69287` |
| Midpoint replay checks | `02864d94e72d75af6b64304d4596ca8300e5c07d2bc0ff6f83c09d30a323a8e0` |
| Independent replication design | `45c476b8571058314a2f3e2cf9a5743b302652e71b48a41cda11b4049b04cf04` |
| Independent replication capture | `b504f11ce5d6c2396afd84145c852fc8fd06e099180698004c503cc9ba1f59e4` |
| Independent replication analysis | `d36f972a8153b2f04462da7cab81fd88a5b135c1ff367a2f8b1690a6ce3deb18` |
