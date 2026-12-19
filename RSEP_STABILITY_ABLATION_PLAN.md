# RSEP stability hyperparameter ablation

Date: **2026-12-19**. Status: **plan only; no experiments launched**.

Purpose: choose **one variance multiplier and one rank-displacement tolerance δ**
to freeze for all Stability-only and RSEP runs in the
[trimmed experiment plan](RSEP_TRIMMED_EXPERIMENT_PLAN.md).
The protocol applies to any supported MoE model; repeat the same study for each
model in the predeclared selection set. Default: the four trimmed-plan models.

## 1. TL;DR and exact configurations

Calibrate on **Evol-CodeAlpaca**, compare exactly the four configurations below,
and evaluate their pruned checkpoints on **LiveCodeBench only**, using a separate
development slice. Calibration remains Evol-CodeAlpaca.
Keep calibration data, model weights, pruning ratios, seeds, and decoding fixed.

| ID | δ: tolerated rank displacement | Variance multiplier m | Noise SD / input SD | Controlled comparison |
|---|---:|---:|---:|---|
| A1 | **1** | **2.0** | √2 ≈ 1.414 | A1 vs A2 changes only δ |
| A2 | **2** | **2.0** | √2 ≈ 1.414 | Reference configuration |
| A3 | **2** | **0.2** | √0.2 ≈ 0.447 | A2 vs A3 reduces variance 10× |
| A4 | **2** | **0.02** | √0.02 ≈ 0.141 | A3 vs A4 reduces variance another 10× |

For every configuration, evaluate **Stability-only (λ=0)** and
**RSEP λ=0.25, 0.50, 0.75**, at **25% and 50% pruning**, with calibration seeds
**42, 11, 99**. Evaluate **REAP once per seed/ratio** as a shared control.

Select the final pair using the average development performance of the **three
fixed RSEP λ values**, with checks for regressions. Show Stability-only separately.
Do not choose a different pair for each model, λ, pruning ratio, or calibration
domain. Final code/math/tools/Tulu evaluations happen after the pair is frozen.

This is a four-point controlled study, not a full factorial grid: it measures
δ=1 vs δ=2 at m=2, and the multiplier sweep at δ=2. It cannot establish the best
δ at m=0.2 or m=0.02, or an optimum outside these four candidates.

## 2. Exact definition being ablated

### Perturbation: multiplier applies to variance

For the clean router input vector `h` of each valid token in each MoE layer:

```text
v = Var(h.float(), across hidden features, unbiased=False)
z ~ Normal(0, I)
epsilon(m) = z * sqrt(max(v, float32_epsilon) * m)
h_perturbed(m) = h + epsilon(m).to(h.dtype)
```

Noise has variance `m × v` before the numerical floor and dtype conversion;
its standard deviation is `sqrt(m) × sqrt(v)`. **Do not multiply the standard
deviation directly by m.** Log the variance floor and dtype conversion policy.

Perturb only the observer's copy of the **router-input hidden state**. Evaluate
the same router weights on clean and perturbed inputs. The actual calibration
forward, downstream hidden states, Frequency/EAN statistics, and REAP statistics
remain clean. Noise must not propagate through the main model forward.

**Definition clarification:** the neighboring `RSEP_DEFINITION.md` describes
logit perturbation, but the inspected `collect_router_observation` implementation
perturbs hidden states before the router. This ablation explicitly uses the
implemented **router-input** perturbation. Logit-noise runs are a different
experiment and cannot be mixed into these four candidates.

### Rank-displacement stability

For each expert `e` originally selected for token `t`, calculate:

```text
x(e,t,m) = abs(rank_perturbed(e,t,m) - rank_clean(e,t))
contribution(e,t,m,delta) = exp(-max(0, x(e,t,m) - delta))

S(e,m,delta) = mean of contribution over valid tokens originally selecting e
S(e,m,delta) = 0 when e was never originally selected
```

Thus δ is a **rank tolerance**, not the perturbation size. For displacement 2,
δ=1 gives `exp(-1)` while δ=2 gives 1. Promotions and demotions of equal size
receive the same penalty. Increasing δ can increase stability scores by
construction; that alone is not evidence of better pruning.

Use actual model router semantics: activation, correction bias, group eligibility,
and deterministic tie handling. Compute the perturbed rank of each originally
selected expert even if it leaves top-k. For group-ineligible experts, use the
explicit sentinel rank `N_routed_experts + 1`; record this policy. Use exact
one-based ranks and verify original selected IDs are in rank order before treating
their positions as ranks. Do not substitute top-k retention or a boundary-window
approximation for absolute rank displacement.

Use each model's actual expert count and top-k; do not hard-code Q38's 512/10.
δ is an absolute number of positions, not a fraction of the expert count.

### Pruning scores

```text
R(e) = REAP(e) / max_expert_in_same_layer(REAP)
       # use all zeros if the layer maximum is zero

Stability-only(e) = S(e,m,delta)
RSEP(e,lambda,m,delta) = lambda * R(e) + (1 - lambda) * S(e,m,delta)
```

Higher score means keep. λ=0 is Stability-only; λ=1 is the shared REAP control.
All λ values for a candidate use the same stability state. The λ convention
above takes precedence over the inconsistent displayed equation in the older
`seap_score.md`.

## 3. Calibration and paired comparisons

| Setting | Fixed protocol |
|---|---|
| Calibration source | `theblackcat102/evol-codealpaca-v1`, `train`; pin immutable revision and fingerprint |
| Formatting | User = `instruction`; assistant = `output`; pinned tokenizer/chat template; `add_generation_prompt=False`; verify thinking-disabled rendering |
| SMALL profile | 1,024 packed sequences × 2,048 positions; use the corrected trimmed-plan packer: retain the fitting prefix of long examples, without pre-filtering them |
| LARGE profile | 12,228 retained examples, each ≤16,384 tokens; no packing/truncation; sample unused candidates until the quota is met |
| Profile selection | Follow the model's assignment in the trimmed plan; record the assignment before running |
| Calibration seeds | **42, 11, 99**, identical across A1–A4 within each model |
| Perturbation replication | One Gaussian direction per valid token/layer per calibration seed; no extra perturbation-trial sweep |
| Pruning | Uniform removal of `int(N × ratio)` routed experts per layer at **25% / 50%**; keep shared experts and dense branches |
| Materialization | Always start from the original model weights; freeze score tie-breaking |
| Evaluation layout | Same tokenizer, dtype, TP/EP, backend, and decoding for every candidate of a model |

**Pair the noise directions.** For the same model, calibration seed, layer, and
valid token, use the **same standard-normal z** for m=2, m=0.2, and m=0.02; scale
it to each amplitude. A1 and A2 share exactly the same perturbed ranks at m=2.
This isolates δ and noise amplitude from accidental changes in sampled noise.
Freeze RNG generation order, batch layout, device mapping, and seeds; save enough
metadata/RNG state to reproduce the draws. Different calibration seeds give the
three repeated runs; they are not independent noise-only trials.

### Capture once, derive multiple scores

Preferred implementation: one clean calibration pass per model/seed, with three
additional **router-only** perturbation evaluations at each observation:

```text
clean model forward → clean router ranks and REAP
  ├─ m=2.0, same z → exact displacements → δ=1 (A1), δ=2 (A2)
  ├─ m=0.2, same z → exact displacements → δ=2 (A3)
  └─ m=0.02, same z → exact displacements → δ=2 (A4)
```

Accumulate exact stability sums and original-selected counts for the four
requested pairs. Save the multiplier/δ axes explicitly; use value-based lookup.
Do not run a separate clean model pass for each δ or λ.

If joint capture is unsupported, replay identical prepared tokens in three passes,
one per multiplier, reusing the same noise-direction sequence. Capture both δ
values in the m=2 pass. This is a fallback execution cost, not another candidate.

**Reuse rules:** δ can be recomputed offline from exact saved displacements or
already captured δ-specific sums. Do not treat a clipped displacement histogram
as exact without resolving its overflow contribution. A different multiplier
requires new perturbed router evaluations; rescaling an existing stability score
is invalid. Reuse old states only if tokens, clean model, formula, noise directions,
rank semantics, dtype, and accumulator axes match this protocol.

## 4. LiveCodeBench-only evaluation, separated from final reporting

**Evaluation scope for this ablation: LiveCodeBench only.** Disable EvalPlus
(HumanEval+/MBPP+), math, tools, Tulu, and other evaluation suites in the launcher.
Every score and selection-table entry below comes from the same LCB development
manifest; no other benchmark is required to select the hyperparameters.

Use a frozen **LiveCodeBench development slice**, with problems released
**2024-08-01 through 2024-12-31**, distinct from the trimmed plan's standalone
2025-01-01 through 2025-04-30 code evaluation window.

Before generating outputs:

1. Pin the LCB dataset snapshot, harness commit, problem IDs, and release-date filter.
2. Exclude overlaps with final evaluation manifests, including the Tulu3-dev LCB
   component, by problem ID/content hash. Verify the calibration data is not being
   reused as evaluation examples. Resolve detected leakage before selection.
3. Sort eligible IDs deterministically. Use all if there are ≤150; otherwise use
   `random.Random(0).sample(sorted_ids, 150)`. Save the ordered IDs and manifest hash.
   Report the actual count and any resulting loss of statistical precision.
4. Freeze this development manifest for **all models and candidates**. If the
   requested slice is unavailable, resolve and record a replacement development
   manifest before any candidate evaluation; do not silently use final test scores.

Metric: **pass@1** on the frozen development slice. Use greedy generation,
temperature 0, top-p 1, one generation, evaluation seed 42, thinking disabled,
maximum 16,384 new tokens, server context 32,768, and execution timeout 300 seconds.
Keep model-specific serving layout fixed and save per-problem pass/fail outcomes.
Evaluate an unpruned reference once per model, or reuse a matching valid result.

This stage chooses hyperparameters for a **code-calibrated, code-development**
objective. The trimmed math/tools/Tulu runs later measure transfer of that fixed
choice; this ablation cannot establish a universal optimum for those domains.
Do not use their final scores to reopen the choice without declaring a new study.

## 5. What to run and what to hold constant

For each model and each seed:

1. Prepare one immutable CODE population and validate the calibration path using
   the trimmed plan's correctness checks.
2. Capture clean REAP and all four requested stability states with paired noise.
3. For each A1–A4, materialize λ=0, 0.25, 0.50, 0.75 at both pruning ratios.
4. Materialize/evaluate REAP once at each ratio and reuse it in all four comparisons.
5. Evaluate all variants on the same **LiveCodeBench-only** development manifest; record failures and
   invalid states rather than filling them with zero.
6. Aggregate the three seeds and complete the decision tables below.

Frequency, EAN, and HOPE do not depend on m or δ. They remain required in the
trimmed experiments, but **do not need four new copies for this ablation** and
are not used to choose the stability parameters. Existing compatible scores may
be displayed as context. REAP is the required shared ablation control.

| Workload | Joint clean calibration passes | Candidate checkpoints | Shared REAP checkpoints | LCB development evaluations |
|---|---:|---:|---:|---:|
| One model, one seed | 1 | 4 pairs × 4 λ × 2 ratios = **32** | **2** | **34** |
| One model, all three seeds | **3** | **96** | **6** | **102** |
| Four models, all three seeds | **12** | **384** | **24** | **408** |

Counts exclude reusable unpruned references and correctness smoke checks, and are
before reuse or checkpoint deduplication. If two variants produce identical prune
masks and weights, one evaluation may serve both labels; retain both table cells
with the same artifact reference. Fallback capture requires three clean passes
per model/seed, while checkpoint/evaluation counts stay unchanged.

## 6. Fill-in results tables

### A. Per-model comparison — repeat this table for each model

Model / revision: `________` · Development manifest: `________` · N problems: `____`

Every method cell is development **pass@1 mean ± sample SD over seeds 42/11/99**,
reported in percent. `RSEP mean` averages the three RSEP λ columns; Stability-only
is shown but excluded from that average. `Δ REAP` is the RSEP mean minus the REAP
mean at the same pruning ratio, in percentage points (pp).

REAP reference: **25% = ____ ± ____%**; **50% = ____ ± ____%**.
Unpruned reference: **____%**.

| Pair | δ | m | Pruned | Stability-only λ=0 | RSEP λ=.25 | RSEP λ=.50 | RSEP λ=.75 | RSEP mean | Δ REAP (pp) |
|---|---:|---:|---:|---|---|---|---|---|---|
| A1 | 1 | 2.0 | 25% | — | — | — | — | — | — |
| A2 | 2 | 2.0 | 25% | — | — | — | — | — | — |
| A3 | 2 | 0.2 | 25% | — | — | — | — | — | — |
| A4 | 2 | 0.02 | 25% | — | — | — | — | — | — |
| A1 | 1 | 2.0 | 50% | — | — | — | — | — | — |
| A2 | 2 | 2.0 | 50% | — | — | — | — | — | — |
| A3 | 2 | 0.2 | 50% | — | — | — | — | — | — |
| A4 | 2 | 0.02 | 50% | — | — | — | — | — | — |

### B. Global decision table — one final setting for the entire trimmed campaign

Let `p(a,M,s,r,λ)` be development pass@1 for candidate a, model M, calibration
seed s, pruning ratio r, and λ. Use equal weights for all predeclared models,
both ratios, all three seeds, and λ ∈ {0.25, 0.50, 0.75}:

```text
G(a) = mean over M, s, r, λ of p(a,M,s,r,λ)
ΔG(a) = 100 * (G(a) - G(A2))                         # percentage points
W(a) = min over M, r, λ of
       100 * (mean_s p(a,M,s,r,λ) - mean_s p(A2,M,s,r,λ))
```

`W` exposes the worst model/ratio/λ regression against A2. Do not pool raw task
counts in a way that gives one model extra weight. Compute candidate seed
variability by averaging over ratios/λ within each model/seed before taking
sample SD; average those SDs equally across models for the table's SD column.

| Pair | δ | m | Global RSEP mean G (%) | ΔG vs A2 (pp) | 95% paired CI for ΔG | Worst-cell Δ W (pp) | Mean seed SD (pp) | Stability-only mean (%) | Valid / regression guard | Decision |
|---|---:|---:|---|---|---|---|---|---|---|---|
| A1 | 1 | 2.0 | — | — | — | — | — | — | — | — |
| A2 | 2 | 2.0 | — | 0 | Reference | 0 | — | — | — | — |
| A3 | 2 | 0.2 | — | — | — | — | — | — | — | — |
| A4 | 2 | 0.02 | — | — | — | — | — | — | — | — |

For the paired CI, use 10,000 bootstrap resamples with RNG seed 0. Resample
problem IDs and calibration-seed labels with replacement; share each draw across
candidates, λ values, ratios, and models, then recompute ΔG with the same equal
weights. Keep the tested model set fixed. Save the sampling recipe and raw
outcomes. The interval is conditional on these models and is descriptive after
candidate selection, not proof of an optimum over all hyperparameters.

### C. Stability diagnostics — repeat by model, inspect layers as well

These are explanations of behavior, not the selection objective. Summarize over
selected experts with equal layer weights and show layer min/max or distributions;
report never-selected experts separately rather than letting their zero fallback
dominate the stability mean.

| Pair | Selected-expert stability mean | Fraction ≥0.99 | Fraction ≤0.01 | Mean absolute rank shift | Prune-set Jaccard vs REAP, 25% / 50% | Check / interpretation |
|---|---|---|---|---|---|---|
| A1 | — | — | — | — | — | Compare stricter δ with A2 |
| A2 | — | — | — | — | — | Reference |
| A3 | — | — | — | — | — | Check whether weaker noise improves useful ordering |
| A4 | — | — | — | — | — | Check for stability saturation and near-tied expert scores |

For Jaccard, use the Stability-only prune set versus REAP at the same model,
seed, and ratio, then summarize the seeds. Stability saturation is a diagnostic:
an almost constant stability score can make RSEP rank experts like REAP, while
Stability-only becomes tie-sensitive. A larger mean stability is not itself a win.

## 7. Decision rule — write this down before observing results

1. **Validity:** require complete results for every predeclared model/seed/ratio/λ
   cell and passing calibration/score validation. Missing or invalid cells cannot
   improve a candidate by being omitted. If A2 is invalid, fix the reference first.
2. **Regression guard:** a candidate is eligible if `W(a) ≥ -2.0 pp`. The 2 pp
   threshold is a proposed campaign tolerance, not a significance threshold; freeze
   it before evaluation. Inspect Stability-only losses separately in the decision
   record, since primary selection targets RSEP's combined pruning behavior.
3. **Primary objective:** among eligible candidates, find the largest `G(a)`.
   Define a practical tie as within **0.5 pp** of that best score; freeze this
   proposed margin before seeing results.
4. **Tie handling:** retain **A2 (δ=2, m=2)** if it is in that tie set. Otherwise
   prefer the candidate with the best worst-cell W, then smaller mean seed SD,
   then candidate ID order. Record the paired CI and avoid claiming a resolved
   improvement when uncertainty remains large.
5. **Freeze one pair:** apply the selected `(δ*, m*)` to every model, calibration
   source, ratio, and Stability-only/RSEP λ in D1, D2, X1, X2, and X3. Do not choose
   λ separately to favor a candidate; all three fixed RSEP values remain reported.

The default selection set is **all four trimmed-plan models**, weighted equally.
If only one model can be used, predeclare it and label the result a **provisional
single-model choice**. One successful model does not establish cross-model
robustness. Do not present model-specific winners as one globally selected pair.

Final decision record:

| Field | Fill after the study |
|---|---|
| Tested model IDs / immutable revisions | — |
| Development manifest / calibration artifact hashes | — |
| Selected candidate | A__ |
| Frozen δ / variance multiplier m | — / — |
| Global mean / Δ vs A2 / paired CI | — |
| Worst-cell regression / guard outcome | — |
| Stability-only performance and any material losses | — |
| Reason for selection, including tie rule if used | — |
| Definition + selection-record hash | — |
| Applies to | All trimmed D1/D2/X1/X2/X3 Stability-only and RSEP runs |

Update the campaign definition only after completing this record. Existing results
using another pair or another perturbation definition retain their provenance;
they do not become results for the selected setting by renaming files. Reuse valid
baseline results and recalibrate/re-score only where required by the saved states.

## 8. Implementation checks before launch

This file is a plan, not a claim that every current launcher supports the grid.
The relevant inspected implementations live in this checkout and the neighboring
`reap-normal-seap` checkout containing the trimmed campaign.

- Use **rank-displacement** statistics, not `1 - selection_lost / selected`.
  The latter cannot recover the requested δ ablation.
- Current router collection draws fresh noise inside its multiplier loop. Implement
  or verify shared-z scaling for this study; metadata must distinguish that policy
  from existing independent-noise captures.
- The older `experiments/seap-sharded.py` fixes m=2 and δ={2,4}. Parameterize or use
  a compatible multi-condition capture path; do not assume flags change those constants.
- `scripts/build_seap_states.py` has a positional fallback for δ={2,4}; δ=1 must
  use an exact named/metadata-matched accumulator, never that fallback. Builders
  must fail on missing m/δ values instead of choosing a nearby/default setting.
- The neighboring `scripts/build_qwen38_v2_method_states.py` hard-codes m=2 and δ=2
  and omits Stability-only. All four pairs and λ=0 require explicit support.
- Check δ monotonicity at fixed m: `S(delta=2) ≥ S(delta=1)` for every expert;
  valid scores lie in [0,1]; unselected experts get 0; padding contributes nothing.
- Check a zero-noise toy case: selected-expert rank displacement is zero and
  stability is 1. Verify full-rank/group-eligibility handling and the sentinel policy.
- Capture `variance_multipliers`, `deltas`, rank/noise definitions, token/mask hashes,
  seed mapping, and clean-statistics hashes. Clean REAP and selected counts must
  match across all four candidates within a model/seed.

Suggested artifact structure:

```text
artifacts/rsep_stability_ablation/
  development_manifest.json
  {model}/CODE/seed{42,11,99}/
    calibration_manifest.json
    clean_state.pt
    rank_displacement_state.pt
    noise_and_rank_metadata.json
    scores/{A1,A2,A3,A4}/lambda{0,.25,.50,.75}/...
    evaluations/{candidate}/ratio{.25,.50}/lambda{...}/...
    controls/reap/ratio{.25,.50}/...
  results_long.csv
  decision_tables.md
  hyperparameter_selection.json
```

Each result record must identify model/revision, calibration and development
manifest hashes, candidate, δ, variance multiplier, perturbation domain, noise
coupling policy, calibration seed, λ/method, pruning ratio, metric, score, per-problem
output path, status, and definition hash. This makes the final setting reproducible
without conflating variance, rank tolerance, and the independent λ mixing weight.
