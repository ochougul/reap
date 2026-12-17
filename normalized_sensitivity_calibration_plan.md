# Normalized local-output sensitivity calibration plan

## Objective

Extend the existing Qwen3.8 local-output sensitivity calibration to measure, for every MoE layer `l` and routed expert `j`,

\[
\operatorname{NSens}_{l,j}
=
\sqrt{
\frac{1}{|X_{l,j}|}
\sum_{x\in X_{l,j}}
\left(
\frac{
\left\|y_l^{(j\rightarrow K+1)}(x)-y_l(x)\right\|_2
}{
\left\|y_l(x)\right\|_2+\eta
}
\right)^2
}.
\]

Here `K=10`, `y_l(x)` is the original router-weighted top-10 expert mixture for token `x`, and `y_l^(j->K+1)(x)` replaces routed expert `j` with candidate 11 and renormalizes the selected router probabilities. `X_l,j` contains the calibration-token occurrences where expert `j` is selected.

The new metric must be collected in the same forward pass as the existing absolute RMS-L2 sensitivity. The existing outputs and behavior remain available for matched comparisons.

## Fixed experiment inputs

| Item | Value |
|---|---|
| Model | `Qwen/Qwen3.8-Flash-Next-FP8` |
| Checkpoint revision | `236dfdf285828023ca3bcd3f37366c58a3469b13` |
| MoE layout | 48 layers, 512 routed experts per layer, top-10 routing |
| Calibration dataset | `theblackcat102/evol-codealpaca-v1`, `train` |
| Selected examples | 12,228, without replacement |
| Seed | 42 |
| Sample-set SHA-256 | `042789c5a55407f9205f6d8dbdfdbd446ea72b452442d2835f081e7d0901466a` |
| Sequence processing | maximum 16,384; no packing, truncation, or padding |
| Batch sizes | batch 1, forward batch 1 |
| Checkpoint interval | every 1,024 examples |

## Phase 1: implement the normalized accumulator

1. Add an explicit normalized-sensitivity mode and configurable `eta` to `experiments/qwen4_calibrate.py`.
   - Suggested environment variables:
     - `QWEN4_NORMALIZED_SENSITIVITY=1`
     - `QWEN4_NORMALIZED_SENSITIVITY_ETA=1e-6`
   - Require `eta > 0`, parse it as float, and record it in every checkpoint and metadata file.
   - Use a new output directory. Do not resume from old absolute-only checkpoints.

2. Extend `_top11_local_output_delta_squares` without changing its counterfactual.
   - The function already constructs `baseline` and `delta` in FP32.
   - For each token chunk, compute:

     ```python
     baseline_norm = torch.linalg.vector_norm(current_baseline, dim=-1)
     delta_norm = torch.linalg.vector_norm(delta, dim=-1)
     normalized_delta_square = (
         delta_norm / (baseline_norm + eta)
     ).square().double()
     ```

   - Scatter-add `normalized_delta_square` by the currently replaced expert ID.
   - Preserve the existing absolute `delta.square().sum(-1)` accumulator.
   - Reuse the same occurrence count for both metrics.

3. Add the CPU state field:

   ```text
   local_output_normalized_delta_squared_sum
   ```

   Initialize it for all 48 layers, reset it after the longest-sequence preflight, save it in intermediate checkpoints, restore it on resume, and check it for finite nonnegative values after every sample.

4. At finalization, calculate and save:

   ```text
   local_output_sensitivity_normalized_rms_l2
   local_output_sensitivity_cumulative_normalized_rms_l2_ascending_reap
   ```

   The primary normalized score is:

   ```python
   sqrt(normalized_delta_squared_sum / occurrence_count)
   ```

   Add it to both `calibration_state.pt` and `local_output_sensitivity_results.pt` while retaining all existing absolute fields.

5. Record the exact interpretation in `metadata.json`:
   - denominator uses the norm of the original routed top-10 mixture for the same token;
   - `eta` is added after taking the L2 norm;
   - shared-expert and residual-stream norms are not part of this denominator;
   - aggregation is RMS over the occurrences of each expert;
   - the measurement is a one-expert, candidate-11 counterfactual and is not exact joint pruning damage.

## Phase 2: tests

Extend `tests/test_qwen4_sensitivity.py` with focused checks:

1. Compare absolute and normalized accumulators with a direct toy counterfactual calculation.
2. Verify the formula uses the matching token's original-output norm.
3. Verify `eta` is added to the norm, rather than to its square.
4. Verify scaling both original and counterfactual outputs by the same constant leaves the score approximately invariant when norms are large relative to `eta`.
5. Verify zero and near-zero original outputs remain finite.
6. Verify chunk size does not change results.
7. Verify checkpoint save/resume reproduces a continuous run exactly.
8. Verify an old absolute-only checkpoint is rejected with a clear schema error instead of silently treating missing normalized sums as zero.
9. Verify the existing absolute RMS-L2 result is unchanged.

Run:

```bash
PYTHONPATH=src .venv-eval/bin/pytest -q tests/test_qwen4_sensitivity.py
```

## Phase 3: smoke calibration

Use 100 examples and a new artifact directory:

```bash
QWEN4_SENSITIVITY_MODE=1 \
QWEN4_NORMALIZED_SENSITIVITY=1 \
QWEN4_NORMALIZED_SENSITIVITY_ETA=1e-6 \
QWEN4_SENSITIVITY_SMOKE_SAMPLES=100 \
QWEN4_OUTPUT_DIR=artifacts/Qwen3.8-Flash-Next-FP8/local-output-normalized-sensitivity-smoke100 \
PYTHONPATH=src \
.venv-eval/bin/python experiments/qwen4_calibrate.py
```

Smoke acceptance checks:

- all 48 layers contain 512 finite normalized scores;
- occurrence counts match the absolute metric;
- no negative sums, NaNs, or infinities;
- sample selection uses seed 42 and no packing/truncation/padding;
- longest-sequence preflight completes;
- normalized scores from the runner match an independently calculated subset;
- absolute scores still match the existing implementation;
- metadata and checkpoint record `eta`, formula version, sample hash, and completion status.

## Phase 4: full calibration

After the smoke checks pass, launch the full 12,228-example run in a fresh directory:

```bash
QWEN4_SENSITIVITY_MODE=1 \
QWEN4_NORMALIZED_SENSITIVITY=1 \
QWEN4_NORMALIZED_SENSITIVITY_ETA=1e-6 \
QWEN4_OUTPUT_DIR=artifacts/Qwen3.8-Flash-Next-FP8/local-output-normalized-sensitivity-evol-codealpaca-12228-16384-unpruned \
PYTHONPATH=src \
.venv-eval/bin/python experiments/qwen4_calibrate.py
```

The previous matched run took 45,693 seconds, or about 12.7 hours, on the same 12,228 examples. Computing one additional vector norm and ratio should add little overhead. Reserve a 13-15 hour execution window.

Full-run acceptance checks:

- status is complete with exactly 12,228 examples and 7,684,711 tokens;
- sample-set hash exactly matches `042789c5a55407f9205f6d8dbdfdbd446ea72b452442d2835f081e7d0901466a`;
- all 48 layers and all 512 experts are present;
- every expert occurrence count is consistent between absolute and normalized outputs;
- all normalized scores are finite and nonnegative;
- final checkpoint, state, results, metadata, and sample manifest are present;
- rerunning from the last intermediate checkpoint produces byte-equivalent numeric tensors.

## Phase 5: build inverse-sum allocations

Add a small analysis script, or generalize the current inverse-sum script, to read `local_output_sensitivity_normalized_rms_l2`.

For every layer:

\[
S_l=\sum_{j=1}^{512}\operatorname{NSens}_{l,j},
\qquad
w_l=1/S_l.
\]

Allocate the exact global removal budget proportionally to `w_l`. When a layer reaches its cap, freeze it at the cap, subtract its assigned removals from the remaining budget, remove it from the active pool, and recompute proportional quotas over the remaining layers. Use floor plus largest-remainder rounding to reach the exact integer budget.

Create these primary candidates:

| Candidate | Global removals | Per-layer cap | Matched control |
|---|---:|---:|---|
| Normalized inverse-sum 25% | 6,144 | 502 | Uniform REAP, 128/layer |
| Normalized inverse-sum 50% | 12,288 | 384 | Uniform REAP, 256/layer |

Within every layer, remove the ascending-REAP prefix from the same new calibration state, with original expert ID as the deterministic tie-breaker.

Allocation acceptance checks:

- exact total removal budgets;
- at least top-10 experts remain in every layer;
- no count exceeds its cap;
- removed IDs are exact ascending-REAP prefixes;
- manifests contain the calibration hash, `eta`, metric formula, layer sums, quotas, counts, expert IDs, checkpoint revision, and source hashes;
- save CSV and PNG comparisons against both uniform REAP and the earlier absolute inverse-sum allocations.

## Phase 6: evaluation and reporting

Evaluate normalized allocations and their matched uniform controls on the same frozen LiveCodeBench slice:

| Setting | Value |
|---|---|
| Tasks | 182 |
| Date interval | 2025-01-01 through 2025-04-30 |
| Task-ID SHA-256 | `ad8b7e21195710bd04fbe4794013aeddb9be2172e3ee2309dbb0caaa2dea5383` |
| Decoding | greedy, `n=1`, temperature 0, top-p 1 |
| Seed | 42 |
| Thinking | disabled |
| Maximum generation | 16,384 tokens |
| Execution timeout | 120 seconds |
| Serving | TP=4, expert parallel enabled, original FP8 checkpoint with runtime mask |

Report, at each budget:

1. normalized inverse-sum + REAP;
2. matched uniform REAP;
3. prior absolute inverse-sum + REAP;
4. unpruned baseline;
5. pass count, pass@1, paired task differences, exact McNemar p-value, and bootstrap interval;
6. per-layer removal counts and manifest hashes.

Do not interpret a lower calibration objective as an accuracy improvement before the execution evaluation completes.

## Deliverables

- implementation and focused tests;
- 16-example smoke artifacts;
- completed full calibration state and metadata;
- normalized layer-score CSV and plot;
- 25% and 50%-cap-384 allocation manifests;
- validated LiveCodeBench outputs;
- a final comparison table against uniform and absolute-sensitivity allocation.
