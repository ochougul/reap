# Qwen3.8 final-logit sensitivity calibration plan

## Goal

Measure, for each of the model's 48 MoE layers, how much a small perturbation
to that layer's MoE output changes the final vocabulary logits. Average the
measurement over **100 perturbations per layer** and use the 48 scores to
propose how many experts to prune from each layer.

The proposed calibration estimates response to a controlled MoE-output
perturbation. It does not directly measure the quality of removing experts or
the benchmark accuracy of the resulting model. The allocation remains a
hypothesis until evaluated.

## Decisions for the first run

- Use the same Qwen3.8-Flash-Next-FP8 checkpoint and Evol-CodeAlpaca train
  source as the handoff.
- Select 100 eligible examples deterministically with seed 42. Use unpadded,
  unpacked examples, reject examples longer than 2,048 tokens, and record the
  selected source-row IDs, token lengths, and token-ID hashes. Using one fixed
  set of 100 examples for every layer makes layer comparisons paired.
- Apply one independent perturbation to one layer for each example. That gives
  100 perturbations for each layer and 4,800 isolated layer/example pairs.
- Also run one unperturbed forward per example and reuse its logits for all 48
  comparisons for that example.
- Use one seeded Gaussian draw per example/layer pair. Derive its scale from
  the original MoE output for that example and layer.

## Perturbation definition

For token position `t` and layer `l`, let `y[l,t]` be the original MoE output
vector. Estimate its variance across hidden dimensions using population
variance:

```text
v[l,t] = Var_hidden(y[l,t])
z[l,t] ~ Normal(0, 2 * v[l,t])
delta[l,t] = alpha * z[l,t]
perturbed_moe_output[l,t] = y[l,t] + delta[l,t]
```

This follows the repository's zero-mean, variance-multiplier-2 Gaussian
convention. Since the user asked for a *small fraction* of that perturbation,
`alpha` is a separate amplitude fraction. The effective noise variance is
`alpha^2 * 2 * v`. Start with `alpha = 0.01` (one percent amplitude) for the
smoke calibration, record it in metadata, and confirm that it is measurable
above model numeric noise before the full 100-per-layer run. Keep `alpha` a
run parameter so later scale checks do not require code edits. The first
calibration uses one fixed alpha; do not choose a different alpha per layer.

Perturb the MoE contribution after the MoE module has computed it and before
the residual stream continues through later decoder layers. Do not alter the
router, expert weights, or any other MoE layer during that counterfactual.
Generate noise deterministically from the global seed plus the example and
layer IDs so a resumed pair recreates the same perturbation.

## Score definition

For each example and target layer:

1. Run the unmodified model and retain its logits for this example only.
2. Run the same input again with noise enabled at the target layer only.
3. Compare logits at all unpadded input-token positions, including the last
   position whose logits predict the next generated token.
4. At each position compute the vocabulary logit RMS difference:

   ```text
   token_delta_rms[t] = sqrt(mean_vocab((perturbed_logits[t] - baseline_logits[t])^2))
   example_score = mean_t(token_delta_rms[t])
   ```

The **layer score** is the arithmetic mean of `example_score` over its 100
examples, giving each example equal weight regardless of sequence length. Also
record the relative logit RMS difference (normalized by baseline logit RMS)
and top-1-token flip rate as diagnostics. These diagnostics do not replace the
primary score after results are observed. Keep per-example scores to report
spread and a bootstrap interval across the 100 examples.

The model must be called through its full forward path so its final
normalization and vocabulary head run. The existing calibration's
`model.model(...)` path omits the vocabulary projection and cannot produce
this measurement.

## Run size and feasibility

The direct isolated design runs:

- 100 baseline model forwards.
- 4,800 perturbed full-model forwards: 100 examples for each of 48 layers.

The baseline logits are reused across all target layers for that example. Keep
only one example's baseline logits resident at a time, compare each candidate
immediately, and discard the candidate logits. Do not save full vocabulary
logits for all examples. A 2,048-token sequence bounds the peak logits size;
measure peak GPU and host memory in the smoke run.

Before launching all pairs, run a **2-example by 2-layer smoke calibration**.
Record wall time per pair, peak memory, logit RMS change, noise mean, and noise
variance. Estimate total run time from the measured pair time. If it exceeds
the available run window, discuss a smaller sample count or a validated suffix
replay design before changing scope. Do not silently stop early and label a
partial result complete.

## Implementation phases

### Phase 1: calibration runner

Add a standalone experiment entry point, separate from
`experiments/qwen4_calibrate.py`, so the existing REAP, router-stability, and
local-output-sensitivity behavior stays untouched. Reuse its deterministic
sample selection, Qwen device map, rotary-device patch, FP8 checks, and layer
indexing. The runner should:

- Require explicit `alpha`; expose sample count, max length, seed, layer subset
  for smoke runs, output directory, and resume options.
- Find and validate exactly 48 indexed MoE modules.
- Register forward hooks on MoE modules. During each target pair, only the
  selected layer's hook adds noise and returns the perturbed MoE output.
- Use inference mode and `use_cache=False`; preserve tuple-shaped module
  outputs if the model returns auxiliary values.
- Compare full-model vocabulary logits for baseline and perturbed forwards.
- Reject non-finite scores, a missing or multiply called target hook, changed
  logit shapes, or a checkpoint whose settings/sample digest do not match.

### Phase 2: resumable artifacts

Write to a new output directory, leaving prior calibration artifacts alone.
Save:

- `sample_manifest.json`: dataset, split, seed, source-row IDs, token lengths,
  token-ID hashes, and sample-set SHA-256.
- A checkpoint containing the per-example/per-layer scores, completed-pair
  mask, perturbation settings, sample digest, and elapsed time.
- `layer_logit_sensitivity.csv`: one row per layer with sample count, mean and
  standard deviation of primary score, mean relative RMS, and mean top-1 flip
  rate.
- `layer_logit_sensitivity.pt`: the full per-example score matrices and layer
  IDs.
- `metadata.json` and `run_status.json`: checkpoint/model identity, data and
  noise settings, run timing, expected/completed pair counts, and completion
  status.

Checkpoint every 48 pairs by default (about one complete example), and permit
resumption without double-counting completed pairs. A partial checkpoint
must remain marked partial until all requested pairs finish.

### Phase 3: allocation from layer scores

For a first comparable allocation, reuse the handoff's 25% budget of 6,144
experts and cap of 502 removed experts per layer. Define the layer sensitivity
as the mean logit-RMS score. A lower score suggests the layer is more tolerant
of pruning, so propose removal quotas proportional to inverse sensitivity,
with a small documented floor for zero or near-zero scores. Use capped
largest-remainder rounding to reach the exact 6,144-expert budget.

Keep expert identity selection separate from layer allocation: use the
existing ascending-REAP expert order within each layer and prune the first
`quota[layer]` experts. Compare the resulting layer counts with uniform
allocation and the handoff's inverse-summed-RMS-L2 allocation. Do not infer
that the logit-sensitivity allocator is better from its calibration score
alone.

### Phase 4: validation

Before the full calibration, validate on the smoke run that:

- A zero-noise control reproduces the unmodified logits within normal model
  numerical tolerance.
- A perturbation is applied to exactly one MoE layer per counterfactual.
- Its sampled noise has near-zero mean and variance consistent with
  `alpha^2 * 2 * v` within sampling tolerance.
- The score is zero for the zero-noise control and finite/nonnegative for
  perturbed runs.
- Resume reconstructs the same sample/layer pairs and reaches the expected
  pair count.

After the 100-per-layer run, inspect score spread and bootstrap intervals. If
the ordering is highly uncertain, increase perturbation repeats in a separate
predeclared run rather than tuning the result after evaluation. Then evaluate
the fixed allocation against matched uniform and inverse-RMS-L2 controls on
the same benchmark protocol before making a pruning claim.

## Interpretation

- A large score means the final logits respond strongly to perturbing that
  layer's MoE contribution, so the allocation should preserve more of that
  layer under this proxy.
- A small score means the final logits respond less to the chosen perturbation,
  which suggests (but does not prove) that more pruning may be tolerated.
- The score depends on perturbation amplitude and direction distribution. It
  is not an exact multi-expert removal effect, a loss gradient, or a direct
  accuracy estimate.

## Progress

- The standalone calibration runner is implemented in
  `experiments/qwen4_logit_sensitivity.py`.
- A 2-example, 2-layer run completed for `alpha = 0.01`, and the same run
  completed with `alpha = 0` as a zero-noise control.
- The zero-noise control produced zero logit change for all four tested
  example/layer pairs. With `alpha = 0.01`, the mean logit-RMS changes were
  0.0473 for layer 0 and 0.0445 for layer 1. These were 2.05% and 1.93% of
  baseline logit RMS. The top-1 flip rates were 5.08% and 4.22%.
- The actual added-noise variance was 1.012 times its target. The added-noise
  mean was approximately zero. About 88.9% of BF16 output elements changed;
  the rest rounded to their original values.
- The two smoke examples had 583 and 628 tokens. The full selected set of 100
  has a mean of 568.9 tokens, a 90th percentile of 826, and a maximum of
  1,535. The smoke timings project to about 3 hours 55 minutes for 100 examples
  and all 48 layers. A simple token-length adjustment gives about 3 hours 40
  minutes. Reserve about 4 hours, plus roughly 2 minutes to load the model.
  These timings include the current CPU offload and fallback attention
  kernels; faster kernels or different machine load can change them.
- The smoke run used a three-GPU decoder map and placed the vocabulary head on
  GPU 3 because another process used most of that GPU's memory.
- The full 100-example calibration and the allocation/evaluation stages are
  not complete.
- Runtime review found that each counterfactual repeated the whole decoder
  prefix and copied the full `[batch, sequence, vocabulary]` logits tensor to
  CPU. The runner now captures each baseline decoder-layer output on its
  existing GPU and replays those outputs to bypass layers before the target.
  It keeps baseline/candidate logits on the output GPU, scores them in 32-token
  chunks, combines the noise diagnostics into one host transfer, and avoids
  synchronizing every GPU around every forward.
- A one-example, all-48-layer `alpha = 0` replay control completed with exactly
  zero logit change for every layer. On the 583-token smoke example, average
  baseline time was 4.02 seconds and average counterfactual time was 1.44
  seconds. Extrapolating that full-layer timing to the 100-example sample set
  gives about 2.03 hours, versus the earlier no-replay estimate of 3.91 hours
  (about 48% lower). Treat this as a rough estimate from one example; the
  reference attention kernels used here are slower than the intended kernels.
- The two-example, two-layer `alpha = 0.01` smoke still measured noise variance
  at 1.012 times target, near-zero mean, and 88.9% of BF16 values changed. Its
  scores remained finite and nonzero. The full 100-example calibration remains
  outstanding.
- The runner now accepts `--batch-size 2`; it pads examples by similar length,
  uses independent per-example noise seeds, and excludes padding from noise
  statistics and logit scores. A two-example, all-48-layer `alpha = 0.01`
  smoke completed without OOM. Its measured variance was 1.013 times target
  with near-zero mean. The estimated full-run time was 2.04 hours, effectively
  unchanged from the batch-size-1 estimate of 2.03 hours. The two-example
  smoke's layer 0/1 per-example RMS scores differed from batch size 1 by at
  most 0.002, consistent with small batch-shape numerical differences. Batch
  size 2 is supported, but this run did not show a useful runtime gain.
