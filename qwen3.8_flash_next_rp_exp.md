# Qwen3.8-Flash-Next Pruning Experiment Plan

## Objective

Compare Dense, REAP, RSEP, EAN-mean, and frequency-based expert pruning on
Qwen3.8-Flash-Next-FP8 at 25% and 50% pruning. Evaluate every variant on
LiveCodeBench, HumanEval+, and MBPP+. Run the Dense baseline once and reuse its
scores in both pruning-level tables.

RSEP uses the repository's SEAP score combination:

```text
RSEP(lambda) = lambda * normalized_REAP + (1 - lambda) * selection_stability
```

The RSEP sweep uses λ values 0.00, 0.25, 0.50, and 0.75. Use the existing
`ean_mean` pruning score for the EAN variant and `frequency` for the frequency
variant. These names match methods supported by the repository's pruning code.

## Calibration

Use the following fixed calibration configuration for all pruned variants:

| Setting | Planned value |
|---|---|
| Random source rows | 12,228 |
| Dataset | `theblackcat102/evol-codealpaca-v1`, `train` split |
| Sampling | Random without replacement |
| Seed | 42 |
| Sequence length | 16,384 tokens |
| Packing | Disabled |
| Truncation | Disabled |

Select source-row indices with a seeded random-without-replacement sample, then
apply the Qwen tokenizer/chat template and filter examples longer than 16,384
tokens. Do not truncate or replace filtered examples. The expected retained
calibration set is 12,000 examples. Save the selected indices, retained indices,
dataset fingerprint, tokenizer identity, and tokenized-example hashes in the
calibration manifest. If filtering does not leave exactly 12,000 examples,
record the discrepancy and stop before pruning; do not silently change the
sample population.

Run one calibration pass over the original Dense model and preserve its combined
observer state as an immutable artifact. That single pass must collect the
frequency counts, EAN-mean values, REAP values, and router-stability statistics
needed by every pruning method. Derive the REAP, EAN-mean, frequency, and four
RSEP score states from this same state; form each RSEP λ score offline from the
shared REAP and stability values. Do not recalibrate separately by pruning
method or ratio. Materialize every 25% and 50% checkpoint from the same original
Dense model and evaluate them with the same tokenizer and benchmark settings.

## Sequential Campaign

Run each experiment to completion, validate and save its artifacts, then start
the next experiment. Use a fresh GPT-6 Luna thread for each experiment and for
each retry. Do not run experiments concurrently. GPT-6 Luna availability is a
prerequisite; do not substitute another agent model.

1. Dense baseline
2. 25% REAP-only
3. 25% RSEP λ=0.00
4. 25% RSEP λ=0.25
5. 25% RSEP λ=0.50
6. 25% RSEP λ=0.75
7. 25% EAN-mean
8. 25% Frequency
9. 50% REAP-only
10. 50% RSEP λ=0.00
11. 50% RSEP λ=0.25
12. 50% RSEP λ=0.50
13. 50% RSEP λ=0.75
14. 50% EAN-mean
15. 50% Frequency

For each experiment, complete all three benchmarks before advancing. If a run
fails, save its logs and diagnosis, then retry up to three total attempts using
a fresh GPT-6 Luna thread. If all attempts fail, record the experiment as failed
and continue to the next one.

Reuse an experiment's validated checkpoint across its evaluation retries. Once
the experiment succeeds or exhausts all retries, remove its checkpoint to save
disk space. Keep the checkpoint validation report, a manifest of removed file
paths and sizes, attempt logs, raw benchmark outputs, and accepted scores so the
result remains auditable. Before starting the next experiment, remove any
terminal checkpoint left by an interrupted cleanup.

## Evaluation Configuration and Validation

Use `.venv/eval` for evaluation and `.venv/calib` for calibration/FP8 model
operations, as specified in `setup.md`. Run commands from the worktree root
with `PYTHONPATH=src`. Use the Qwen3.8-Flash-Next-FP8 checkpoint identified in
the repository handoff and the same tokenizer for calibration and evaluation.

Keep evaluation settings identical for Dense and every pruned variant:

- Four-GPU vLLM with tensor parallel size 4 and expert parallel enabled.
- Seed 42; greedy decoding; temperature 0.0; top-p 1.0; one generation.
- Maximum model length 32,768; GPU memory utilization 0.90.
- EvalPlus thinking disabled and parallel task count 32.
- LiveCodeBench snapshot 2025-01-01 through 2025-04-30, maximum 16,384
  generated tokens, and 120-second timeout.
- Evaluate both EvalPlus tasks: HumanEval+ and MBPP+.

Validate each pruned checkpoint before evaluating it: confirm all 48 layers
are present, each layer retains 384 experts at 25% or 256 experts at 50%, and
expert weights, FP8 scales, router dimensions, and saved configuration agree.
Accept experiment results only when all three benchmark outputs are present,
parseable, and complete. Preserve raw outputs and logs so results can be
audited.

## Artifacts and Results

Store campaign artifacts under
`artifacts/qwen3.8_flash_next_rp_exp/`, including the single calibration
manifest and combined observer state, derived score states, each checkpoint
while needed, its retained validation report and cleanup manifest, evaluation
outputs, logs, attempt history, and a resumable status/next-action record. Save
a combined CSV with one row per
experiment, including variant, pruning ratio, λ where applicable, all three
scores, artifact paths, and status. Preserve full-precision pass@1 scores and
LiveCodeBench passed/total counts. Represent failed or incomplete experiments
explicitly; never invent scores or silently omit a run.

Produce these two result tables, using the single Dense evaluation result in
both:

### 25% Pruning

| Variant | LiveCodeBench | HumanEval+ | MBPP+ |
|---|---:|---:|---:|
| Dense | | | |
| REAP-only | | | |
| RSEP λ=0.00 | | | |
| RSEP λ=0.25 | | | |
| RSEP λ=0.50 | | | |
| RSEP λ=0.75 | | | |
| EAN-mean | | | |
| Frequency | | | |

### 50% Pruning

| Variant | LiveCodeBench | HumanEval+ | MBPP+ |
|---|---:|---:|---:|
| Dense | | | |
| REAP-only | | | |
| RSEP λ=0.00 | | | |
| RSEP λ=0.25 | | | |
| RSEP λ=0.50 | | | |
| RSEP λ=0.75 | | | |
| EAN-mean | | | |
| Frequency | | | |

