# Batched normalized-sensitivity calibration plan

## Goal

Reduce the wall time of the 12,228-example normalized local-output sensitivity calibration without changing its sample set, counterfactual, per-token denominator, expert occurrence counts, or final allocation semantics.

The current grouped-MM, four-GPU layer-sharded implementation runs one unpadded example per forward. The completed 100-example normalized smoke run processed 56,890 tokens in 343.7 calibration seconds (165.5 tokens/s). At that throughput, the known 7,684,711-token full sample set requires about 12.9 calibration hours. Batching is accepted only if it preserves batch-1 results and gives a measured throughput improvement.

## Non-negotiable experiment definition

| Item | Required value |
|---|---|
| Model | `Qwen/Qwen3.8-Flash-Next-FP8` |
| Revision | `236dfdf285828023ca3bcd3f37366c58a3469b13` |
| Calibration dataset | `theblackcat102/evol-codealpaca-v1`, `train` |
| Full samples | 12,228, seed 42, without replacement |
| Full sample hash | `042789c5a55407f9205f6d8dbdfdbd446ea72b452442d2835f081e7d0901466a` |
| Sequence policy | no truncation and no cross-example packing; right-padding is allowed only inside a batch |
| Counterfactual | replace one routed top-10 expert with candidate 11 and renormalize |
| Normalized denominator | matching token's original routed top-10 mixture norm plus `eta` |
| Default `eta` | `1e-6` |
| Outputs | absolute RMS-L2 and normalized RMS-L2 from the same forward |

## Why an environment-variable-only change is unsafe

Sensitivity mode currently forces batch size and forward batch size to one. `_forward_local_output_sensitivity_sample` rejects batched or padded inputs, while the expert callback assumes every flattened token is a real token. Simply increasing a batch variable would include padding routes in the sensitivity sums and would corrupt occurrence counts.

The model is layer-sharded across four GPUs, not replicated four ways. Batching should improve grouped-MM and attention utilization, but a fourfold speedup is not expected.

## Phase 1: deterministic batch construction

1. Keep `_prepare_sensitivity_samples` and the selected-example manifest unchanged so the sample-set hash remains stable.
2. Add a deterministic batching stage after sample selection.
3. Bucket examples by token length, preserving original sample indices in a separate processing-order manifest.
4. Form batches subject to both:
   - `QWEN4_SENSITIVITY_MAX_BATCH_SIZE`; and
   - `QWEN4_SENSITIVITY_MAX_PADDED_TOKENS`, calculated as `batch_size * max_sequence_length_in_batch`.
5. Right-pad with the tokenizer pad token and create a binary attention mask. Do not concatenate independent examples into one causal sequence.
6. Save `sensitivity_batch_manifest.json` containing:
   - original sample indices and row indices per batch;
   - unpadded lengths, padded length, and padded-token overhead;
   - batching parameters and deterministic batch-plan hash.
7. Resume by completed batch index plus completed original sample indices. Reject checkpoints whose batch-plan hash differs.

Suggested initial settings:

```text
QWEN4_SENSITIVITY_MAX_BATCH_SIZE=4
QWEN4_SENSITIVITY_MAX_PADDED_TOKENS=8192
QWEN4_SENSITIVITY_LENGTH_BUCKET_SIZE=32
```

## Phase 2: mask-correct sensitivity capture

1. Generalize the forward helper to accept `[batch, sequence]` inputs and return both example and real-token counts.
2. Construct one flattened `valid_token_mask` from `attention_mask` and attach it to the current capture context.
3. Keep the ordinary model forward unchanged, including padded rows required by the dense tensor layout.
4. In the candidate-11 capture and ordinary expert-output callback:
   - align callback rows to flattened token indices;
   - exclude padded token rows before sensitivity scatter-add;
   - compact valid token indices consistently for candidate probabilities, selected IDs, selected weights, candidate-11 outputs, routed outputs, and route permutations.
5. Continue using each valid token's own original top-10 mixture norm. Never use a batch-level, sequence-level, or padded-token norm.
6. Ensure router stability, REAP state, expert frequency, MoE contribution counts, absolute sums, normalized sums, and occurrence counts all use the identical valid-token mask.
7. Record batch size, padded-token limit, real tokens, padded tokens, and padding fraction in checkpoints and metadata.

## Phase 3: memory-safe preflight

1. Retain the single longest-example preflight.
2. Also identify the batch with the largest padded activation footprint and run it before calibration.
3. On OOM, reduce the padded-token limit and rebuild the deterministic batch plan; do not silently drop or truncate examples.
4. Record peak allocated and reserved CUDA memory per GPU after the preflight and benchmark.

## Phase 4: tests

Add focused tests for:

1. deterministic bucket and batch construction;
2. exact recovery of original sample indices and lengths;
3. padded routes contributing zero counts and zero sensitivity;
4. two differently padded batches producing identical results for the same real tokens;
5. batch-1 and batched absolute squared sums matching;
6. batch-1 and batched normalized squared sums matching;
7. exact equality of occurrence counts, expert frequency, and selected expert IDs;
8. checkpoint/resume with a fixed batch plan;
9. rejection of a checkpoint with a different batch-plan hash;
10. exact global sample and token counts after processing a partial final batch.

## Phase 5: 100-example parity and throughput matrix

Use the completed batch-1 smoke run as the reference:

```text
artifacts/Qwen3.8-Flash-Next-FP8/local-output-normalized-sensitivity-smoke100
```

Benchmark the same 100 examples with these candidates:

| Candidate | Max batch | Max padded tokens |
|---|---:|---:|
| Reference | 1 | 16,384 |
| B2 | 2 | 4,096 |
| B4-small | 4 | 4,096 |
| B4 | 4 | 8,192 |
| B8 | 8 | 8,192 |
| B8-large | 8 | 16,384 |

For every candidate, report real tokens/s, examples/s, padding fraction, peak memory by GPU, and projected full-run time.

Parity requirements:

- identical 100 selected rows and token IDs;
- identical real-token count;
- identical expert occurrence counts and routing frequencies for all 48x512 entries;
- identical ascending-REAP expert IDs unless a documented floating-point router tie is proven;
- finite, nonnegative absolute and normalized scores;
- absolute and normalized accumulators numerically close to batch 1, initially checked with `rtol=1e-4`, `atol=1e-6`, plus reported maximum absolute and relative differences;
- no change in the existing absolute metric when normalized collection is enabled.

If exact routing differs, do not select that batching configuration for the full calibration until the cause is understood.

## Phase 6: selection gate and full run

Choose the fastest candidate that passes every parity and memory check. Require at least a 1.25x real-token throughput improvement; otherwise retain batch 1.

Expected range, subject to measurement:

| Speedup | Projected calibration time |
|---:|---:|
| 1.0x | 12.9 hours |
| 1.25x | 10.3 hours |
| 1.5x | 8.6 hours |
| 2.0x | 6.5 hours |

Launch the full run only in a fresh output directory. Preserve checkpoints every 1,024 completed examples, and verify the final 12,228 examples, 7,684,711 real tokens, and fixed sample hash.

## Deliverables for the revisit

- batched calibration implementation and tests;
- deterministic batch-plan manifest and hash;
- batch-1 versus batched parity report;
- throughput and peak-memory comparison table;
- selected launch configuration and projected runtime;
- full-run command using the selected padded-token budget;
- fallback command retaining the validated batch-1 implementation.
