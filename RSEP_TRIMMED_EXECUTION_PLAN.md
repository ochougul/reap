# RSEP trimmed campaign — final execution plan (Q38, seed 42)

Updated 2026-12-19. Implements `RSEP_TRIMMED_EXPERIMENT_PLAN.md` for Qwen3.8-Flash-Next-FP8,
seed 42. **Not started**: execution begins only when the user says go, one GPU job at a time.

## 1. What is reused

| Item | Path | Use |
|---|---|---|
| CODE calibration `Q38-CODE-s42` | `artifacts/qwen3.8_flash_next_calibration_v2/output` | D2 + X2. Ran on fixed code (`6ee332a` ⊃ fix `4655f6b`; n-gram self-check passed in log). 12,228 examples, 7,845,565 tokens. Closed-thinking prefix verified 12,228/12,228; 0 overlength rejects |
| 7 score states | `artifacts/qwen3.8_rsep_eval_campaign/score_states/{frequency,ean_sum,reap,stability_only,rsep_0.25,rsep_0.50,rsep_0.75}` | All CODE checkpoints. No ties at either cut in any layer |
| Checkpoint `reap_50` (validated, kept-set verified) | `…/ckpt/reap_50/checkpoint` | D2/X2 round 1 without rebuilding |
| Dense CODE | `results/dense/code` | Unpruned ref D2, X1-code: HE+ 0.9390, MBPP+ 0.7963, LCB 0.7033 |
| Dense MATH | `results/dense/suite/math` | Unpruned ref D1, X1-math: GSM8K 0.9136, MATH-500 0.974 |
| Dense TOOL (prompt mode) | `results/dense/suite/tool` | Unpruned ref X1-tool: non-live 0.8635, live 0.6837, multi-turn 0.0613, overall 0.5361. Provisional until the FC test (step 5a) |
| CODE prepared tokens | `artifacts/qwen3.8_flash_next_rp_exp/calibration/tokenized_examples.pt` | CODE component of MIX (via merge) |

Not reused: the old `rp_exp` observer (pre-fix); Dense GEN (not in the trimmed matrix; its
MMLU/IFEval/BBH configs aren't the pinned Tulu ones).

## 2. Scope and cell count (Q38, seed 42)

7 methods (Frequency, EAN, REAP, Stability-only, RSEP λ 0.25/0.50/0.75) × 25 %/50 %.

| Exp | Calibration | Checkpoints | Eval | Score cells |
|---|---|---|---|---|
| D2 CODE→CODE | reuse v2 | 14 (1 already built) | HE+, MBPP+, LCB | 42 |
| X2 CODE→Tulu | reuse v2 | same 14 IDs as D2 (rebuild if deleted) | Tulu3-dev (8 tasks) | 112 |
| D1 MATH→MATH | **new** MATH (~16.7 M tok, ~22 h) | 14 | GSM8K, MATH-500 | 28 |
| X1 MIX→CODE/MATH/TOOL | merge(CODE v2, MATH, **new** WRITING ~10.6 M tok, ~14 h) | 14 | CODE + MATH + BFCL (4) | 126 |
| **Total** | 2 new passes | 56 builds | | **308** |

Deferred, not in this plan's execution: **HOPE** (no implementation or statistics; adds 2
checkpoints per source later), **X3 SWE→Tulu** (about 4,800 eligible trajectories ≤16,384
tokens vs the 12,228 quota; needs a protocol revision), seeds 11/99, and GLM/Q30/G30.

## 3. Step-by-step order

Each GPU step is one job; nothing overlaps on the GPUs. CPU prep (step 0) runs alongside.

| Step | GPU? | What | Est. |
|---|---|---|---|
| **0** | no | Prep (details §4): round-script modes, trimmed workbook + filler, Tulu bundle pin, MIX merge script, MATH/WRITING data prep | agents, ~0 GPU |
| **1** | yes | Backend gate top-1 part: 100 CODE examples, HF calibration path vs vLLM next-token top-1 ≥ 0.99 (frequency/REAP agreement was already shown in `4655f6b`) | ~1 h |
| **2** | yes | **D2**: 14 rounds, CODE only (order in §5) | ~12.5 h |
| **3** | yes | Tulu smoke on Dense (limited), then **Dense TULU** full | ~2–3 h |
| **4** | yes | **X2**: 14 rounds (rebuild ckpt → TULU) | ~20–24 h |
| **5** | yes | MATH calibration (`Q38-MATH-s42`) + validation; build 7 states | ~22 h |
| **6** | yes | **D1**: 14 rounds (build → MATH) | ~8 h |
| **7** | yes | WRITING calibration (`Q38-WRITING-s42`) + validation; merge → `Q38-MIX-s42`; 7 states | ~14 h |
| **8a** | yes | BFCL FC slice test on Dense; decide TOOL mode; rerun Dense TOOL if FC | ~1 h |
| **8b** | yes | **X1**: 14 rounds (build → CODE + MATH + TOOL) | ~23 h |
| | | **Total** | **≈ 105–110 h (~4.5 days)** |

If the Tulu bundle is pinned before step 2 finishes, steps 2 and 4 merge into one pass
(build once → CODE → TULU), saving ~3.5 h of rebuilds.

## 4. Step 0 prep tasks (CPU, before or during step 2)

1. **Round script modes** (me): `eval_round.sh <slug> <ckpt> <mode>` with modes `code`,
   `math`, `x1` (code + math + tool), `tulu`. Score checks are limited to the mode's keys,
   and the GEN suite is removed.
2. **Trimmed workbook** (Sonnet agent): new `RSEP_TRIMMED_EXPERIMENT_RESULTS.xlsx` with
   D1/D2/X1/X2/X3 sections, seeds 42/11/99, 8 method columns (EAN, HOPE, Frequency, REAP,
   **Stability-only**, RSEP×3), the Calibration Log with `Q38-CODE-s42`, and Dense
   CODE/MATH/TOOL references. The old workbook stays untouched. `fill_xlsx.py` is
   repointed to the new layout and slugs.
3. **Tulu3-dev pin** (Sonnet agent): OLMES (or equivalent) task configs for GSM8K, MATH,
   IFEval, MMLU, BBH, TruthfulQA, PopQA, LiveCodeBench: dataset revisions, splits,
   few-shot, extraction, metrics. Settings: 8,192 context, ≤ 2,048 generated tokens,
   greedy, thinking off. Installed in an isolated venv and dry-run without GPUs. Result:
   a `--suites tulu` path in the suite runner.
4. **MIX merge script** (me): sums additive accumulators, takes the max of
   `max_activations`, recomputes REAP/EAN-mean as ratios, and concatenates per-example
   extras. Unit test: merging two halves of the v2 state reproduces v2 Frequency/EAN/REAP
   exactly.
5. **MATH and WRITING prep** (Sonnet agent): pin the `allenai/tulu-3-sft-personas-math`
   and `euclaise/WritingPrompts_curated` revisions. LARGE rules: seed 42, draw without
   replacement, reject > 16,384 tokens and refill until 12,228 are retained; no
   packing/truncation. Writes `tokenized_examples.pt` and a manifest, verifies the
   closed-thinking prefix, and records attempted/rejected/retained counts.

## 5. Round protocol (same for every checkpoint)

Slugs: `<source>-<method>_<pct>` (e.g. `code-rsep_0.50_50`, `math-frequency_25`,
`mix-reap_25`). The existing `ckpt/reap_50` and `results/dense` keep their names; the
ledger maps `reap_50` → `code-reap_50`.

Method order per source: 50 % first, then 25 %, each as reap → stability_only → rsep_0.25 →
rsep_0.50 → rsep_0.75 → ean_sum → frequency.

1. **Builder agent (Sonnet)**, one checkpoint only:
   `PYTHONPATH=src .venv/calib/bin/python scripts/materialize_qwen38_pruned.py <base> <state> ckpt/<slug>/staging --method seap --compression-ratio <0.25|0.50>`,
   with GPUs visible and no vLLM running. Then
   `scripts/validate_qwen38_pruned_checkpoint.py --expected-experts 384|256`, move to
   `ckpt/<slug>/checkpoint`, and copy the state metadata.
2. **Me**: `verify_kept.py <slug> <method> <kept>`; it must print `KEPT_SET_OK`.
3. **Eval agent (Sonnet)**: `eval_round.sh <slug> <ckpt> <mode>`, waits for
   `ROUND_DONE`, and reports the scores. No other actions.
4. **Me**: run the filler on the new workbook, sanity-check the scores against Dense, delete
   `ckpt/<slug>/checkpoint` (validation JSON kept), and update `LEDGER.md`.

Stop rules: a failed build or validation, `KEPT_SET_OK` missing, or any benchmark failing
after its retries means stop and report. Nothing is skipped silently.

## 6. Decisions already fixed

- **Stability:** rank displacement, variance ×2.0, δ = 2 (`RSEP_DEFINITION.md`).
  Stability-only is λ = 0 of the same score.
- **MIX by exact accumulator merge.** Frequency/EAN/REAP are identical to a concatenated
  pass; only the stability noise draws use independent seeded streams per component,
  recorded in the MIX manifest.
- **CODE/MATH eval:** 16,384 new tokens, LCB 300 s, EvalPlus parallel 32.
- **TOOL eval:** ≤ 4,096 tokens, prompt mode unless the FC test (8a) shows multi-turn
  recovers.
- **Serving, all evals:** vLLM, TP4 + EP, greedy, seed 42, max_model_len 32,768, gpu_mem 0.90.

## 7. Open items needing the user

- OK to delete the ~40 GB of v2 intermediate checkpoints (`calibration_state_checkpoint_*`,
  `capture_extras_checkpoint_*`, `router_stability_checkpoint_*`).
- HOPE: implement now (before the MATH/WRITING passes, so they capture it) or defer.
- Commit the campaign code and documents (nothing committed since `6ee332a`).
