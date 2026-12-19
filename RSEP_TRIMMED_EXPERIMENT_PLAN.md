# RSEP — trimmed experiment plan

Updated: **2026-12-18**. Status: planning only; no runs launched by this document.

This is a separate, reduced schedule derived from
`../reap-normal-seap/RSEP_EXPERIMENT_PLAN.md`. Repeat the same experiment matrix
on all four models. Compatible completed work is reused; historical results are
not reproduced here.

## TL;DR

- **Domain-to-domain:** math → math; code → code.
- **Cross-domain:** mixed → code, math, tools; code → Tulu3-dev; SWE-smith → Tulu3-dev.
- **Every evaluation compares eight variants:** EAN, HOPE, Frequency, REAP,
  **Stability-only**, RSEP λ=0.25, RSEP λ=0.50, RSEP λ=0.75.
- Keep the original **25% / 50% pruning** and calibration seeds
  **42 / 11 / 99**, matching the author-confirmed seed values [R4]. Three seeds
  for every model/task is our replication extension; the trimming is in coverage.
- Only **four shared calibration states per model/seed**: MATH, CODE, MIX, SWE.
  Reuse CODE checkpoints for both code and Tulu evaluation.
- **Stability-only is mandatory in every comparison**, using the exact stability
  component of RSEP with **λ=0**. It is not an optional ablation.

**Confirmed scope:** “Tulu” is the **Tulu3-dev evaluation suite**. The requested
SWE calibration source is **`SWE-bench/SWE-smith-trajectories`, `tool` split**,
using the repository's existing trajectory processor. Pin dataset revisions and
exact evaluation task configurations before running.

## Calibration audit against REAP

Checked against **arXiv:2510.13999v3 (May 13, 2026)** and the released preparation
code at upstream commit `1970473`. References with exact locations are at the end.

| Item | Finding and action | Evidence |
|---|---|---|
| SMALL long-example handling | **Corrected:** remove the planned pre-filter of rows longer than 2,048; the released packer keeps the fitting prefix | [R2], packed loader |
| LARGE sample counting | **Corrected:** a completed state must contain 12,228 eligible examples; the previous sample-then-drop rule could undershoot. This counting policy is resolved from released code, not stated explicitly in the paper | [R1] §5; [R2], unpacked loader |
| Calibration seed values | **Corrected to 42, 11, 99**, the values confirmed by an author. Keeping three seeds for every model/task remains our extension | [R4]; [R1] §5 |
| Math/code source choices | Retained: personas-math for math; Evol-CodeAlpaca for code. GLM-4.5-Air is 106.9B and belongs to the packed profile | [R1] §5 / Table 1, pp. 6–7 |
| Mixed calibration | Retained: CODE + MATH + WritingPrompts, 3× budget. This is the Figure A9 mixture | [R1], p. 30 |
| Large-model domain experiments | **Relabeled as extensions:** isolated CODE/MATH/SWE sources and our MIX are not the reported large-model tool/agent calibration mixture | [R1] §5 / Appendix F, pp. 7 / 25 |
| Thinking during calibration | Require verification of the rendered closed thinking prefix, not just a nominal template flag | [R1] §5, p. 7 |

REAP's large-model calibration also includes xLAM tool calls and SWE-smith
trajectories. Its current release README describes **4,096 code + 4,096 xLAM +
4,096 SWE-smith = 12,288** non-reasoning examples, plus another 12,288 reasoning
examples for its agentic-reasoner recipe [R5]. The paper reports **12,228** for its
large-model setup [R1]. These are different documented counts; do not silently
substitute one or describe our per-domain state as that released mixture.
For this trimmed domain-comparison campaign, retain the paper's **12,228** quota
per LARGE source and label the domain/mixing choices as extensions. No extra
mixture experiment is added to the requested matrix.

## 1. Experiment matrix — run identically for every model

| ID | Classification | Calibration to run | Evaluation datasets / suite | State and checkpoint reuse |
|---|---|---|---|---|
| D1 | Domain-to-domain: math → math | **MATH:** `allenai/tulu-3-sft-personas-math`, train | GSM8K test; MATH-500 | One MATH state per seed; eight variants at both ratios |
| D2 | Domain-to-domain: code → code | **CODE:** `theblackcat102/evol-codealpaca-v1`, train | HumanEval+; MBPP+; LiveCodeBench | Same CODE states and checkpoints as X2 |
| X1 | Cross-domain: mixed → individual domains | **MIX:** CODE + MATH + `euclaise/WritingPrompts_curated`, train; equal component budgets | **Code:** HumanEval+, MBPP+, LiveCodeBench; **math:** GSM8K, MATH-500; **tools:** BFCLv3 | One combined MIX state per seed; evaluate each checkpoint on these three suites |
| X2 | Cross-domain: code → Tulu suite | **CODE:** reuse D2 calibration | Tulu3-dev: GSM8K, MATH, IFEval, MMLU, BBH, TruthfulQA, PopQA, LiveCodeBench; exact task configs to pin | **No additional calibration or checkpoint materialization** beyond D2 |
| X3 | Cross-domain: SWE-smith → Tulu suite | **SWE:** `SWE-bench/SWE-smith-trajectories`, `tool` split; pin revision | The **same pinned Tulu3-dev suite/configuration as X2** | One SWE state per seed; eight variants at both ratios |

This is the complete evaluation matrix. Do not expand every calibration source
into every available evaluation suite.

### Classification rules

**Domain-to-domain** uses a single calibration domain and evaluates that same
domain on separate benchmark data. Calibration examples are not evaluation examples.

**X1 is mixed → single-domain.** Its mixture already includes code and math;
those results measure mixed-calibration coverage, not transfer to wholly unseen
domains. Tools have no dedicated component in this mixture. Keep X1 separate from
single-source mismatch results.

**X2/X3 are single-domain → multi-domain-suite evaluations.** Keep the requested
cross-domain grouping at the experiment level, but retain each Tulu task's domain
in the result records. For example, CODE → Tulu's LiveCodeBench task is code → code;
calling the entire Tulu suite cross-domain does not make that task a mismatch.

## 2. Models and common settings

| Code | Model | Calibration profile | Fixed evaluation layout |
|---|---|---|---|
| Q38 | `Qwen/Qwen3.8-Flash-Next-FP8`, revision `236dfdf285828023ca3bcd3f37366c58a3469b13` | LARGE | FP8; TP4 + EP |
| GLM | `zai-org/GLM-4.5-Air`; pin revision | SMALL | BF16; TP4 |
| Q30 | Qwen4-30B MoE; exact HF ID/revision still to pin | SMALL | BF16; TP1 if the unpruned model fits at 32k context, otherwise TP2 |
| G30 | Gemma4-30B MoE; exact HF ID/revision still to pin | SMALL | BF16; TP1 if the unpruned model fits at 32k context, otherwise TP2 |

For every model, freeze the tokenizer, dtype, backend, and TP/EP configuration
across all variants. Remove `int(N × ratio)` routed experts uniformly per MoE
layer, at ratios **0.25 and 0.50**; preserve shared experts and dense branches.
Always materialize from the original unpruned weights.

All comparisons use calibration seeds **42, 11, 99** [R4], the same prepared tokens
for every method, and one shared observer pass per `(model, calibration source,
seed)`. Start with seed 42 across the whole trimmed matrix, then complete the
other two seeds. REAP §5 uses three seeds for ≤50B coding/MC and generally one for
larger models and math; our three-seed coverage everywhere is intentional [R1].
There are no additional pruning-rate or stability-parameter sweeps.

## 3. Required methods — including the missing Stability-only result

| Method / report label | Score or selection rule | λ |
|---|---|---|
| EAN | Sum of expert output norms over routed tokens; `ean_sum` | — |
| HOPE | Pinned higher-order interaction objective and validated solver | — |
| Frequency | Routed-token count; `expert_frequency` / pruning method `frequency` | — |
| REAP | Mean gate-weighted expert output norm over routed tokens; `reap` | 1 endpoint |
| **Stability-only** | **The same frozen stability score used inside every RSEP variant** | **0.00** |
| RSEP λ=0.25 | `0.25 × normalized_REAP + 0.75 × stability` | 0.25 |
| RSEP λ=0.50 | `0.50 × normalized_REAP + 0.50 × stability` | 0.50 |
| RSEP λ=0.75 | `0.75 × normalized_REAP + 0.25 × stability` | 0.75 |

Normalize REAP by the maximum REAP score within each layer; use zeros if that
maximum is zero. **λ weights REAP.** λ=0 is Stability-only; λ=1 has REAP's ranking
and is reported as REAP rather than requiring another checkpoint. Freeze a
consistent tie-breaking rule for score-based pruning.

The earlier plan's unresolved stability definition remains a prerequisite:
pin selection-retention or rank-displacement stability, its perturbation
parameters, RNG handling, boundary/δ settings where applicable, and treatment
of never-selected experts in one definition artifact. Use that **same formula,
parameters, and accumulated state** for Stability-only and the three RSEP λ values.
Do not compare one stability definition alone against a different one inside RSEP.

Collect Frequency, EAN sum, REAP, stability accumulators, and HOPE interaction
statistics together. Stability-only and all RSEP λ states are derived offline;
**adding Stability-only does not require another calibration pass**. `ean_mean`
is not the EAN baseline in this plan.

## 4. Calibration recipes

### Source preparation

| Source | Required preparation |
|---|---|
| MATH | Load pinned `allenai/tulu-3-sft-personas-math`, train; preserve its supplied conversations and answers using `PersonasMathChatDataset` |
| CODE | Load pinned `theblackcat102/evol-codealpaca-v1`, train; user = `instruction`, assistant = `output`, using `CodeAlpacaChatDataset` |
| MIX | Prepare CODE, MATH, and pinned `euclaise/WritingPrompts_curated` independently at the same seed; WRITING uses the repository prompt wrapper and `body` response. Concatenate CODE → MATH → WRITING and collect one combined observer state |
| SWE | Load pinned `SWE-bench/SWE-smith-trajectories`, `tool` split, using `SWESmithTrajectoriesDataset` in `src/reap/data.py`. Preserve trajectory conversations and the processor's tool schemas; record source/issue IDs, conversion-code hash, and rendered examples |

For chat data, use the model's pinned tokenizer/template and
`add_generation_prompt=False`. Verify the rendered assistant prefix actually
closes/disables thinking for hybrid reasoning models, as specified in REAP §5
[R1]; passing an unsupported template argument is insufficient. Save a decoded
prefix check with the manifest. Preserve provided responses rather than generating
new ones. Persist rendered messages,
input IDs, attention masks, and hashes before calibration. Tool-call IDs must
be deterministic or saved with the rendered data.

Use **SWE-smith** as the calibration label in reports so the selected trajectory
source remains explicit. Record the `tool` split and immutable dataset revision
in every SWE calibration manifest.

### Corrected calibration size profiles

Use these explicit preparation settings. The short paper description and the
released data-loader behavior are distinguished in the audit below; the local
modified loader must not silently override this recipe.

| Setting | SMALL — GLM, Q30, G30 | LARGE — Q38 |
|---|---|---|
| Budget counted at model input | **1,024 packed sequences**, each 2,048 positions | **12,228 retained examples**, each at most 16,384 tokens |
| Long source examples | **Keep the prefix that fits the current pack; do not pre-filter long rows** | Reject overlength examples; continue sampling unused candidates until the retained quota is met |
| Packing | Enabled; reproduce upstream masked separators and prefix-at-boundary behavior; discard unused suffix | Disabled |
| Tokenization / truncation | Tokenize without a pre-filter; the packer itself crops to remaining capacity | No token truncation |
| Sampling | Seeded isolated Python RNG; `randint` draws with duplicate indices rejected | Same without-replacement candidate-draw policy; rejected rows do not count toward the retained quota |
| Preparation batching | `batch_size=1`, `batches_per_category=1024`, `max_input_len=2048`, `pack_samples=True` | `batch_size=1`, retained-example target 12,228, `max_input_len=16384`, `pack_samples=False`, `truncate=False` |
| MIX budget | 1,024 packed sequences per component; **3,072 total** | 12,228 retained examples per component; **36,684 total**, a campaign extrapolation |

**SMALL is resolved using the released implementation:** the CLI's batch size 1
and 1,024-batch quota count packed input sequences, not a fixed pool of 1,024 raw
rows. The packed loader takes a fitting prefix even when a source example exceeds
2,048 tokens [R2, R3]. This matters for SWE-smith: SMALL calibration uses trajectory
prefixes, not necessarily full trajectories.

**Local implementation prerequisite:** `src/reap/data.py` currently contains an
extra overlength-skip branch inside `_process_batches_for_category_packed` when
`truncate=False`. That branch differs from the inspected upstream code. Prepare
inputs with the pinned upstream packed behavior, or make a focused implementation
adjustment before a new SMALL calibration. This document changes the plan only.
Persist the resulting tensors so observer microbatching cannot change the budget.

**LARGE quota clarification:** the paper supplies the 12,228 / 16,384 / no-packing /
no-truncation settings [R1]. It does not specify a sample-then-drop-without-refill
policy. We now follow the released unpacked loader's accepted-example quota
semantics [R2]. Record attempted, rejected, and retained counts separately; never
label a shortened population as a completed 12,228-example run. If insufficient
eligible data remain, record the shortfall and leave that calibration incomplete.

**MIX scope:** CODE + MATH + WRITING and the 3× total budget follow Figure A9 [R1].
Equal per-component quotas and fixed component ordering are our explicit
reproducibility choices. Extending that setup to Q38, tools, and the new models is
our experiment, not a literal reproduction of the Qwen3-30B figure. Report actual
component token counts; equal sequence quotas do not imply equal token shares.

**SWE feasibility:** for SMALL, inspect how much trajectory content the prefixes
retain; do not discard long trajectories wholesale. For LARGE, count complete
trajectories that fit 16,384 tokens. Do not introduce windowing, reduce the quota,
or duplicate examples without documenting a separate protocol revision.

### Required calibration record

Save a manifest and immutable prepared inputs for every source/seed. Include:

- Exact model/tokenizer/dataset revisions; split; ordered source/retained/rejected
  indices; SWE issue/trajectory IDs; rendering and packing-code hashes.
- Input/mask hashes; actual retained rows, sequence lengths, and non-padding tokens;
  per-component counts and fixed ordering for MIX.
- Code commit/dirty-diff hash, environment versions, backend/device layout,
  microbatch size, RNG seeds, frozen stability definition, and HOPE configuration.
- Calibration-path correctness report and saved observer-state validation.

Validate the calibration backend before pruning; carry over the full plan's
100-example correctness gate: next-token top-1 agreement ≥0.99 against a trusted
reference, per-layer routing-frequency Spearman ≥0.95, and top-10% route-share
difference ≤0.10. Require finite, complete statistics and correct masking/token
counts. A failed or undefined check must be resolved before using that state.

## 5. Evaluation recipes

| Suite | Benchmark definition | Metrics / harness |
|---|---|---|
| CODE | HumanEval+ (164); MBPP+ (378); LiveCodeBench `codegeneration`, 2025-01-01 through 2025-04-30, expected 182 problems | pass@1 per benchmark; Eval+ = mean(HE+, MBPP+); Code average = mean(Eval+, LCB). Pin EvalPlus and LCB harness commits |
| MATH | GSM8K test (1,319); MATH-500 (500) | Accuracy per benchmark; pin evalscope and exact task configurations |
| TOOL | BFCLv3 non-live, live, multi-turn, overall | Accuracy per category and harness overall; pin BFCL commit/task files and aggregation |
| TULU | Tulu3-dev task bundle: GSM8K, MATH, IFEval, MMLU, BBH, TruthfulQA, PopQA, LiveCodeBench | Pin an exact OLMES task-bundle/config revision, per-task dataset/split, prompt/few-shot settings, answer extraction, and metrics before X2/X3 |

**Freeze the Tulu3-dev task configuration before X2/X3.** Record each dataset
revision, evaluation split, metric, and prompt recipe. The exact MATH variant and
LCB snapshot inside Tulu must be pinned rather than assumed identical to the
separate CODE/MATH suites. This evaluation uses the confirmed benchmark bundle;
the `allenai/tulu-3-sft-mixture` training dataset is not an evaluation source here.

These are campaign evaluation settings, not a claim to reproduce every REAP
serving choice. In particular, Appendix C uses a 768-output-token EvalPlus cap
for large models; matching a published anchor requires its exact evaluation
configuration as well as its calibration [R1].

Common serving settings: vLLM, greedy decoding, temperature 0, top-p 1, one
generation, evaluation seed 42, thinking disabled where supported, server
`max_model_len=32768`, and `gpu_memory_utilization=0.90`.

- Standalone CODE/MATH: maximum 16,384 new tokens; LCB timeout 300 seconds;
  EvalPlus parallel task count 32.
- TOOL: maximum 4,096 new tokens; fixed tool formatting and multi-turn settings.
- TULU: carry forward the initial Tulu evaluation proposal of an 8,192-token task
  context window and maximum 2,048 generated tokens, subject to a frozen harness
  configuration. X2 and X3 must use identical per-task settings.

Reuse an evaluation result across suites only when dataset revision, exact problem
IDs, prompts, decoding, scoring, and checkpoint identity match. Identical benchmark
names alone are not sufficient; otherwise keep the results distinct.

## 6. Execution and reuse

1. Pin outstanding model identities, stability/HOPE definitions, and available
   calibration paths. Pin Tulu task configs and the SWE-smith dataset revision before their
   affected runs; they do not expand the experiment matrix.
2. Run CODE calibration once per model/seed, derive all eight methods at both
   ratios, and evaluate those checkpoints for **D2 and X2**.
3. Run MATH → **D1**; MIX → **X1's three suites**; SWE → **X3**. Each source requires
   only one shared calibration pass per model/seed.
4. Complete seed 42 across the four models, then seeds 11 and 99. Save raw
   benchmark outputs, score states/prune masks, manifests, validation, and logs.
5. Aggregate by experiment, model, pruning ratio, benchmark, and method; report
   calibration-seed mean ± standard deviation and keep every fixed λ visible.

Skip valid compatible completed cells after checking full provenance. Reuse a
previous calibration only if its state has the required statistics and passes the
same correctness checks. In particular, recover **Stability-only offline from a
compatible saved stability state**, then materialize/evaluate only its missing
checkpoints/results. Invalid old calibration results do not satisfy completion.
Run only missing compatible unpruned references; they are outside the eight pruned
variants. There is no separate dense noise-floor campaign.

## 7. Workload and result layout

Five experiment IDs correspond to **four calibration sources** and **seven
source → evaluation-suite pairs**: MATH→MATH, CODE→CODE, MIX→CODE, MIX→MATH,
MIX→TOOL, CODE→TULU, SWE→TULU.

| Scope | Shared calibrations | Unique pruned checkpoints | Suite evaluations |
|---|---:|---:|---:|
| One model, one seed | 4 | 4 × 8 × 2 = **64** | 7 × 8 × 2 = **112** |
| Four models, seed 42 first | **16** | **256** | **448** |
| One model, all three seeds | **12** | **192** | **336** |
| Four models, all three seeds | **48** | **768** | **1,344** |

Counts are before compatible reuse and exclude unpruned references and validation
runs. A Tulu suite evaluation includes multiple benchmarks. MIX uses a 3× calibration
population; suite/pass counts therefore do not imply equal compute costs. Identical
cross-suite benchmark runs can be deduplicated under the rule in §5.

Use these eight method-result columns alongside the experiment identifiers:

| Model | Experiment | Calibration dataset | Evaluation dataset / task | Pruned % | EAN | HOPE | Frequency | REAP | **Stability-only (λ=0)** | RSEP λ=0.25 | RSEP λ=0.50 | RSEP λ=0.75 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| … | … | … | … | … | … | … | … | … | **…** | … | … | … |

Keep three report sections: **domain-to-domain (D1/D2)**, **mixed → single-domain
(X1)**, and **single-domain → Tulu suite (X2/X3)**. Show individual benchmark
results; do not use a suite average to hide losses or the Stability-only endpoint.

Store raw result rows with model/revision, experiment, calibration source and
manifest hash, calibration seed, method, λ, stability-definition hash, pruning
ratio, evaluation suite/task, task domain, metric, score, evaluation-config hash,
status, and artifact path. Shared CODE calibration/checkpoint IDs must be identical
between D2 and X2.

## References and exact locations

- **[R1]** Lasby et al., *REAP the Experts*, arXiv:2510.13999v3, May 13, 2026:
  [§5 setup / datasets / Table 1, pp. 6–7](https://arxiv.org/pdf/2510.13999v3#page=7);
  [Appendix C evaluation settings, p. 23](https://arxiv.org/pdf/2510.13999v3#page=23);
  [Appendix F large-model mixture, p. 25](https://arxiv.org/pdf/2510.13999v3#page=25);
  [Figure A9 mixed calibration, p. 30](https://arxiv.org/pdf/2510.13999v3#page=30).
- **[R2]** Released [data preparation at commit 1970473](https://github.com/CerebrasResearch/reap/blob/1970473/src/reap/data.py#L478):
  `_process_batches_for_category_unpacked` (line 478) and
  `_process_batches_for_category_packed` (line 529).
  Inspected file SHA-256: `46940ef745e5fe6aaedf92e83047b73b57d5df59fe302c58e7a270ee6bb4cbff`.
- **[R3]** Released [pruning CLI, batch size and quota](https://github.com/CerebrasResearch/reap/blob/1970473/experiments/pruning-cli.sh#L37):
  `batch_size=1`, `num_batches=1024`.
- **[R4]** [Author response in reproduction issue #4](https://github.com/CerebrasResearch/reap/issues/4),
  December 3, 2025: published coding averages use seeds 42, 11, and 99.
- **[R5]** Released [README calibration recipe](https://github.com/CerebrasResearch/reap/blob/1970473/README.md#L35):
  per-source counts, reasoning addition, and SWE-smith `tool` split.
