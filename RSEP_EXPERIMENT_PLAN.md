# RSEP experiment plan — calibration → evaluation

Updated: 2026-12-17. **Planning document; this revision does not launch runs.**

## TL;DR

Repeat the **same five calibration experiments on each of the four models**.
Each calibration produces checkpoints at **25% and 50% pruning**, using exactly
**Frequency, HOPE, EAN, REAP, RSEP λ=0.25, RSEP λ=0.50, and RSEP λ=0.75**.
Evaluate every checkpoint on code, math, tool use, and general capability.
Use calibration seeds **42, 1337, 2024** throughout.

| Experiment | Calibration to run | Domain-to-domain evaluation | Cross-domain evaluation |
|---|---|---|---|
| E1 — Code | Evol-CodeAlpaca | HumanEval+, MBPP+, LiveCodeBench | Math + tool use + general suites |
| E2 — Math | Tulu-3 personas-math | GSM8K, MATH-500 | Code + tool use + general suites |
| E3 — Tool use | xLAM function calling | BFCLv3 | Code + math + general suites |
| E4 — General | C4 English | MC8, IFEval, BBH | Code + math + tool-use suites |
| E5 — Mixed | Equal-budget CODE + MATH + WritingPrompts | None: calibration is multi-domain | All four suites; report separately as mixed → single-domain |

**Domain-to-domain** means a single calibration domain evaluated on the same
domain, using separate calibration and evaluation datasets. It does **not** mean
evaluating on calibration examples. **Cross-domain** means a different evaluation
domain, or mixed-domain calibration. Mixed results form their own subgroup because
the mixture already contains code and math.

There are **seven method variants**, **14 checkpoints per calibration seed**, and
**42 checkpoints per experiment per model**. The full design contains 60 shared
calibration passes and 840 pruned checkpoints across all four models, before
subtracting reusable completed work. Domain-to-domain and cross-domain evaluations
reuse those same checkpoints.

## 1. Fixed scope for every experiment

### Models

| Code | Model | Calibration profile | Model identity / execution requirement |
|---|---|---|---|
| Q38 | `Qwen/Qwen3.8-Flash-Next-FP8` | LARGE | Revision `236dfdf285828023ca3bcd3f37366c58a3469b13`; FP8; evaluation TP4 + EP |
| GLM | `zai-org/GLM-4.5-Air` | SMALL | Pin model/tokenizer revisions; BF16; evaluation TP4 |
| Q30 | Qwen4-30B MoE | SMALL | Exact HF ID and revision remain to be filled from the original plan; verify architecture support; BF16 |
| G30 | Gemma4-30B MoE | SMALL | Exact HF ID and revision remain to be filled from the original plan; verify architecture support; BF16 |

For Q30/G30, choose TP1 if the unpruned model fits at 32,768 context, otherwise
TP2. Freeze that choice for every variant of that model. These are the only four
models in scope; unresolved IDs must be pinned before their runs are scheduled.

### Comparisons

| Report label | Definition / required calibration state |
|---|---|
| Frequency | Routed-token count per expert: `expert_frequency` / pruning method `frequency` |
| HOPE | Higher-order expert interaction objective; collect the Q matrix and required normalization/counts, then use a pinned, validated HOPE solver |
| EAN | **Sum** of expert output norms over routed tokens: `ean_sum` |
| REAP | Mean gate-weighted expert output norm over routed tokens: `reap` |
| RSEP λ=0.25 | `0.25 × normalized_REAP + 0.75 × stability` |
| RSEP λ=0.50 | `0.50 × normalized_REAP + 0.50 × stability` |
| RSEP λ=0.75 | `0.75 × normalized_REAP + 0.25 × stability` |

`normalized_REAP` divides each expert's REAP score by its layer maximum; use zeros
if that maximum is zero. **λ always weights normalized REAP.** All three λ values
use the same stability definition, parameters, and calibration state.

EAN here is `ean_sum`; `ean_mean` is a different criterion and is excluded.
No extra methods, λ endpoints, method hybrids, merging, fine-tuning, rate sweeps,
or auxiliary ablation campaigns are scheduled by this plan.

**RSEP definition prerequisite:** the repository contains both selection-retention
stability and rank-displacement stability. The original plan had not resolved
which definition to freeze. Before calibration, pin one in `RSEP_DEFINITION.md`,
including its exact formula, perturbation distribution, variance multiplier,
number of perturbations, δ/boundary settings where applicable, RNG/device handling,
and score for never-selected experts. Record that file's hash in every run.
This is one campaign-wide prerequisite, not an extra comparison or per-model choice.

### Shared run settings

| Setting | Value |
|---|---|
| Calibration seeds | `42`, `1337`, `2024`, for **every experiment and every model** |
| Pruning ratios | `0.25`, `0.50` of routed experts removed uniformly per MoE layer |
| Expert count | Remove `int(N × ratio)` routed experts per layer; preserve shared experts and dense branches |
| Checkpoint source | Always the original unpruned checkpoint; no sequential pruning |
| Calibration pass | One shared observer pass per `(model, experiment, seed)` |
| State collected | Frequency, EAN sum, REAP, frozen RSEP stability accumulators, and HOPE interaction statistics |
| Method fairness | Identical calibration tokens, weights, preprocessing, and evaluation settings for all seven variants |
| Calibration execution | Evaluation mode, no gradients; start with microbatch size 1; freeze backend, batch size, and perturbation RNG order in the run specification |

## 2. Reproducible calibration recipes

Each E1–E5 row in §3 means: **use the source below + the model's size profile + all
three seeds + the shared observer configuration**. Save the prepared inputs first;
calibration consumes those immutable inputs without further sampling.

### Sources and formatting

Pin every dataset revision and fingerprint before preparation. All sources use
`train`; C4 additionally uses the English configuration and shard specified below.

| Source | Dataset | Content and formatting |
|---|---|---|
| CODE | `theblackcat102/evol-codealpaca-v1` | `CodeAlpacaChatDataset`: user = `instruction`, assistant = `output` |
| MATH | `allenai/tulu-3-sft-personas-math` | `PersonasMathChatDataset`: preserve the supplied conversation/messages, including answers |
| TOOL | `Salesforce/xlam-function-calling-60k` | `XLamFunctionCallingDataset`: user query, assistant function calls from `answers`, and the row's tool schemas |
| GEN | `allenai/c4`, English | `C4LMDataset`: raw `text`, no chat template; use only `en/c4-train.00000-of-01024.json.gz`, matching the local loader; pin its revision and file hash |
| WRITING (E5 component only) | `euclaise/WritingPrompts_curated` | `WritingPromptsChatDataset`: repository instruction wrapper around `prompt`, assistant = `body` |

For chat sources, use the selected model's pinned tokenizer and chat template,
`add_generation_prompt=False`, and thinking disabled where the template supports
it. Preserve provided answers; do not generate replacement responses. Record the
rendering arguments, special-token behavior, and template hash.

For TOOL, replace the processor's random UUID tool-call IDs with deterministic
IDs derived from source-row index and call index during preparation, or persist
and reuse the fully rendered messages. A seed alone cannot reproduce random UUIDs.
Save both rendered data and token tensors so preprocessing can be audited.

### Size profiles

| Setting | SMALL — GLM, Q30, G30 | LARGE — Q38 |
|---|---|---|
| Single-source budget | **1,024 packed sequences**, each 2,048 positions; this is a sequence budget, not 1,024 raw rows | **12,228 sampled source rows**, before length filtering |
| Packing | Enabled; pinned repository packing behavior described below | Disabled |
| Maximum input length | 2,048 | 16,384 |
| Overlong source rows | Filter rows longer than 2,048 before packing | Filter rows longer than 16,384 after rendering/tokenization |
| Row truncation | Disabled before packing; a row crossing a pack boundary contributes its fitting prefix | Disabled; no replacement of filtered rows |
| Final population | Exactly 1,024 packed sequences; record actual non-padding tokens and source-row consumption | Actual retained count after filtering; record it rather than assuming 12,000 or 12,228 retained rows |
| E5 mixture budget | 1,024 packed sequences **per component**, 3,072 total | 12,228 sampled rows **per component**, 36,684 total before filtering |

**SMALL preparation:** seed an isolated Python RNG with the calibration seed.
Match the packed processor in the pinned `src/reap/data.py`: draw row indices
with `randint(0, n_rows - 1)`, reject previously drawn indices, tokenize and filter,
then fill each 2,048-position sequence. Preserve its masked separator position
between rows and its fitting-prefix behavior at the end of a pack; discarded
suffixes are not carried to the next pack. With preparation batch size 1,
`batches_per_category=1024` means 1,024 packed sequences. Stop and report insufficient
data if that budget cannot be filled. Persist input IDs and attention masks;
exclude masked positions from every observer statistic. Record the packing-code
hash so a future implementation change cannot silently alter this recipe.

**LARGE preparation:** use
`random.Random(seed).sample(range(len(dataset)), 12228)` without replacement,
retain the resulting order, render/tokenize, and discard overlength rows. Do not
pack, truncate, or refill. Save selected, retained, and rejected indices with
rejection reasons. The old Q38 preparation script has a fixed retained-count
assertion; adapt that assertion to the recorded population for each source/seed.

**E5 preparation:** independently prepare CODE, MATH, and WRITING using the same
seed and the full size-profile budget for each component. Concatenate prepared
inputs in the fixed order CODE → MATH → WRITING, without packing across components,
and collect **one combined observer state**. Do not average single-domain scores.
This retains the original plan's **3× calibration budget**. Equal component budgets
do not imply equal token counts, especially after LARGE length filtering. Report
per-component retained rows/tokens and do not attribute gains solely to diversity.

### Artifacts required before calibration

Save `calibration_manifest.json`, rendered source examples, and tokenized tensors
with masks. The manifest must include:

- Model/tokenizer IDs and immutable revisions; dataset IDs, revisions, split,
  configuration/shard, fingerprints, and content hashes.
- Seed, ordered sampled/retained/rejected indices, rendering arguments, source-to-pack
  mapping and prefix cuts, packing/filtering settings, and component ordering.
- Source-row count, retained-row count, sequence count, lengths, non-padding token
  count, per-component counts for E5, and SHA-256 hashes of the prepared artifacts.
- Code commit and dirty-diff hash, dependency lock/version information, backend,
  dtype, device layout, microbatch size, and frozen RSEP/HOPE configurations.

Existing helpers are implementation starting points, not ready-made launchers
for this entire matrix: `scripts/prepare_qwen38_calibration.py` currently renders
CODE fields, while `src/reap/data.py` provides the other source processors.
Generalize preparation as necessary and validate its manifest against this recipe.

## 3. Experiments to run — identical for each model

For **every row**: prepare and calibrate at seeds **42, 1337, 2024**; produce all
**seven variants × two pruning ratios** from each state; evaluate the same
checkpoints on **all four suites** in §4. There is no second calibration for a
cross-domain evaluation.

### A. Single-domain calibration experiments

| ID | Calibration to run | Domain-to-domain evaluations | Cross-domain evaluations | Question answered |
|---|---|---|---|---|
| E1 | CODE recipe + SMALL/LARGE profile | **Code → code:** HumanEval+, MBPP+, LiveCodeBench | **Code → math:** GSM8K, MATH-500; **code → tools:** BFCLv3; **code → general:** MC8, IFEval, BBH | Does code calibration preserve code performance and transfer to other domains? |
| E2 | MATH recipe + SMALL/LARGE profile | **Math → math:** GSM8K, MATH-500 | **Math → code:** HumanEval+, MBPP+, LiveCodeBench; **math → tools:** BFCLv3; **math → general:** MC8, IFEval, BBH | Does math calibration preserve math performance and transfer to other domains? |
| E3 | TOOL recipe + SMALL/LARGE profile | **Tools → tools:** BFCLv3 | **Tools → code:** HumanEval+, MBPP+, LiveCodeBench; **tools → math:** GSM8K, MATH-500; **tools → general:** MC8, IFEval, BBH | Does tool-use calibration preserve function calling and transfer to other domains? |
| E4 | GEN recipe + SMALL/LARGE profile | **General → general:** MC8, IFEval, BBH | **General → code:** HumanEval+, MBPP+, LiveCodeBench; **general → math:** GSM8K, MATH-500; **general → tools:** BFCLv3 | How much specialized capability survives general-text calibration? |

“General” is a broad capability grouping: C4 → MC8/IFEval/BBH is domain-to-domain
under this plan's taxonomy, but not a claim of matched data distribution or task
format. Keep the individual benchmark results visible.

### B. Mixed-domain calibration experiment

| ID | Calibration to run | Evaluation datasets | Classification | Question answered |
|---|---|---|---|---|
| E5 | CODE + MATH + WRITING; independently prepared equal-budget components; one combined calibration pass | HumanEval+, MBPP+, LiveCodeBench; GSM8K, MATH-500; BFCLv3; MC8, IFEval, BBH | **Cross-domain / mixed → single-domain**, reported separately from E1–E4 mismatches | Does the larger mixed calibration set preserve capability across all four evaluation domains? |

For E5, code and math are represented in calibration; tool use is not a dedicated
component. Keep this distinction visible when interpreting transfer results.

### Classification matrix

| Calibration ↓ / evaluation → | CODE | MATH | TOOL | GEN |
|---|---|---|---|---|
| E1 CODE | **Domain-to-domain** | Cross-domain | Cross-domain | Cross-domain |
| E2 MATH | Cross-domain | **Domain-to-domain** | Cross-domain | Cross-domain |
| E3 TOOL | Cross-domain | Cross-domain | **Domain-to-domain** | Cross-domain |
| E4 GEN | Cross-domain | Cross-domain | Cross-domain | **Domain-to-domain** |
| E5 MIX | Cross-domain: mixed | Cross-domain: mixed | Cross-domain: mixed | Cross-domain: mixed |

## 4. Evaluation datasets and fixed settings

| Suite | Datasets / tasks | Harness | Report |
|---|---|---|---|
| CODE | HumanEval+ (164), MBPP+ (378), LiveCodeBench `codegeneration`, **2025-01-01 through 2025-04-30** (expected 182 problems; verify pinned snapshot) | Vendored EvalPlus `2f6b0ebf`; LCB fork `40089728`; record full commits | pass@1 per benchmark; Eval+ = mean(HE+, MBPP+); Code average = mean(Eval+, LCB) |
| MATH | GSM8K test (1,319), MATH-500 (500) | evalscope; pin version and task configs | Accuracy per benchmark |
| TOOL | BFCLv3 non-live, live, multi-turn, overall | Gorilla BFCL; pin commit, task files, and category aggregation | Accuracy per category and overall |
| GEN | MC8: `arc_challenge`, `arc_easy`, `boolq`, `hellaswag`, `mmlu`, `openbookqa`, `rte`, `winogrande`; plus IFEval and BBH | lm-eval `0.4.9.1`; pin exact task YAMLs | MC8 mean (acc_norm for ARC/HS/OBQA, accuracy otherwise); IFEval prompt-strict; BBH exact match |

All evaluations use vLLM, temperature 0, top-p 1, one generation, seed 42,
thinking disabled where supported, `max_model_len=32768`, and
`gpu_memory_utilization=0.90`. Keep tokenizer, dtype, TP/EP, prompt format,
timeouts, and harness revisions fixed within a model.

- CODE and MATH: maximum 16,384 new tokens. LCB execution timeout: **300 seconds**;
  EvalPlus parallel task count: **32**.
- TOOL: maximum 4,096 new tokens. Pin tool formatting and multi-turn settings.
- GEN: MC8 zero-shot likelihood evaluation; IFEval and BBH maximum 2,048 new
  tokens, with the original plan's zero-shot CoT setting for BBH. Persist resolved
  task configs; a harness default must not silently change the intended protocol.

The unpruned model is a reference, outside the seven pruning variants. Reuse a
compatible valid reference for each model/suite; run only missing references.
No repeated dense noise-floor campaign is included.

## 5. Execution order and completion rules

1. **Resolve only outstanding prerequisites:** exact Q30/G30 identities and model
   support, the single frozen RSEP definition, and validated HOPE collection/solver
   support. Pin HOPE reference code and numerical settings in the run specification.
2. **Validate each calibration path** using the same 100 prepared examples on the
   calibration backend and an independent trusted path. Retain the original plan's
   gates: dense next-token top-1 agreement ≥0.99, per-layer routing-frequency
   Spearman ≥0.95, and per-layer top-10% route-share difference ≤0.10. Require finite,
   complete method statistics, correct token counts, and exclusion of masked tokens.
   Record undefined correlations explicitly and investigate; do not silently pass.
3. Run **E1–E4 at seed 42** for all models, then **E5 at seed 42**. For each calibration,
   validate the full saved state, derive all seven variants, materialize both ratios,
   validate checkpoint structure/loading, and evaluate all four suites.
4. Repeat **E1–E5 at seeds 1337 and 2024** for all models with the same configuration.
5. Aggregate by domain-to-domain, single-domain cross-domain, and mixed cross-domain.

Completed experiments and their historical score tables are omitted from this
forward plan. At scheduling time, skip any **valid, compatible completed cell**,
matching model revision, calibration artifact hash, method/λ, ratio, and evaluation
configuration. An old state may be reused only if it contains all required
statistics and passes the same validation. The earlier Q38 calibration was marked
invalid in the original plan; affected pruned results do not satisfy completion.
Reusing or regenerating a cell never requires repeating an already verified fix.

Use the dependency chain:

```text
prepare immutable inputs → validate calibration path → shared calibration
  → validate saved state → derive scores / HOPE selection
  → materialize 7 variants × 2 ratios → evaluate 4 suites → aggregate
```

Never recalibrate for another method, λ, pruning ratio, or evaluation domain.
Reuse checkpoints across evaluations and retries; record failures rather than
omitting them. Save observer states, configurations, prune masks, checkpoint
validation, per-problem outputs, and final metrics.

### Workload before subtracting compatible completed cells

| Unit | Shared calibrations | Pruned checkpoints | Suite evaluations |
|---|---:|---:|---:|
| One experiment, one seed, one model | 1 | 14 | 56 |
| One experiment, three seeds, one model | 3 | 42 | 168 |
| Five experiments, one model | 15 | 210 | 840 |
| Five experiments, four models | **60** | **840** | **3,360** |

A suite evaluation includes all benchmarks in that suite. Counts exclude missing
unpruned references and small validation runs. E5 is one calibration pass over a
3× population, so pass counts are not estimates of equal compute cost.

## 6. Results to produce

Produce three result groups, using the same seven comparison rows in each:

1. **Domain-to-domain:** E1→CODE, E2→MATH, E3→TOOL, E4→GEN.
2. **Cross-domain, single-source:** the 12 off-diagonal E1–E4 pairs.
3. **Cross-domain, mixed-source:** E5→CODE/MATH/TOOL/GEN, with component coverage and
   its larger calibration budget explicitly labeled.

Report each model and pruning ratio, every benchmark, and calibration-seed
mean ± standard deviation. Show all three RSEP λ rows. An optional `RSEP-best`
summary is the maximum of the three **seed-mean** scores for a given model,
calibration, ratio, and benchmark; show its winning λ and label it as test-selected.
It requires no extra run and must not replace fixed-λ comparisons. Do not select
one λ per seed and then average those winners.

Also produce a 5×4 calibration/evaluation heatmap per method and pruning ratio,
with RSEP-minus-REAP and RSEP-minus-HOPE differences. Retention relative to the
unpruned reference is `pruned_score / unpruned_score` (undefined if the reference
is zero); keep raw scores visible. Report wins and losses without assuming a
preferred method wins.

Use one long-format result row per benchmark/metric with at least:

```text
model, model_revision, experiment, calibration_source, calibration_manifest_hash,
calibration_seed, calibration_definition_hash, method, lambda, pruning_ratio,
evaluation_suite, benchmark, metric, domain_class, value, n_total,
evaluation_config_hash, status, artifact_path
```
