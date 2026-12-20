# Router stability pilot

Use a few representative calibration packs to propose a variance multiplier
`m` and a rank tolerance `delta` for a linear, ungrouped top-k router. The pilot
measures how the clean routes respond to noise. It does not measure the quality
of a pruned checkpoint.

## Capture once and select on CPU

The Qwen4 capture command uses the pinned Qwen4-35B-A3B BF16 checkpoint and a
local Transformers installation matching the source hash in the PLE proof.
Run it from the dedicated Qwen4 calibration environment. Validation used
PyTorch `2.11.0+cu130` and Transformers `5.27.1`. The base versions pinned in
`pyproject.toml` do not include the verified native Qwen4 implementation.
Supply the verified model receipt and native PLE proof from checkpoint setup.
The packed inputs require a matching `calibration_manifest.json` next to the
tensor file, or an explicit `--inputs-manifest`. Capture needs one CUDA device
large enough for the text model and CPU memory for loading the checkpoint and
holding the full PLE embedding.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/select_router_stability.py capture-qwen4 \
  --model /path/to/pinned-qwen4-checkpoint \
  --model-receipt /path/to/setup-reports/model.json \
  --ple-proof /path/to/setup-reports/qwen4-native-ple-bitwise.json \
  --inputs /path/to/calibration_inputs.pt \
  --pack-count 6 --tokens-per-pack 256 --seed 42 \
  --output /tmp/router-capture.pt

python scripts/select_router_stability.py select \
  --capture /tmp/router-capture.pt \
  --multipliers .005 .02 .05 .1 .2 .5 1 2 5 \
  --deltas 0 1 2 3 4 --threads 8 \
  --output /tmp/router-selection.json
```

Pack IDs are zero-based rows of the packed calibration tensor. Use `--pack-ids`
in place of `--pack-count` to capture specific packs, and give both
`--fit-pack-ids` and `--holdout-pack-ids` to select a prespecified disjoint split.
The seeded defaults sample packs without replacement and hold out one third
of the capture, rounded down with at least one holdout pack when possible.
Start with at least two fit and two holdout packs. Larger captures can be
tested at prespecified fit sizes with the same holdout IDs, which saves model
loads. Once results have informed new settings, use new holdout packs to
check those settings.

Each chosen pack runs once at its original sequence width. The token cap
only limits which valid router rows the hooks save. It takes the centers of
evenly spaced bins over valid token positions. The hooks retain gate inputs,
clean logits, and native selected IDs. They leave the forward untouched. The
capture records checkpoint and packed input identity and times for loading,
full resident PLE verification, and each pack. The selector records its own
load and sweep times. Output paths must be new files in existing directories.

For Qwen3.8-Flash-Next-FP8, use the adapter in the Qwen3.8 calibration
environment with four visible GPUs. Pass the prepared `tokenized_examples.pt`
and its `calibration_manifest.json`. The adapter assigns fit and holdout
examples within sequence length strata before the model runs, then captures
all 48 router layers. The first fit example also checks matched-noise CPU
and native GPU replay on up to 32 saved rows per layer.

```bash
PYTHONPATH=src .venv/calib/bin/python scripts/capture_qwen38_router_pilot.py \
  --inputs /path/to/tokenized_examples.pt \
  --manifest /path/to/calibration_manifest.json \
  --per-split 12 --split-seed 42 --tokens-per-pack 256 \
  --output /tmp/qwen38-router-capture.pt
```

For `select`, pass the capture and the printed IDs with `--fit-pack-ids`
and `--holdout-pack-ids` to preserve the prespecified split. The Qwen3.8
capture records the difference between native clean top-k ordering and
stable clean ranks. At score ties, the frozen RSEP accumulator uses the
native top-k position for the clean rank, and the selector uses the
stable rank across all experts. Both use stable ranks after perturbation.
The frozen Qwen3.8 RSEP state contains displacement histograms for
`m=1` and `m=2`. A proposal at another multiplier requires a new full
calibration pass to produce its expert scores.
See the [measured Qwen3.8 pilot](ROUTER_STABILITY_QWEN38_PILOT.md) for the
selection results and replay checks.

CPU selection requires PyTorch. It can also read a compatible `.pt` capture
produced elsewhere. The format is a dictionary saved with `torch.save`:

| Field | Value |
| --- | --- |
| `format` | `reap.router-stability-capture.v1` |
| `top_k` | Positive integer, smaller than the expert count |
| `gate_weights` | Layer ID to `[experts, hidden]` floating weights |
| `packs` | Pack ID to a dictionary with a `layers` field |
| `packs[id]["layers"][layer]` | `inputs` `[tokens, hidden]`, `clean_logits` `[tokens, experts]`, `selected_ids` `[tokens, top_k]` |
| `metadata`, `timing_seconds` | Optional provenance and timing dictionaries made of JSON values |

Use nonnegative integer pack and layer IDs. Input tensors, clean logits, and
weights share a dtype. Native IDs are int64. Pack rows contain only valid
tokens and all layers have gate weights in the capture. If a router uses
expert groups, eligibility masks, or score corrections, this linear replay
does not model its routing.

An existing Qwen4 `raw_audit.pt` also works with `select --legacy-audit
/path/to/raw_audit.pt --model /path/to/pinned-qwen4-checkpoint`. This path reads
only the gate weights from the supplied safetensors checkpoint, so use the
checkpoint that produced the audit. It requires the `safetensors` package.
Use `--use-saved-noise` to reuse the audit’s saved GPU Gaussian directions.
The historical audit covers three pack prefixes of 32 valid tokens each,
which limits its representativeness.

## How the proposal is made

For each pack and layer, the selector draws one FP32 Gaussian direction per
saved token. All multipliers use that same direction. For a gate input `h`,
the noise variance per feature is `m * max(var(h), eps_FP32)`, using population
variance over the features. The selector rounds the added noise and perturbed
input to the captured dtype, projects with the same gate weights, and ranks
the FP32 softmax scores. Exact score ties favor the lower expert ID. Saved
native clean selected IDs determine which routes get displacement credit,
including selections at a cutoff tie. Fresh replay uses CPU Gaussian draws
over the sampled rows. Native full-pack CUDA draws and CPU/GPU BF16 rounding
can produce different noisy ranks.

The fit rule combines two observations:

- A useful perturbation can change the order of weak routes while largely
  preserving strong ones. For stable clean rank `k+1` as challenger, compare
  how often it overtakes the weakest `max(1, k//4)` routed ranks versus the
  strongest `max(1, k//4)` ranks. The positive part of that difference is
  the contrast.
- A tolerance is informative when the displacement histogram has mass on
  both sides of its plateau. Let `F` be the fraction of native clean
  selections whose absolute rank displacement is at most `delta`. The
  factor `4F(1−F)` is largest at half coverage and approaches zero when
  nearly every selection receives full credit or nearly none do.

The selector maximizes the product averaged equally over fit packs and
layers, across the supplied finite grid. Each multiplier produces one
displacement histogram per pack and layer. All deltas are evaluated from
that histogram, using the stability kernel
`exp(-max(displacement - delta, 0))` for expert scores. The defaults and
objective are diagnostic choices. They have no independent downstream
quality validation. A candidate at the edge of the grid indicates that the
search has not explored values beyond that edge.

The separate margin check solves for the multiplier at which an ideal
Gaussian linear-gate model predicts a mean 10% overtake rate for clean rank
`max(1,k//2)` versus rank `k+1` (rank 4 versus 9 at top-8), and reports the
predicted rate against rank 1 at that multiplier. The 10% target is
illustrative. The fit does not use this diagnostic to pick the winner.

Read `proposal` alongside `status`. A `tentative` result records any holdout
winner change, holdout without a unique positive winner, fit winner change
under whole-pack omissions, a single holdout pack, or a fit gap to the
runner-up within twice the paired pack standard error. That standard error
describes pack sensitivity on the
current grid. It is not a confidence interval after selection. An
`insufficient_evidence` result has no proposal when the split is too small
or when the fit has no unique positive maximum. The report includes
candidate-by-candidate overtakes and plateau coverage for both splits.
Its objective weights packs equally. Its accompanying event plateau pools
tokens within a layer, while equal-expert plateau weights each observed
expert equally within a layer.

The report also compares the fit and holdout expert keep sets at the
requested keep fractions and shows support on both sides of each cutoff.
These are useful diagnostics for pruning budgets. Experts that received
few or zero clean selections have little evidence, and small packs can
produce unreliable keep sets even when they agree on the noise settings.

## Measured pilot

A 12-pack capture on an H100 NVL retained 256 token positions per pack and
layer. It took 149.77 seconds including process startup, with 23.58 seconds
to load the model, 31.36 seconds to verify the resident PLE table, and
6.21–7.44 seconds per pack. Peak host RSS was 77.0 GiB.

With six fit and six disjoint holdout packs, the 45-pair CPU sweep took
39.90 seconds wall time with eight threads and a concurrent independent
replay. The proposed `m=.5, delta=1` also led on the holdout and in all six
fit pack omissions. The fit and holdout objectives were 0.35490 and
0.36093. The fit objective led the runner-up by 0.00434 (paired pack
standard error 0.00167). Fit versus holdout mask overlap was 85.21% at
75% keep and 74.43% at 50% keep. Both sides of the cutoff had at least
ten observations in both splits in 13 and 25 of 40 layers, respectively.
The frozen 1,024-pack state lacks a histogram for `m=.5`.

Using four of the fit packs and two of the holdout packs took 22.90
seconds. It picked the same pair, with a tentative status because the
fit gap to the runner-up was 0.00376 (paired pack standard error 0.00256).
On the grid shared with the frozen reference, the pilot chose
`m=.2, delta=1`. At that pair, the six-pack fit and holdout layer event
plateaus differed from the 1,024-pack measurements by a mean absolute
0.82 and 0.58 percentage points, respectively. Their 75% keep sets
overlapped the full-state keep sets by 85.68% and 86.64%. At 50% keep
the overlaps were 78.75% and 79.43%. The pilot packs come from the
same pool as the frozen reference.

On three saved Qwen4 audit prefixes, replaying with the stored CUDA noise
directions matched at least 99.925% of the 30,720 native selected route
displacements at each of `m=.02,.2,2`. The event plateau differed by at
most 0.0066 percentage points across deltas 0–4. The three-pack selection
on that grid took 3.38 seconds including Python startup. These checks
isolate replay differences on the same saved inputs and noise.
