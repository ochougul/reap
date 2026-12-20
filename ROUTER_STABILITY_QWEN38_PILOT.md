# Qwen3.8 Flash Next FP8 router stability pilot

For the Qwen3.8-Flash-Next-FP8 checkpoint and code calibration population below, take **hidden-input variance multiplier 0.5 and rank tolerance δ=1** into a full calibration and pruning benchmark. This pilot measures how the clean router responds to noise. It did not evaluate any pruned checkpoints.

The [follow-up refinement](ROUTER_STABILITY_QWEN38_REFINEMENT.md) found a small improvement in the quick selector objective at multiplier 0.475 and δ=1 on 240 new examples. The gain was below the prespecified practical threshold, so 0.5 remains a reasonable calibration setting.

## Protocol and provenance

The CPU selector was used as merged from `origin/router-stability-4gpu` at `996e38ec6f3e838dff8e0a2e66dad2eb152a229f`, local merge `ed5e3246ba1a01d14798cbacaa24dbbf1e8e07db`. The capture adapter used the existing single-process grouped-mm FP8 loader on four H100s, with verified FP8 PLE embedding scaling on CPU. The pinned device runtime was PyTorch `2.13.0+cu130` and Transformers `5.17.0`. The checkpoint contains 48 router layers, 512 routed experts and top-10 routing. Native selection uses a bias-free linear gate followed by FP32 softmax and top-k. See the [selector method](ROUTER_STABILITY_SELECTOR.md) and the [frozen protocol](artifacts/qwen3.8_router_pilot_20261220/PROTOCOL.md).

The input pool consisted of 12,228 prepared, unpacked examples of `theblackcat102/evol-codealpaca-v1` train, dataset fingerprint `80361a1eb287cc50`. Before reading sweep results, the adapter sorted examples by length, split them into 12 equal-count strata and drew two IDs per stratum with seed 42, one per split. IDs are zero-based positions in the prepared tensor file.

| Split | Example IDs |
| --- | --- |
| Fit | `1597 9164 4443 11557 3455 5998 10731 11685 4952 3134 11750 4050` |
| Holdout | `8027 6483 2873 5390 5144 10298 1976 7686 3399 4155 916 1327` |

All 24 sequences ran at their original lengths, 170–1,542 tokens and 14,234 tokens total. The hooks kept up to 256 evenly spaced valid positions per sequence, for 6,047 sampled rows per layer and 2,902,560 routed events. Setup and model loading took 184.8 seconds and capture took another 67.0 seconds.

The selector perturbs each hidden feature with Gaussian noise using variance `m × max(population variance of the token's hidden features, FP32 epsilon)`. It scores the contrast between challenger overtakes of weak and strong routes, weighted by how much displacement mass falls on either side of the tolerance. The fit selects on a fixed grid, with each pack and layer weighted equally. The grid was `m ∈ {0.005, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5}` and `δ ∈ {0, 1, 2, 3, 4}`. Seed 42 was primary. Noise seeds 11 and 99 reused the same examples to check sensitivity to noise draws.

| Input or component | Pinned identity |
| --- | --- |
| Qwen/Qwen3.8-Flash-Next-FP8 snapshot | `236dfdf285828023ca3bcd3f37366c58a3469b13` |
| Model config SHA-256 | `c22eb0a053eed62e18f0184d3ca62d3798f208c3e00b9feee939fc3dbacdc8ca` |
| Checkpoint index SHA-256 | `0419e2c2dfbb925257d7409405433a793cf7ff7d96f3eba882a815ec6d9fe7a6` |
| Finegrained FP8 local kernel snapshot | `0e5764aa5c27d0f005117a92645156481540950a` |
| Prepared tokens SHA-256 | `f9a89915ea10f44c8d77491f9ef881c4491ebc6fde74fac55c96e83b837902b7` |
| Calibration manifest SHA-256 | `3b2da957da7b17cd69b0a25de766c50f78b2a40c9529ec4d90ea08a722a09043` |
| Executed capture source SHA-256 | `1717e99f79ca4a629f9a7b84cdddde4c7fbabb6e359ffc8e2b019a8d62737431` |
| Capture SHA-256 | `1735877193c762c71d855cf82e7d354fc5780271ed46a38362c6e15bdc63aead` |
| CPU selector SHA-256 | `b1e38319645f1fbe0518efa84e5111c11a239e383d12c7fc73be9e85c6f6bd44` |

## Results

All three sweeps ranked `(0.5, 1)` first on fit and holdout and in every leave-one-fit-pack-out run. Each fit runner-up was `(1, 2)`. Holdout regret was zero for the primary pair in all three sweeps. The winner was interior to the grid, so the protocol's expansion rule did not trigger. The CPU sweeps took 35–37 seconds each with eight threads.

| Noise seed | Fit winner | Holdout winner | Fit objective | Holdout objective | Paired fit gap ± SE | Fit omissions agreeing |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [42 (primary)](artifacts/qwen3.8_router_pilot_20261220/selection_default_seed42.json) | (0.5, 1) | (0.5, 1) | 0.386839 | 0.388011 | 0.005647 ± 0.001160 | 12/12 |
| [11](artifacts/qwen3.8_router_pilot_20261220/selection_default_seed11.json) | (0.5, 1) | (0.5, 1) | 0.387031 | 0.387313 | 0.005049 ± 0.000947 | 12/12 |
| [99](artifacts/qwen3.8_router_pilot_20261220/selection_default_seed99.json) | (0.5, 1) | (0.5, 1) | 0.386495 | 0.385060 | 0.005480 ± 0.000960 | 12/12 |

The standard errors describe variation in the paired gap across fit examples. The seed sweeps use the same holdout examples, so they check sensitivity to noise rather than generalization to new examples.

At the primary winner, the challenger overtook the weakest routed quartile on 41.62% of fit comparisons and 41.47% of holdout comparisons. It overtook the strongest quartile on 2.37% and 2.15%, respectively. The event-weighted plateau at δ=1 covered 46.67% of fit events and 47.24% of holdout events. Giving each observed expert equal weight yielded 39.52% and 38.80%. The historical pair `(2, 2)` scored 0.325569 on fit and 0.329948 on holdout under this pilot's objective.

The seed-42 stability-only keep sets agreed on 85.87% of slots at 75% keep and 72.75% at 50% keep, averaged across layers. At these two budgets, 24/48 and 30/48 layers, respectively, had at least ten events for each expert immediately adjacent to the cutoff in both splits. The parameter agreement supports the choice for a larger calibration, while the variation in keep sets limits using this sample to prune experts directly.

## Replay validation and rank conventions

On 32 sampled rows in each of the 48 native layers, the CPU and GPU replays shared the same Gaussian directions. Their exact displacement agreement was 99.974%, 99.993% and 99.870% for `m=0.02, 0.2, 2` respectively. The worst layer agreed on 99.063% of events. GPU and CPU rank reductions agreed for every checked routed event when given identical logits. Across these multipliers and δ=0–4, the maximum absolute plateau difference was 0.00651 percentage points pooled and 0.3125 percentage points within a layer. See the [device replay report](artifacts/qwen3.8_router_pilot_20261220/verify_device_replay.json).

The selector uses stable full ranks on both sides of the displacement. The historical Qwen3.8 collector uses the position in native top-k order for the clean rank and stable full ranks for noisy routes. Ties caused a clean-rank difference in 232,562 of 2,902,560 captured events (8.01%), by up to five ranks. In a seed-42 sensitivity rerun, restoring native clean ranks kept `(0.5, 1)` first on fit, holdout and all 12 fit omissions. The fit objective went from 0.386839 to 0.386837 and the holdout objective from 0.388011 to 0.387961. The paired gap to the runner-up was 0.005653. Event plateau coverage fell by 0.0140 percentage points on fit and 0.0255 on holdout. See the [historical convention report](artifacts/qwen3.8_router_pilot_20261220/check_historical_tie_convention.json) and the [campaign definition](RSEP_DEFINITION.md) for the hidden-input perturbation used in both experiments.

## Reproduce

Run from the repository root. Use the pinned local checkpoint and kernel snapshots and the existing calibration environment. Set a new capture path in an existing directory.

```bash
pilot_dir=artifacts/qwen3.8_router_pilot_reproduction
mkdir -p "$pilot_dir"
PYTHONPATH=src .venv/calib/bin/python scripts/capture_qwen38_router_pilot.py \
  --inputs artifacts/qwen3.8_flash_next_rp_exp/calibration/tokenized_examples.pt \
  --per-split 12 --split-seed 42 --tokens-per-pack 256 \
  --output "$pilot_dir/capture.pt"

for seed in 42 11 99; do
  .venv/calib/bin/python scripts/select_router_stability.py select \
    --capture "$pilot_dir/capture.pt" --seed "$seed" --threads 8 \
    --fit-pack-ids 1597 9164 4443 11557 3455 5998 10731 11685 4952 3134 11750 4050 \
    --holdout-pack-ids 8027 6483 2873 5390 5144 10298 1976 7686 3399 4155 916 1327 \
    --multipliers .005 .02 .05 .1 .2 .5 1 2 5 --deltas 0 1 2 3 4 \
    --keep-fractions .75 .5 --min-expert-events 10 \
    --output "$pilot_dir/selection_default_seed$seed.json"
done
```

The [executed capture source](artifacts/qwen3.8_router_pilot_20261220/capture_qwen38_router_pilot.executed.py) is retained alongside the local 1.9 GB capture. The current adapter adds shape and source integrity checks. The [sweep journal](artifacts/qwen3.8_router_pilot_20261220/sweep_runs.jsonl) contains the exact logged commands and report hashes.

## Full calibration and evaluation

The existing full calibration stores multipliers 1.0 and 2.0 with δ values 1, 2 and 4. Its accumulated ranks cannot recover ranks under a different noise multiplier. To evaluate the proposed pair, produce a fresh full capture with `QWEN4_VARIANCE_MULTIPLIERS=0.5`, `QWEN4_RANK_DELTAS=1` and `QWEN4_RANK_STABILITY=1`. The [historical state builder](scripts/build_qwen38_v2_method_states.py) fixes `(2, 2)` and needs a way to select the new axes explicitly for the new experiment. A comparison can capture both multipliers and both tolerances in one full run using the same input population and routing implementation. Compare their pruned checkpoints and a REAP-only reference at a fixed expert budget before changing the historical campaign definition.
