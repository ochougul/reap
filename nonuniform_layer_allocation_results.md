# Non-uniform layer-allocation result bundle

This branch includes the compact, reproducible result artifacts needed to continue the Qwen3.8 non-uniform layer-allocation work. Large generated model states, intermediate checkpoints, routing-event tables, and server logs remain local because the artifact tree is approximately 604 GB and several individual model files are 100-150 GB.

## Confirmed LiveCodeBench results

All rows use the same 182-task LiveCodeBench slice dated 2025-01-01 through 2025-04-30, greedy decoding, seed 42, thinking disabled, and a maximum generation length of 16,384.

| Pruning | Allocation | Passed | Pass@1 | Included evidence |
|---:|---|---:|---:|---|
| 25% | Uniform REAP, 128 removed/layer | 87/182 | 47.80% | allocation manifest, summary, and raw task outputs |
| 25% | Absolute RMS-L2 inverse layer sum + ascending REAP | 111/182 | 60.99% | allocation manifest, summary, and raw task outputs |
| 50% | Uniform REAP, 256 removed/layer | 36/182 | 19.78% | allocation manifest, paired summary, and raw task outputs |
| 50% | Absolute RMS-L2 inverse layer sum, uncapped + ascending REAP | 38/182 | 20.88% | allocation manifest, paired summary, and raw task outputs |
| 50% | Absolute RMS-L2 inverse layer sum, cap 384 + ascending REAP | 46/182 | 25.27% | allocation manifest, summary, allocation CSV/PNG, and raw task outputs |

The cap-384 result is the relevant 50% non-uniform comparison. The uncapped result is retained as historical evidence.

## Calibration evidence included

- Full 12,228-example absolute local-output sensitivity result tensor.
- Compact full calibration state containing complete per-layer REAP scores,
  sensitivity scores, frequencies, occurrence counts, and REAP statistics.
- Full calibration metadata, sample manifest, run status, layer allocation CSV, and plots.
- Completed 100-example normalized-sensitivity result tensor, metadata, sample manifest, and run status.
- Compact normalized-smoke calibration state containing REAP, absolute sensitivity,
  and normalized sensitivity vectors for every layer and expert.
- The original full calibration states and resumable checkpoints are not committed
  because each is over 100 MB. They can be reduced reproducibly with
  `scripts/build_compact_sensitivity_checkpoint.py`.

## Reproducibility identifiers

| Item | Value |
|---|---|
| Model revision | `236dfdf285828023ca3bcd3f37366c58a3469b13` |
| Full calibration sample hash | `042789c5a55407f9205f6d8dbdfdbd446ea72b452442d2835f081e7d0901466a` |
| Normalized smoke sample hash | `58259db6bdf216faa1ef52bab63405065ec694214b71a5bbd33357b139b09e26` |
| LiveCodeBench task hash | `ad8b7e21195710bd04fbe4794013aeddb9be2172e3ee2309dbb0caaa2dea5383` |
| Normalization epsilon | `1e-6` |

## Local-only artifacts intentionally excluded

- compact or materialized model checkpoints;
- calibration state and intermediate checkpoints larger than GitHub's ordinary object limit;
- router event Parquet files;
- vLLM server and runner logs;
- unrelated historical benchmark directories.

Their hashes and relevant commands are retained in the included metadata, manifests, and evaluation summaries. The local workspace remains unchanged and still contains the complete artifact tree.
