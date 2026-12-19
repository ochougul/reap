# Q38-E1-s42 evaluation campaign ledger

Calibration: artifacts/qwen3.8_flash_next_calibration_v2/output
Score states: score_states/<method>/state.pt (built by scripts/build_qwen38_v2_method_states.py; materialize with --method seap)
RSEP: RSEP_DEFINITION.md (rank-displacement, var 2.0, delta 2)
Checkpoints: ckpt/<slug>/checkpoint (deleted after eval; validation json kept)
Results: results/<slug>/code/attempt_N/evaluation/ (CODE, LCB timeout 300 s) and results/<slug>/suite/ (MATH/TOOL/GEN)

| # | slug | build | CODE | MATH/TOOL/GEN | xlsx | ckpt deleted |
|---|---|---|---|---|---|---|
| 0 | dense | n/a | done | done (BFCL prompt mode, provisional) | written | n/a |
| 1 | reap_50 | validated 114G | | | | |
| 2 | rsep_0.50_50 | | | | | |
| 3 | rsep_0.25_50 | | | | | |
| 4 | rsep_0.75_50 | | | | | |
| 5 | ean_sum_50 | | | | | |
| 6 | frequency_50 | | | | | |
| 7 | reap_25 | | | | | |
| 8 | rsep_0.50_25 | | | | | |
| 9 | rsep_0.25_25 | | | | | |
| 10 | rsep_0.75_25 | | | | | |
| 11 | ean_sum_25 | | | | | |
| 12 | frequency_25 | | | | | |
