# Q38 seed-42 ledger — trimmed plan (see RSEP_TRIMMED_EXECUTION_PLAN.md)

Old round list: LEDGER.pre_trim.md. Calibration Q38-CODE-s42 = artifacts/qwen3.8_flash_next_calibration_v2/output (valid, fixed code 6ee332a).
Step 1 backend top-1 gate: not run.

| step | slug | mode | build | eval | xlsx | ckpt deleted |
|---|---|---|---|---|---|---|
| ref | dense | code/math/tool | n/a | done (TOOL provisional) | old wb | n/a |
| ref | dense | tulu | n/a | | | n/a |
| D2-1 | code-reap_50 (ckpt/reap_50) | code | validated 114G | | | |
| D2-2..7 | code-{stability_only,rsep_0.25,rsep_0.50,rsep_0.75,ean_sum,frequency}_50 | code | | | | |
| D2-8..14 | code-{reap,stability_only,rsep_0.25,rsep_0.50,rsep_0.75,ean_sum,frequency}_25 | code | | | | |
| X2-1..14 | same 14 code-* slugs | tulu | | | | |
| D1-1..14 | math-* (after MATH calibration) | math | | | | |
| X1-1..14 | mix-* (after WRITING calibration + merge) | x1 | | | | |
| deferred | hope_* (all sources); X3 swe-*; seeds 11/99; GLM/Q30/G30 | | | | | |
