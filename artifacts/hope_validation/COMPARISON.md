# HOPE comparison: ours vs upstream reference

Layer mapping: sorted our MoE layer index -> upstream ordinal 0..47 (see comparison.json `mapping`).

| metric | min | median | max | argmin ord | argmax ord |
|---|---|---|---|---|---|
| coselect_exact | all_true=True (48/48) | | | | |
| coselect_max_abs_diff | 0 | 0 | 0 | 0 | 0 |
| total_tokens_equal | all_true=True (48/48) | | | | |
| gate_sums_rel | 0 | 0 | 0 | 0 | 0 |
| norm_prod_sums_rel | 0.000460312 | 0.0024509 | 0.021893 | 14 | 9 |
| gate_norm_sums_rel | 0.000806133 | 0.00115121 | 0.00422714 | 45 | 4 |
| norm_sums_rel | 0.000820997 | 0.00109704 | 0.00160714 | 46 | 4 |
| F_rel | 0.000878377 | 0.00439909 | 0.0212828 | 47 | 9 |
| F_diag_spearman | 0.999988 | 0.999993 | 0.999995 | 43 | 4 |
| hope128_pruned_jaccard | 0.939394 | 1 | 1 | 22 | 1 |
| hope128_kept_jaccard | 0.979381 | 1 | 1 | 22 | 1 |
| hope128_n_ours | 128 | 128 | 128 | 0 | 0 |
| reap128_pruned_jaccard | 0.984496 | 1 | 1 | 19 | 0 |
| hope256_pruned_jaccard | 0.992218 | 1 | 1 | 4 | 0 |
| hope256_kept_jaccard | 0.992218 | 1 | 1 | 4 | 0 |
| hope256_n_ours | 256 | 256 | 256 | 0 | 0 |
| reap256_pruned_jaccard | 0.992218 | 1 | 1 | 0 | 1 |
| reap_spearman_vs_upstream_metric | 0.999987 | 0.999994 | 0.999997 | 46 | 0 |
| upstream_metric_vs_upstream_reap128_jaccard | 1 | 1 | 1 | 0 | 0 |
| upstream_metric_vs_upstream_reap256_jaccard | 1 | 1 | 1 | 0 | 0 |

## Solver cross-check (our solve_qp on upstream F, 128 pruned)

- ordinal 0: identical=True jaccard=1.0000 success=True nit=118
- ordinal 15: identical=True jaccard=1.0000 success=True nit=46
- ordinal 31: identical=True jaccard=1.0000 success=True nit=42
- ordinal 47: identical=True jaccard=1.0000 success=False nit=37

## Resume vs ours

{
 "counts_exact": true,
 "total_tokens_equal": true,
 "float_rel": {
  "norm_prod_sums": {
   "min": 8.686791314861527e-19,
   "median": 1.1151255953167127e-16,
   "max": 2.477144362013493e-16,
   "argmin_ord": 47,
   "argmax_ord": 40
  },
  "gate_sums": {
   "min": 0.0,
   "median": 0.0,
   "max": 0.0,
   "argmin_ord": 0,
   "argmax_ord": 0
  },
  "norm_sums": {
   "min": 0.0,
   "median": 0.0,
   "max": 0.0,
   "argmin_ord": 0,
   "argmax_ord": 0
  },
  "norm_square_sums": {
   "min": 7.801033240323272e-17,
   "median": 6.239827160873034e-16,
   "max": 1.2184598367642546e-15,
   "argmin_ord": 4,
   "argmax_ord": 8
  },
  "gate_norm_sums": {
   "min": 0.0,
   "median": 0.0,
   "max": 0.0,
   "argmin_ord": 0,
   "argmax_ord": 0
  },
  "gate_norm_square_sums": {
   "min": 1.231670892702371e-18,
   "median": 1.179147924237741e-16,
   "max": 3.0533964901965944e-16,
   "argmin_ord": 4,
   "argmax_ord": 15
  }
 }
}
