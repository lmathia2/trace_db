# X0009: Shard skipping: per-shard summary + tool-call-id map

Does pruning shards with a small summary cut the p95 plateau and scan time?

Parent: X0003

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.2636 | 0.461 | 109.653 | 256049 | 145.64 | 137.36 | 51.6 | 11.85 |

**main against X0003** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.886 | [0.845, 0.933] | better |
| time_lookup | 1.015 | [1.009, 1.027] | same |
| time_scan | 0.729 | [0.643, 0.816] | better |
| p95_time | 0.985 | [0.724, 1.045] | same |
| p50_time | 1.007 | [0.848, 1.02] | same |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 0.999 | [0.976, 1.015] | same |
| requests | 0.908 | [0.704, 1.018] | same |
| store_gb | 1.001 | [1.001, 1.001] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 0.997 | [0.997, 0.997] | same |
| class Q1_trace_open | 1.02 | [1.011, 1.043] | same |
| class Q10_sequence | 1.124 | [0.956, 1.26] | same |
| class Q11_window | 1.017 | [0.998, 1.037] | same |
| class Q12_structure | 0.87 | [0.76, 1.112] | same |
| class Q13_conjunction | 1.018 | [0.824, 1.103] | same |
| class Q14_chain | 0.982 | [0.909, 1.051] | same |
| class Q15_compare | 0.956 | [0.766, 1.259] | same |
| class Q16_pattern | 1.016 | [0.982, 1.037] | same |
| class Q17_trend | 0.615 | [0.452, 0.803] | better |
| class Q2_call_input | 1.016 | [1.002, 1.028] | same |
| class Q3_filter | 0.252 | [0.148, 0.425] | better |
| class Q4_text_search | 0.884 | [0.662, 1.032] | same |
| class Q5_retry_chain | 1.021 | [0.992, 1.039] | same |
| class Q6_cohort | 0.551 | [0.09, 1.168] | same |
| class Q7_reconstruct | 1.007 | [0.998, 1.029] | same |
| class Q8_exact | 0.366 | [0.205, 0.582] | better |
| class Q9_range | 0.447 | [0.177, 0.975] | better |
