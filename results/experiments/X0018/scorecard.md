# X0018: X0016 rerun on a quiet machine

Was X0016's Q3/Q8 slowdown machine noise? (no code cause found; A/B of X0014 vs X0016 code gives equal Q3/Q8 times)

Parent: X0014

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 11.0 | 10 | 11 | 0.2223 | 0.4136 | 31.7819 | 164155 | 129.68 | 137.82 | 51.6 | 11.02 |

**main against X0014** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.723 | [0.688, 0.746] | better |
| time_lookup | 0.738 | [0.701, 0.761] | better |
| time_scan | 0.703 | [0.644, 0.757] | better |
| p95_time | 0.923 | [0.88, 0.987] | better |
| p50_time | 0.761 | [0.736, 0.851] | better |
| over5 | 0.0 | [-1.0, 0.0] | same |
| gb_read | 1.016 | [0.997, 1.039] | same |
| requests | 1.092 | [1.028, 1.158] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.051 | [1.051, 1.051] | same |
| class Q1_trace_open | 0.697 | [0.62, 0.759] | better |
| class Q10_sequence | 0.921 | [0.858, 0.981] | better |
| class Q11_window | 0.61 | [0.529, 0.708] | better |
| class Q12_structure | 0.74 | [0.59, 1.317] | same |
| class Q13_conjunction | 0.98 | [0.937, 1.015] | same |
| class Q14_chain | 0.737 | [0.689, 0.803] | better |
| class Q15_compare | 0.923 | [0.831, 1.051] | same |
| class Q16_pattern | 0.939 | [0.853, 1.033] | same |
| class Q17_trend | 1.027 | [0.965, 1.181] | same |
| class Q2_call_input | 0.75 | [0.686, 0.774] | better |
| class Q3_filter | 1.286 | [1.11, 1.375] | worse |
| class Q4_text_search | 0.916 | [0.859, 0.951] | better |
| class Q5_retry_chain | 0.457 | [0.391, 0.515] | better |
| class Q6_cohort | 1.193 | [0.969, 1.525] | same |
| class Q7_reconstruct | 0.771 | [0.748, 0.804] | better |
| class Q8_exact | 1.001 | [0.995, 1.091] | same |
| class Q9_range | 1.009 | [0.971, 1.081] | same |
