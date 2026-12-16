# X0053: Leave-one-out: eager_input off

Final design with eager_input off.

Parent: X0049

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.0862 | 0.2713 | 46.1981 | 164688 | 128.41 | 137.82 | 51.6 | 9.54 |

**main against X0049** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 1.055 | [1.039, 1.07] | same |
| time_lookup | 1.117 | [1.093, 1.14] | worse |
| time_scan | 0.972 | [0.958, 0.98] | better |
| p95_time | 1.075 | [0.966, 1.234] | same |
| p50_time | 1.0 | [0.972, 1.032] | same |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 1.0 | [0.999, 1.002] | same |
| requests | 1.007 | [0.997, 1.025] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.028 | [1.028, 1.028] | same |
| class Q1_trace_open | 0.995 | [0.984, 1.001] | same |
| class Q10_sequence | 0.953 | [0.917, 0.985] | better |
| class Q11_window | 0.991 | [0.984, 0.996] | better |
| class Q12_structure | 0.957 | [0.9, 0.99] | better |
| class Q13_conjunction | 0.94 | [0.853, 1.031] | same |
| class Q14_chain | 0.986 | [0.978, 0.995] | better |
| class Q15_compare | 0.752 | [0.691, 0.821] | better |
| class Q16_pattern | 0.948 | [0.939, 1.002] | same |
| class Q17_trend | 1.201 | [0.958, 1.732] | same |
| class Q2_call_input | 1.474 | [1.432, 1.517] | worse |
| class Q3_filter | 0.979 | [0.965, 0.992] | better |
| class Q4_text_search | 1.066 | [0.892, 1.257] | same |
| class Q5_retry_chain | 0.979 | [0.961, 0.991] | better |
| class Q6_cohort | 0.93 | [0.806, 0.999] | better |
| class Q7_reconstruct | 0.985 | [0.982, 0.989] | better |
| class Q8_exact | 0.98 | [0.963, 0.997] | better |
| class Q9_range | 0.98 | [0.954, 0.998] | better |
