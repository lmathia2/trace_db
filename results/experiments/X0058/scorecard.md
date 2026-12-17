# X0058: X0044 record-level text index, full suite (evaluation)

Full suite of X0044 against X0043.

Parent: X0043

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 11 | 12 | 0.08424999999999999 | 0.2452 | 44.1418 | 148255 | 126.57 | 139.4 | 53.18 | 11.12 |

**main against X0043** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.987 | [0.978, 0.996] | better |
| time_lookup | 0.986 | [0.982, 0.989] | better |
| time_scan | 0.988 | [0.966, 1.011] | same |
| p95_time | 0.982 | [0.897, 1.038] | same |
| p50_time | 0.985 | [0.964, 1.004] | same |
| over5 | 0.0 | [-3.0, 2.0] | same |
| gb_read | 0.994 | [0.982, 1.005] | same |
| requests | 0.968 | [0.942, 0.994] | better |
| store_gb | 1.011 | [1.011, 1.011] | traded |
| index_gb | 1.031 | [1.031, 1.031] | traded |
| peak_gb | 1.005 | [1.005, 1.005] | same |
| class Q1_trace_open | 0.991 | [0.985, 0.998] | better |
| class Q10_sequence | 0.981 | [0.858, 1.022] | same |
| class Q11_window | 0.984 | [0.972, 0.989] | better |
| class Q12_structure | 0.967 | [0.915, 1.031] | same |
| class Q13_conjunction | 0.782 | [0.61, 1.031] | same |
| class Q14_chain | 0.991 | [0.967, 0.999] | better |
| class Q15_compare | 0.982 | [0.861, 1.073] | same |
| class Q16_pattern | 0.949 | [0.932, 1.002] | same |
| class Q17_trend | 0.808 | [0.572, 1.123] | same |
| class Q2_call_input | 0.987 | [0.982, 0.989] | better |
| class Q3_filter | 0.987 | [0.973, 1.01] | same |
| class Q4_text_search | 0.897 | [0.822, 0.966] | better |
| class Q5_retry_chain | 0.986 | [0.979, 0.991] | better |
| class Q6_cohort | 0.982 | [0.918, 1.029] | same |
| class Q7_reconstruct | 0.981 | [0.974, 0.984] | better |
| class Q8_exact | 1.169 | [0.965, 1.625] | same |
| class Q9_range | 0.971 | [0.917, 1.009] | same |
