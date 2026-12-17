# X0056: Baseline store + footer/file-size prewarm

Baseline indexed reader (X0033) with steps_prewarm.

Parent: X0033

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 14.0 | 14 | 14 | 0.23435 | 0.4272 | 138.1956 | 417443 | 195.23 | 182.4 | 60.6 | 12.8 |

**main against X0033** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.795 | [0.739, 0.824] | better |
| time_lookup | 0.827 | [0.792, 0.827] | better |
| time_scan | 0.75 | [0.651, 0.846] | better |
| p95_time | 0.557 | [0.28, 0.823] | better |
| p50_time | 0.819 | [0.774, 0.831] | better |
| over5 | -4.0 | [-8.0, 0.0] | same |
| gb_read | 0.921 | [0.756, 0.982] | better |
| requests | 0.78 | [0.531, 0.897] | better |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.018 | [1.018, 1.018] | same |
| class Q1_trace_open | 0.799 | [0.722, 0.797] | better |
| class Q10_sequence | 0.26 | [0.152, 0.476] | better |
| class Q11_window | 1.053 | [0.961, 1.126] | same |
| class Q12_structure | 0.002 | [0.001, 0.02] | better |
| class Q13_conjunction | 0.071 | [0.005, 0.976] | better |
| class Q14_chain | 1.016 | [0.985, 1.034] | same |
| class Q15_compare | 0.861 | [0.764, 0.923] | better |
| class Q16_pattern | 0.977 | [0.949, 1.0] | better |
| class Q17_trend | 1.08 | [0.982, 1.387] | same |
| class Q2_call_input | 0.842 | [0.821, 0.861] | better |
| class Q3_filter | 0.956 | [0.906, 1.014] | same |
| class Q4_text_search | 0.918 | [0.825, 0.998] | better |
| class Q5_retry_chain | 0.849 | [0.814, 0.875] | better |
| class Q6_cohort | 0.997 | [0.913, 1.044] | same |
| class Q7_reconstruct | 0.845 | [0.814, 0.856] | better |
| class Q8_exact | 0.927 | [0.733, 1.046] | same |
| class Q9_range | 1.005 | [0.967, 1.057] | same |
