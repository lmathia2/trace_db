# X0050: A/A calibration 1: X0043's code and spec, repeated

Same code and spec as X0043: how often does the decision rule call it better or worse?

Parent: X0043

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.08524999999999999 | 0.2461 | 47.1048 | 153059 | 127.15 | 137.82 | 51.6 | 11.19 |

**main against X0043** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.982 | [0.98, 0.989] | better |
| time_lookup | 0.977 | [0.976, 0.983] | better |
| time_scan | 0.989 | [0.981, 1.001] | same |
| p95_time | 0.986 | [0.907, 1.011] | same |
| p50_time | 0.964 | [0.956, 1.002] | same |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 0.999 | [0.994, 1.0] | same |
| requests | 0.999 | [0.993, 1.002] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.012 | [1.012, 1.012] | same |
| class Q1_trace_open | 0.977 | [0.972, 0.988] | better |
| class Q10_sequence | 1.018 | [0.905, 1.042] | same |
| class Q11_window | 0.97 | [0.961, 0.977] | better |
| class Q12_structure | 0.994 | [0.955, 1.054] | same |
| class Q13_conjunction | 0.96 | [0.919, 1.043] | same |
| class Q14_chain | 0.967 | [0.956, 0.978] | better |
| class Q15_compare | 1.045 | [0.912, 1.132] | same |
| class Q16_pattern | 1.011 | [0.994, 1.07] | same |
| class Q17_trend | 0.802 | [0.567, 1.155] | same |
| class Q2_call_input | 0.974 | [0.972, 0.986] | better |
| class Q3_filter | 1.005 | [0.983, 1.061] | same |
| class Q4_text_search | 0.982 | [0.96, 1.065] | same |
| class Q5_retry_chain | 0.994 | [0.99, 1.008] | same |
| class Q6_cohort | 0.991 | [0.93, 1.06] | same |
| class Q7_reconstruct | 0.979 | [0.976, 0.986] | better |
| class Q8_exact | 0.978 | [0.952, 0.996] | better |
| class Q9_range | 0.988 | [0.949, 1.031] | same |
