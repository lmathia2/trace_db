# X0051: A/A calibration 2: X0043's code and spec, repeated

As X0050.

Parent: X0043

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.08495 | 0.2417 | 46.8884 | 152133 | 127.48 | 137.82 | 51.6 | 10.52 |

**main against X0043** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.995 | [0.99, 0.998] | better |
| time_lookup | 0.997 | [0.994, 1.001] | same |
| time_scan | 0.992 | [0.982, 0.997] | better |
| p95_time | 0.968 | [0.91, 1.006] | same |
| p50_time | 0.989 | [0.975, 1.013] | same |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 1.002 | [1.0, 1.008] | same |
| requests | 0.993 | [0.977, 1.002] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 0.951 | [0.951, 0.951] | same |
| class Q1_trace_open | 1.003 | [0.999, 1.016] | same |
| class Q10_sequence | 0.991 | [0.882, 1.02] | same |
| class Q11_window | 0.997 | [0.988, 1.004] | same |
| class Q12_structure | 0.986 | [0.937, 1.075] | same |
| class Q13_conjunction | 0.955 | [0.905, 1.013] | same |
| class Q14_chain | 1.001 | [0.99, 1.008] | same |
| class Q15_compare | 0.959 | [0.843, 1.014] | same |
| class Q16_pattern | 1.01 | [0.953, 1.065] | same |
| class Q17_trend | 0.821 | [0.546, 1.18] | same |
| class Q2_call_input | 0.993 | [0.99, 0.997] | better |
| class Q3_filter | 0.996 | [0.981, 1.008] | same |
| class Q4_text_search | 0.982 | [0.957, 1.013] | same |
| class Q5_retry_chain | 1.001 | [0.995, 1.007] | same |
| class Q6_cohort | 0.973 | [0.893, 1.018] | same |
| class Q7_reconstruct | 0.994 | [0.987, 0.996] | better |
| class Q8_exact | 0.995 | [0.961, 1.007] | same |
| class Q9_range | 0.986 | [0.95, 1.031] | same |
