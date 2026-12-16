# X0052: Leave-one-out: steps_projection off

Final design with steps_projection off.

Parent: X0049

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.13715 | 0.2695 | 46.244 | 164512 | 128.44 | 137.82 | 51.6 | 9.71 |

**main against X0049** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 1.245 | [1.199, 1.291] | worse |
| time_lookup | 1.402 | [1.333, 1.474] | worse |
| time_scan | 1.051 | [1.007, 1.093] | same |
| p95_time | 1.068 | [0.973, 1.184] | same |
| p50_time | 1.376 | [1.315, 1.539] | worse |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 1.0 | [0.999, 1.004] | same |
| requests | 1.006 | [1.0, 1.018] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.046 | [1.046, 1.046] | same |
| class Q1_trace_open | 2.411 | [2.232, 2.595] | worse |
| class Q10_sequence | 0.937 | [0.902, 0.975] | better |
| class Q11_window | 0.949 | [0.733, 1.192] | same |
| class Q12_structure | 0.972 | [0.91, 1.01] | same |
| class Q13_conjunction | 0.939 | [0.859, 0.994] | better |
| class Q14_chain | 1.29 | [1.205, 1.377] | worse |
| class Q15_compare | 0.734 | [0.693, 0.805] | better |
| class Q16_pattern | 0.95 | [0.933, 0.994] | better |
| class Q17_trend | 1.217 | [0.992, 1.745] | same |
| class Q2_call_input | 1.119 | [1.069, 1.163] | worse |
| class Q3_filter | 0.979 | [0.963, 1.003] | same |
| class Q4_text_search | 0.97 | [0.835, 1.152] | same |
| class Q5_retry_chain | 1.206 | [1.16, 1.252] | minor |
| class Q6_cohort | 0.952 | [0.864, 1.006] | same |
| class Q7_reconstruct | 0.987 | [0.985, 0.991] | better |
| class Q8_exact | 0.989 | [0.972, 1.004] | same |
| class Q9_range | 0.982 | [0.963, 1.036] | same |
