# X0012: Combination: skip zones + text path

Do X0009's shard skipping and X0010's text path add up?

Parent: X0009

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.259975 | 0.4565 | 61.22825 | 249012.0 | 141.95 | 137.36 | 51.6 | 13.28 |

**main against X0009** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.961 | [0.95, 0.972] | better |
| time_lookup | 0.981 | [0.969, 0.984] | better |
| time_scan | 0.933 | [0.913, 0.963] | better |
| p95_time | 0.99 | [0.911, 1.033] | same |
| p50_time | 0.982 | [0.933, 1.017] | same |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 0.975 | [0.936, 1.0] | better |
| requests | 0.973 | [0.938, 0.999] | better |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.121 | [1.121, 1.121] | worse |
| class Q1_trace_open | 0.979 | [0.96, 0.988] | better |
| class Q10_sequence | 0.798 | [0.698, 0.95] | better |
| class Q11_window | 0.981 | [0.962, 1.007] | same |
| class Q12_structure | 1.029 | [0.835, 1.468] | same |
| class Q13_conjunction | 0.818 | [0.645, 1.368] | same |
| class Q14_chain | 1.009 | [0.932, 1.054] | same |
| class Q15_compare | 0.77 | [0.579, 0.903] | better |
| class Q16_pattern | 0.545 | [0.52, 0.648] | better |
| class Q17_trend | 1.041 | [0.704, 1.439] | same |
| class Q2_call_input | 0.975 | [0.962, 0.981] | better |
| class Q3_filter | 0.951 | [0.849, 0.991] | better |
| class Q4_text_search | 0.581 | [0.502, 0.71] | better |
| class Q5_retry_chain | 0.957 | [0.943, 0.997] | better |
| class Q6_cohort | 0.962 | [0.896, 1.074] | same |
| class Q7_reconstruct | 0.989 | [0.969, 0.995] | better |
| class Q8_exact | 0.957 | [0.861, 1.089] | same |
| class Q9_range | 0.995 | [0.939, 1.064] | same |
