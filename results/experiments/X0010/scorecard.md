# X0010: Text path: more requests in flight, error-text table, zstd 12

Does a wider, single-pass text reader cut the over-5 s queries?

Parent: X0003

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.26155 | 0.473 | 63.5133 | 245531 | 141.3 | 137.2 | 51.6 | 13.42 |

**main against X0003** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.972 | [0.959, 0.984] | better |
| time_lookup | 1.003 | [0.995, 1.009] | same |
| time_scan | 0.93 | [0.903, 0.954] | better |
| p95_time | 1.011 | [0.918, 1.15] | same |
| p50_time | 1.007 | [0.915, 1.019] | same |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 0.97 | [0.908, 1.0] | same |
| requests | 0.87 | [0.642, 1.009] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.129 | [1.129, 1.129] | worse |
| class Q1_trace_open | 1.014 | [1.007, 1.033] | same |
| class Q10_sequence | 0.873 | [0.733, 0.939] | better |
| class Q11_window | 0.989 | [0.964, 1.013] | same |
| class Q12_structure | 0.815 | [0.704, 0.997] | better |
| class Q13_conjunction | 0.85 | [0.668, 1.027] | same |
| class Q14_chain | 0.974 | [0.885, 1.021] | same |
| class Q15_compare | 0.776 | [0.626, 0.902] | better |
| class Q16_pattern | 0.592 | [0.525, 0.77] | better |
| class Q17_trend | 0.956 | [0.683, 9.001] | same |
| class Q2_call_input | 1.003 | [0.99, 1.018] | same |
| class Q3_filter | 0.94 | [0.903, 0.982] | better |
| class Q4_text_search | 0.505 | [0.332, 0.684] | better |
| class Q5_retry_chain | 0.99 | [0.954, 0.994] | better |
| class Q6_cohort | 1.004 | [0.929, 1.168] | same |
| class Q7_reconstruct | 0.991 | [0.972, 0.995] | better |
| class Q8_exact | 0.818 | [0.717, 0.907] | better |
| class Q9_range | 0.964 | [0.889, 1.138] | same |
