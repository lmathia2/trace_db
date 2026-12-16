# X0055: Leave-one-out: run hint tables off (runloc false)

Final design with runloc off: look-up through the baseline runs table and the older rungroups hints.

Parent: X0049

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.15465 | 0.2965 | 43.5505 | 148667 | 126.8 | 137.82 | 51.6 | 9.42 |

**main against X0049** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 1.559 | [1.502, 1.627] | worse |
| time_lookup | 1.766 | [1.691, 1.856] | worse |
| time_scan | 1.303 | [1.233, 1.383] | worse |
| p95_time | 1.175 | [0.977, 1.245] | same |
| p50_time | 1.474 | [1.406, 1.586] | worse |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 0.988 | [0.973, 0.999] | better |
| requests | 0.909 | [0.825, 1.016] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.015 | [1.015, 1.015] | same |
| class Q1_trace_open | 2.353 | [2.127, 2.629] | worse |
| class Q10_sequence | 0.925 | [0.896, 0.961] | better |
| class Q11_window | 1.71 | [1.532, 1.98] | worse |
| class Q12_structure | 1.059 | [0.964, 1.128] | same |
| class Q13_conjunction | 0.927 | [0.855, 0.985] | better |
| class Q14_chain | 1.375 | [1.317, 1.492] | worse |
| class Q15_compare | 0.727 | [0.678, 0.786] | better |
| class Q16_pattern | 0.862 | [0.827, 0.953] | better |
| class Q17_trend | 0.62 | [0.272, 0.989] | better |
| class Q2_call_input | 1.56 | [1.488, 1.641] | worse |
| class Q3_filter | 0.965 | [0.949, 0.977] | better |
| class Q4_text_search | 0.959 | [0.827, 1.113] | same |
| class Q5_retry_chain | 1.752 | [1.581, 1.936] | worse |
| class Q6_cohort | 0.92 | [0.808, 0.996] | better |
| class Q7_reconstruct | 1.474 | [1.406, 1.549] | worse |
| class Q8_exact | 0.952 | [0.938, 0.965] | better |
| class Q9_range | 0.969 | [0.949, 0.992] | better |
