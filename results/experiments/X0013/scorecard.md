# X0013: Combination with the low-memory text path

Does X0012 keep its time gains at pool 16 / 64 requests, within the peak tolerance?

Parent: X0011

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.27985 | 0.489 | 99.7679 | 238046 | 139.6 | 137.8 | 51.6 | 12.95 |

**main against X0011** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 1.054 | [1.036, 1.057] | same |
| time_lookup | 1.055 | [1.038, 1.058] | same |
| time_scan | 1.053 | [1.024, 1.064] | same |
| p95_time | 1.093 | [0.984, 1.095] | same |
| p50_time | 1.032 | [1.006, 1.085] | same |
| over5 | 0.0 | [0.0, 2.0] | same |
| gb_read | 0.957 | [0.921, 0.979] | better |
| requests | 0.923 | [0.87, 0.957] | better |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.11 | [1.11, 1.11] | worse |
| class Q1_trace_open | 1.086 | [1.063, 1.098] | worse |
| class Q10_sequence | 0.956 | [0.871, 0.999] | better |
| class Q11_window | 1.042 | [1.008, 1.051] | same |
| class Q12_structure | 0.997 | [0.931, 1.376] | same |
| class Q13_conjunction | 1.025 | [0.985, 1.425] | same |
| class Q14_chain | 1.047 | [0.982, 1.076] | same |
| class Q15_compare | 0.989 | [0.952, 1.037] | same |
| class Q16_pattern | 0.921 | [0.886, 0.965] | better |
| class Q17_trend | 1.009 | [0.905, 1.742] | same |
| class Q2_call_input | 1.05 | [1.025, 1.054] | same |
| class Q3_filter | 1.201 | [1.103, 1.27] | worse |
| class Q4_text_search | 0.847 | [0.65, 1.049] | same |
| class Q5_retry_chain | 1.044 | [1.009, 1.054] | same |
| class Q6_cohort | 1.047 | [0.93, 1.146] | same |
| class Q7_reconstruct | 1.03 | [1.009, 1.038] | same |
| class Q8_exact | 1.099 | [1.029, 1.144] | same |
| class Q9_range | 1.018 | [0.965, 1.067] | same |
