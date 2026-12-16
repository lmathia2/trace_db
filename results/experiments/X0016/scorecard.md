# X0016: Combination: text I/O pipeline + look-up CPU diet

Do X0014 (with X0017) and X0015, which touch disjoint code and queries, together beat X0011 on a majority of headline metrics?

Parent: X0014

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 11.0 | 11 | 11 | 0.2375 | 0.4224 | 31.499 | 157568 | 128.47 | 137.82 | 51.6 | 10.58 |

**main against X0014** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.743 | [0.702, 0.759] | better |
| time_lookup | 0.756 | [0.712, 0.774] | better |
| time_scan | 0.724 | [0.66, 0.772] | better |
| p95_time | 0.943 | [0.888, 1.0] | same |
| p50_time | 0.794 | [0.749, 0.888] | better |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 1.006 | [0.995, 1.016] | same |
| requests | 1.048 | [1.001, 1.087] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.009 | [1.009, 1.009] | same |
| class Q1_trace_open | 0.692 | [0.611, 0.742] | better |
| class Q10_sequence | 0.877 | [0.815, 0.947] | better |
| class Q11_window | 0.666 | [0.56, 0.765] | better |
| class Q12_structure | 0.957 | [0.611, 2.299] | same |
| class Q13_conjunction | 0.979 | [0.946, 1.032] | same |
| class Q14_chain | 0.816 | [0.742, 0.856] | better |
| class Q15_compare | 0.886 | [0.797, 0.959] | better |
| class Q16_pattern | 0.931 | [0.847, 1.025] | same |
| class Q17_trend | 1.051 | [0.986, 1.223] | same |
| class Q2_call_input | 0.761 | [0.689, 0.78] | better |
| class Q3_filter | 1.259 | [1.071, 1.313] | worse |
| class Q4_text_search | 0.936 | [0.885, 1.019] | same |
| class Q5_retry_chain | 0.46 | [0.395, 0.525] | better |
| class Q6_cohort | 1.211 | [1.01, 1.565] | same |
| class Q7_reconstruct | 0.822 | [0.784, 0.854] | better |
| class Q8_exact | 1.141 | [1.074, 1.208] | worse |
| class Q9_range | 1.066 | [1.007, 1.125] | same |
