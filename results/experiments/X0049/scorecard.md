# X0049: Final design (X0043 + X0046b), full suite

Full scorecard of the merged design; reference for the leave-one-out ablations.

Parent: X0043

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.08829999999999999 | 0.2523 | 49.1095 | 163507 | 128.39 | 137.82 | 51.6 | 9.28 |

**main against X0043** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 1.034 | [1.027, 1.039] | same |
| time_lookup | 1.034 | [1.027, 1.041] | same |
| time_scan | 1.033 | [1.021, 1.043] | same |
| p95_time | 1.01 | [0.94, 1.037] | same |
| p50_time | 1.009 | [0.995, 1.043] | same |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 1.009 | [1.0, 1.017] | same |
| requests | 1.067 | [0.982, 1.135] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 0.839 | [0.839, 0.839] | better |
| class Q1_trace_open | 1.069 | [1.053, 1.085] | minor |
| class Q10_sequence | 1.044 | [0.927, 1.076] | same |
| class Q11_window | 1.016 | [1.006, 1.024] | same |
| class Q12_structure | 1.019 | [0.968, 1.1] | same |
| class Q13_conjunction | 1.037 | [0.984, 1.123] | same |
| class Q14_chain | 1.011 | [0.996, 1.023] | same |
| class Q15_compare | 1.337 | [1.162, 1.44] | minor |
| class Q16_pattern | 1.118 | [1.037, 1.198] | same |
| class Q17_trend | 0.835 | [0.579, 1.056] | same |
| class Q2_call_input | 1.015 | [1.011, 1.019] | same |
| class Q3_filter | 1.013 | [0.997, 1.029] | same |
| class Q4_text_search | 1.017 | [0.986, 1.249] | same |
| class Q5_retry_chain | 1.035 | [1.027, 1.057] | same |
| class Q6_cohort | 1.044 | [0.963, 1.164] | same |
| class Q7_reconstruct | 1.017 | [1.01, 1.019] | same |
| class Q8_exact | 1.011 | [0.978, 1.024] | same |
| class Q9_range | 1.006 | [0.965, 1.059] | same |
