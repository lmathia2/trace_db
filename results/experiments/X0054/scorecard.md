# X0054: Leave-one-out: pipeline off

Final design with the text I/O pipeline off.

Parent: X0049

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.08424999999999999 | 0.2502 | 80.2538 | 270175 | 147.17 | 137.82 | 51.6 | 12.76 |

**main against X0049** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.982 | [0.974, 0.99] | better |
| time_lookup | 0.975 | [0.972, 0.981] | better |
| time_scan | 0.991 | [0.973, 1.009] | same |
| p95_time | 0.992 | [0.949, 1.083] | same |
| p50_time | 0.97 | [0.958, 1.012] | same |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 1.146 | [1.092, 1.215] | worse |
| requests | 1.652 | [1.436, 1.956] | worse |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.375 | [1.375, 1.375] | worse |
| class Q1_trace_open | 0.998 | [0.987, 1.007] | same |
| class Q10_sequence | 1.053 | [0.987, 1.165] | same |
| class Q11_window | 0.97 | [0.966, 0.98] | better |
| class Q12_structure | 0.98 | [0.914, 1.056] | same |
| class Q13_conjunction | 0.954 | [0.871, 1.013] | same |
| class Q14_chain | 1.11 | [1.056, 1.152] | worse |
| class Q15_compare | 0.734 | [0.682, 0.81] | better |
| class Q16_pattern | 1.62 | [1.58, 1.665] | worse |
| class Q17_trend | 1.172 | [0.932, 1.635] | same |
| class Q2_call_input | 0.967 | [0.966, 0.974] | better |
| class Q3_filter | 0.976 | [0.959, 0.991] | better |
| class Q4_text_search | 1.564 | [1.219, 1.933] | worse |
| class Q5_retry_chain | 0.992 | [0.971, 1.019] | same |
| class Q6_cohort | 0.956 | [0.915, 0.998] | better |
| class Q7_reconstruct | 0.96 | [0.959, 0.963] | better |
| class Q8_exact | 0.938 | [0.879, 0.986] | better |
| class Q9_range | 0.972 | [0.948, 0.999] | better |
