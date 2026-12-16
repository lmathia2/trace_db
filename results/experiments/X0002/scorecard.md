# X0002: Unnested JSON strings, one merged word index per batch

Does the unnested store (127 GB) beat the baseline on the v4 scorecard from S3?

Parent: X0001

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 17.0 | 17 | 17 | 0.28575 | 0.7948 | 108.1124 | 403413.0 | 195.36 | 126.96 | 41.32 | 11.74 |

**main against X0001** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 1.065 | [1.026, 1.094] | same |
| time_lookup | 1.121 | [1.075, 1.132] | traded |
| time_scan | 0.99 | [0.932, 1.068] | same |
| p95_time | 0.912 | [0.479, 1.294] | same |
| p50_time | 1.078 | [1.037, 1.106] | same |
| over5 | -1.0 | [-5.0, 4.0] | same |
| gb_read | 0.924 | [0.756, 1.298] | same |
| requests | 0.769 | [0.664, 0.981] | better |
| store_gb | 0.696 | [0.696, 0.696] | better |
| index_gb | 0.682 | [0.682, 0.682] | better |
| peak_gb | 0.883 | [0.883, 0.883] | better |
| class Q1_trace_open | 0.991 | [0.904, 0.995] | better |
| class Q10_sequence | 1.057 | [0.792, 2.029] | same |
| class Q11_window | 1.234 | [1.05, 1.348] | same |
| class Q12_structure | 0.965 | [0.879, 1.243] | same |
| class Q13_conjunction | 1.109 | [0.588, 1.833] | same |
| class Q14_chain | 1.239 | [1.199, 2.368] | traded |
| class Q15_compare | 0.947 | [0.817, 1.424] | same |
| class Q16_pattern | 0.959 | [0.726, 1.114] | same |
| class Q17_trend | 0.875 | [0.704, 1.312] | same |
| class Q2_call_input | 1.193 | [1.175, 1.211] | traded |
| class Q3_filter | 0.97 | [0.735, 1.379] | same |
| class Q4_text_search | 0.744 | [0.616, 0.893] | better |
| class Q5_retry_chain | 0.989 | [0.911, 1.002] | same |
| class Q6_cohort | 1.018 | [0.812, 1.143] | same |
| class Q7_reconstruct | 1.201 | [1.146, 1.231] | traded |
| class Q8_exact | 0.683 | [0.45, 1.034] | same |
| class Q9_range | 0.871 | [0.739, 1.34] | same |
