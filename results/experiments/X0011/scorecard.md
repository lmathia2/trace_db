# X0011: Run look-up hint: one round trip

Does fetching steps, records and strings in one round trip cut look-up time?

Parent: X0009

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 11 | 12 | 0.25644999999999996 | 0.4473 | 105.1057 | 257900 | 145.91 | 137.8 | 51.6 | 11.67 |

**main against X0009** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.955 | [0.938, 0.964] | better |
| time_lookup | 0.939 | [0.921, 0.947] | better |
| time_scan | 0.979 | [0.95, 0.999] | better |
| p95_time | 0.97 | [0.912, 1.025] | same |
| p50_time | 0.961 | [0.924, 1.034] | same |
| over5 | 0.0 | [-1.0, 0.0] | same |
| gb_read | 1.002 | [0.998, 1.011] | same |
| requests | 1.007 | [0.987, 1.045] | same |
| store_gb | 1.003 | [1.003, 1.003] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 0.985 | [0.985, 0.985] | same |
| class Q1_trace_open | 0.967 | [0.944, 0.972] | better |
| class Q10_sequence | 0.824 | [0.728, 0.935] | better |
| class Q11_window | 0.89 | [0.841, 0.934] | better |
| class Q12_structure | 1.092 | [0.829, 1.742] | same |
| class Q13_conjunction | 0.893 | [0.645, 0.996] | better |
| class Q14_chain | 0.961 | [0.818, 1.042] | same |
| class Q15_compare | 0.731 | [0.546, 0.818] | better |
| class Q16_pattern | 0.965 | [0.942, 0.998] | better |
| class Q17_trend | 1.004 | [0.558, 1.135] | same |
| class Q2_call_input | 0.947 | [0.933, 0.965] | better |
| class Q3_filter | 0.97 | [0.879, 1.021] | same |
| class Q4_text_search | 1.006 | [0.961, 1.062] | same |
| class Q5_retry_chain | 1.068 | [1.035, 1.096] | same |
| class Q6_cohort | 0.999 | [0.928, 1.091] | same |
| class Q7_reconstruct | 0.905 | [0.867, 0.926] | better |
| class Q8_exact | 0.999 | [0.971, 1.065] | same |
| class Q9_range | 0.987 | [0.926, 1.049] | same |
