# X0057: Baseline store + prewarm + projected run reads

As X0056 plus steps_projection.

Parent: X0033

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 14.0 | 14 | 14 | 0.1946 | 0.3869 | 136.9115 | 416127 | 195.02 | 182.4 | 60.6 | 12.01 |

**main against X0033** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.669 | [0.623, 0.698] | better |
| time_lookup | 0.646 | [0.608, 0.66] | better |
| time_scan | 0.703 | [0.608, 0.792] | better |
| p95_time | 0.505 | [0.276, 0.755] | better |
| p50_time | 0.694 | [0.65, 0.721] | better |
| over5 | -4.0 | [-8.0, 0.0] | same |
| gb_read | 0.92 | [0.755, 0.981] | better |
| requests | 0.777 | [0.531, 0.894] | better |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 0.955 | [0.955, 0.955] | same |
| class Q1_trace_open | 0.46 | [0.406, 0.475] | better |
| class Q10_sequence | 0.255 | [0.148, 0.466] | better |
| class Q11_window | 1.097 | [0.932, 1.299] | same |
| class Q12_structure | 0.002 | [0.001, 0.02] | better |
| class Q13_conjunction | 0.071 | [0.005, 0.971] | better |
| class Q14_chain | 0.892 | [0.832, 0.958] | better |
| class Q15_compare | 0.869 | [0.777, 0.976] | better |
| class Q16_pattern | 0.966 | [0.937, 0.99] | better |
| class Q17_trend | 1.151 | [1.004, 1.452] | same |
| class Q2_call_input | 0.724 | [0.707, 0.748] | better |
| class Q3_filter | 0.968 | [0.915, 1.025] | same |
| class Q4_text_search | 0.913 | [0.825, 0.992] | better |
| class Q5_retry_chain | 0.708 | [0.679, 0.732] | better |
| class Q6_cohort | 0.988 | [0.889, 1.037] | same |
| class Q7_reconstruct | 0.822 | [0.796, 0.837] | better |
| class Q8_exact | 0.926 | [0.738, 1.042] | same |
| class Q9_range | 0.994 | [0.945, 1.068] | same |
