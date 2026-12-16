# X0035: Look-up CPU floor: run reads decode only the steps columns the query names (projection), and Q2 starts its text fetch with its steps

Run reads decode the whole 54-59k-row steps row group with SELECT * (resource-attribute maps are 58% of its uncompressed bytes) to return 8-280 rows: Q1 is 14 ms of pure CPU (0 requests in the counted run), Q2 spends 14 ms before its first request. Do projected run reads plus an eager Q2 text fetch take time_all to <= 0.80 for the whole interval (decisive KEEP), which also clears the R006 stop bar (<= 0.90)?

Parent: X0028

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.1485 | 0.3338 | 44.1365 | 156078 | 128.0 | 137.82 | 51.6 | 10.45 |

**main against X0028** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.787 | [0.767, 0.823] | better |
| time_lookup | 0.698 | [0.676, 0.738] | better |
| time_scan | 0.937 | [0.895, 0.998] | better |
| p95_time | 0.819 | [0.739, 0.975] | better |
| p50_time | 0.742 | [0.66, 0.792] | better |
| over5 | 0.0 | [0.0, 2.0] | same |
| gb_read | 0.992 | [0.967, 1.015] | same |
| requests | 0.971 | [0.935, 1.006] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 0.916 | [0.916, 0.916] | same |
| class Q1_trace_open | 0.524 | [0.49, 0.573] | better |
| class Q10_sequence | 0.926 | [0.74, 1.266] | same |
| class Q11_window | 1.091 | [0.871, 1.406] | same |
| class Q12_structure | 0.955 | [0.37, 1.044] | same |
| class Q13_conjunction | 0.981 | [0.909, 1.015] | same |
| class Q14_chain | 0.805 | [0.767, 0.854] | better |
| class Q15_compare | 0.957 | [0.815, 1.034] | same |
| class Q16_pattern | 0.969 | [0.893, 1.028] | same |
| class Q17_trend | 1.039 | [0.955, 1.123] | same |
| class Q2_call_input | 0.656 | [0.63, 0.685] | better |
| class Q3_filter | 0.988 | [0.973, 1.248] | same |
| class Q4_text_search | 1.07 | [0.878, 1.275] | same |
| class Q5_retry_chain | 0.848 | [0.788, 0.898] | better |
| class Q6_cohort | 0.997 | [0.945, 4.621] | same |
| class Q7_reconstruct | 0.983 | [0.966, 1.033] | same |
| class Q8_exact | 0.967 | [0.917, 0.99] | better |
| class Q9_range | 0.992 | [0.964, 1.019] | same |
