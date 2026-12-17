# X0082: Shared local read-through disk cache for the store's small structures (cold-client evaluation)

For a client that starts fresh processes, does a bounded on-disk cache shared by reader processes (small objects keyed by key+ETag, and the run locator built once as a DuckDB file) cut start-up and first-run time against main HEAD without the cache, with 587/587 right?

Parent: X0049

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.08574999999999999 | 0.2432 | 44.523 | 148422 | 126.77 | 137.82 | 51.6 | 9.84 |

**main against X0049** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.912 | [0.88, 0.941] | better |
| time_lookup | 0.993 | [0.986, 1.001] | same |
| time_scan | 0.808 | [0.739, 0.869] | better |
| p95_time | 0.964 | [0.852, 0.985] | better |
| p50_time | 0.882 | [0.766, 0.978] | better |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 0.987 | [0.97, 0.999] | better |
| requests | 0.908 | [0.813, 1.011] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.06 | [1.06, 1.06] | same |
| class Q1_trace_open | 1.029 | [1.011, 1.049] | same |
| class Q10_sequence | 0.831 | [0.577, 0.993] | better |
| class Q11_window | 1.012 | [0.994, 1.039] | same |
| class Q12_structure | 0.99 | [0.749, 1.168] | same |
| class Q13_conjunction | 0.917 | [0.86, 0.996] | better |
| class Q14_chain | 0.972 | [0.963, 0.978] | better |
| class Q15_compare | 0.831 | [0.76, 0.904] | better |
| class Q16_pattern | 0.881 | [0.843, 0.959] | better |
| class Q17_trend | 0.308 | [0.127, 0.882] | better |
| class Q2_call_input | 0.972 | [0.969, 0.975] | better |
| class Q3_filter | 0.497 | [0.324, 0.737] | better |
| class Q4_text_search | 0.963 | [0.824, 1.028] | same |
| class Q5_retry_chain | 1.011 | [0.988, 1.023] | same |
| class Q6_cohort | 0.515 | [0.089, 0.984] | better |
| class Q7_reconstruct | 0.977 | [0.974, 0.98] | better |
| class Q8_exact | 0.49 | [0.359, 0.651] | better |
| class Q9_range | 0.64 | [0.332, 0.98] | better |
