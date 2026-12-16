# X0003: Unnested + tool-span edges + one-round-trip run reads + shard term lists on S3 (first KEEP attempt)

With its three known gaps closed, does the unnested store beat the indexed baseline on more than half of the headline metrics with no class worse?

Parent: X0002

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.25875 | 0.4679 | 106.0434 | 282139.0 | 145.72 | 137.2 | 51.6 | 11.89 |

Requests and GB read: counts from arm counts (its proxy was used by this experiment alone); times are from the main arm.

**main against X0002** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.835 | [0.777, 0.868] | better |
| time_lookup | 0.879 | [0.865, 0.898] | better |
| time_scan | 0.775 | [0.648, 0.844] | better |
| p95_time | 0.589 | [0.272, 0.914] | better |
| p50_time | 0.914 | [0.878, 0.934] | better |
| over5 | -5.0 | [-12.0, -2.0] | better |
| gb_read | 0.746 | [0.437, 0.909] | better |
| requests | 0.699 | [0.406, 0.869] | better |
| store_gb | 1.081 | [1.081, 1.081] | traded |
| index_gb | 1.249 | [1.249, 1.249] | traded |
| peak_gb | 1.013 | [1.013, 1.013] | same |
| class Q1_trace_open | 1.011 | [1.003, 1.023] | same |
| class Q10_sequence | 0.205 | [0.121, 0.296] | better |
| class Q11_window | 0.917 | [0.8, 0.966] | better |
| class Q12_structure | 0.002 | [0.001, 0.016] | better |
| class Q13_conjunction | 0.057 | [0.006, 0.458] | better |
| class Q14_chain | 1.099 | [0.967, 1.207] | same |
| class Q15_compare | 1.024 | [0.69, 1.21] | same |
| class Q16_pattern | 0.995 | [0.885, 1.036] | same |
| class Q17_trend | 1.388 | [0.852, 1.67] | same |
| class Q2_call_input | 0.926 | [0.918, 0.943] | better |
| class Q3_filter | 0.888 | [0.614, 0.92] | better |
| class Q4_text_search | 1.003 | [0.942, 1.046] | same |
| class Q5_retry_chain | 0.988 | [0.98, 1.021] | same |
| class Q6_cohort | 1.026 | [0.896, 1.098] | same |
| class Q7_reconstruct | 0.73 | [0.709, 0.753] | better |
| class Q8_exact | 1.037 | [0.798, 1.139] | same |
| class Q9_range | 0.954 | [0.621, 1.076] | same |
