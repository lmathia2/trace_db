# X0060: Held-out queries: final design (X0043 spec, main with X0046b)

Final design on the same held-out queries, compared pairwise with X0059.

Parent: X0043

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 579 | 4 | 0 | 8.0 | 8 | 8 | 0.08449999999999999 | 0.2313 | 50.1806 | 166203 | 135.02 | 137.82 | 51.6 | 9.82 |

**main against X0043** (583 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.933 | [0.88, 0.988] | better |
| time_lookup | 0.997 | [0.938, 1.068] | same |
| time_scan | 0.847 | [0.755, 0.947] | better |
| p95_time | 0.929 | [0.803, 1.228] | same |
| p50_time | 0.885 | [0.737, 0.971] | better |
| over5 | -3.0 | [-7.0, 0.0] | same |
| gb_read | 1.061 | [0.518, 1.771] | same |
| requests | 1.085 | [0.53, 1.939] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 0.888 | [0.888, 0.888] | better |
| class Q1_trace_open | 1.05 | [0.927, 1.196] | same |
| class Q10_sequence | 0.958 | [0.854, 1.022] | same |
| class Q11_window | 0.799 | [0.63, 0.988] | better |
| class Q12_structure | 0.43 | [0.082, 1.198] | same |
| class Q13_conjunction | 0.782 | [0.327, 1.354] | same |
| class Q14_chain | 0.764 | [0.472, 1.006] | same |
| class Q15_compare | 0.986 | [0.878, 1.073] | same |
| class Q16_pattern | 0.79 | [0.571, 1.134] | same |
| class Q17_trend | 0.42 | [0.135, 1.036] | same |
| class Q2_call_input | 0.958 | [0.898, 1.021] | same |
| class Q3_filter | 0.795 | [0.502, 1.355] | same |
| class Q4_text_search | 0.984 | [0.488, 2.251] | same |
| class Q5_retry_chain | 0.962 | [0.843, 1.088] | same |
| class Q7_reconstruct | 0.98 | [0.881, 1.106] | same |
| class Q8_exact | 0.59 | [0.302, 1.065] | same |
| class Q9_range | 0.953 | [0.785, 1.183] | same |
