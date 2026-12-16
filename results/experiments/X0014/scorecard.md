# X0014: Text I/O pipeline: fetch decoupled from decode, coalesced spans, no footer wave

Do 64-96 requests in flight (instead of the 10-31 the 16-thread pool allows) and 3-5x fewer dense-scan requests take Q10-009, Q4-004, Q13-003 and Q4-000 under 5 s, within X0011's peak?

Parent: X0011

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 11.0 | 11 | 11 | 0.25639999999999996 | 0.448 | 36.7808 | 150290 | 127.65 | 137.82 | 51.6 | 10.49 |

**main against X0011** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.976 | [0.963, 0.988] | better |
| time_lookup | 0.992 | [0.986, 0.998] | better |
| time_scan | 0.954 | [0.925, 0.98] | better |
| p95_time | 1.002 | [0.927, 1.025] | same |
| p50_time | 0.996 | [0.944, 1.02] | same |
| over5 | -1.0 | [-3.0, 1.0] | same |
| gb_read | 0.875 | [0.822, 0.916] | better |
| requests | 0.583 | [0.502, 0.665] | better |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 0.899 | [0.899, 0.899] | better |
| class Q1_trace_open | 1.007 | [1.001, 1.017] | same |
| class Q10_sequence | 0.977 | [0.779, 1.122] | same |
| class Q11_window | 1.023 | [0.999, 1.059] | same |
| class Q12_structure | 0.927 | [0.648, 1.248] | same |
| class Q13_conjunction | 0.827 | [0.468, 1.301] | same |
| class Q14_chain | 0.923 | [0.881, 1.01] | same |
| class Q15_compare | 1.114 | [1.023, 1.23] | same |
| class Q16_pattern | 0.356 | [0.308, 0.372] | better |
| class Q17_trend | 0.999 | [0.836, 1.785] | same |
| class Q2_call_input | 0.994 | [0.984, 1.006] | same |
| class Q3_filter | 0.98 | [0.933, 1.067] | same |
| class Q4_text_search | 0.391 | [0.296, 0.508] | better |
| class Q5_retry_chain | 0.978 | [0.956, 0.987] | better |
| class Q6_cohort | 0.918 | [0.741, 1.015] | same |
| class Q7_reconstruct | 0.974 | [0.96, 0.984] | better |
| class Q8_exact | 0.934 | [0.81, 1.011] | same |
| class Q9_range | 0.989 | [0.933, 1.035] | same |
