# X0015: Look-up CPU diet for run reads

With the round trip gone, a run read is one 30 ms wave plus ~30-50 ms CPU; does halving the CPU make Q1/Q2/Q7 and Q5/Q11/Q14 (480 queries) 20-30% faster?

Parent: X0011

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.21255000000000002 | 0.3745 | 113.2073 | 264834 | 145.21 | 137.8 | 51.6 | 12.73 |

**main against X0011** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.681 | [0.66, 0.713] | better |
| time_lookup | 0.679 | [0.661, 0.711] | better |
| time_scan | 0.683 | [0.638, 0.743] | better |
| p95_time | 0.837 | [0.792, 0.943] | better |
| p50_time | 0.688 | [0.676, 0.835] | better |
| over5 | 0.0 | [0.0, 2.0] | same |
| gb_read | 0.995 | [0.971, 1.007] | same |
| requests | 1.027 | [0.983, 1.083] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.091 | [1.091, 1.091] | same |
| class Q1_trace_open | 0.632 | [0.587, 0.699] | better |
| class Q10_sequence | 1.057 | [0.965, 1.15] | same |
| class Q11_window | 0.644 | [0.57, 0.727] | better |
| class Q12_structure | 0.789 | [0.611, 1.045] | same |
| class Q13_conjunction | 1.167 | [0.991, 1.751] | same |
| class Q14_chain | 0.755 | [0.717, 0.782] | better |
| class Q15_compare | 1.05 | [0.971, 1.227] | same |
| class Q16_pattern | 1.057 | [1.014, 1.124] | same |
| class Q17_trend | 0.999 | [0.853, 1.877] | same |
| class Q2_call_input | 0.671 | [0.634, 0.708] | better |
| class Q3_filter | 0.971 | [0.933, 1.047] | same |
| class Q4_text_search | 1.013 | [0.947, 1.144] | same |
| class Q5_retry_chain | 0.443 | [0.391, 0.515] | better |
| class Q6_cohort | 1.004 | [0.919, 1.127] | same |
| class Q7_reconstruct | 0.737 | [0.72, 0.765] | better |
| class Q8_exact | 0.982 | [0.929, 1.017] | same |
| class Q9_range | 0.995 | [0.936, 1.045] | same |
