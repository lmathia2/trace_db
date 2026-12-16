# X0043: DuckDB metadata prewarm for steps: every steps footer and file size loaded into DuckDB's own parquet/HTTP metadata caches at service start

Under first-run timing X0035's p50 is the Q1 band (0.148 s) and its p95 the Q7 band (0.334 s); 1,056 of 1,668 timed rows open a steps file cold (HEAD + 2 footer GETs before the data, measured 145.8 -> 43.9 ms projected and 230.7 -> 130.8 ms SELECT * on the s3-v5 proxy when footers are cached). Does filling DuckDB's parquet_metadata_cache and HTTP metadata cache with all 1,242 steps footers at start (2.0 s, not scored) move p50 to <= 0.90x of X0035 for the whole interval and keep with a decisive time_all (top <= 0.80), within the peak guard?

Parent: X0035

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 12.0 | 12 | 12 | 0.08524999999999999 | 0.2497 | 46.3731 | 153191 | 127.29 | 137.82 | 51.6 | 11.06 |

**main against X0035** (587 queries; ratio candidate/parent, lower is better; 95% interval over queries and repetitions):

| metric | value | 95% interval | verdict |
|---|---|---|---|
| time_all | 0.717 | [0.693, 0.74] | better |
| time_lookup | 0.68 | [0.652, 0.709] | better |
| time_scan | 0.772 | [0.734, 0.812] | better |
| p95_time | 0.748 | [0.641, 0.919] | better |
| p50_time | 0.648 | [0.578, 0.669] | better |
| over5 | 0.0 | [0.0, 0.0] | same |
| gb_read | 0.994 | [0.987, 0.999] | better |
| requests | 0.982 | [0.963, 1.006] | same |
| store_gb | 1.0 | [1.0, 1.0] | same |
| index_gb | 1.0 | [1.0, 1.0] | same |
| peak_gb | 1.058 | [1.058, 1.058] | same |
| class Q1_trace_open | 0.545 | [0.5, 0.596] | better |
| class Q10_sequence | 0.961 | [0.924, 1.07] | same |
| class Q11_window | 0.763 | [0.682, 0.84] | better |
| class Q12_structure | 1.087 | [0.94, 1.445] | same |
| class Q13_conjunction | 1.008 | [0.95, 1.058] | same |
| class Q14_chain | 0.737 | [0.68, 0.825] | better |
| class Q15_compare | 1.018 | [0.949, 1.148] | same |
| class Q16_pattern | 0.997 | [0.942, 1.073] | same |
| class Q17_trend | 0.821 | [0.404, 1.088] | same |
| class Q2_call_input | 0.743 | [0.704, 0.784] | better |
| class Q3_filter | 0.64 | [0.515, 0.81] | better |
| class Q4_text_search | 0.918 | [0.733, 1.038] | same |
| class Q5_retry_chain | 0.751 | [0.711, 0.795] | better |
| class Q6_cohort | 0.998 | [0.926, 1.084] | same |
| class Q7_reconstruct | 0.788 | [0.754, 0.823] | better |
| class Q8_exact | 0.794 | [0.696, 0.92] | better |
| class Q9_range | 0.723 | [0.453, 1.029] | same |
