# X0074: S3 sensitivity rate3k: final design on the fixed subset

Does the final design behave the same on s3-v5/rate3k?

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 138 | 0 | 0 | 11.0 | 11 | 11 | 0.0804 | 11.3518 | 48.25865 | 149440.5 | 128.16 | 137.82 | 51.6 | 10.05 |
