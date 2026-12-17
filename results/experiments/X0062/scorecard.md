# X0062: S3 sensitivity ref: final design on the fixed subset

Does the final design behave the same on s3-v5?

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 138 | 0 | 0 | 11.0 | 11 | 11 | 0.08727499999999999 | 12.501750000000001 | 51.0076 | 149616.5 | 128.29 | 137.82 | 51.6 | 9.46 |
