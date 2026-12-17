# X0068: S3 sensitivity tail: final design on the fixed subset

Does the final design behave the same on s3-v5/tail?

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 138 | 0 | 0 | 11.5 | 11 | 12 | 0.145225 | 16.41435 | 62.53045 | 230742.0 | 179.36 | 137.82 | 51.6 | 9.49 |
