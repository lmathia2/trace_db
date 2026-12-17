# X0066: S3 sensitivity lat60: final design on the fixed subset

Does the final design behave the same on s3-v5/lat60?

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 138 | 0 | 0 | 11.0 | 11 | 11 | 0.14115 | 15.905100000000001 | 54.7529 | 150331.5 | 127.82 | 137.82 | 51.6 | 9.39 |
