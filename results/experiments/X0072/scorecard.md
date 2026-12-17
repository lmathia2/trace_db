# X0072: S3 sensitivity conn45: final design on the fixed subset

Does the final design behave the same on s3-v5/conn45?

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 138 | 0 | 0 | 11.0 | 11 | 11 | 0.08745 | 14.258600000000001 | 58.036699999999996 | 151489.5 | 128.05 | 137.82 | 51.6 | 9.61 |
