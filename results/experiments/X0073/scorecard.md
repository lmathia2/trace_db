# X0073: S3 sensitivity rate3k: base design on the fixed subset

Does the base design behave the same on s3-v5/rate3k?

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 138 | 0 | 0 | 18.0 | 18 | 18 | 0.25615 | 37.481350000000006 | 135.1517 | 519853.5 | 210.53 | 182.4 | 60.6 | 12.83 |
