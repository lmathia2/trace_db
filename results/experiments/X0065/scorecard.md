# X0065: S3 sensitivity lat60: base design on the fixed subset

Does the base design behave the same on s3-v5/lat60?

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 138 | 0 | 0 | 20.0 | 20 | 20 | 0.44545 | 62.016000000000005 | 220.29305 | 515095.0 | 210.89 | 182.4 | 60.6 | 12.07 |
