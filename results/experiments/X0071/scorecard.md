# X0071: S3 sensitivity conn45: base design on the fixed subset

Does the base design behave the same on s3-v5/conn45?

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 138 | 0 | 0 | 19.0 | 19 | 19 | 0.28715 | 46.5668 | 163.7391 | 513904.5 | 210.17 | 182.4 | 60.6 | 12.77 |
