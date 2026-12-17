# X0063: S3 sensitivity lat10: base design on the fixed subset

Does the base design behave the same on s3-v5/lat10?

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 138 | 0 | 0 | 14.0 | 13 | 15 | 0.15035 | 24.53385 | 88.05535 | 510341.0 | 209.06 | 182.4 | 60.6 | 13.22 |
