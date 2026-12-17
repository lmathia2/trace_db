# X0061: S3 sensitivity ref: base design on the fixed subset

Does the base design behave the same on s3-v5?

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 138 | 0 | 0 | 18.0 | 18 | 18 | 0.268225 | 38.71595000000001 | 142.29165 | 516582.0 | 210.3 | 182.4 | 60.6 | 12.62 |
