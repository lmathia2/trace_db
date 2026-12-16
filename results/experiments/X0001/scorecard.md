# X0001: Baseline: indexed Parquet store (the report's) on S3

Scorecard v4 of the report's indexed store: 587 queries x 5 repetitions from simulated S3.

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 587 | 0 | 0 | 18.0 | 18 | 18 | 0.259775 | 0.8715 | 116.769 | 524334.5 | 211.46 | 182.4 | 60.6 | 13.29 |
