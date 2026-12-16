# X0059: Held-out queries: baseline design (X0033 spec, indexed reader)

Baseline design on 583 held-out queries (seed 20261216, disjoint from the frozen 587), s3-v5, 3 repetitions.

| arm | right | wrong | errors | over5_median | over5_min | over5_max | lookup_median_s | p95_s | max_s | requests_total | gb_read_total | store_gb | index_gb | peak_gb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| main | 582 | 1 | 0 | 11.0 | 11 | 11 | 0.28395000000000004 | 0.5134 | 179.4954 | 478943 | 195.62 | 182.4 | 60.6 | 13.27 |
