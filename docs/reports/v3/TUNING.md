# Tuning rules (written before any tuning run)

Purpose: each system is measured at its best documented setup, under the same limits.

1. **Same limits:** one machine, at most 12 threads for a query, 14.4 GB for the whole process, the same data and queries.
   More threads than 12 are tried only where a system waits for storage.
2. **Same sweep:** one setting is changed at a time, from each vendor's read-tuning guidance, about the same number per system.
3. **Separate test queries:** text settings are chosen with four phrases and one pattern that are not among the 587
   measured queries. Other settings are chosen with a tenth of the measured look-ups and counts, so those are not fully held out.
4. **Choice:** the setting with the lowest total time for the test queries wins; a gain under 5% keeps the simpler setting.
   Winners are combined and checked once more.
5. **Final runs:** every system is then measured again from the start, three times on disk and once on the simulated S3.
   A setup that gives a wrong answer is not used.
6. **Everything tried is reported**, also what did not help.

| System | Tried |
|---|---|
| DuckDB, plain Parquet | threads, memory, metadata cache, file checks, asynchronous reads |
| DuckDB, indexed Parquet | threads, memory, metadata cache, file checks |
| LanceDB | text index (three-letter pieces, words with a word list, FM), I/O threads, CPU threads, batch size, read-ahead buffer, index cache, DuckDB memory, text compression and layout |
| All, on S3 | requests at once, read-ahead, cache |

Ruled out on a 1% sample, before these rules: LanceDB's FM index. It is exact, but takes 6 times the space of the
three-letter index (about 450 GB at full size) and needs 142 s for the common word "Error" against 1.3 s.
DuckDB's full-text extension finds whole words only and its docs describe no substring search, so it cannot answer these queries exactly.
