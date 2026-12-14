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

Ruled out at full size: LanceDB's word index. With a list of all 702 million distinct words, which is needed to find words
inside longer ones, it takes 160 GB against 66 GB for the three-letter index. No query ran within the memory limit: every
setup went over 13 GB within seconds. Lance 15.0.0 loads the full word dictionary of every part of the index when the
index is opened (`TokenSet::load_fst` in `inverted/index/token_set.rs`), and these dictionaries take 31 GB here. Lance's
default limit of 40 characters a word would leave an estimated 12 GB of dictionaries (by share of letters in a 1/64
sample; not built) and would miss words inside longer ones, so the answers would not be exact.

LanceDB's text compression and layout, on the 1% store: the strongest compression (zstd 9) saves 3% of space for three
times the writing time, and no layout changed reading by 5% or more except leaving out zstd, which adds 30% to the size.

Lance's index builds (n-gram) stopped making progress twice on the same piece; with a time limit and another try they finished.

## Outcome

Change to rule 4, made after the sweep and applied to every system: text searches and the other queries are judged
separately, because text searches make up nearly all of the total time and hide gains on look-ups. A setting is kept
if one of the two gets at least 5% faster and the other does not get slower.

| System | Disk | S3 |
|---|---|---|
| Plain Parquet | metadata cache; 12 threads, 6 for text searches | metadata cache; 32 threads, 4 for text searches, 6 for Q13 |
| Indexed Parquet | metadata cache | starting settings |
| LanceDB | LANCE_IO_THREADS=32 | defaults kept |

Withdrawn or lowered after the final runs, because a setting must stay within the memory limit:

- Indexed Parquet on S3, 256 asynchronous threads: 6% faster on the test queries, but a measured phrase search went over
  the limit (13.4 GB). All its S3 runs were repeated with the starting settings.
- Plain Parquet on S3, 32 threads for Q13 and 6 for text searches: Q13-002, Q4-001 and Q16-001 ran out of memory.
  Q13 was repeated with 6 threads and the text classes with 4, and all 587 answers were then right.
- LanceDB on disk, `LANCE_IO_THREADS=32`: over the limit with eight users who mix look-ups and text searches. It stays
  the setting for one user; that one case is reported with the defaults.

All results: `runs/v3-full/tuning/tune.jsonl`; the report's appendix lists them.
