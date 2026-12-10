# Baseline B1 (`parquet_spans`): headroom report

Run `runs/s1k/parquet_spans/20261210T200119Z_metrics-v2`, scorecard v2. Corpus: 998 Exgentic traces-v2
runs (57,285 spans), on an Apple M4 Max (16 CPUs, 64 GB), DuckDB 2.0.1 with 8 threads. The run is valid:
fidelity, parity, parity under concurrency, parity after append and visibility all pass. Durability and
access are not tested yet. Datasets for the published report come from `scripts/report_data.py`.

## TL;DR

Storage is near its ceiling. Reading and LLM context are where the headroom is.

| Area | B1 today | Reference / ceiling | Headroom |
|---|---|---|---|
| Footprint | 43.9 MB | OTLP+zstd 69.3 MB; canonical OTLP 5.2 GB | 0.63× floor already; payload 1.24× (per-run dedup) to 2.05× (global) |
| Q2 fetch one prompt | 8.0 MB read for 31.7 KB | ~1× read amplification | ~228× |
| Q1 open trace | 39 file opens, 1.0 MB, 158× amp | 1–2 opens via locator | ~20–40× opens |
| Q4 text search / Q5 retry chain | 3,548× / 49,932× amp | index / edge table | orders of magnitude |
| Mixed 70/15/10/5 | 893 QPS @ p95 37 ms (16 workers, top of sweep) | CPU-bound decode | unknown until scaled further |
| Append freshness | commit p50 51 ms, visible +13 ms | fine | — |
| Append fragmentation | files 19→73, Q1 opens 39→147 | flat with compaction | ~3.8× |
| Context, raw trace | p50 273,885 tokens; 31.7% fit 128k | gold evidence p50 151 tokens | ~1,800× |
| Context, skinny timeline | p50 4,575 tokens; 98.6% fit 32k; ≥97% complete evidence | — | the cheap win |
| Cost | $1.01 / month per 1M runs stored | GETs $23.20 per 1M mixed queries | reads dominate |

## Findings

1. **Storage: little headroom.** zstd already absorbs the quadratic prompt history. Payload is 34.6 MB of
   the 43.9 MB store. Message-level dedup plus zstd would bring it to 27.9 MB (per run) or 16.9 MB (global).
2. **Reads: the biggest gap.** There is no trace→file locator, so every lookup touches all 19 files'
   footers (39 opens). Fetching a prompt decompresses whole pages of neighbours. Queries are CPU-bound:
   p50 CPU is 11–40 ms against 2–13 ms of wall time.
3. **Concurrency** levels off: 322 QPS at 1 worker, 893 at 16, while p95 goes from 6.8 to 37.1 ms. At
   peak the store is read at 2.7 GB/s, which is fine on local SSD and infeasible straight from S3.
4. **Appends** become visible on the reader's first poll, but each small batch adds files. After 10
   batches (+10% data), Q1 opens 3.8× the files and reads 2.6× the bytes. Compaction or a locator is needed.
5. **Context.** 68% of raw runs exceed 128k tokens. Head truncation at 32k keeps complete evidence for
   only 3–7% of runs on failed-call, tool-error and final-answer questions. The skinny timeline (no
   prompts) keeps 97–100%.
6. **Shape.** Of LLM calls, 65.1% extend an earlier input, 27.1% repeat it exactly (retries; 25.3% of
   calls fail), and 3.5% mutate history. 17.5% of runs mutate at least once, versus ~80% reported for
   production in TrajectoryDB (arXiv 2609.07782). Prefix-sharing designs are flattered by this corpus.

## Next experiments (one worktree each)

1. `exp/b2-manifests`: trace locator + message-dedup input manifests + retry edges. Targets: Q1 ≤ 2 file
   opens, Q2 amplification near 1×, payload toward 17–28 MB.
2. `exp/skinny-view`: stored skinny timeline; measure evidence coverage at 8k/32k.
3. `exp/compaction`: publisher with compaction; hold Q1 file opens flat across appends.
4. Before s10k: stream ingest (peak RSS 7.6 GB) and add true cold reads via the local S3 endpoint.

## Caveats

Tokens are bytes/4, not a pinned tokenizer. "Cold" does not drop the OS page cache. GET cost treats every
read call as a range GET, which is an upper bound. Results are from a single host.
