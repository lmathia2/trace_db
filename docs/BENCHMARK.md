# Trace-store benchmark: baseline and hill-climbing contract

> **Historical.** This is the first benchmark (Exgentic traces-v2, tiers `dev|s1k|s10k`, queries Q1–Q6). The paper
> uses the v3 corpus, its 587 frozen queries and the scorecard of [EXPERIMENT_LOOP.md](EXPERIMENT_LOOP.md); to
> reproduce it, follow [REPRODUCE.md](../REPRODUCE.md).

Every storage candidate is scored on the same frozen corpus, the same frozen queries,
and the same gates. A candidate "wins" only by improving a metric **while passing all
gates and staying within guardrails**. This document is the contract; `trace-bench`
implements it.

## Corpus

Source: [`Exgentic/traces-v2`](https://huggingface.co/datasets/Exgentic/traces-v2) pinned at
revision `57f41f45…`, CDLA-Permissive-2.0. It has 10,573 agent runs across AppWorld,
BrowseCompPlus, SWE-bench and τ²-bench (airline/retail/telecom). Each run is one OTel
trace with `invoke_agent` → chat / `execute_tool` spans, every retry attempt, and
`gen_ai.evaluation.result` score events.

Each run becomes one **canonical OTLP/JSON** document (`trace_db.otlp`). Typed attributes
and nanosecond times are preserved, run-level fields become `exgentic.row.*` resource
attributes, and two documents are equal iff their canonical bytes are equal.

| tier | runs | selection |
|---|---|---|
| `dev` | 60 | 10 per benchmark |
| `s1k` | 1,000 | proportional to benchmark size |
| `s10k` | 10,573 | whole corpus |

Selection is `sha256(seed:session_id)` order within each benchmark, which is stable and
seedable. The shards are split by benchmark, so a sample must be stratified.

## Baselines

**B0: OTLP/JSON + zstd (floor).** One file per UTC day. Each trace is one canonical
JSON line in its own zstd-3 frame. This is what a collector file exporter would keep.
It anchors the storage ratio and is the oracle's input, but it can't answer queries
without a full scan.

**B1: span-per-row Parquet + DuckDB (`parquet_spans`).** This is the common OTel trace
table shape (ClickHouse `otel_traces`, Tempo vParquet):
- one row per span;
- GenAI semconv attributes promoted to typed columns;
- remaining string attributes in `map<string,string>`, other types kept exactly as
  AnyValue JSON in `attributes_typed`;
- prompts and tool payloads stored inline;
- daily files, rows sorted by `(trace_id, start_time, span_id)`, zstd-3, ~128 MiB row
  groups;
- no locator index and no content dedup.

Every LLM span stores its full message history, so storage grows as O(n²) in the number
of steps. B1 is set up fairly (sorted, typed, compressed) so that later gains are real.

**B1′: B1 with a rule-selected layout (`parquet_spans@rg=<MiB>,pi=<0|1>,bloom=<ndv>`).**
`trace-bench sensitivity --tier T` builds a 16-point grid (row-group target 128/32/8/2 MiB ×
page index × bloom filter on `trace_id`), checks parity for each variant, and picks the one
with the lowest geometric mean of p50 bytes read over Q1, Q2, Q5 and Q7 whose footprint is
≤ 1.25× B1. The rule is fixed in `sensitivity.py`. Candidates report headroom against both
B1 and B1′.

## Gates (a run is `valid` only if every required gate *passes*; skipped is not a pass)

| gate | rule |
|---|---|
| source_fidelity | every selected source row round-trips row → OTLP → row (declared normalizations only) |
| fidelity | every trace reconstructed from the store has the corpus's canonical OTLP bytes |
| parity | every query instance's normalized result digest equals the oracle's |
| parity_under_concurrency | every op in the mixed sweep matches the oracle |
| parity_after_append, fidelity_after_append | after appends, the workload and every trace still match |
| visibility | every appended batch is visible to an independent reader within 30 s |
| determinism | deterministic metrics (footprint, I/O, amplification, cost, fidelity counts) are identical across repetitions |
| inputs_locked | shard, corpus and workload digests equal `bench.lock.json` |
| durability | *not yet tested*: zero acked events lost after crash, no partial batch visible |
| access | *not yet tested*: zero results from out-of-scope data |

The oracle (`trace_db.bench.workload.Oracle`) is plain Python over B0 and shares no query
engine with any adapter (it does share the attribute-promotion rules in `semconv.py`).

## Workload (frozen per tier: `data/workload/<tier>/queries.json`)

| class | what | instances |
|---|---|---|
| Q1 trace_open | span tree of one trace (skinny columns), plus one missing-ID control | 101 |
| Q2 call_input | exact input messages of one LLM call (sha256 + bytes) | 100 |
| Q3 filter | 1-day window × chat errors × model; 7-day window × tool name | 30 |
| Q4 text_search | exact substring in `status.message` / `error.type` / tool result, plus a zero-hit control | 9 |
| Q5 retry_chain | chat spans with the same parent and identical input (≥2) + run score outcome | 100 (half with retries) |
| Q6 cohort | full-corpus aggregates: benchmark×model, benchmark×harness, tool | 3 |
| Q7 reconstruct | the complete trace as canonical OTLP/JSON (sha256 + bytes), plus a missing-ID control | 51 |

Instance counts are for `s1k`. Q7 makes faithful reconstruction a query class: it gets parity,
I/O, latency and amplification like every other query.

## Metrics (scorecard v3)

**Climb on deterministic metrics, guard with timing.** Every metric is computed by
`trace-bench`. "Ideal" is a computed floor, so each metric also shows how much headroom
is left.

### Repetitions (baked in)
`run` defaults to **5 repetitions** (reported results use 10), each with a fresh ingest, and 10
warm trials per query instance. The scorecard's top-level values are per-leaf medians across
repetitions; `repeats.spread` gives min/max/CV for every metric that varies. Latency
percentiles are over per-instance medians (n = instances, no pseudo-replication); p95 needs
n ≥ 20 and p99 n ≥ 1000.

### Faithful reconstruction (tracked, not only gated)
| metric | definition |
|---|---|
| `corpus.source_fidelity` | rows checked / exact / not representable, mismatch classes, declared normalizations |
| `fidelity.store` | exact rate, missing, extra, structural mismatch classes (`otlp.diff`), bulk traces/s and MB/s |
| Q7 | per-trace reconstruction latency, bytes read, amplification |
| `fidelity.after_append` | mismatches after the append batches |

### Store-independent (`trace-bench analyze` → `data/workload/<tier>/analysis.json`)
| family | metric | definition |
|---|---|---|
| shape | calls per trace, chat error rate | from span ops and status |
| shape | call-input classes | each LLM call's input is **new**, **identical** (a retry), **extends** an earlier input (message-level prefix), or **mutated** (shares a prefix but history was rewritten). This is the TrajectoryDB paper's "context mutation" statistic. |
| shape | traces with mutation, traces with fork | fork = an earlier input extended by ≥2 different later inputs |
| shape | prefix-shared input share | bytes of each input already covered by an earlier input's prefix |
| dedup | payload ceilings | payload bytes: raw → exact-value dedup → message-level dedup (per trace / global), each also zstd-3 compressed |
| context | tokens per representation | raw trace, final model call (input + output), skinny timeline (no payloads; tool results ≤300 B, outputs ≤1 KB), gold evidence only |
| context | fit rate | share of traces fitting in 8K / 32K / 128K tokens |
| context | evidence coverage @ budget | uncapped gold evidence for CQ1 outcome, CQ2 failed LLM calls, CQ3 tool errors and CQ4 final answer. **unit recall** and **complete rate** under raw head/tail, final-call head/tail and skinny-head truncation. Skinny coverage is an upper bound for structure-only views |
| corpus | by benchmark, days, data quality | runs, spans, calls, sizes, success; rebuilt / zero-duration / estimated-token shares; error types |
| floors | B0 variants; dedup scaling | per-trace zstd-19 long, per-file zstd-9 long window; global dedup on nested 1/8…1 subsets |

Tokens are UTF-8 bytes ÷ the corpus's median per-call bytes per provider-reported input token
(`token_calibration`; source-estimated counts excluded). bytes/4 is reported for comparison.

### Store-dependent
| family | metric | deterministic? |
|---|---|---|
| footprint | store / OTLP+zstd; bytes by category; payload / dedup ceiling | yes |
| read I/O | bytes read, read calls (≈ range GETs), files opened per query class | yes |
| read amplification | bytes read ÷ **zstd-3 size** of the answer (≥ 1× floor); logical-size ratio kept for reference | yes |
| store fraction read | bytes read ÷ store bytes (the meaningful figure for scans and aggregates) | yes |
| latency | warm (10 trials) and fresh-connection p50/p95/max over per-instance medians | no |
| CPU | process CPU-ms per query (all engine threads) | no |
| concurrency | closed loop, workers doubling from 1 until p95 > 50 ms (cap 64; `censored` if never breached), 1000 ops each, mix 70% Q1 / 15% Q3 / 10% Q4 / 5% Q6: QPS, p50/p95/p99, process CPU utilization, **max QPS with p95 ≤ 50 ms** | no |
| IO under load | filesystem bytes and read calls per op, measured in a counted pass at the peak worker count (engine caches on) | no |
| append | 100 held-out traces in batches of 10: commit latency, **commit→visible** for a separate reader that polls from before the commit (resolution = one poll), files added, per-class IO before/after (fragmentation cost) | partly |
| ingest | bulk build spans/s, MB/s, CPU-s, peak RSS | no |
| cost | S3 Standard list prices × stored GB and read calls: $/month, $/month per 1M traces, $ per 1M queries (mixed and per class) | yes (given prices) |

Cache modes:
- **warm**: one connection, unmeasured warmup pass, engine caches on.
- **fresh connection**: a fresh in-process DuckDB per query. The OS page cache is *not* dropped, so this is not a cold-storage measurement.
- **accounting**: a fresh instance per query, 1 thread, file cache off, every read going
  through a counting fsspec layer.

## Hill-climbing rule

A new candidate's scorecard counts as an improvement only if all of these hold:
1. `valid == true` on the same tier and locked inputs (`inputs_locked` passes), with ≥ 5 repetitions.
2. It improves its target metric.
3. No query class gets worse than 1.10× the baseline in p95 bytes read, or 1.25× in p95
   warm latency.
4. The footprint ratio doesn't get worse, unless that is the stated trade-off.

## Running

```bash
uv sync --extra all
uv run trace-bench fetch                       # once, needs network (~470 MB); shards are then locked
uv run trace-bench reproduce --tier s1k --repeats 10
# verify shards -> corpus -> workload -> lock check -> analyze -> sensitivity (B1') -> run B1, B1' -> report
# -> runs/s1k/reproduce/<stamp>_<exp>/reproduce.json, runs/s1k/report/<stamp>_<exp>/{paper.md,numbers.json,datasets/}
```

Single steps: `corpus`, `workload`, `analyze`, `sensitivity`, `run --adapter A [--repeats N]`,
`report RUN_DIR...`, `lock`, `verify`. `run --require-clean` (and `reproduce` by default)
refuse to run with uncommitted changes under `src/`, so every result maps to a commit.

Experiments run in parallel git worktrees (`git worktree add ../trace_db-worktrees/<name> -b exp/<name>`).
Raw shards and corpora are shared from the main checkout's `data/`. Workloads and
stores are per worktree. Results from every worktree go to the main checkout's `runs/`,
tagged `<stamp>_<experiment>`.

To add a candidate, implement `trace_db.bench.adapters.base.Adapter` and register it in
`adapters/__init__.py`.

### Building the v3 pool under a memory limit

`trace-bench pool` and the signature step of `trace-bench dedup` keep all their processes
together under `--max-gb` (default 16). On 2026-12-11 two builds with a fixed count of 12-14
workers exhausted a 64 GB machine (kernel panic: watchdog timeout, compressor segments 100%).

- **Map:** each task (a file batch, or a ~256 MB run of lines of a large JSONL file) converts in
  its own process. **Reduce:** none needed; the per-task index files add up.
- A task starts only when its estimated peak fits. Tasks above a quarter of the limit run one at
  a time. If the total nears the limit, the worst overrunner is killed and retried.
- The build stops if the system has under `--min-free-gb` (default 8) or swap grows by 1 GB.
  Rerun it to resume. A lock refuses a second build on the same pool.
- `memory.jsonl` logs the estimate and measured peak per task; `deferred.json` lists tasks that
  did not finish. They stay "to do".

Estimates (peak / uncompressed bytes of the largest file or row group) come from 33 single-task
runs on a Mac16,9 (M4 Max, 64 GB): text 3-14x (one session 29x), Parquet 4-7x, HAL archives
2-5x, TraceLab 2x.

### The full pool in Parquet (`trace-bench load-pool`)

The baseline on all pooled traces (`adapters/parquet_pool.py`, store `data/stores/v3-full/parquet_pool`).
It holds what the pool holds; inputs reconstructed by manifests are not expanded.

- The index is sorted by (day, trace_id) and cut into files of about 1 GB canonical JSON. Each file is an
  independent job that reads its traces by offset, so there is no shuffle. Same limits as the pool build.
- A file is renamed into place only if every trace rebuilds its canonical digest. A rerun loads what is missing.
- `trace_db.record`, `trace_db.message.role` and `trace_db.step` are columns (`record`, `message_role`, `step`),
  and rows within a trace follow the step. Without timestamps the B1 order is random. On two 1 GB slices of
  undated traces this is 4.6% smaller than the B1 schema and order (columns alone 2.1%, order alone 2.6%).
- Unpaired surrogates (42 traces) are kept exactly in `attributes_typed`; the column shows U+FFFD.
- Eight Exgentic runs were recorded under two trace ids. Their rows stay in one file, each with its own id;
  `mixed_ids` in `files.jsonl` lists them.
- `traces.parquet` has one row per trace with its source. `training_rows` marks files of more than 50 traces in
  the two aisa-group repos: fine-tuning and evaluation rows, not agent runs. Nothing is left out of the store.

Load of 2026-12-11 (Mac16,9, M4 Max, 64 GB; pyarrow 26.0.1; commits 9ed2687 and c31d251): 16,641,283 traces,
770,323,149 spans, 1,722 files, 176.3 GB against 223.7 GB of OTLP+zstd frames (0.79x). 86 minutes, peak 12.13 GB
for all processes, no swap. `record` is 154 GB of it.

Labelled runs (`bench/sources/labelled.py`, `codetrace.py`, `agentrx.py`) are in the same store as everything else,
added on 2026-12-12: TRAIL (148 runs), Who&When (184), CodeTraceBench (2,986 of 3,316; the rest have no agent log) and
AgentRx (29). Total: 16,644,630 traces, 770,789,773 spans, 1,752 files. Their human failure labels are **not** in the
store: the converters refuse label fields, and `trace-bench labels` writes them to `data/labels/failures.jsonl`, by
trace and span id. Marks that cannot be tied to a step keep a `problem` and are not scored.

- CodeTraceBench: only marks that quote their step count (10,688 of 19,040, in 1,048 runs), because its step numbers
  alone are not reliable.
- AgentRx: 334 marks in 73 runs, 331 usable, 315 of them with a description (147 distinct). Its 58 Magentic-One runs
  are step for step the hand-crafted runs of Who&When, so they were not loaded twice: their 295 marks point at the
  Who&When runs. Only its 29 tau-bench retail runs are new.
- TRAIL's terms forbid resharing it publicly, so neither the runs nor the labels may leave the machine. AgentRx is
  CC BY 4.0 (attribution), behind a form on Hugging Face.

#### Queries on the full pool (`trace-bench workload-pool`, `trace-bench run-pool`)

587 queries in 17 classes. Q1-Q7 are the original ones, per source stratum. The others (`workload_search.py`,
SQL in `adapters/pool_search.py`) are: Q8 exact id or string, Q9 numeric range and top-k, Q10 order of steps,
Q11 window around a step, Q12 parent/child structure, Q13 several conditions in one run, Q14 from a tool call to
its result and its next use, Q15 comparison of the runs of one task, Q16 regular expression, Q17 trend by day.
Expected answers come from plain Python over the pool, never from the store.

- A run has 3 repetitions in fresh processes. Queries that read all text are timed once per repetition, and
  their I/O is counted once. Times are with the operating system's file cache, on a local SSD: "warm" reuses a
  connection, "fresh" opens a new one. Neither is a cold disk or a remote store; for those use bytes and calls.
- `io_determinism` fails on this store. Queries with one pushed-down condition read exactly the same bytes each
  time. With two or more, DuckDB 2.0.1 reads a varying amount, even with one thread (up to 52% between two passes
  for Q11, 17% for Q8, 11% for Q5). The likely cause is that it reorders conditions by measured speed. Compare
  I/O of those classes as a median over passes, with `io_spread` as the noise level.
- `run-pool --rescore RUN_DIR` recomputes the statistics of a finished run from its saved samples.
- The reference run `20261212T214649Z_corpus-v3` was made before CodeTraceBench was added (16,641,615 traces). Its
  workload is kept in the run directory as `queries.json`. All 587 queries were checked again after that addition,
  but not yet after AgentRx was added.

#### Three systems compared (`trace-bench run-tuned`)

Plain Parquet, the indexed Parquet store and LanceDB on the same 587 queries (`bench/tuned.py`). Each runs with the
settings that tuning chose; the rules, what was tried and what was withdrawn are in `docs/reports/v3/TUNING.md`.

- Stores: `bench/indexed_build.py` builds the indexed store from the span table, `bench/lance_build.py` builds the Lance
  tables from the indexed store, and `bench/indexed_update.py` adds, publishes and merges batches.
- Every query runs twice in a row on one connection and the second time counts. Every answer is checked.
- The whole process may use 14.4 GB. A query or a group of queries that goes over the limit is reported as failed.
- `--users` runs 1, 4 and 8 users at once. `--s3` reads from the simulated S3 (`bench/s3local.py`), which has to be
  running: `python -m trace_db.bench.s3local serve DIR --delay-ms 30`. It needs no internet and uses its own credentials.
- The numbers of the report come from `runs/v3-full/final/20261214_tuned`, made by the scripts this module was written
  from. `docs/reports/v3/build.py` builds the report from those files.
  `docs/reports/v3/dash.py` writes the published form of the page and `docs/reports/v3/paper.md`.

#### Failure search (`trace-bench failure-search`)

Question: a person's description of a failure. Answer: the step they marked. 832 distinct descriptions from TRAIL and
Who&When in the run `20261213T021741Z_corpus-v3`; AgentRx adds 147 to later runs. CodeTraceBench marks steps but does
not describe the failures. Two scopes: the whole pool, and the run
known to have failed. Reported: recall@10, recall@20, MRR, and inside a run also what random order would give.

- The ranker is the lexical baseline: BM25 over each step's text with the 8 rarest words of the description, as
  substrings. One pass scores all steps for all questions and counts those above each gold step, so ranks are exact.
  `failure_search.top_sql` is the same ranking as a DuckDB query.
- Descriptions that repeat six words in a row of their step (`quote`) or have at most eight words (`vague`) are
  reported apart from the others (`described`).
- Whole-pool recall is a lower bound: a similar failure in an unlabelled run counts as a miss.
- Inside a run, compare with chance: half of the labelled runs have 11 steps or fewer.

## Simulated S3 (instrument `s3-v5`)

Every experiment reads through a proxy of its own (`s3local.py`) that applies one explicit model; the parameters
live in `s3local.MODEL` and are recorded in each experiment's `experiment.json` (`instrument`,
`instrument_model`) and in every job event. Token buckets are "free at" times (deterministic, no randomness); the
total and request-rate buckets are shared by the proxy's worker processes.

| Parameter | Value | Basis |
|---|---|---|
| first byte per request | 30 ms | assumed (S3 first-byte latency is typically 10-50 ms) |
| per connection | 90 MB/s | AWS S3 performance guidance: ~85-90 MB/s per single GET connection |
| total | 2000 MB/s | what this machine sustains through the proxy (below); a 100 Gbit/s instance (~12.5 GB/s, ~10 GB/s usable) would be 10000 |
| request rate | 5,500 GET/HEAD per s | AWS documented limit per partitioned prefix (all of a store is one prefix here) |

Calibration (`python -m trace_db.bench.calibrate_s3`, 8 MB ranged GETs, 16-core machine under other load):
the old single-process proxy (s3-v4) topped out at ~1.7-1.8 GB/s (3 GB/s at best, unloaded). Straight to the
SeaweedFS server the machine sustains ~4.1-4.9 GB/s; through the new multi-process proxy ~2.5 GB/s at 64
connections. The modelled 10 GB/s of a 100 Gbit/s instance is therefore not reachable on this machine, and the
model's total is set at what is: reads of 15-39 GB cost at least 8-20 s here. A single connection gets ~60 MB/s
with 8 MB requests (90 MB/s plus 30 ms per request). Uploads (PUT) are counted but not limited.

Experiments are comparable only within one instrument: `ledger.decide` raises `InstrumentMismatch` against a best
of another instrument, and no `vs_parent` is computed across them. Experiments without the field count as `s3-v4`.

Each counted query also appends one line to `arms/<arm>/requests.jsonl.zst` (zstd frames): `{qid, rep, req:
[[start_ms, end_ms, bytes_out, file_kind], ...]}`, no keys, paths or content. About 6 bytes per request compressed;
a suite of 587 queries x 5 repetitions (~700 requests each) is roughly 12 MB. Another bandwidth model can re-time a
suite from these logs without running it.

## Reference results

Reference numbers are not kept in this file, because hand-copied numbers drift (they did). The
current reference is the latest generated report: `runs/s1k/report/latest_<experiment>/paper.md`
and `numbers.json`, produced by `trace-bench reproduce --tier s1k`.

## Hill climbing: scorecard and verdicts

`trace-bench compare BASE_RUN CAND_RUN` prints the scorecard (`src/trace_db/bench/scorecard.py`, `METRICS`)
for a baseline run and a candidate run, each with ≥ 5 (default 10) repetitions from fresh ingests.

- The headline is `DIMENSIONS`: per-query metrics are combined by geometric mean within each repetition,
  separately for point lookups (Q1, Q2, Q5, Q7) and search/analytics (Q3, Q4, Q6), plus storage, serving,
  appends and ingest. `--detail` adds the per-query rows (`METRICS`).
- Each metric is reported as mean ± sample standard deviation over repetitions (`n` = repeats).
- Exact metrics (bytes, read calls, files, footprint, fidelity) are deterministic (the determinism gate
  enforces it), so any change of 0.5% or more is real; smaller changes are reported as "same".
- Measured metrics (latency, throughput, engine-default I/O, ingest) are better or worse only when the means
  differ by more than 2 · sqrt(sd_base²/n_base + sd_cand²/n_cand) (a Welch-style test, about 95%); otherwise
  the verdict is "no detectable change". The ratio column is cand mean ÷ base mean.
- A candidate counts as progress when its targeted metrics improve and no other row is worse beyond what the
  experiment declared in advance. `trace-bench report` writes the same table to `scorecard.md` and the
  `scorecard` dataset.
