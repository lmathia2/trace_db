# Trace-store benchmark: baseline and hill-climbing contract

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

## Gates (a run is `valid` only if these pass)

| gate | rule |
|---|---|
| fidelity | every trace reconstructed from the store has the same canonical OTLP sha256 as the corpus |
| parity | every query instance's normalized result digest equals the oracle's |
| durability | *not yet tested*: zero acked events lost after crash, no partial batch visible |
| access | *not yet tested*: zero results from out-of-scope data |

The oracle (`trace_db.bench.workload.Oracle`) is plain Python over B0 and shares no query
engine with any adapter.

## Workload (frozen per tier: `data/workload/<tier>/queries.json`)

| class | what | instances |
|---|---|---|
| Q1 trace_open | span tree of one trace (skinny columns), plus one missing-ID control | 101 |
| Q2 call_input | exact input messages of one LLM call (sha256 + bytes) | 100 |
| Q3 filter | 1-day window × chat errors × model; 7-day window × tool name | 30 |
| Q4 text_search | exact substring in `status.message` / `error.type` / tool result, plus a zero-hit control | 9 |
| Q5 retry_chain | chat spans with the same parent and identical input (≥2) + run score outcome | 100 (half with retries) |
| Q6 cohort | full-corpus aggregates: benchmark×model, benchmark×harness, tool | 3 |

## Metrics (scorecard v2)

**Climb on deterministic metrics, guard with timing.** Every metric is computed by
`trace-bench`. "Ideal" is a computed floor, so each metric also shows how much headroom
is left.

### Gates
| gate | rule |
|---|---|
| fidelity | every stored trace reconstructs to the corpus's canonical OTLP digest |
| parity | every query instance matches the oracle (single client) |
| parity_under_concurrency | every op in the mixed sweep matches the oracle |
| parity_after_append | after the held-out traces are re-appended, the full workload matches the oracle |
| visibility | every appended batch becomes visible to an independent reader within 30 s |
| durability, access | *not yet tested* (crash/partial-publish and scoped-access fixtures) |

### Store-independent (`trace-bench analyze` → `data/workload/<tier>/analysis.json`)
| family | metric | definition |
|---|---|---|
| shape | calls per trace, chat error rate | from span ops and status |
| shape | call-input classes | each LLM call's input is **new**, **identical** (a retry), **extends** an earlier input (message-level prefix), or **mutated** (shares a prefix but history was rewritten). This is the TrajectoryDB paper's "context mutation" statistic. |
| shape | traces with mutation, traces with fork | fork = an earlier input extended by ≥2 different later inputs |
| shape | prefix-shared input share | bytes of each input already covered by an earlier input's prefix |
| dedup | payload ceilings | payload bytes: raw → exact-value dedup → message-level dedup (per trace / global), each also zstd-3 compressed |
| context | tokens per representation | raw trace, skinny timeline (no payloads; tool results ≤300 B, outputs ≤1 KB), gold evidence only |
| context | fit rate | share of traces fitting in 8K / 32K / 128K tokens |
| context | evidence coverage @ budget | gold evidence derived from trace structure for CQ1 outcome, CQ2 failed LLM calls, CQ3 tool errors and CQ4 final answer. **unit recall** and **complete rate** under raw-head, raw-tail and skinny-head truncation |

Tokens are estimated as UTF-8 bytes / 4 until a pinned offline tokenizer is staged.

### Store-dependent
| family | metric | deterministic? |
|---|---|---|
| footprint | store / OTLP+zstd; bytes by category; payload / dedup ceiling | yes |
| read I/O | bytes read, read calls (≈ range GETs), files opened per query class | yes |
| read amplification | bytes read ÷ bytes the query returns (Q2: the prompt's size) | yes |
| latency | warm (10 trials) and cold p50/p95/max; **p99 only when n ≥ 1000** | no |
| CPU | process CPU-ms per query (all engine threads) | no |
| concurrency | closed-loop sweep over 1/2/4/8/16 workers, 1000 ops each, mix 70% Q1 / 15% Q3 / 10% Q4 / 5% Q6: QPS, p50/p95/p99, **max QPS with p95 ≤ 50 ms** | no |
| IO density | bytes read/s at peak QPS ÷ bytes stored ("data temperature") | derived |
| append | 100 held-out traces in batches of 10: commit latency, **commit→visible** for a separate reader process (5 ms polls), files added, Q1 IO before/after (fragmentation cost) | partly |
| ingest | bulk build spans/s, MB/s, CPU-s, peak RSS | no |
| cost | S3 Standard list prices × stored GB and read calls: $/month, $/month per 1M traces, $ per 1M queries (mixed and per class) | yes (given prices) |

Cache modes:
- **warm**: one connection, unmeasured warmup pass, engine caches on.
- **cold**: a fresh in-process DuckDB per query. The OS page cache is *not* dropped.
- **accounting**: a fresh instance per query, 1 thread, file cache off, every read going
  through a counting fsspec layer.

## Hill-climbing rule

A new candidate's scorecard counts as an improvement only if all of these hold:
1. `valid == true` on the same tier, seed and `queries_sha256`.
2. It improves its target metric.
3. No query class gets worse than 1.10× the baseline in p95 bytes read, or 1.25× in p95
   warm latency.
4. The footprint ratio doesn't get worse, unless that is the stated trade-off.

## Running

```bash
uv sync --extra all
uv run trace-bench fetch                 # once, needs network (~470 MB)
uv run trace-bench corpus   --tier s1k
uv run trace-bench workload --tier s1k
uv run trace-bench analyze  --tier s1k
uv run trace-bench ingest   --tier s1k --adapter parquet_spans
uv run trace-bench run      --tier s1k --adapter parquet_spans
# -> <main checkout>/runs/s1k/parquet_spans/<stamp>_<experiment>/{scorecard.json,samples.jsonl,summary.md}
```

Experiments run in parallel git worktrees (`git worktree add ../trace_db-worktrees/<name> -b exp/<name>`).
Raw shards and corpora are shared from the main checkout's `data/`. Workloads and
stores are per worktree. Results from every worktree go to the main checkout's `runs/`,
tagged `<stamp>_<experiment>`.

To add a candidate, implement `trace_db.bench.adapters.base.Adapter` and register it in
`adapters/__init__.py`.

## Reference result: B1 `parquet_spans`, tier `s1k` (2026-12-10, M4 Max, DuckDB 2.0.1)

The run is valid: fidelity 998/998 and parity 343/343.

| | |
|---|---|
| canonical OTLP / OTLP+zstd / B1 store | 5,205 MB / 69.3 MB / **43.9 MB** (0.63× the floor) |
| B1 by category | payload 34.6 MB · attributes 4.9 · structure 3.4 · other 1.0 |
| ingest | 18.6 s · 3.1k spans/s · 279 MB/s canonical · peak RSS 7.7 GB |

| class | warm p50 / p95 ms | bytes read p50 / p95 | read calls p50 |
|---|---|---|---|
| Q1 trace_open | 2.1 / 2.3 | 1.0 / 1.2 MB | 51 |
| Q2 call_input | 6.2 / 13.7 | 8.0 / 8.5 MB | 73 |
| Q3 filter | 2.3 / 2.6 | 1.3 / 1.5 MB | 46 |
| Q4 text_search | 6.5 / 11.1 | 15.5 / 20.9 MB | 110 |
| Q5 retry_chain | 13.6 / 36.5 | 9.8 / 10.5 MB | 124 |
| Q6 cohort | 5.0 / 9.5 | 1.4 / 29.9 MB | 76 |

Raw-trace context is p50 275K tokens and p95 5.4M (estimated). 68.5% of traces exceed
128K tokens and 22.7% exceed 1M.

How to read this: zstd already removes most of the quadratic prompt repetition *at
rest* (118× on canonical bytes), so storage-only dedup has less headroom than the
"92 GB → 1.5 GB" figure suggests, because that one is measured against uncompressed
data. The repetition still costs **at read time** (Q2 decompresses ~8 MB to return one
prompt, Q1 opens every file's footer) and **in LLM context** (most traces don't fit a
128K window). Those are the axes to climb.
