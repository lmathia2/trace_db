# Experiment loop

How the storage and retrieval experiments are run, scored and followed up. The loop climbs one scorecard. Models are
set in `src/trace_db/bench/loop.json`.

## Scorecard (v4)

Every experiment is one candidate: a store and a reader. Each is measured the same way, by `trace_db.bench.suite`:

- all 587 frozen queries, read from the simulated S3 (30 ms a request, no bandwidth limit), with the report's tuned
  S3 settings (12 threads, DuckDB 5 GB, 14.4 GB per process);
- 5 repetitions; each runs the queries in chunks of 40, every chunk in a new guarded process; a chunk that runs out
  of memory is retried one query per process;
- each query runs twice in a row and the second run counts, as in the report;
- one proxy per experiment, so experiments running together do not mix their request counts.

| Part | Measure |
|---|---|
| Gates | 587/587 right in every repetition; peak memory within 14.4 GB |
| Headline | Queries over 5 s, median over repetitions, with the lowest and highest |
| Exact | S3 requests and GB read per query and per class |
| Look-ups | Median time of Q1, Q2 and Q7 |
| Space | Store GB and index GB |
| Against the parent | Geometric mean of per-query time ratios, with a 95% bootstrap interval over queries |
| Guards (BENCHMARK.md) | No class more than 1.25x slower at p95, or 1.10x more MB read |

Each experiment keeps only its setup (command, commit and code patch, to run it again), a row per query and
repetition (times, digest, requests and MB by file kind), job events, and its scorecard.

## Keep or discard

`ledger.decide` compares a finished experiment with the current best (`runs/experiments/best.json`):

1. **CRASH** if a gate fails.
2. **KEEP** if the guards hold and it has fewer queries over 5 s; or the same and at least 10% fewer GB read; or the
   same and the whole interval of its time ratio below 1. A kept candidate becomes the best, its code is merged, and
   new candidates start from it.
3. **DISCARD** otherwise; its code stays on its branch.

Every decision goes to `runs/experiments/decisions.jsonl`. `ledger.pareto` keeps, for each query class, the
experiment with the lowest p95: a candidate that wins only one class is kept for later combination.

## Roles

| Role | Model | Does |
|---|---|---|
| Orchestrator | Opus 5.5 (main session) | schedules, runs `decide`, merges kept code |
| Reviewer | Opus 5.5, high effort | reads finished experiments (rows, S3 counts by file kind, Pareto archive), reorders the queue, proposes new candidates and combinations, each with the evidence |
| Implementer | Sonnet 5.5, medium effort | builds and runs a proposed candidate in its own worktree, exactly as specified |
| Tracker | Sonnet 5.5, low effort | checks jobs, updates queue status and progress, regenerates `EXPERIMENTS.md` and the dashboard data, commits |

## Scheduling

The queue is `runs/experiments/queue.json`, one entry per candidate: priority, memory, dependencies and why.
When an experiment finishes: score it, decide, run the reviewer, then start the highest-priority candidates that
fit in 32 GB for all experiments together (keeping 8 GB free). Two suites fit at once.
