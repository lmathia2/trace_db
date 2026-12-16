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

`ledger.decide` compares a finished experiment with the current best (`runs/experiments/best.json`), metric by
metric (`ledger.compare`). Each metric is a ratio, candidate over best, lower is better (for queries over 5 s, the
difference), with a 95% bootstrap interval. Every resample draws the queries with replacement and, for each drawn
query, one repetition of each side, so the interval covers both the query mix and run-to-run noise.

| Headline metric | Measure |
|---|---|
| time_all, time_lookup, time_scan | Geometric mean of per-query time ratios: all queries, look-ups (Q1, Q2, Q7), the rest |
| p95_time | p95 over all queries |
| over5 | Queries over 5 s (difference) |
| gb_read, requests | S3 bytes and requests, summed over the queries |
| peak_gb, store_gb, index_gb | Single numbers, no interval: a change counts past 10%, 1% and 1% |

A metric is **better** if its whole interval is below 1 (below 0 for over5) and **worse** if its whole interval is
more than 5% above 1 (above 0 for over5). Each query class's time ratio is checked for "worse" the same way.

**Space against time.** Time is worth three times space (`SPACE_TIME` = 1/3), on point estimates: a store that
grows by g% is not counted worse if some time metric (all, look-ups, other, p95) is significantly better by at least
g/3 %; a time metric that is worse by d% is not counted worse if the store shrinks by at least 3d%. Index size
follows the store. A traded metric is marked "traded": it no longer blocks KEEP and leaves the count of metrics.
Correctness, queries over 5 s and per-class regressions are never traded.

**Decisive space win.** A store at least 25% smaller (`DECISIVE_SPACE` = 0.75) is kept even if slower: its time
and per-class regressions are accepted and recorded as "traded". Correctness, memory and queries over 5 s still
must not get worse.

**Decisive wins.** The report's goals are every query under 5 s and fast queries from S3. A candidate with fewer
queries over 5 s (whole interval below 0), or a time ratio (all, other, or p95) whose whole interval is at or below
0.8, is kept without the majority rule, as long as nothing is worse.

1. **CRASH** if a gate fails: any wrong or failed query in any repetition, or memory over budget.
2. **KEEP** if nothing (metric or class) is worse after trades, and it is either better on more than half of the
   remaining headline metrics or has a decisive win. It becomes
   the best, its code is merged, and new candidates start from it.
3. **DISCARD** otherwise; its code stays on its branch.

Each decision and its reasons go to `runs/experiments/decisions.jsonl`, and the full comparison to the
experiment's `vs_best.json`. `ledger.pareto` keeps, for each query class, the experiment with the lowest p95, so a
candidate that wins only some metrics or classes can be combined with others later.

**All experiments stay comparable** (user, 2026-12-15). Propose a change to the instrument (simulated S3,
proxy, suite) or to how a metric is computed only if it can be recomputed for every past experiment from its
replay folder (rows, per-kind counts, per-request timing), or if the proposal includes re-measuring every
affected experiment. Scores from different instrument versions are never compared.

**Stopping and minimal experiments** (user, 2026-12-15). The loop continues only while each review round's kept
arm moves the current best by at least 10% (whole 95% interval at or below 0.90x) on median query time (p50), tail
query time (p95) or store size (``ledger.progress``); moving the tail counts as much as moving the median. The first
round that falls short ends the loop (counted from R006). p50 is measured for this rule only and is not part of the
keep decision. Each round proposes at most 2 arms; no full suite runs without a pilot that shows the decisive gain;
no combination arm unless both parts were kept (exception approved by the user, 2026-12-15: X0042 compact store, index term ids plus chunk dedup, from the P-STORE pilot).

**Goal** (user, 2026-12-15; LanceDB taken off 2026-12-16 after X0045). The experiments look for a better use of
databases (DuckDB, SQLite) with S3
as the object backing store. Prefer DB-native configurations (the engine's own indexes, pruning, full-text search,
layouts it exploits) to more custom reader code; a candidate that matches the scorecard with far less custom code
is a win, and every proposal states how much custom code it adds or removes.

**Dashboard** (user, 2026-12-15: help steer toward the goal; tables over visuals; no per-experiment detail beyond a
sortable scorecard with what each experiment explored). The page has five tables, from ``exp dashboard``: goal
(baseline / best / target), decisions for the user, what worked (approach, architecture area, measured effect,
lesson), promising directions (expected effect, cost, evidence) and the scorecard (ov_*.json). The lessons,
directions and decisions live in runs/experiments/overview_notes.json: the reviewer rewrites them each round from
measured evidence only, and the tracker uploads the ov_*.json files with the other datasets.

**Exploration and screening** (user, 2026-12-15: explore diverse candidates, escape local minima, use past
experiments intelligently). Every review round:
1. Builds a candidate pool of at least 6 ideas spanning at least 3 *system families* (store layout, engine/index
   type, reader, I/O and caching, compression), not only refinements of the current best's reader. The archive is
   kept per family and lever (patterns.json): families never tried, or tried only once, are favoured.
2. Screens every idea offline before any build, by counterfactual replay: re-score the best's stored per-query rows
   and per-request logs with the idea's predicted per-query effect (bytes, requests, CPU), giving a predicted
   time_all / store interval and an upper bound. Ideas whose upper bound cannot clear the stop bar are cut here.
3. Discounts predictions by the reviewer's own track record: every earlier prediction is compared with its pilot or
   suite result (calibration table in the review), and the shrink factor is applied to new predictions.
4. Screens a *Pareto merge* (user, 2026-12-15): the union of Pareto-optimal configurations, taking for each query
   class (or each dimension: time, store, peak) the experiment that is best on it, as one candidate (e.g. a per-class
   reader route). Score it from stored rows, deduplicated by code, with the winner picked on some repetitions and
   scored on the held-out ones (cross-validation), so noise does not pass for a gain. Such a merge may combine parts
   that were not kept, as an exception to the combination rule, if it passes this screen. A merge that passes is
   built and run as a full suite with that configuration (user, 2026-12-15): its parts were already measured, so it
   needs no separate pilot.
5. Picks at most 2 arms: the best exploit (refines the best) and the best explore (another family), each pilot-gated.
   A round counts towards the stop rule only if it included an explore arm, so the loop does not stop in a local
   minimum.

**First-run timing** (user, 2026-12-15). Each query is timed on its first run in its process (``s_first``); the
repeat run re-executes the identical query and lets engine caches answer it, which is not a storage or retrieval
gain. The first query of every process also pays the process start (opening the store, loading hint tables): it is
timed on its repeat run and the start is reported once as ``startup_s``. Bytes, requests and peak are still
counted on the repeat run. Every scorecard was recomputed from stored rows, and the keep chain was replayed on
s3-v4 (runs/experiments/replay_first_run.json): X0009, X0011 and X0018 become DISCARD, the best is X0014. X0015+
(look-up CPU cut) load hint tables at start: ~19-24 s per process against ~0.25 s before.

**Division of labor** (user, 2026-12-16, matching the evidence so far): DuckDB does SQL execution, vectorized
Parquet decoding, column projection and HTTP/footer caching; small external indexes (in-memory run hints,
X0044's record-level text index) decide which byte ranges DuckDB reads. An arm that moves locating into DuckDB
(X0046) must match this on look-ups, not only on code size.

**Simplifications** (user, 2026-12-16): an arm that removes custom code in favor of an engine feature with the
same scorecard (look-ups within 5%, all digests right, peak within +0.3 GB) is merged on a passed S3 pilot,
outside the keep rule (first: X0046b, run locator as a DuckDB in-memory table).

**End of the loop** (user, 2026-12-16): finish X0046b (merge on a passed pilot) and X0044 (pilot; full suite if
it removes >=3 slow queries). One more round only if X0044's audit finds slow queries that are not dense (must
read less than ~10 GB) and have a known fix; otherwise stop and write the final report. History-only
re-measures (X0029-X0031, X0034) dropped.

**Slow queries in the stop rule** (user, 2026-12-16): a round also counts as progress if a kept arm removes at
least 3 queries over 5 s with its whole interval (``ledger.STOP_OVER5``). The 12 slow text searches are 2% of the
587 queries, above p95, so p50/p95 alone cannot see them.

**Deployment target** (user, 2026-12-15): a long-running query service, so process start-up and one-off
per-class warm-up (hint tables loaded on the first query of a class) do not count. Scoring sets them aside for every
experiment, from stored rows: the first query of each class in each process is timed on its repeat run
(``ledger.mark_firsts``). Instrument s3-v6 (an untimed warm-up query set per process) was tried and abandoned as the
default: its text-search warm-ups cost minutes per process on the baseline store. It stays opt-in.

**Small class slowdowns.** A query class counts as regressed only if its interval is more than 5% worse *and* its
median slows by at least 10 ms (`CLASS_MIN_S`; set by the user on 2026-12-15). Smaller slowdowns are shown as
"minor" and do not block a KEEP.

## Stopping and resuming

Transient failures (S3 timeouts, refused connections, and DuckDB's own "Out of Memory Error", which it hits
nondeterministically) are rerun once on resume in a fresh process, for every experiment alike; the rerun's result counts.


Each query run is written the moment it finishes, so stopping loses at most the queries in flight. To resume, run
`python -m trace_db.bench.suite <id>` again: repetitions and queries already written are skipped, a half-written
last line is ignored (that query runs again), and a proxy left on the experiment's port is reused. Each run writes
its process id to `run.json`; on every iteration the loop calls `ledger.stale()` and restarts any experiment marked
running whose process is gone.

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

## Parallelism

Keep the 32 GB busy. Every data job (suite chunks, builds, pilots) runs through `trace_db.bench.guarded`, which
shares one machine-wide budget (`TRACE_DB_MACHINE_GB`, 32): each job registers its reservation in
`~/.cache/trace_db/memory/`, and a job starts only if its estimate fits beside the larger of every other job's
reservation and its measured use, with 8 GB of the system kept free. A job that does not fit waits; nothing has to
be scheduled by hand. Suite chunks reserve 1.5x what the same chunk used in an earlier repetition (13 GB the first
time), so a suite typically holds 1-2 GB and only its text-search chunks hold more.

So at all times: up to three suites (CPU: 16 cores; ports 8400, 8420, 8440, ... one block of 20 each), plus
implementers building and piloting the next candidates. Pilots use their own ledger root
(`TRACE_DB_RUNS=runs/pilots`) so they stay off the leaderboard. Each chunk's event records the load average, since
experiments that overlap add timing noise; bytes and requests are unaffected. CPU: guarded jobs run at nice 10
unless started by a suite (`TRACE_DB_NICE`), so builds and pilots fill idle cores without slowing timed runs.
At most two timed runs (suites and pilots) go at once; a third waits for a slot. A CPU governor
(`python -m trace_db.bench.governor --high 11 --low 8`, keep it running) pauses the busiest low-priority job when
the whole machine uses more than 11 of its 16 cores, and resumes it below 8, which leaves the timed runs and the
person using the machine their CPU. After a suite, compare its per-repetition times with the logged load; a repetition run under heavy load can be
run again when the machine is quieter.

## Storage

Every queue entry lists the files it creates (`artifacts`: local paths or globs under the main checkout, and
`s3://` keys or prefixes). After every decision the loop runs `python -m trace_db.bench.cleanup` (dry run) and
`--apply`: it removes the artifacts of discarded, crashed and dropped experiments unless the experiment holds the
best p95 of some query class, is the current best, or a queued entry depends on it; and pilot ledgers and raw pilot
outputs once the experiment is decided. Source data, unlisted stores and the ledger folders are never removed. If a
new kind of output is created, add it to the entry's `artifacts` when the entry is queued. Check `df` each
iteration; SeaweedFS refuses writes when the disk is nearly full (compact it with
`curl "http://127.0.0.1:9333/vol/vacuum?garbageThreshold=0.05"` after deleting from it).

**Source copy.** Since 2026-12-15 the Parquet store `data/stores/v3-full/parquet_unnested` is the source copy of
the v3 corpus: `rebuild_corpus verify` showed all 1923 corpus shards rebuild byte for byte (16.6M lines, 1.33 TB
decompressed), so the 208 GB of zstd shards were deleted. Never rewrite or delete the store's base files;
experiments only add files. Anything that reads `data/corpus/v3-pool/shards` needs them exported first:
`python -m trace_db.bench.rebuild_corpus export --store data/stores/v3-full/parquet_unnested --corpus
data/corpus/v3-pool --layout data/corpus/v3-pool/layout.parquet --out data/corpus/v3-pool/shards`, checked
against `shards.sha256.jsonl`. See `data/corpus/v3-pool/SOURCE.md`. The raw downloads (`data/raw/hf`,
`data/raw/leaderboard`) were deleted the same day.

## Tracker steps (Sonnet, low effort)

Run from `/Users/mathiasl/src/trace_db-worktrees/leaderboard` with
`PYTHONPATH=src ../report-v3/.venv/bin/python -m trace_db.bench.cli exp ...`:

0. (Opus 5.5, medium effort, as its own agent: the user's choice) Precompute the explanations, once per
   decided experiment, into its queue entry (the page only reads them):
   - `summary`: 2-3 self-contained sentences a newcomer understands without experiment IDs: what the system is
     and its headline result.
   - `system`: {storage, indexes, query_engine, s3_access, compute, new_vs_parent}, each 1-2 concrete sentences
     (formats, engines, file kinds and sizes, settings and what they mean).
   - `lever` (one of: Read less data, Fewer round trips, Overlap I/O and CPU, Less CPU in the reader, Compress /
     dedupe more, Combine changes) and `finding`: one sentence, what happened and why.
   - `adds`: one self-contained sentence, what this configuration changes (`adds_by: "inferred"` if you wrote it).
   - `notes_base`: 2-4 short bullets, the key differences from the baseline X0001 and why they help or hurt.
   - `notes_parent`: 2-4 short bullets reflecting on this experiment against its parent: what changed, and
     which scorecard differences (ratios with intervals in its scorecard.json `vs_parent`) it explains.
   Work from the suite settings in both experiments' experiment.json, `git log`/`git diff --stat` and the
   changed functions between their branches (or merge commits on main), and the scorecards. Skip entries
   that already have all three. Never from trace text, queries or answers.
1. `exp board` (writes docs/reports/v3/EXPERIMENTS.md) and `exp dashboard` (writes runs/experiments/
   dashboard.json, scorecards.json, next_arms.json, decisions.json, pareto.json, leaders.json, patterns.json).
2. Upload the five files to the dashboard artifact (slug `314a0f9c-c40c-4de6-a720-ff059a8c32ce`) with
   `upload_asset`, named experiments.json, scorecards.json, next_arms.json, decisions.json, pareto.json, leaders.json, patterns.json.
3. `db_list` collection `datasets` for the current versions, then one `db_write` of `update` ops on
   datasets/arms, cards, next, decisions, pareto, leaders, patterns: `source.url` = the new blob url, `updated` =
   {at: now UTC, by: "Claude"}, with ifVersion.
4. Commit the board (if changed) in the worktree, fast-forward main in /Users/mathiasl/src/trace_db, push.
Never print trace text; report counts only.
