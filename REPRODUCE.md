# Reproducing "Architecture Search for an S3-Backed Agent Trace Database"

This file explains how to rebuild the paper `docs/reports/final_s3_experiments.html` from nothing. The steps are:
download the pinned sources, build the dataset, build the two stores, generate the queries and their answers, start
the simulated S3, run the suites and recompute the scorecards. Every command below comes from the code in this
repository and from the records the experiments left (`setup.json`, build manifests and logs). Where something was
not recorded, this file says so.

The scripts in `scripts/reproduce/` are small drivers for the steps that have no command of their own. Expected
values are in `scripts/reproduce/expected/`. Our scorecards, one folder per experiment, are in
`results/experiments/`.

## Contents

1. Data: what is and is not shared
2. Hardware and software
3. Disk, memory and time
4. Stages, in order
5. Running one experiment
6. Which experiment gives which result
7. Checking that your data matches ours
8. What was not recorded

## 1. Data: what is and is not shared

The dataset is redistributed only in part. It combines 532 public sources (552 pinned sources were read; 20 gave
no runs).
Their licenses are mixed: 351 of the 532 state no license, which is not permission to share. Two are non-commercial
(cc-by-nc-4.0 and cc-by-nc-sa-4.0). One, PatronusAI/TRAIL, is gated, and its terms forbid resharing it outside a
gated or private Hugging Face repository. microsoft/AgentRx is also gated behind a form. `docs/DATA_SOURCES.md`
lists every source with its license and run count, and `docs/data_sources.json` holds the exact revision of each.

No trace data is shared. After the environment of section 4.1, the one command that rebuilds the pool of section 4.3
from the sources is:

```bash
PY=.venv/bin/python
.venv/bin/hf auth login                                  # a read token; accept TRAIL's and AgentRx's terms first
PYTHONPATH=src $PY -m trace_db.bench.release rebuild    # fetch + convert + verify
```

It replaces sections 4.2 and 4.3: it fetches every source at its pinned revision, converts each one under the shard
names the full corpus gave it, and checks all 1,923 shards against `scripts/reproduce/expected/pool_shards.sha256.jsonl`.
Continue with section 4.4. `docs/DATASET.md` describes the dataset (size, licenses, distribution, diversity) and
what the rebuild needs.

What is shared: the code (every experiment's code is a git tag named after the experiment, for example `X0043`),
the expected checksums and counts in `scripts/reproduce/expected/`, and our results in `results/experiments/`. Each
folder there holds the experiment's `setup.json` (command, commit, branch, code-patch digest, versions, hardware),
`experiment.json` (store, reader, S3 model), `code.patch`, `scorecard.json` and `scorecard.md`, any comparison it
was decided or evaluated by (`vs_*.json`), and one row per query and repetition (`rows/main.jsonl.zst`: query id,
class, times, request and byte counts, answer digest, no text). `results/experiments/index.json` lists them with
their verdicts and tags.

Trace content is data. Nothing here prints or stores trace text, queries or answers. Keep it that way: do not
commit anything under `data/`, `runs/` or `bundle/`.

## 2. Hardware and software

All results come from one machine, as recorded in every `setup.json`:

- Apple M4 Max, 16 cores, 64 GB of memory (Mac16,9), macOS 26.6.2 (arm64), local SSD.
- Python 3.12.10, DuckDB 2.0.1, PyArrow 26.0.1, NumPy 2.5.5, zstandard 0.26.0 (also LanceDB 0.42.1 and Lance 15.0.0,
  which the paper does not use). These are the versions in `uv.lock`; `uv sync` installs them.
- SeaweedFS 4.57 (`darwin_arm64_large_disk` build) as the S3-compatible server, and the DuckDB 2.0.1 `httpfs`
  extension for `osx_arm64`, both loaded from `bundle/` (no runtime downloads).

You need macOS on Apple silicon to run the simulated S3 as it is: the server runs under `sandbox-exec` with a
profile that allows only loopback connections, and the bundled binaries are `darwin_arm64`. We have not tried other
platforms.

Other tools: [uv](https://docs.astral.sh/uv/), git and git-lfs (repos with many small files are fetched with git),
curl, and a Hugging Face account whose token can read the two gated sources (accept their terms first).

## 3. Disk, memory and time

Disk. The corpus is 1.33 TB as JSON. You never hold it uncompressed, but the intermediate copies add up:

| What | Where | Size |
|---|---|---|
| Raw downloads | `data/raw/hf`, `data/raw/url`, `data/raw/labelled` | about 362 GB |
| Pool (zstd JSON lines, index, blobs) | `data/corpus/v3-pool` | about 235 GB |
| Span table (Parquet) | `data/stores/v3-full/parquet_pool` | 176 GB |
| Indexed store (baseline) | `data/stores/v3-full/parquet_indexed` | 182 GB, of which 61 GB index |
| Unnested store (final) | `data/stores/v3-full/parquet_unnested` | 127 GB core plus side tables; its steps files are hard links into the indexed store |
| S3 server copy of both stores | `data/s3` | 182 GB + 138 GB |

Plan for about 1.4 TB if you keep everything until the end. The raw downloads can go once the pool is built. The pool
shards are read by `workload-pool` and `workload_heldout`, and the span table by the indexed build. The unnested
store can rebuild the pool shards byte for byte (`python -m trace_db.bench.rebuild_corpus export`), so after the
stores are built the shards can go too.

Memory. Every data job runs through `trace_db.bench.guarded`, which keeps all guarded jobs on the machine under one
budget (`TRACE_DB_MACHINE_GB`, default 32 GB) and keeps 8 GB free. Builds take `--max-gb` (pool and load 16 GB by
default). A suite process may use 14.4 GB (DuckDB 5 GB, 12 threads). 32 GB of free memory is enough for every step;
our machine had 64 GB. The guard keeps its records in `~/.cache/trace_db/` (`TRACE_DB_MEMORY_DIR`,
`TRACE_DB_PORTS_DIR` move them).

Time, as recorded on our machine (blank where nothing was recorded):

| Stage | Time | Source |
|---|---|---|
| Download | not recorded | |
| Pool | 102 min, plus 14 min for 16 tasks on a second pass | `data/corpus/v3-pool/build.log`, `build-redo.log` |
| Span table | 86 min, peak 12.1 GB for all processes | `docs/BENCHMARK.md` |
| Queries (frozen set) | not recorded as one run; the held-out set, built the same way with 3 workers, took 2.3 h | `data/workload/v3-full-heldout/manifest.json` |
| Indexed store | 64 min, largest job 6.5 GB | `built.json` |
| Unnested store | 15 min, largest job 6.4 GB | `built.json` |
| Side tables, uploads | not recorded | |
| One suite, 3 repetitions | 0.5 to 1.3 h (X0043 0.8 h, X0033 1.3 h, X0059 2.3 h) | `experiment.json`, started to finished |

## 4. Stages, in order

Run everything from the root of a clone. `PY` is the project's interpreter:

```bash
PY=.venv/bin/python
```

### 4.1 Environment and bundle

System tools (macOS on Apple silicon; `sandbox-exec` and `curl` come with macOS):

```bash
xcode-select --install               # git, if not installed yet
brew install uv git-lfs              # or uv from https://docs.astral.sh/uv/; we used uv 0.10.9, git-lfs 3.7.1
git lfs install                      # once per user: some sources are fetched with git and LFS
```

Python and its packages: `uv sync` reads `.python-version` (3.12) and `uv.lock`, downloads Python 3.12 if needed,
and creates `.venv` in the clone. Use that interpreter for every command (`$PY` below); no other environment is
needed. The `bench` extra brings `huggingface_hub` and its CLI, `.venv/bin/hf`, used to log in for the gated sources.

```bash
uv sync --extra all                  # Python 3.12, versions from uv.lock; the `hal` extra decrypts HAL archives
scripts/reproduce/fetch_bundle.sh    # bundle/seaweedfs/weed and bundle/duckdb/httpfs.duckdb_extension, checksummed
```

Expected: `bundle ok: version 8000GB 4.57 7ccf7edd... darwin arm64`. The checksums are the ones the paper's machine
recorded: SeaweedFS archive sha256 `3bc4295f8944a283b419207a3950f0581d89e4b259b9b677df0ccb381d6f18a1`, binary
`7a310ba2cd3dcaec57bc56787628d5f633f7f9e74c28941d5ca74b8d798355a4`; httpfs extension
`883b9f2626acd76c4fbe30aa452101465ad0e46adc1fe26b6c36447743b3ba17`.

### 4.2 Download the pinned sources (needs network)

Skip 4.2 and 4.3 if you used `release rebuild` (section 1): they are the same steps, by hand.

```bash
.venv/bin/hf auth login                                     # a token that may read the gated sources
PYTHONPATH=src $PY -m trace_db.bench.cli fetch-all          # 547 Hugging Face datasets + 1 URL -> data/raw/hf, data/raw/url
PYTHONPATH=src $PY scripts/reproduce/fetch_labelled.py      # TRAIL, Who&When, CodeTraceBench, AgentRx -> data/raw/labelled
```

Each source is fetched at the revision pinned in `src/trace_db/bench/sources/catalog.py` (and
`sources/labelled.py`), every file is checked against that commit's tree, and the folder gets a `.fetched.json`.
Both commands resume. The URL source (TraceLab) is checked against its sha256.

### 4.3 The pool: every source converted to canonical OTLP

```bash
PYTHONPATH=src $PY -m trace_db.bench.cli pool --max-gb 16   # -> data/corpus/v3-pool/{shards,index,coverage,blobs}
```

Run it again until it reports no tasks to do (ours needed a second pass for 16 tasks). Every converted trace is
checked to rebuild its source unit exactly. Expected: 1,923 shard files (1,826 holding runs), 16,644,630 runs, and
1,333,539,700,077 bytes of JSON once decompressed. The sha256, size and line count of every decompressed shard are
in `scripts/reproduce/expected/pool_shards.sha256.jsonl` (section 7).

We built the pool in steps as sources were added (CodeTraceBench and AgentRx came last, with `pool --only <name>`).
Shard names come from a deterministic plan over the folders present, so one pass over all sources should give the
same shards. We have not tested a single pass.

`trace-bench dedup` (cross-repo duplicate labels) is not needed: no step below reads it.

### 4.4 The span table

```bash
PYTHONPATH=src $PY -m trace_db.bench.cli load-pool --max-gb 16   # -> data/stores/v3-full/parquet_pool
PYTHONPATH=src $PY -m trace_db.bench.cli sources                 # rewrites docs/DATA_SOURCES.md, docs/data_sources.json
git diff --stat docs/                                            # expected: no change
```

Expected: 16,644,630 traces, 770,789,773 spans, 1,752 files, 176,407,617,126 bytes. A file is moved into place only
if every trace in it rebuilds its pool digest.

### 4.5 Queries and their answers

```bash
PYTHONPATH=src $PY -m trace_db.bench.cli workload-pool           # seed 0, 15 per class and stratum -> data/workload/v3-full
PYTHONPATH=src $PY -m trace_db.bench.workload_heldout            # seed 20261216 -> data/workload/v3-full-heldout
```

The answers come from plain Python over the pool shards, never from a store. Expected:
`data/workload/v3-full/queries.json` with 587 queries and sha256
`4f3658c96abf10c0a34859b2d617d579a820422038b0bb68bc80d58f31089e24`, and the held-out set with 583 queries and sha256
`fd7d8cd1ac68481fc9629890f507bf1d61fec541321e07485fab9c7db9963a5c`. Its `manifest.json` must report
`"overlap_check": {"identical_instances": 0, "shared_traces": 0, "passed": true}`.

Our frozen set was also built in steps (the pool gained sources after the first build, and `workload-pool` resumes
from per-shard partial results). We have not checked that one run gives the same file. Our held-out set was built
from shards exported from the unnested store; those are byte-identical to the pool shards (`rebuild_corpus verify`),
and the module reads `data/corpus/v3-pool`.

### 4.6 The baseline store: indexed Parquet

```bash
PYTHONPATH=src $PY scripts/reproduce/build_indexed.py --max-gb 13          # -> data/stores/v3-full/parquet_indexed/batches/00000
PYTHONPATH=src $PY scripts/reproduce/upload_stores.py indexed-catalog       # catalog.json, batch 0
```

Runs are sorted by task and cut into 1,242 shards of about 1 GB of JSON. Each shard has steps, texts, terms,
postings and long-word files; the batch has a run table. Expected (`built.json`): 16,644,638 runs (8 runs carry two
trace ids), 1,242 shards, 770,789,773 rows, 348,375,695 texts. The store on S3 is 182.4 GB, 60.6 GB of it index.

### 4.7 The final store: unnested Parquet and its side tables

```bash
PYTHONPATH=src $PY -m trace_db.bench.unnested_build --out data/stores/v3-full/parquet_unnested/batches/00000
PYTHONPATH=src $PY scripts/reproduce/upload_stores.py unnested-catalog
```

The unnested store keeps the indexed store's runs, shards and steps (hard links, so both stores must be on one file
system) and stores each record as its shape and its distinct strings, with one word index per batch. Every record is
rebuilt from the finished files and compared with the original. Expected (`built.json`): 1,242 shards, 348,375,695
records, 481,596,626 strings, 126,960,209,528 bytes.

Then the side tables, in the order they were built. Each is built into a folder of its own and copied into the store
(`upload --to` takes a directory or an `s3://` store; a reader uses a table only if its manifest is there):

```bash
U=data/stores/v3-full/parquet_unnested
S=data/stores/v3-full/side
PYTHONPATH=src $PY -m trace_db.bench.tool_edges build --root $U --out $S/edges          # tools, errors (edges.json)
PYTHONPATH=src $PY -m trace_db.bench.tool_edges upload --out $S/edges --to $U
PYTHONPATH=src $PY -m trace_db.bench.unnested_extras build --root $U --out $S/extras    # rungroups, shard terms (extras.json)
PYTHONPATH=src $PY -m trace_db.bench.unnested_extras upload --out $S/extras --to $U
PYTHONPATH=src $PY -m trace_db.bench.skip_zones build --root $U --out $S/skip           # zones, callids (skip.json)
PYTHONPATH=src $PY -m trace_db.bench.skip_zones upload --out $S/skip --to $U
PYTHONPATH=src $PY -m trace_db.bench.errtext build --root $U --out $S/errtext           # errtext.json
PYTHONPATH=src $PY -m trace_db.bench.errtext upload --out $S/errtext --to $U
PYTHONPATH=src $PY -m trace_db.bench.runloc build --root $U --out $S/runloc             # run locator (runloc.json)
PYTHONPATH=src $PY -m trace_db.bench.runloc upload --out $S/runloc --to $U
PYTHONPATH=src $PY -m trace_db.bench.footers build --root $U --out $S/footers           # footer sidecar (footers.json)
PYTHONPATH=src $PY -m trace_db.bench.footers upload --out $S/footers --to $U
```

Only X0058 also needs the record-level text index of X0044:
`PYTHONPATH=src $PY -m trace_db.bench.textidx build --root $U` (into `$U/x0044/`).

The final store on S3 is 137.8 GB, 51.6 GB of it index.

### 4.8 The simulated S3

Start the server and leave it running (in its own terminal):

```bash
PYTHONPATH=src $PY -m trace_db.bench.s3local serve data/s3 --delay-ms 30
```

Expected: `ready: s3 on 8333, delayed by 30.0 ms on 8334`. This starts SeaweedFS from `bundle/seaweedfs/weed` under
`sandbox-exec` (loopback only), with credentials that exist only in `data/s3/s3.json`, and creates the bucket
`traces`. Your cloud credentials are never read. It also starts a proxy on 8334, which only the upload below waits
for.

Copy both stores to it (straight to the server, resumable):

```bash
PYTHONPATH=src $PY scripts/reproduce/upload_stores.py indexed-s3     # s3://traces/full
PYTHONPATH=src $PY scripts/reproduce/upload_stores.py unnested-s3    # s3://traces/unnested
```

For X0058, also `PYTHONPATH=src $PY -m trace_db.bench.textidx upload --root $U` (to `s3://traces/unnested/x0044/`).

Readers never talk to the server directly. Each suite starts its own proxy on its own port (8400 and up) that applies
the S3 model of the paper, instrument `s3-v5`, defined in `s3local.MODEL`:

| Parameter | Value |
|---|---|
| Wait for the first byte | 30 ms per request |
| Bandwidth per connection | 90 MB/s |
| Total bandwidth | 2,000 MB/s |
| Request rate (GET and HEAD) | 5,500 per second |

The model has no randomness: token buckets are "free at" times. The proxy counts requests and bytes by kind of
file. An experiment may carry its own model (`s3_model`, the S3 sensitivity runs), recorded as instrument
`s3-v5/<label>`. Experiments X0001 to X0018 ran on the older instrument `s3-v4`; their checkouts bring their own
proxy, so the tag reproduces the instrument too. Experiments are only compared within one instrument.

Optional: `PYTHONPATH=src $PY -m trace_db.bench.governor --high 11 --low 8` pauses low-priority builds while a suite
runs. We ran it during the search.

### 4.9 Check the data

```bash
python3 scripts/reproduce/verify_inputs.py
```

Section 7 explains the checks.

### 4.10 Run the suites

Every experiment runs from a checkout of its own code. One at a time, as the paper did:

```bash
scripts/reproduce/run_chain.sh                 # X0033 X0032 X0035 X0043 X0049 X0050 ... X0082 X0029 X0031 X0034
scripts/reproduce/run_s3sens.sh                # X0061 to X0074, then runs/s3sens/report.json
```

Or one at a time, as in section 5. The chain resumes: run it again after a stop and finished repetitions are skipped.

### 4.11 Recompute the scorecards and compare

```bash
PYTHONPATH=src $PY -m trace_db.bench.cli exp score X0043                     # rescore from rows -> runs/experiments/X0043/scorecard.{json,md}
PYTHONPATH=src $PY scripts/reproduce/compare.py X0033 X0043                  # final vs baseline, your runs
PYTHONPATH=src $PY scripts/reproduce/compare.py results/experiments/X0043 X0043   # our run vs yours
PYTHONPATH=src $PY scripts/reproduce/cold_client.py                          # Table 10
```

`compare.py` gives the paper's comparison (Appendix B.5): the geometric mean of per-query time ratios with a 95%
bootstrap interval (1,000 resamples, seed 7), the same for look-ups and scans, the median and 95th percentile, the
change in queries over 5 s, bytes and requests, and the keep rule. On our rows, `compare.py X0033 X0043` gives
0.304 (0.28 to 0.323) per query, 0.312 for look-ups, 0.326 for the 95th percentile, 6 fewer queries over 5 s and
0.286 of the requests, as in the paper.

Each folder in `results/experiments` carries the per-query rows and the job events of its suite
(`rows/main.jsonl.zst`, `rows/main.trace.jsonl.zst`), so `compare.py` rescores it exactly, peak memory included.
`scripts/export_results.py` regenerates the folder from `runs/experiments`.

## 5. Running one experiment

```bash
scripts/reproduce/checkout.sh X0043        # worktree ../trace_db-repro/X0043 at tag X0043, plus its code.patch if any
scripts/reproduce/run_suite.sh X0043       # its suite, its own repetitions; log in runs/experiments/X0043.log
cat runs/experiments/X0043/scorecard.md
```

What these do, so you can do it by hand:

1. `git worktree add --detach ../trace_db-repro/X0043 X0043`. Re-measures and evaluation runs ran their commit with a
   small patch (to the harness, or the baseline reader on newer code). If the experiment's `setup.json` has a
   `patch_sha256` other than the empty file's (`e3b0c442...`), apply `results/experiments/X0043/code.patch` with
   `git apply` after checking its sha256.
2. Install the experiment's queue entry: `python3 scripts/reproduce/install_queue.py X0043`. The suite reads its store,
   reader settings, repetitions and query file from `runs/experiments/queue.json`. The entries are in
   `scripts/reproduce/queue.json`. They are installed standalone: the parent is cleared and the run is marked as a
   re-measure, so it is scored but not decided against a best you have not run. Evaluation runs keep their reference;
   run it first. `--keep-parents` installs them as recorded.
3. With the S3 server running, from the worktree: `TRACE_DB_NICE=0 PYTHONPATH=src <clone>/.venv/bin/python -m trace_db.bench.suite X0043 --reps 3`.

The suite runs all 587 queries (583 for the held-out runs) in batches of 40, each batch in a fresh guarded process
with 12 DuckDB threads, 5 GB for DuckDB and 14.4 GB for the process. Each query runs twice; the first run is timed,
and the first query of each process and of each class within a process is timed on its repeat run instead. It counts
only if every answer matches the frozen answer digest and no process exceeds 14.4 GB. Results go to
`runs/experiments/X0043/`: `setup.json`, `experiment.json`, `arms/main/queries.jsonl` (one row per query and
repetition), `arms/main/trace.jsonl` (job events), `arms/main/requests.jsonl.zst` (every S3 request: start, end,
bytes, file kind), `scorecard.json` and `scorecard.md`.

Data and results are shared: a worktree reads `data/` and writes `runs/` of the main checkout
(`trace_db.bench.paths`).

## 6. Which experiment gives which result

| Paper | Experiments | How |
|---|---|---|
| Main result, baseline and final (Tables 1, 12, 16; Figure 8) | X0033 (baseline), X0043 (final), X0049 (X0043 with the locator as a DuckDB table, merged on main) | `compare.py X0033 X0043`, `compare.py X0033 X0049` |
| The climb (Appendix C, Figures 6 and 7) | X0001 to X0043 in `results/experiments/index.json`; s3-v5 re-measures X0028, X0029, X0031, X0032, X0033, X0034 | `compare.py PARENT ID` |
| Lineage on one model (Table 8) | X0034, X0029, X0031 against X0033 | `compare.py X0033 X0034` and so on |
| A/A calibration | X0050, X0051 (X0043's code again) | `compare.py X0043 X0050` |
| Ablation (Appendix D) | X0052 to X0055 against X0049; X0056, X0057 against X0033 | `compare.py X0049 X0052` and so on |
| Held-out queries (Table 9) | X0059 (baseline), X0060 (final) on the 583 held-out queries | `compare.py X0059 X0060` |
| S3 sensitivity | X0061 to X0074 on 138 queries, 2 repetitions | `run_s3sens.sh`, then `runs/s3sens/report.json` |
| Cold client (Table 10) | X0033, X0032, X0035, X0043, X0049 | `cold_client.py` |
| Concurrent users (Table 11) | one service process per design, 200 queries at 1, 2, 4, 8 clients | `python -m trace_db.bench.service baseline\|final --n 200 --port 8420` |
| X0044 in full | X0058 | needs the X0044 text index (4.7, 4.8) |
| Shared disk cache | X0082 against X0049 | `compare.py X0049 X0082` |
| Dataset (Table 2, Appendix A) | | `docs/DATA_SOURCES.md`, from `trace-bench sources` |

Only the 34 experiments in `scripts/reproduce/queue.json` can be rerun: they have a tag and (except X0038, whose
scorecard was not kept) a folder in `results/experiments/`. The paper also mentions earlier pilots and discarded
ideas (X0004, X0008, X0017, X0019 to X0027, X0036, X0037, X0041, X0042, X0044 to X0048, X0079, X0080) whose run
folders were not kept. They have no tag and no results here; the paper describes them, and X0044's idea is
measured in full by X0058.

The concurrency runs wrote `runs/service/<design>/concurrency.json`. The final design ran from commit `cbce79d`
(now on main) with the X0043 spec; the baseline ran the X0033 spec from a checkout of `b0dd979` (see section 8).

Costs (Appendix L) are the scorecards' request counts and store sizes at the prices stated in the paper.

## 7. Checking that your data matches ours

`python3 scripts/reproduce/verify_inputs.py` compares your files with `scripts/reproduce/expected/checksums.json`.
It hashes only small files and reads the build manifests; it never hashes a multi-GB store file.

| Check | Expected |
|---|---|
| `data/workload/v3-full/queries.json` | sha256 `4f3658c96abf10c0a34859b2d617d579a820422038b0bb68bc80d58f31089e24`, 587 queries, pool digest `f79e6c4577f12b1af985a9c754fae4ac7b49d72f03e3226b6ff3bd12378ef19a` |
| `data/workload/v3-full/cohorts.json` | `c7fee7e03db95d8433a5637aa47e0bc7eefe44d3b00a5b52ec72cd1566ca1c9b` |
| `data/workload/v3-full-heldout/queries.json` | `fd7d8cd1ac68481fc9629890f507bf1d61fec541321e07485fab9c7db9963a5c`, 583 queries |
| `data/workload/v3-full-heldout/queries-raw.json` | `a05407ca7e12ebf31875115000d1d1d9d0fc901388553bce7442efa4a0c77f4e` |
| `data/workload/v3-full-heldout/cohorts.json` | `66cc6c3dd860ce1b1027de806dcffd55ac2b0cfa8ca41d74eee0de998b7b2c7d` |
| `parquet_indexed/batches/00000/ident.json` (the span table's 1,752 files and their sizes) | `22c52c01d9eafcfcf3e6d0e16026e42078d788738c7941af02d3690df1451c2f` |
| `parquet_unnested/catalog.json` | `c36609f07c922d62959d11ba7b02b4219a01778b1d1b0c74f254c214b2f9de0d` |
| `runs/s3sens/subset.json` (after `s3sens plan`) | `f135308acbad4cf495bec31d38b31906ef5b076252a6baf8fb6360dac389f1c9`, 138 query ids |
| `docs/data_sources.json` after `trace-bench sources` | unchanged |
| `built.json` of both stores | runs, shards, rows, texts, strings, postings and bytes per file kind |
| side-table manifests (`edges.json`, `extras.json`, `skip.json`, `errtext.json`, `runloc.json`, `footers.json`) | rows, bytes and the sha256 of each table |

`--side-tables` also hashes the side tables themselves (about 0.9 GB). `--pool-shards` decompresses every pool shard
and compares its sha256, size and line count with `expected/pool_shards.sha256.jsonl` (hours).

Query files and pool shards are produced by plain Python and should match exactly. Parquet sizes and digests can
change with another library version even when the content is the same, so if a Parquet digest differs, compare the
row counts first. Timings will differ on other hardware. Request and byte counts depend only on the code and the
data, up to DuckDB's own variation: two runs of X0043's code (X0050, X0051) made 152,133 to 153,191 requests for one
pass of the 587 queries.

## 8. What was not recorded

- The download time, the time of the side-table builds and of the uploads.
- The frozen query set and the pool were built in steps as sources were added; a single pass has not been checked
  against the recorded checksums.
- The output folders of the side-table builds were not kept for `edges` and `extras`; the folder names in 4.7 are
  ours. The `--out` of `unnested_build` is inferred from the store's layout (`batches/00000`).
- The indexed store was built in two steps: its shards first, then the long-word tables added by a helper that calls
  the same function (`indexed_build.long_words`). The current code does both in one run. The local `catalog.json`
  of the indexed store was published before that, so its `bytes` field (169,828,596,671) leaves out those tables.
- The unnested store has a folder `batches/00000/aside/` that was not uploaded to S3; what it held was not recorded.
- The baseline concurrency run used a checkout of `b0dd979` with the service harness added; the exact files were not
  recorded. Running `service baseline` from main uses the baseline reader of main instead.
- The figures of the paper were drawn from these results by hand-written page code; there is no script that
  regenerates the HTML.
- X0035 ran on `3749f11`, the merge of main into its branch (tag X0035); the idea itself is commit `c1e5e8d`.
