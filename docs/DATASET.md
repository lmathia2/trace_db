# The dataset: agent traces v3

The corpus behind the paper (`docs/reports/final_s3_experiments.html`): 16,644,630 AI-agent runs from
532 public sources, each converted to one canonical OTLP/JSON trace (1.33 TB of JSON, 223.8 GB as zstd shards).

**No trace data is redistributed here.** Every source is downloaded from its own host at the revision pinned in
`docs/data_sources.json`, converted with this repository's converters, and each of the 1,923 shards is checked
byte for byte against the corpus the paper used (`scripts/reproduce/expected/pool_shards.sha256.jsonl`). What you
download stays on your machine and stays under its source's license. See [Rebuild](#rebuild-the-corpus-byte-for-byte).

Numbers on this page come from `docs/dataset_stats.json` (`python -m trace_db.bench.release stats`, over the pool
index) and the manifests in `docs/dataset/`.

**Licenses.** Each source keeps its own license. `docs/dataset/sources.jsonl` lists every source with its URL,
pinned revision, license, license class and run count; `docs/dataset/shards.jsonl` maps every shard to its source,
license class and expected SHA-256. Below, *redistributable* means a license that allows redistribution: permissive
ones, two non-commercial ones (CC-BY-NC, CC-BY-NC-SA: use those runs under those terms only) and two copyleft ones.
*Restricted* means no license stated (not a permission to share), a custom license not yet reviewed, or gated
access (PatronusAI/TRAIL, microsoft/AgentRx: accept their terms first; TRAIL's terms forbid resharing it outside a
gated or private repository). `release --released` limits every step to the redistributable sources. When you use
a source, follow its license and credit its authors.

## Size

|  | Redistributable licenses | Restricted | Full corpus |
|---|---|---|---|
| Runs (traces) | 16,177,354 | 467,276 | 16,644,630 |
| Sources with runs | 161 | 371 | 532 |
| Spans | 751,780,661 | 19,009,112 | 770,789,773 |
| Model calls | 221,765,045 | 5,259,056 | 227,024,101 |
| Canonical JSON | 1.16 TB | 173.8 GB | 1.33 TB |
| Shards (zstd) | 191.9 GB | 31.9 GB | 223.8 GB |
| Shard files | 1,020 | 903 | 1,923 |

## Licenses

| License class | Group | Sources | Runs | Share of runs | JSON | Share of bytes |
|---|---|---|---|---|---|---|
| permissive | redistributable | 157 | 16,167,050 | 97.1% | 1.16 TB | 86.7% |
| non-commercial | redistributable | 2 | 5,425 | 0.0% | 3.5 GB | 0.3% |
| copyleft | redistributable | 2 | 4,879 | 0.0% | 0.3 GB | 0.0% |
| no license | restricted | 351 | 289,772 | 1.7% | 153.1 GB | 11.5% |
| other | restricted | 18 | 177,327 | 1.1% | 20.5 GB | 1.5% |
| gated | restricted | 2 | 177 | 0.0% | 0.2 GB | 0.0% |

## Format

`shards/<task>.jsonl.zst`: one trace per line, canonical OTLP/JSON (`resourceSpans` → `scopeSpans` → `spans`), each line
its own zstd frame, so `index/<task>.jsonl` (one row per trace: trace id, source, path in the source, format, harness,
spans, model calls, day, bytes, SHA-256, offset and length in the shard) gives random access. `coverage/<task>.jsonl`
records every source file the shard was made from and what became of it. `blobs/` holds binary payloads that traces
reference as `{"$blob": sha256}`. Every trace was checked to convert back to its source unit exactly.

Read a shard with any zstd tool (`zstd -dc data/corpus/v3-pool/shards/00000-6fcced86a064.jsonl.zst | head -1`),
or the index with DuckDB:

```sql
SELECT repo, format, harness, count(*) runs, sum(n_spans) spans
FROM read_json('data/corpus/v3-pool/index/*.jsonl') GROUP BY ALL ORDER BY runs DESC;
```

## Distribution and diversity

The corpus is large but not diverse: one source, SWE-ZERO-12M, holds most runs. Weight or sample by source if you
need a balanced set.

|  | Full corpus | Redistributable |
|---|---|---|
| Largest source, share of runs | 73.8% | 76.0% |
| Ten largest sources, share of runs | 97.3% | 99.1% |
| Effective number of sources (1 / Herfindahl over runs) | 1.77 | 1.67 |
| Runs with a usable timestamp | 2.1% |  |
| Model calls with token usage | 5.0% | 4.1% |

Largest sources (full corpus):

| # | Source | Runs | Share of runs | JSON | Redistributable |
|---|---|---|---|---|---|
| 1 | [AlienKevin/SWE-ZERO-12M-trajectories](https://huggingface.co/datasets/AlienKevin/SWE-ZERO-12M-trajectories) | 12,290,800 | 73.8% | 815.4 GB | yes |
| 2 | [aisa-group/ResearchArena-Trajectories](https://huggingface.co/datasets/aisa-group/ResearchArena-Trajectories) | 2,052,722 | 12.3% | 7.7 GB | yes |
| 3 | [aisa-group/PostTrainBench-Trajectories](https://huggingface.co/datasets/aisa-group/PostTrainBench-Trajectories) | 989,261 | 5.9% | 7.1 GB | yes |
| 4 | [nvidia/SWE-Zero-openhands-trajectories](https://huggingface.co/datasets/nvidia/SWE-Zero-openhands-trajectories) | 318,115 | 1.9% | 60.1 GB | yes |
| 5 | [Andromede-AI/messier](https://huggingface.co/datasets/Andromede-AI/messier) | 165,650 | 1.0% | 16.2 GB | no |
| 6 | [SWE-bench/SWE-smith-trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories) | 102,078 | 0.6% | 21.2 GB | yes |
| 7 | [nebius/SWE-agent-trajectories](https://huggingface.co/datasets/nebius/SWE-agent-trajectories) | 80,035 | 0.5% | 10.3 GB | yes |
| 8 | [AI-Secure/DTap-Bench-Agent-Trajectories](https://huggingface.co/datasets/AI-Secure/DTap-Bench-Agent-Trajectories) | 67,561 | 0.4% | 5.0 GB | yes |
| 9 | [nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories) | 67,074 | 0.4% | 27.9 GB | yes |
| 10 | [agent-evals/hal_traces](https://huggingface.co/datasets/agent-evals/hal_traces) | 58,046 | 0.3% | 87.3 GB | no |
| 11 | [jedisct1/security-audits](https://huggingface.co/datasets/jedisct1/security-audits) | 35,216 | 0.2% | 2.2 GB | yes |
| 12 | [nvidia/SWE-Hero-openhands-trajectories](https://huggingface.co/datasets/nvidia/SWE-Hero-openhands-trajectories) | 34,269 | 0.2% | 13.3 GB | yes |
| 13 | [lambdasec/frame-agent-traces](https://huggingface.co/datasets/lambdasec/frame-agent-traces) | 28,721 | 0.2% | 1.7 GB | no |
| 14 | [nebius/SWE-rebench-leaderboard-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard-trajectories) | 27,333 | 0.2% | 14.5 GB | yes |
| 15 | [agent-data/misc-merged-claude-code-traces-v1](https://huggingface.co/datasets/agent-data/misc-merged-claude-code-traces-v1) | 24,798 | 0.1% | 6.5 GB | no |

By harness (full corpus):

| Harness | Runs | Share | JSON |
|---|---|---|---|
| trajectory | 16,413,950 | 98.6% | 1.07 TB |
| pi | 102,020 | 0.6% | 97.7 GB |
| hal | 58,046 | 0.3% | 87.3 GB |
| claude_code | 47,625 | 0.3% | 9.3 GB |
| exgentic | 10,217 | 0.1% | 53.7 GB |
| tracelab | 8,058 | 0.0% | 2.7 GB |
| codex | 4,558 | 0.0% | 5.4 GB |
| pi_events | 156 | 0.0% | 2.8 GB |

By year of the run's timestamp (most sources record none):

| Year | Runs | Share | JSON |
|---|---|---|---|
| 2000 | 1 | 0.0% | 0.0 GB |
| 2023 | 2 | 0.0% | 0.0 GB |
| 2024 | 5,693 | 0.0% | 5.3 GB |
| 2025 | 76,952 | 0.5% | 97.3 GB |
| 2026 | 270,206 | 1.6% | 215.1 GB |
| no timestamp | 16,291,776 | 97.9% | 1.02 TB |

Shape of a run:

| Percentiles p10 / p50 / p90 / p99 | Full corpus | Restricted part |
|---|---|---|
| Spans per run | 4 / 48 / 48 / 164 | 4 / 18 / 83 / 332 |
| Model calls per run | 1 / 15 / 15 / 53 | 1 / 4 / 26 / 91 |
| JSON bytes per run | 3,828 / 62,386 / 87,676 / 379,088 | 10,919 / 92,606 / 425,945 / 4,203,088 |

The restricted part is smaller but more varied: 371 sources, real coding-agent sessions (pi, Claude Code,
Codex) and the HAL evaluation traces, with longer runs.


## Rebuild the corpus byte for byte

```bash
git clone https://github.com/lmathia2/trace_db && cd trace_db
git checkout dataset-v3                      # the code that built the corpus and the paper
brew install uv git-lfs && git lfs install   # system tools (macOS; see REPRODUCE.md 4.1)
uv sync --extra all                          # Python 3.12 and every package into .venv, incl. the hf CLI
.venv/bin/hf auth login                      # accept the terms of PatronusAI/TRAIL and microsoft/AgentRx first
PYTHONPATH=src .venv/bin/python -m trace_db.bench.release rebuild
```

`rebuild` runs three steps; each resumes where it stopped and can be run on its own:

1. `fetch`: every source at its pinned revision into `data/raw` (551 Hugging Face datasets, one URL release).
   Every file is checked against the pinned commit's tree (the URL release against its SHA-256), and a source's
   folder is marked fetched only then. Failed sources are listed; run it again to retry them.
2. `convert`: every fetched source into its shards in `data/corpus/v3-pool`, under all processes together at most
   `--max-gb` of memory (default 16). Every converted trace is checked to rebuild its source unit exactly. A shard's
   name depends only on its source and files, so a source converts to the same shard whatever else is present.
3. `verify`: all 1,923 shards against the expected SHA-256 of their decompressed bytes. It ends with
   `"complete": true` when the corpus is the paper's, byte for byte.

`--only REPO ...` limits the three steps to some sources (names as in `docs/dataset/sources.jsonl`), and
`--released` to the redistributable ones (16,177,354 runs, 191.9 GB of shards).

What it needs:

| | |
|---|---|
| Disk | the sources' files in `data/raw`: 362 GB of files are read, and some repositories hold more (delete `data/raw` once `verify` passes); 223.8 GB of shards and 11 GB of index, coverage and blobs; plan for 700 GB |
| Memory | `--max-gb` (default 16 GB) for all conversion processes together |
| Network | 552 downloads from Hugging Face and GitHub |
| Access | a Hugging Face token (read); the terms of the two gated sources accepted |

What we checked: before this release, ten sources were downloaded afresh and converted on their own into an empty
pool, and all 38 shards they gave matched the paper's byte for byte. The ten: SWE-ZERO-12M, which holds 74% of the
runs (4 of its 124 shards; 400,000 runs), nebius/SWE-agent-trajectories and OpenHands/openhands-evaluation-outputs
(20 shards, including files split into parts), five small sources fetched by git and by the Hub API (12 shards), and
the labelled TRAIL and Who&When. The full corpus was built in steps as sources were added; a single `rebuild` over
all sources has not been run end to end.

If a source has changed or gone upstream, `verify` lists its shards (`different`, `missing_first`): the corpus is
then not the paper's, and the frozen queries and their answers no longer apply as they are. The rest of the
experiments (span table, queries and their answers, both stores, the simulated S3, the suites) follow
`REPRODUCE.md` from section 4.4.

With `--released`, the redistributable part is a corpus of its own. The frozen queries were drawn from the full
corpus, so to benchmark on it, generate queries for it (`trace-bench workload-pool`, `REPRODUCE.md` 4.5) and compare
designs on that set, not with the paper's numbers.

## How the manifests were made

1. `release split`: every shard of the pool gets its source and the license class of that source
   (`trace_db.bench.release.license_class`) → `docs/dataset/shards.jsonl`, `docs/dataset/sources.jsonl`.
2. `release stats`: size, distribution and diversity → `docs/dataset_stats.json` and the tables above.

The code of the release is tagged `dataset-v3` in this repository.
