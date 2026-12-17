# trace_db

Store agent traces once. Query them for the task at hand.

A trace-native store for agent trajectories built from basic primitives: Parquet files on S3, read by DuckDB,
with a dependency-free core library for the trace protocol, views, and token-budgeted LLM evidence windows.

**The paper.** `docs/reports/final_s3_experiments.html`, "Architecture Search for an S3-Backed Agent Trace
Database": an architecture search over 16.6 million agent runs on a simulated S3. [REPRODUCE.md](REPRODUCE.md)
rebuilds its data, stores and experiments step by step, with expected values for each; every experiment's code is
a git tag (`X0043`, ...) and our results are in `results/experiments/`. It needs macOS on Apple silicon.

Coding agents: read [AGENTS.md](AGENTS.md) first (its "Start here" section says what is current and what is
historical). [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) lists where every trace came from, with its version and
license.

**Dataset.** The corpus (16.6 million agent runs from 532 public sources, canonical OTLP/JSON, 224 GB as zstd
shards) is not redistributed: `python -m trace_db.bench.release rebuild` downloads every source at its pinned
revision, converts it, and checks all 1,923 shards byte for byte against the corpus of the paper. Size, licenses,
distribution, diversity and how to rebuild it: [docs/DATASET.md](docs/DATASET.md).

## Quickstart

```bash
uv sync --extra all
uv run pytest
```
