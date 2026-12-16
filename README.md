# trace_db

Store agent traces once. Query them for the task at hand.

A trace-native store for agent trajectories built from basic primitives: Lance on S3,
embedded LanceDB and DuckDB readers, and a dependency-free core library for the trace
protocol, views, and token-budgeted LLM evidence windows.

See `docs/` for the architecture brief and the offline demo execution plan, and
[AGENTS.md](AGENTS.md) for contributor guidance. [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) lists where
every trace in the combined dataset came from, with its version and license. [REPRODUCE.md](REPRODUCE.md) rebuilds
the data, the stores and the experiments of the final S3 report.

**Dataset.** The corpus (16.6 million agent runs from 532 sources, canonical OTLP/JSON) is published, as far as its
licenses allow, on Hugging Face: [lambert-mathias/agent-traces-v3](https://huggingface.co/datasets/lambert-mathias/agent-traces-v3)
(16.2 million runs, 192 GB). `python -m trace_db.bench.release restore` downloads it, fetches and converts the
restricted sources, and checks the full corpus byte for byte. Size, licenses, distribution, diversity and how to
rebuild it: [docs/DATASET.md](docs/DATASET.md).

## Quickstart

```bash
uv sync --extra all
uv run pytest
```
