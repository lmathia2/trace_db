# trace_db

Store agent traces once. Query them for the task at hand.

A trace-native store for agent trajectories built from basic primitives: Lance on S3,
embedded LanceDB and DuckDB readers, and a dependency-free core library for the trace
protocol, views, and token-budgeted LLM evidence windows.

See `docs/` for the architecture brief and the offline demo execution plan, and
[AGENTS.md](AGENTS.md) for contributor guidance. [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md) lists where
every trace in the combined dataset came from, with its version and license. [REPRODUCE.md](REPRODUCE.md) rebuilds
the data, the stores and the experiments of the final S3 report.

## Quickstart

```bash
uv sync --extra all
uv run pytest
```
