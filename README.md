# trace_db

Store agent traces once. Query them for the task at hand.

A trace-native store for agent trajectories built from basic primitives: Lance on S3,
embedded LanceDB and DuckDB readers, and a dependency-free core library for the trace
protocol, views, and token-budgeted LLM evidence windows.

See `docs/` for the architecture brief and the offline demo execution plan, and
[AGENTS.md](AGENTS.md) for contributor guidance.

## Quickstart

```bash
uv sync --extra all
uv run pytest
```
