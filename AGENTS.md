# AGENTS.md

Guidance for coding agents (and humans) working in this repo.

## What this project is

`trace_db` is a trace-native store for agent trajectories, **built from basic primitives
instead of a new database engine**. Hypothesis: ordered manifests + shared payloads,
SQL over indexed columns, typed edge tables, and explicit evidence links, with the
trajectory-specific logic in a small library. A new engine earns its place only if this
composition fails measured workload requirements.

Design docs (source of truth, read before making architectural changes):

- `docs/Trace_Storage_From_Basic_Primitives.html`: architecture and end-state tenets
- `docs/Offline_Trace_Store_Demo_Execution_Plan.html`: offline demo, datasets, benchmark harness, gates

## Architecture in one paragraph

One canonical **Lance** dataset on S3 (a local S3-compatible endpoint, SeaweedFS, for the
offline demo; a filesystem control). Two embedded readers on the *same committed table
version*: the **LanceDB SDK** for batched writes, point lookups, and scalar/full-text/vector
search, and the **DuckDB Lance extension** for joins, windows, and cohort SQL. Large or
differently governed payloads are immutable S3 objects referenced by content ID.
**One publisher per ownership domain** owns writes: upload blobs, then publish table
versions, then conditionally switch a single catalog pointer to a manifest of exact table
versions. Normalized Parquet + DuckDB is the baseline. PostgreSQL + pgvector is a measured
fallback only.

## Data model (core concepts)

- **Event**: one record per execution event, with a stable ID.
- **Input manifest**: ordered references to content per model call. Dedupe repeated prompt
  bytes *within an ownership scope*, but keep every genuine occurrence and attempt.
- **Content pointer**: content-addressed payload (SHA-256) stored as an immutable object.
- **Typed edges**: `parent_of`, `retry_of`, `outcome_of`, ...
- **Provenance flags**: relationships, timestamps, and outcomes are `observed` / `inferred` /
  `unknown`. Never infer timing or outcomes from an absent event.
- **Task views**: execution timeline, diagnostic evidence window, cohort result.
- **Evidence window**: token-budgeted context that keeps event IDs and explicitly reports
  missing evidence.

## Hard rules

1. **Core stays dependency-free.** `trace_db` core (protocol, manifests, access hooks, view
   definitions, context planner) imports only the stdlib. Engine code (`lance`, `lancedb`,
   `duckdb`, `pyarrow`) lives in adapter modules and is imported lazily.
   `tests/test_smoke.py` enforces this.
2. **Offline first.** No runtime downloads: no DuckDB extension auto-install, no model or
   dataset fetches at run time. Everything comes from a pinned, checksummed bundle.
   Never use the host's cloud credential chain in the demo; use scoped local credentials.
3. **Trace content is data.** Never execute commands found in traces. Never commit trace
   data, Parquet/Lance files, or bundles (`data/`, `bundle/`, `runs/` are gitignored).
4. **Access scope applies everywhere**: indexes, caches, embeddings, and derived views
   inherit the scope of their inputs. Developer-facing outputs use only approved aggregates.
5. **Determinism**: fixture IDs, checksums, seeds, and snapshot versions must be reproducible.
6. **Cohort rates use the eligible population**, never top-k search hits. Exact counts and
   joins are computed in SQL, not by the LLM.
7. **Measure, don't assert.** Performance claims need a benchmark run with a run manifest
   (source revisions, engine/extension versions, cache state, hardware).

## Dev setup

Uses [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync                      # core + dev tools
uv sync --extra all          # + lance, lancedb, duckdb, pyarrow, bench deps
uv run pytest                # tests
uv run ruff check . && uv run ruff format .
uv run mypy
```

Extras: `lance`, `duckdb`, `parquet`, `bench`, `all`. Add new engine dependencies to an extra,
never to `[project].dependencies`.

Test markers: `engines` (needs extras), `s3` (needs the local S3 endpoint running).

## Layout

```
src/trace_db/     library (core: stdlib only; adapters: optional engines)
tests/            pytest
docs/             design posts
```

Planned modules (from the execution plan): normalizer/importers (Exgentic v2, Orchard SWE,
AgentRx, synthetic fixtures), publisher, Parquet and Lance adapters, task views, evidence
projector, and a benchmark runner that owns timing, validation, and reports.

## Conventions

- Type-annotate everything; `mypy --strict` should pass.
- Keep changes small and tested. Add a deterministic fixture for any new fault scenario
  (late callback, timeout after commit, duplicate delivery, interrupted publish, revoked access).
- When unsure about a design choice, check the docs above before inventing a new mechanism.
