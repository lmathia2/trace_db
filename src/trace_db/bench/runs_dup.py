# ruff: noqa: E501
"""X0006: size and local timing of the two run tables (``runs`` sorted by trace_id, ``by_source`` sorted by source).

Prints sizes (per column) and the median local time of the queries that read them, with either table; no trace text.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from trace_db.bench import guarded
from trace_db.bench.memory import GB


def sizes(batch: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    out: dict[str, Any] = {}
    for name in ("runs", "by_source"):
        m = pq.ParquetFile(batch / f"{name}.parquet").metadata
        cols: dict[str, int] = {}
        for g in range(m.num_row_groups):
            for c in range(m.num_columns):
                cc = m.row_group(g).column(c)
                cols[cc.path_in_schema] = cols.get(cc.path_in_schema, 0) + cc.total_compressed_size
        out[name] = {"file_bytes": (batch / f"{name}.parquet").stat().st_size, "row_groups": m.num_row_groups,
                     "rows": m.num_rows, "column_bytes": cols}  # fmt: skip
    return out


def timings(batch: Path) -> dict[str, Any]:
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads = 8; SET memory_limit = '5GB'")
    con.execute("SET enable_progress_bar = false")
    src = con.execute(
        f"SELECT source FROM read_parquet('{batch}/by_source.parquet') GROUP BY 1 ORDER BY count(*) DESC LIMIT 1"
    ).fetchone()
    assert src
    task = con.execute(
        f"SELECT task_id FROM read_parquet('{batch}/by_source.parquet') WHERE task_id IS NOT NULL LIMIT 1"
    ).fetchone()
    top, small = (
        src[0],
        con.execute(
            f"SELECT source FROM read_parquet('{batch}/by_source.parquet') GROUP BY 1 ORDER BY count(*) LIMIT 1"
        ).fetchone(),
    )
    assert task and small
    queries = {
        "Q6_by_source": "SELECT source, count(*), sum(n_rows)::BIGINT, sum(calls)::BIGINT, sum(call_errors)::BIGINT, sum(tools)::BIGINT FROM {t} GROUP BY 1",
        "Q6_by_outcome": "SELECT source, outcome, sum(roots)::BIGINT FROM {t} WHERE outcome IS NOT NULL GROUP BY 1, 2",
        "Q3_shards_of_source_small": f"SELECT DISTINCT shard FROM {{t}} WHERE source = '{small[0]}' ORDER BY 1",
        "Q3_shards_of_source_large": f"SELECT DISTINCT shard FROM {{t}} WHERE source = '{top}' ORDER BY 1",
        "task_lookup": f"SELECT trace_id, outcome, calls, call_errors, input_tokens, root_ns FROM {{t}} WHERE task_id = '{task[0]}' AND root_ns IS NOT NULL",
        "source_failed_runs": f"SELECT trace_id, call_errors FROM {{t}} WHERE source = '{top}' AND outcome = 'failure' AND call_errors > 0",
        "trace_lookup": f"SELECT shard, run FROM {{t}} WHERE trace_id = (SELECT trace_id FROM read_parquet('{batch}/runs.parquet') LIMIT 1 OFFSET 7777777)",
    }  # fmt: skip
    out: dict[str, Any] = {}
    for q, sql in queries.items():
        out[q] = {}
        for t in ("runs", "by_source"):
            s = sql.format(t=f"read_parquet('{batch}/{t}.parquet')")
            ts, n = [], 0
            for _ in range(5):
                t0 = time.perf_counter()
                n = len(con.execute(s).fetchall())
                ts.append(time.perf_counter() - t0)
            out[q][t] = {"median_s": round(statistics.median(ts[1:]), 3), "first_s": round(ts[0], 3), "rows": n}
    return out


def _target(p: str) -> dict[str, Any]:
    b = Path(p)
    return {"sizes": sizes(b), "timings": timings(b)}


if __name__ == "__main__":
    res = next(
        guarded.run(_target, [guarded.Job("runs_dup", sys.argv[1], 7 * GB)], guarded.Limits(budget=8 * GB, workers=1))
    )
    print(json.dumps(res.value if res.status == "ok" else {"status": res.status, "value": res.value}))
