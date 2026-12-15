"""The run side of an unnested store in one DuckDB database file (``runs.duckdb``), for look-ups as SQL.

Tables (shard numbers count through all batches, as in the readers):

- ``steps``: every shard's steps, shard by shard in file order (a shard's file is sorted by run), so no global sort;
- ``records``: (shard, text, parts) of every shard;
- ``runloc``: (trace_id, shard, run), sorted by trace_id so that zone maps find a run;
- with ``small``: the small tables of the batches (``runs``, ``by_source``, ``tools``, ``callids``, ``errtext``,
  ``zones``), which the pilot measures for size only.

Strings stay in their Parquet files (read through DuckDB with ``IN`` lists). Built by one process under
``trace_db.bench.guarded``; the file is then uploaded like any other object (``s3local.Place.upload``).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths, s3local
from trace_db.bench.memory import GB

SMALL = ("runs", "by_source", "tools", "callids", "errtext", "zones")
SHARDED = {"callids", "errtext", "zones", "runs", "by_source"}  # tables with a (batch-local) shard column


def build(store: Path, out: Path, shards: list[int] | None = None, small: bool = False, threads: int = 2,
          memory_gb: float = 3.0) -> dict[str, Any]:  # fmt: skip
    """Write ``out`` from the store at ``store`` (only ``shards`` for steps and records; all of runloc)."""
    import duckdb

    cat = json.loads((store / "catalog.json").read_text())
    names = [f"{b['dir']}/shards/{s:05d}" for b in cat["batches"] for s in b["shards"]]
    base = [0]
    for b in cat["batches"]:
        base.append(base[-1] + len(b["shards"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.unlink(missing_ok=True)
    con = duckdb.connect(
        config={"threads": threads, "memory_limit": f"{memory_gb}GB", **s3local.DUCK},
    )
    con.execute(f"ATTACH '{out}' AS rdb")
    con.execute("USE rdb")
    t0 = time.time()
    todo = list(range(len(names))) if shards is None else sorted(shards)
    for i, n in enumerate(todo):
        d = f"{store}/{names[n]}"
        for name, cols in (("steps", "*"), ("records", "*")):
            sel = f"SELECT {n}::INTEGER AS shard, {cols} FROM read_parquet('{d}/{name}.parquet')"
            con.execute(f"INSERT INTO {name} {sel}" if i else f"CREATE TABLE {name} AS {sel}")
    dirs = [f"{store}/{b['dir']}" for b in cat["batches"]]

    def union(sql: str) -> str:
        return " UNION ALL ".join(sql.format(d=d, n=n) for d, n in zip(dirs, base, strict=False))

    every = union("SELECT trace_id, shard + {n} AS shard, run FROM read_parquet('{d}/runloc.parquet')")
    con.execute(f"CREATE TABLE runloc AS SELECT * FROM ({every}) ORDER BY trace_id, shard, run")
    if small:
        for t in (t for t in SMALL if all(Path(d, f"{t}.parquet").exists() for d in dirs)):
            shard = "SELECT * REPLACE (shard + {n} AS shard)" if t in SHARDED else "SELECT *"
            con.execute(f"CREATE TABLE {t} AS " + union(shard + " FROM read_parquet('{d}/" + t + ".parquet')"))
    con.execute("CHECKPOINT")
    rows = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0] for t in ("steps", "records", "runloc")}  # type: ignore[index]
    con.close()
    return {"file": str(out), "bytes": out.stat().st_size, "shards": len(todo), "rows": rows,
            "seconds": round(time.time() - t0, 1)}  # fmt: skip


def _job(a: dict[str, Any]) -> dict[str, Any]:
    return build(Path(a["store"]), Path(a["out"]), a.get("shards"), a.get("small", False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--store", type=Path, default=paths.SHARED / "stores" / "v3-full" / "parquet_unnested")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shards", help="comma-separated shard numbers (default: all)")
    ap.add_argument("--small", action="store_true", help="also copy the small tables")
    ap.add_argument("--gb", type=float, default=4.0, help="memory to reserve")
    a = ap.parse_args()
    shards = [int(x) for x in a.shards.split(",")] if a.shards else None
    limits = guarded.Limits(budget=int(12 * GB), min_free=8 * GB, workers=1)
    job = guarded.Job("runstore", {"store": str(a.store), "out": str(a.out), "shards": shards, "small": a.small},
                      int(a.gb * GB))  # fmt: skip
    (r,) = guarded.run(_job, [job], limits)
    print(json.dumps({"status": r.status, "peak_gb": round(r.peak / GB, 2), "result": r.value}), flush=True)
    os._exit(0 if r.status == "ok" else 1)


if __name__ == "__main__":
    main()
