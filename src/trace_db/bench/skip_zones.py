"""Summary tables that let a reader open only the steps files that can match (X0009).

Per batch, two additive files next to ``tools.parquet``:

- ``zones.parquet``: one row per (shard, operation, model, status, tool, source) present in the shard's steps, with
  the first and last ``start_time`` and the lowest and highest input-token count of those rows, and the row count.
  A query that filters on these columns keeps only the shards with a matching row; a shard with no such row cannot
  hold an answer, so the pruning is exact. A null in a filtered column never matches an equality or a range, as in
  SQL, and rows whose time is null are kept in the zone (their time bounds are null).
- ``callids.parquet``: (tool_call_id, shard) of every tool span with a call id, sorted by id, so one id is found in
  one row group and names the shard (or shards) to open.
- ``skip.json``: the manifest (sizes, rows, sha256); a reader uses the tables only if every batch has it.

Build: ``python -m trace_db.bench.skip_zones build --root <store> --out <dir>``; upload is additive (manifest last),
as in ``tool_edges``.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from trace_db.bench import guarded
from trace_db.bench.memory import GB
from trace_db.bench.tool_edges import ROW_GROUP, _connect, _steps, sha256, upload

MANIFEST = "skip.json"
FILES = ("zones.parquet", "callids.parquet", MANIFEST)
PORTION = 60  # shards read at once


def _portions(a: dict[str, Any], sql: str, table: str) -> Any:
    """Run ``sql`` over the steps files, ``PORTION`` at a time, into ``table``. ``{ix}`` is the file's number."""
    con = _connect(a)
    files = a["steps"]
    con.execute("CREATE TEMP TABLE fm (filename VARCHAR, ix INTEGER)")
    con.execute("INSERT INTO fm SELECT unnest($1), unnest(range($2))", [files, len(files)])
    first = True
    for i in range(0, len(files), PORTION):
        part = files[i : i + PORTION]
        q = sql.format(files=part)
        con.execute(f"CREATE TEMP TABLE {table} AS {q}" if first else f"INSERT INTO {table} {q}")
        first = False
    return con


def _zones(a: dict[str, Any]) -> dict[str, Any]:
    out = Path(a["out"])
    con = _portions(a, """
        SELECT fm.ix AS shard, op, model, status, tool, source, tmin, tmax, imin, imax, n
        FROM (SELECT filename, gen_ai_operation_name AS op, gen_ai_request_model AS model, status_code AS status,
                     gen_ai_tool_name AS tool, source, min(start_time) AS tmin, max(start_time) AS tmax,
                     min(gen_ai_usage_input_tokens) AS imin, max(gen_ai_usage_input_tokens) AS imax,
                     count(*)::BIGINT AS n
              FROM read_parquet({files}, filename = true) GROUP BY ALL) JOIN fm USING (filename)""", "z")  # fmt: skip
    tmp = out.with_suffix(".tmp")
    con.execute(f"""COPY (SELECT * FROM z ORDER BY shard, op, model, status, tool, source) TO '{tmp}'
                    (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {ROW_GROUP})""")
    os.replace(tmp, out)
    con.close()
    shutil.rmtree(a["tmp"], ignore_errors=True)
    return {"file": "zones.parquet"}


def _callids(a: dict[str, Any]) -> dict[str, Any]:
    out = Path(a["out"])
    con = _portions(a, """
        SELECT DISTINCT gen_ai_tool_call_id AS id, fm.ix AS shard
        FROM read_parquet({files}, filename = true) JOIN fm USING (filename)
        WHERE gen_ai_operation_name = 'execute_tool' AND gen_ai_tool_call_id IS NOT NULL""", "c")  # fmt: skip
    tmp = out.with_suffix(".tmp")
    con.execute(f"""COPY (SELECT DISTINCT id, shard FROM c ORDER BY id, shard) TO '{tmp}'
                    (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {ROW_GROUP})""")
    os.replace(tmp, out)
    con.close()
    shutil.rmtree(a["tmp"], ignore_errors=True)
    return {"file": "callids.parquet"}


def build(root: Path, out: Path, max_gb: float = 4.0, threads: int = 4, min_free_gb: float = 8.0) -> dict[str, Any]:
    import duckdb

    t0 = time.time()
    cat = json.loads((root / "catalog.json").read_text())
    lim = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=1, large=0.5)
    mem = round(max_gb * 0.55, 2)
    manifests: dict[str, Any] = {}
    for b in cat["batches"]:
        batch, dest = root / b["dir"], out / b["dir"]
        dest.mkdir(parents=True, exist_ok=True)
        steps = _steps(batch, b["shards"])
        assert b["shards"] == list(range(b["shards"][0], b["shards"][0] + len(b["shards"])))
        for target, name in ((_zones, "zones"), (_callids, "callids")):
            if (dest / f"{name}.parquet").exists():
                continue
            base = {"mem": mem, "threads": threads, "tmp": str(out / f".tmp-{name}"), "steps": steps,
                    "out": str(dest / f"{name}.parquet")}  # fmt: skip
            for r in guarded.run(target, [guarded.Job(name, base, int(max_gb * GB))], lim):
                if r.status != "ok":
                    raise RuntimeError(f"{name}: {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
        files = {}
        for name in ("zones.parquet", "callids.parquet"):
            f = dest / name
            n = duckdb.execute(f"SELECT count(*) FROM read_parquet('{f}')").fetchone()
            assert n is not None
            files[name] = {"bytes": f.stat().st_size, "rows": int(n[0]), "sha256": sha256(f)}
        man = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files,
               "first_shard": b["shards"][0], "shards": len(b["shards"])}  # fmt: skip
        (dest / MANIFEST).write_text(json.dumps(man, indent=1))
        manifests[b["dir"]] = man
    return {"batches": manifests, "minutes": round((time.time() - t0) / 60, 1)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--max-gb", type=float, default=4.0)
    u = sub.add_parser("upload")
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--to", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        print(json.dumps(build(args.root, args.out, args.max_gb), indent=1))
    else:
        print(f"uploaded {upload(args.out, args.to, FILES)} bytes")


if __name__ == "__main__":
    main()
