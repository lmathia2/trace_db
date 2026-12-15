"""Tool-span edge tables for the indexed and unnested stores.

A tool call is a span whose operation is ``execute_tool``; only about 0.9% of the rows of ``steps``. The queries
that look at the order, the failures and the parents of tool calls (Q10 sequences, Q12 structure, Q13
``errors_and_tool``) read all 1242 steps files to find them. Here the tool spans are written once, per batch, to:

- ``tools.parquet``: every tool span (trace_id, span_id, parent_span_id, start_time, end_time, status_code,
  gen_ai_tool_name, source) and ``parent_is_chat``, sorted by (tool, trace, start, span) in row groups of 100k rows.
  ``parent_is_chat`` is found by a join over all steps of the batch, so runs that arrived in pieces are right.
- ``errors.parquet``: for the runs that have both a failed chat call and another failed span, the failed chat calls
  and every ancestor of them (trace_id, span_id, parent_span_id, status_code, is_chat), for ``error_above``.
- ``edges.json``: the manifest (sizes, rows, sha256). A reader uses the tables only if every batch has it.

Build: ``python -m trace_db.bench.tool_edges build --root <store> --out <dir> [--max-gb 5]``. It runs in separate
processes under ``trace_db.bench.guarded`` with an explicit memory limit, and skips outputs already written.
Upload (additive, never replaces a file of a different size): ``... upload --out <dir> --to s3://bucket/store``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from trace_db.bench import guarded
from trace_db.bench.memory import GB

ROW_GROUP = 100_000
PORTION_ROWS = 4_000_000  # rows of steps held at once while the ancestors of failed calls are found
MANIFEST = "edges.json"
FILES = ("tools.parquet", "errors.parquet", MANIFEST)
VARIANTS = frozenset({"fail_streak", "directly", "recovery", "unverified", "bounds", "child_errors", "siblings",
                      "error_above", "errors_and_tool"})  # fmt: skip

_T = """t AS (SELECT trace_id, span_id, parent_span_id, start_time, status_code = 2 AS err, gen_ai_tool_name AS tool
                  FROM tool_spans)"""

# The same answers as ``pool_search.SQL`` of the span table, from the two small tables.
SQL = {
    "child_errors": """
        SELECT trace_id, parent_span_id AS span_id, count(*) AS n FROM tool_spans
        WHERE status_code = 2 AND parent_is_chat GROUP BY 1, 2 HAVING count(*) >= $min""",
    "siblings": """
        SELECT trace_id, parent_span_id AS span_id FROM tool_spans
        WHERE parent_is_chat AND gen_ai_tool_name IN ($a, $b)
        GROUP BY 1, 2 HAVING count(DISTINCT gen_ai_tool_name) = 2""",
    "error_above": """
        WITH RECURSIVE
          c AS (SELECT trace_id, span_id, parent_span_id FROM error_spans WHERE is_chat AND status_code = 2),
          up AS (SELECT trace_id, span_id AS origin, parent_span_id AS above FROM c
                 UNION
                 SELECT up.trace_id, up.origin, e.parent_span_id FROM up
                 JOIN error_spans e ON e.trace_id = up.trace_id AND e.span_id = up.above)
        SELECT up.trace_id, above, count(*) FROM up
        JOIN error_spans e ON e.trace_id = up.trace_id AND e.span_id = above
        WHERE e.status_code = 2 AND NOT e.is_chat AND above <> origin GROUP BY 1, 2""",
    "errors_and_tool": """
        WITH t AS (SELECT trace_id, count(*) AS t FROM tool_spans WHERE status_code = 2 AND trace_id IN (
                     SELECT trace_id FROM tool_spans WHERE gen_ai_tool_name = $tool) GROUP BY 1),
          c AS (SELECT trace_id, count(*) AS c FROM error_spans WHERE is_chat AND status_code = 2 GROUP BY 1)
        SELECT trace_id, c, t FROM t JOIN c USING (trace_id) WHERE c > 0 AND t > 0""",
}


def _from_pool_search() -> None:
    """The five sequence queries differ from the span table's only in where the tool spans come from."""
    from trace_db.bench.adapters import pool_search

    for name in ("fail_streak", "directly", "recovery", "unverified", "bounds"):
        sql = pool_search.SQL[name]
        assert pool_search._TOOLS in sql, name
        SQL[name] = sql.replace(pool_search._TOOLS, _T)


_from_pool_search()


def run(conn: Any, q: dict[str, Any]) -> list[list[Any]]:
    """Answer one of the ``VARIANTS`` on a connection that has the views ``tool_spans`` and ``error_spans``."""
    p = {k: v for k, v in q["params"].items() if k != "variant"}
    return [list(r) for r in conn.con.execute(SQL[q["params"]["variant"]], p).fetchall()]


def open_views(con: Any, place: Any, batches: list[dict[str, Any]]) -> bool:
    """Create the views ``tool_spans`` and ``error_spans`` if every batch has its tables (listed in ``edges.json``)."""
    dirs = []
    for b in batches:
        raw, _ = place.get(f"{b['dir']}/{MANIFEST}")
        if raw is None:
            return False
        dirs.append(f"{place.root}/{b['dir']}")
    for view, name in (("tool_spans", "tools"), ("error_spans", "errors")):
        files = [f"{d}/{name}.parquet" for d in dirs]
        con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet({files})")
    return True


# ----------------------------------------------------------------------------------------------- build


def _steps(batch: Path, shards: list[int]) -> list[str]:
    return [str(batch / "shards" / f"{s:05d}" / "steps.parquet") for s in shards]


def _connect(a: dict[str, Any]) -> Any:
    import duckdb

    con = duckdb.connect(config={"memory_limit": f"{a['mem']}GB", "threads": a["threads"]})
    tmp = Path(a["tmp"])
    tmp.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory = '{tmp}'")
    con.execute("SET enable_progress_bar = false")
    return con


def _tools(a: dict[str, Any]) -> dict[str, Any]:
    """tools.parquet of one batch."""
    out = Path(a["out"])
    con = _connect(a)
    files = a["steps"]
    con.execute(f"""CREATE TEMP TABLE t AS SELECT trace_id, span_id, parent_span_id, start_time, end_time, status_code,
        gen_ai_tool_name, source FROM read_parquet({files}) WHERE gen_ai_operation_name = 'execute_tool'""")
    con.execute(f"""CREATE TEMP TABLE pc AS SELECT DISTINCT trace_id, span_id FROM
        (SELECT trace_id, span_id FROM read_parquet({files}) WHERE gen_ai_operation_name = 'chat')
        SEMI JOIN (SELECT DISTINCT trace_id, parent_span_id AS span_id FROM t) USING (trace_id, span_id)""")
    tmp = out.with_suffix(".tmp")
    con.execute(f"""COPY (SELECT t.*, pc.span_id IS NOT NULL AS parent_is_chat FROM t LEFT JOIN pc
                          ON pc.trace_id = t.trace_id AND pc.span_id = t.parent_span_id
                          ORDER BY gen_ai_tool_name, trace_id, start_time, span_id)
                    TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {ROW_GROUP})""")
    os.replace(tmp, out)
    con.close()
    shutil.rmtree(a["tmp"], ignore_errors=True)
    return {"file": "tools.parquet"}


def _portions(runs: list[tuple[int, int, str, int]], cap: int) -> list[list[tuple[int, int, str, int]]]:
    """Runs grouped by trace into portions of at most ``cap`` rows (a trace is never cut)."""
    by: dict[str, list[tuple[int, int, str, int]]] = {}
    for r in runs:
        by.setdefault(r[2], []).append(r)
    out: list[list[tuple[int, int, str, int]]] = []
    cur: list[tuple[int, int, str, int]] = []
    rows = 0
    for _t, pieces in sorted(by.items(), key=lambda kv: (min(p[0] for p in kv[1]), kv[0])):
        n = sum(p[3] for p in pieces)
        if cur and rows + n > cap:
            out.append(cur)
            cur, rows = [], 0
        cur += pieces
        rows += n
    if cur:
        out.append(cur)
    return out


def _errors(a: dict[str, Any]) -> dict[str, Any]:
    """errors.parquet of one batch, a portion of the runs at a time (each portion's file is kept: resumable)."""
    import pyarrow as pa

    out, batch = Path(a["out"]), Path(a["batch"])
    parts = out.parent / "errors.parts"
    parts.mkdir(exist_ok=True)
    con = _connect(a)
    runs = con.execute(f"""SELECT shard, run, trace_id, n_rows FROM read_parquet('{batch}/runs.parquet')
        WHERE trace_id IN (SELECT trace_id FROM read_parquet('{batch}/runs.parquet') WHERE call_errors > 0)
        ORDER BY 1, 2""").fetchall()
    done = 0
    for i, part in enumerate(_portions(runs, a["portion_rows"])):
        target = parts / f"{i:05d}.parquet"
        if target.exists():
            continue
        con.execute("DROP TABLE IF EXISTS e")
        con.execute("""CREATE TEMP TABLE e (trace_id VARCHAR, span_id VARCHAR, parent_span_id VARCHAR,
                       status_code TINYINT, is_chat BOOLEAN)""")
        con.register("pr", pa.table({"shard": pa.array([r[0] for r in part], pa.int32()),
                                     "run": pa.array([r[1] for r in part], pa.int32())}))  # fmt: skip
        for s in sorted({r[0] for r in part}):
            f = batch / "shards" / f"{s:05d}" / "steps.parquet"
            con.execute(f"""INSERT INTO e SELECT trace_id, span_id, parent_span_id, status_code,
                gen_ai_operation_name IS NOT DISTINCT FROM 'chat' FROM read_parquet('{f}')
                WHERE run IN (SELECT run FROM pr WHERE shard = {s})""")
        con.unregister("pr")
        tmp = target.with_suffix(".tmp")
        con.execute(f"""COPY (
            WITH RECURSIVE
              b AS (SELECT DISTINCT trace_id FROM e WHERE status_code = 2 AND NOT is_chat),
              c AS (SELECT trace_id, span_id, parent_span_id FROM e
                    WHERE is_chat AND status_code = 2 AND trace_id IN (SELECT trace_id FROM b)),
              up AS (SELECT trace_id, span_id AS origin, parent_span_id AS above FROM c
                     UNION
                     SELECT up.trace_id, up.origin, e.parent_span_id FROM up
                     JOIN e ON e.trace_id = up.trace_id AND e.span_id = up.above)
            SELECT DISTINCT trace_id, span_id, parent_span_id, status_code, is_chat FROM e
            WHERE (is_chat AND status_code = 2 AND trace_id IN (SELECT trace_id FROM b))
               OR (trace_id, span_id) IN (SELECT trace_id, above FROM up)
        ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd)""")
        os.replace(tmp, target)
        done += 1
    tmp = out.with_suffix(".tmp")
    con.execute(f"""COPY (SELECT * FROM read_parquet('{parts}/*.parquet') ORDER BY trace_id, span_id)
                    TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {ROW_GROUP})""")
    os.replace(tmp, out)
    con.close()
    shutil.rmtree(parts, ignore_errors=True)
    shutil.rmtree(a["tmp"], ignore_errors=True)
    return {"file": "errors.parquet", "portions_written": done}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(8 << 20):
            h.update(block)
    return h.hexdigest()


def build(root: Path, out: Path, max_gb: float = 5.0, threads: int = 4, min_free_gb: float = 8.0,
          portion_rows: int = PORTION_ROWS) -> dict[str, Any]:  # fmt: skip
    """Write ``tools.parquet``, ``errors.parquet`` and ``edges.json`` for every batch of the store at ``root`` under
    ``out/<batch dir>``. Jobs run one at a time in their own process, within ``max_gb`` of memory."""
    import duckdb

    t0 = time.time()
    cat = json.loads((root / "catalog.json").read_text())
    lim = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=1, large=0.5)
    mem = round(max_gb * 0.55, 2)  # DuckDB's share; the rest is for pyarrow, python and the spill buffers
    manifests: dict[str, Any] = {}
    peak = 0
    for b in cat["batches"]:
        batch, dest = root / b["dir"], out / b["dir"]
        dest.mkdir(parents=True, exist_ok=True)
        tmp = out / f".tmp-{Path(b['dir']).name}"
        base = {"mem": mem, "threads": threads, "tmp": str(tmp)}
        jobs = []
        if not (dest / "tools.parquet").exists():
            jobs.append(guarded.Job("tools", {**base, "out": str(dest / "tools.parquet"),
                                              "steps": _steps(batch, b["shards"])}, int(max_gb * GB)))  # fmt: skip
        if not (dest / "errors.parquet").exists():
            jobs.append(guarded.Job("errors", {**base, "out": str(dest / "errors.parquet"), "batch": str(batch),
                                               "portion_rows": portion_rows}, int(max_gb * GB)))  # fmt: skip
        for target, kind in ((_tools, "tools"), (_errors, "errors")):
            for r in guarded.run(target, [j for j in jobs if j.id == kind], lim):
                if r.status != "ok":
                    raise RuntimeError(f"{kind} of {b['dir']}: {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
                peak = max(peak, r.peak)
        files = {}
        for name in ("tools.parquet", "errors.parquet"):
            f = dest / name
            n = duckdb.execute(f"SELECT count(*) FROM read_parquet('{f}')").fetchone()
            assert n is not None
            files[name] = {"bytes": f.stat().st_size, "rows": int(n[0]), "sha256": sha256(f)}
        man = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": files,
               "max_gb": max_gb, "largest_job_bytes": peak}  # fmt: skip
        (dest / MANIFEST).write_text(json.dumps(man, indent=1))
        manifests[b["dir"]] = man
    return {"batches": manifests, "minutes": round((time.time() - t0) / 60, 1)}


def upload(out: Path, to: str, files: tuple[str, ...] = FILES) -> int:
    """Copy the tables of every batch under ``out`` to the store ``to`` (S3 or a directory). Additive: a file that
    is already there with a different size is an error; the manifest goes last, so a reader never sees it early."""
    from trace_db.bench import s3local

    place = s3local.Place(to)
    paths = sorted(p for name in files for p in out.glob(f"batches/*/{name}"))
    paths.sort(key=lambda p: p.name == MANIFEST)
    total = 0
    for p in paths:
        rel = str(p.relative_to(out))
        if place.s3:
            if place.exists(rel):
                raise RuntimeError(f"{rel} exists in {to}; files are never replaced")
            total += place.upload(out, "", [p], resume=False)
        else:
            dest = Path(to) / rel
            if dest.exists() and dest.stat().st_size != p.stat().st_size:
                raise RuntimeError(f"{rel} exists in {to} with another size")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            total += p.stat().st_size
    return total


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])  # type: ignore[union-attr]
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", type=Path, required=True, help="the store (has catalog.json)")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--max-gb", type=float, default=5.0)
    b.add_argument("--threads", type=int, default=4)
    b.add_argument("--min-free-gb", type=float, default=8.0)
    u = sub.add_parser("upload")
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--to", required=True, help="s3://bucket/store or a directory")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        print(json.dumps(build(args.root, args.out, args.max_gb, args.threads, args.min_free_gb), indent=1))
    else:
        print(f"uploaded {upload(args.out, args.to)} bytes")


if __name__ == "__main__":
    main()
