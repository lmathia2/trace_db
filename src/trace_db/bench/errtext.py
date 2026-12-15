"""Error-text side table for the unnested store: ``batches/<b>/errtext.parquet`` and its manifest ``errtext.json``.

Q4 asks for steps whose ``error_type`` or ``status_message`` contains a phrase. Only about 0.02% of steps rows have
either, but without a side table the query reads those two columns of every steps file. The table holds those rows:

``shard`` (number across all batches, as ``file_index`` of the steps files), ``trace_id``, ``source``, ``record_id``,
``gen_ai_tool_call_result_id`` (to tell whether the row is also a text hit), ``error_type``, ``status_message``.
Rows are sorted by (shard, trace_id, span_id). A row is kept if either text is non-empty; ``contains`` of a
non-empty phrase is false for the rest, so the answer is exact. A reader uses the table only if every batch lists it
in its own manifest ``errtext.json`` (a new file, so no existing S3 object is replaced).

Build: ``python -m trace_db.bench.errtext build --root <store> --out <dir>``; upload (new keys, manifest last):
``python -m trace_db.bench.errtext upload --out <dir> --to s3://bucket/store``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from trace_db.bench import guarded
from trace_db.bench.memory import GB

TABLE, MANIFEST = "errtext.parquet", "errtext.json"
COLUMNS = ("shard", "trace_id", "source", "record_id", "gen_ai_tool_call_result_id", "error_type", "status_message")


def _build(a: dict[str, Any]) -> dict[str, Any]:
    import duckdb

    con = duckdb.connect(config={"memory_limit": f"{a['mem']}GB", "threads": a["threads"]})
    con.execute("SET enable_progress_bar = false")
    out = Path(a["out"])
    tmp = out.with_suffix(".tmp")
    files = a["steps"]
    con.execute("CREATE TEMP TABLE s_of (filename VARCHAR, shard INTEGER)")
    con.execute("INSERT INTO s_of SELECT unnest($1), unnest($2)", [files, a["numbers"]])
    con.execute(f"""COPY (SELECT o.shard, f.trace_id, f.source, f.record_id, f.gen_ai_tool_call_result_id,
                                 f.error_type, f.status_message, f.span_id
                          FROM read_parquet({files}, filename = true) f JOIN s_of o USING (filename)
                          WHERE f.error_type <> '' OR f.status_message <> ''
                          ORDER BY o.shard, f.trace_id, f.span_id)
                    TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 9, ROW_GROUP_SIZE 100000)""")
    con.close()
    tmp.replace(out)
    return {"bytes": out.stat().st_size}


def sha256(path: Path) -> str:
    from trace_db.bench.tool_edges import sha256 as h

    return h(path)


def build(root: Path, out: Path, max_gb: float = 3.0, threads: int = 4, min_free_gb: float = 8.0) -> dict[str, Any]:
    import duckdb

    t0 = time.time()
    cat = json.loads((root / "catalog.json").read_text())
    lim = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=1, large=0.5)
    base, manifests = 0, {}
    for b in cat["batches"]:
        batch, dest = root / b["dir"], out / b["dir"]
        dest.mkdir(parents=True, exist_ok=True)
        table = dest / TABLE
        if not table.exists():
            job = guarded.Job("errtext", {
                "mem": round(max_gb * 0.6, 2), "threads": threads, "out": str(table),
                "steps": [str(batch / "shards" / f"{s:05d}" / "steps.parquet") for s in b["shards"]],
                "numbers": [base + i for i in range(len(b["shards"]))]}, int(max_gb * GB))  # fmt: skip
            for r in guarded.run(_build, [job], lim):
                if r.status != "ok":
                    raise RuntimeError(f"{b['dir']}: {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
        n = duckdb.execute(f"SELECT count(*) FROM read_parquet('{table}')").fetchone()
        assert n is not None
        man = {
            "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base": base,
            "files": {TABLE: {"bytes": table.stat().st_size, "rows": int(n[0]), "sha256": sha256(table)}},
        }
        (dest / MANIFEST).write_text(json.dumps(man, indent=1))
        manifests[b["dir"]] = man
        base += len(b["shards"])
    shutil.rmtree(out / ".tmp", ignore_errors=True)
    return {"batches": manifests, "minutes": round((time.time() - t0) / 60, 1)}


def upload(out: Path, to: str) -> int:
    """Copy the tables under ``out`` to the store ``to``: new keys only, manifests last."""
    from trace_db.bench import s3local

    place = s3local.Place(to)
    paths = sorted(out.glob(f"batches/*/{TABLE}")) + sorted(out.glob(f"batches/*/{MANIFEST}"))
    total = 0
    for p in paths:
        rel = str(p.relative_to(out))
        if place.s3:
            if place.exists(rel):
                raise RuntimeError(f"{rel} exists in {to}; files are never replaced")
            total += place.upload(out, "", [p], resume=False)
        else:
            dest = Path(to) / rel
            if dest.exists():
                raise RuntimeError(f"{rel} exists in {to}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            total += p.stat().st_size
    return total


def open_view(con: Any, place: Any, batches: list[dict[str, Any]]) -> bool:
    """Create the view ``errtext`` if every batch lists its table in ``errtext.json``."""
    files = []
    for b in batches:
        raw, _ = place.get(f"{b['dir']}/{MANIFEST}")
        if raw is None or TABLE not in json.loads(raw).get("files", {}):
            return False
        files.append(f"{place.root}/{b['dir']}/{TABLE}")
    con.execute(f"CREATE VIEW errtext AS SELECT * FROM read_parquet({files})")
    return True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--max-gb", type=float, default=3.0)
    u = sub.add_parser("upload")
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--to", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        print(json.dumps(build(args.root, args.out, args.max_gb), indent=1))
    else:
        print(f"uploaded {upload(args.out, args.to)} bytes")


if __name__ == "__main__":
    main()
