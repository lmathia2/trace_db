"""Additive files for the unnested store (``parquet_unnested``): run hints and shard term lists.

- ``batches/<b>/rungroups.parquet``: for every run (shard, run), the row groups of ``records.parquet`` and of
  ``strings.parquet`` that hold the texts the run's steps name. A reader that opens a run asks for these groups
  together with the steps (they depend only on the run), so records and strings arrive in one wave instead of one
  after the other. Rows: ``key`` (shard << 32 | run, sorted), ``rec`` and ``strs`` (lists of row group numbers).
- ``batches/<b>/shards/<s>/terms.parquet``: the sorted distinct ``term`` column of the shard's ``words.parquet``.
  A search limited to a few shards reads these instead of the whole vocabulary.
- ``batches/<b>/extras.json``: the manifest (sizes, rows, sha256 of every file); a reader uses a file kind only if
  the manifest lists it.

Tool-span tables for the same store come from ``trace_db.bench.tool_edges`` (same ``steps``).

Build: ``python -m trace_db.bench.unnested_extras build --root <store> --out <dir> [--max-gb 5]`` (resumable, in
processes under ``trace_db.bench.guarded``). Upload, additive, manifest last:
``... upload --out <dir> --to s3://bucket/store``.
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

MANIFEST = "extras.json"
ROW_GROUP = 10_000  # rows of rungroups per row group: a lookup reads about 1 MB
IDS = ("record_id", "gen_ai_tool_call_result_id", "gen_ai_input_messages_id", "gen_ai_output_messages_id",
       "gen_ai_system_instructions_id", "gen_ai_tool_definitions_id", "gen_ai_tool_call_arguments_id")  # fmt: skip


def key(shard: int, run: int) -> int:
    return (shard << 32) | run


def _first(path: Path) -> Any:
    """First row number of every row group of a file, and its number of rows."""
    import numpy as np
    import pyarrow.parquet as pq

    md = pq.read_metadata(path)
    return np.cumsum([0, *[md.row_group(i).num_rows for i in range(md.num_row_groups)]])


def _groups(first: Any, ids: Any) -> Any:
    import numpy as np

    return np.searchsorted(first, ids, side="right") - 1


def hints(steps: Path, records: Path, strings: Path, shard: int) -> Any:
    """The rungroups rows of one shard as a pyarrow table (sorted by key)."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t = pq.read_table(steps, columns=["run", *IDS])
    run = t.column("run").to_numpy(zero_copy_only=False).astype(np.int64)
    pairs = []
    for c in IDS:
        col = t.column(c).combine_chunks()
        ok = col.is_valid().to_numpy(zero_copy_only=False)
        ids = col.fill_null(0).to_numpy(zero_copy_only=False).astype(np.int64)
        pairs.append((run[ok] << 32) | ids[ok])
    pair = np.unique(np.concatenate(pairs)) if pairs else np.empty(0, np.int64)
    del t, run, pairs
    p_run, p_id = pair >> 32, pair & 0xFFFFFFFF
    rec_g = np.unique((p_run << 32) | _groups(_first(records), p_id))
    parts = pq.read_table(records, columns=["parts"]).column("parts").combine_chunks()
    lens = pc.list_value_length(parts).to_numpy(zero_copy_only=False).astype(np.int64)
    vals = pc.list_flatten(parts).to_numpy(zero_copy_only=False).astype(np.int64)
    starts = np.cumsum(lens) - lens
    n = lens[p_id]
    at = np.repeat(starts[p_id], n) + (np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n))
    s_id, s_run = vals[at], np.repeat(p_run, n)
    keep = s_id >= 0
    str_g = np.unique((s_run[keep] << 32) | _groups(_first(strings), s_id[keep]))

    def lists(k: Any) -> dict[int, list[int]]:
        out: dict[int, list[int]] = {}
        if len(k):
            r, g = k >> 32, (k & 0xFFFFFFFF).astype(np.int32)
            cuts = np.flatnonzero(np.diff(r)) + 1
            for rr, gg in zip(np.split(r, cuts), np.split(g, cuts), strict=True):
                out[int(rr[0])] = gg.tolist()
        return out

    rec, strs = lists(rec_g), lists(str_g)
    runs = sorted(rec)
    return pa.table({"key": pa.array([key(shard, r) for r in runs], pa.int64()),
                     "rec": pa.array([rec[r] for r in runs], pa.list_(pa.int32())),
                     "strs": pa.array([strs.get(r, []) for r in runs], pa.list_(pa.int32()))})  # fmt: skip


def _hints(a: dict[str, Any]) -> dict[str, Any]:
    import pyarrow.parquet as pq

    d = Path(a["dir"])
    out = Path(a["out"])
    t = hints(d / "steps.parquet", d / "records.parquet", d / "strings.parquet", a["shard"])
    tmp = out.with_suffix(".tmp")
    pq.write_table(t, tmp, compression="zstd")
    os.replace(tmp, out)
    return {"rows": t.num_rows}


def _terms(a: dict[str, Any]) -> dict[str, Any]:
    import duckdb

    out = Path(a["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    con = duckdb.connect(config={"memory_limit": f"{a['mem']}GB", "threads": 2})
    con.execute(f"""COPY (SELECT DISTINCT term FROM read_parquet('{a["words"]}') ORDER BY term)
                    TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL 9, ROW_GROUP_SIZE 1000000)""")
    con.close()
    os.replace(tmp, out)
    return {"bytes": out.stat().st_size}


def _merge(parts: list[Path], out: Path) -> int:
    """One sorted file from the shards' parts (shards ascend, rows within a part are sorted)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    tmp = out.with_suffix(".tmp")
    rows = 0
    w = None
    buf: list[Any] = []
    held = 0
    for p in parts:
        t = pq.read_table(p)
        if w is None:
            w = pq.ParquetWriter(tmp, t.schema, compression="zstd")
        buf.append(t)
        held += t.num_rows
        if held >= ROW_GROUP:
            big = pa.concat_tables(buf)
            w.write_table(big, row_group_size=ROW_GROUP)
            rows += big.num_rows
            buf, held = [], 0
    if buf and w is not None:
        big = pa.concat_tables(buf)
        w.write_table(big, row_group_size=ROW_GROUP)
        rows += big.num_rows
    if w is not None:
        w.close()
    os.replace(tmp, out)
    return rows


def _estimate(batch: Path, s: int) -> int:
    import pyarrow.parquet as pq

    d = batch / "shards" / f"{s:05d}"
    steps = pq.read_metadata(d / "steps.parquet").num_rows
    recs = pq.read_metadata(d / "records.parquet").num_rows
    return int(0.4 * GB + 140 * steps + 120 * recs)


def build(root: Path, out: Path, max_gb: float = 5.0, workers: int = 3, min_free_gb: float = 8.0) -> dict[str, Any]:
    """Write the files above for every batch of the store at ``root`` under ``out``. Skips what already exists."""
    from trace_db.bench.tool_edges import sha256

    t0 = time.time()
    cat = json.loads((root / "catalog.json").read_text())
    lim = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=workers, large=0.5)
    peak = 0
    manifests: dict[str, Any] = {}
    for b in cat["batches"]:
        batch, dest = root / b["dir"], out / b["dir"]
        dest.mkdir(parents=True, exist_ok=True)
        parts_dir = out / f".parts-{Path(b['dir']).name}"
        parts_dir.mkdir(exist_ok=True)
        hint_jobs, term_jobs = [], []
        for i, s in enumerate(b["shards"]):
            d = batch / "shards" / f"{s:05d}"
            part = parts_dir / f"{i:05d}.parquet"
            if not part.exists():
                hint_jobs.append(guarded.Job(f"hints-{i:05d}", {"dir": str(d), "out": str(part), "shard": i},
                                             _estimate(batch, s)))  # fmt: skip
            term = dest / "shards" / f"{s:05d}" / "terms.parquet"
            if not term.exists():
                term_jobs.append(guarded.Job(f"terms-{i:05d}", {"words": str(d / "words.parquet"), "out": str(term),
                                                                "mem": 0.8}, int(1.2 * GB)))  # fmt: skip
        for target, jobs in ((_hints, hint_jobs), (_terms, term_jobs)):
            for r in guarded.run(target, jobs, lim):
                if r.status != "ok":
                    raise RuntimeError(f"{r.id}: {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
                peak = max(peak, r.peak)
        final = dest / "rungroups.parquet"
        if not final.exists():
            _merge([parts_dir / f"{i:05d}.parquet" for i in range(len(b["shards"]))], final)
        shutil.rmtree(parts_dir, ignore_errors=True)
        import duckdb

        n = duckdb.execute(f"SELECT count(*) FROM read_parquet('{final}')").fetchone()
        terms = [dest / "shards" / f"{s:05d}" / "terms.parquet" for s in b["shards"]]
        rg = {"bytes": final.stat().st_size, "rows": int(n[0]) if n else 0, "sha256": sha256(final)}
        tm = {"bytes": sum(p.stat().st_size for p in terms), "files": len(terms),
              "sha256": {p.parent.name: sha256(p) for p in terms}}  # fmt: skip
        man = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "max_gb": max_gb,
               "largest_job_bytes": peak, "shards": len(terms),
               "files": {"rungroups.parquet": rg, "terms": tm}}  # fmt: skip
        (dest / MANIFEST).write_text(json.dumps(man))
        manifests[b["dir"]] = {"rungroups": rg, "terms_bytes": tm["bytes"], "terms_files": len(terms)}
    return {"batches": manifests, "minutes": round((time.time() - t0) / 60, 1)}


def upload(out: Path, to: str) -> int:
    """Copy the files under ``out`` to the store ``to``, additively (never replacing a file); manifests last."""
    from trace_db.bench import s3local

    place = s3local.Place(to)
    paths = sorted(out.glob("batches/*/shards/*/terms.parquet")) + sorted(out.glob("batches/*/rungroups.parquet"))
    paths += sorted(out.glob(f"batches/*/{MANIFEST}"))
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
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", type=Path, required=True, help="the unnested store (has catalog.json)")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--max-gb", type=float, default=5.0)
    b.add_argument("--workers", type=int, default=3)
    b.add_argument("--min-free-gb", type=float, default=8.0)
    u = sub.add_parser("upload")
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--to", required=True, help="s3://bucket/store or a directory")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        print(json.dumps(build(args.root, args.out, args.max_gb, args.workers, args.min_free_gb), indent=1))
    else:
        print(f"uploaded {upload(args.out, args.to)} bytes")


if __name__ == "__main__":
    main()
