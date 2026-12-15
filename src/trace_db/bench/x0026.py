"""X0026: strings recompressed at zstd 19 and a smaller word index, as new files beside the base store.

Nothing in the base store is touched. Two mirrors of its layout are written under ``--out``:

- ``z19/batches/<b>/shards/<n>/strings.parquet``: the same row groups (rows and order) as the base file, so run hints,
  record numbers and candidate lists stay valid, written at zstd 19; plus ``z19/batches/<b>/footers.parquet`` and
  ``footers.json`` (the footer sidecar of those files, strings only).
- ``fc/batches/<b>/index/<part>.parquet``: the same row groups, ``term`` as DELTA_BYTE_ARRAY without a dictionary, and
  ``ids`` emptied for every row the reader never reads ids of (``n`` > POSTING_SHARE x the shard's strings, not the
  long-word term; the reader keeps ``n`` of such rows and drops their ids, see ``_load``). ``index.parquet`` and
  ``sizes.parquet`` are copied unchanged (the row groups are the same).

Each file is read back and compared with its source before it counts (rows, row groups, content hash; for the index,
every column but the emptied ``ids``, and the emptied rows must be exactly the dense ones). A reader uses a mirror
through its ``kinds`` setting, ``{"strings": <z19 root>, "index": <fc root>}``.

Build: ``python -m trace_db.bench.x0026 build --root <store> --out <dir>``; upload (new keys, manifest ``x0026.json``
last): ``python -m trace_db.bench.x0026 upload --out <dir>/z19 --to s3://bucket/prefix/z19``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, recompress
from trace_db.bench.memory import GB

MANIFEST = "x0026.json"
LEVEL = 19
POSTING_SHARE = 0.2  # as parquet_indexed.POSTING_SHARE; asserted equal by the tests
LONG = "~long"  # as indexed_build.LONG


def _strings(a: dict[str, Any]) -> dict[str, Any]:
    src, dst = Path(a["src"]), Path(a["dst"])
    r = recompress.rewrite(src, dst, a["level"])
    ok = recompress.digest(src) == recompress.digest(dst)
    return {**r, "ok": ok}


def dense_mask(term: Any, n: Any, size: Any) -> Any:
    """Rows whose ids a reader drops: more than POSTING_SHARE of the shard's strings, and not the long-word row."""
    import numpy as np
    import pyarrow.compute as pc

    not_long = np.asarray(pc.not_equal(term, LONG).to_numpy(zero_copy_only=False), bool)
    return (n > POSTING_SHARE * size) & not_long


def empty_ids(t: Any, sizes: Any) -> tuple[Any, Any]:
    """(table with the ids of dense rows emptied, mask of those rows)."""
    import numpy as np
    import pyarrow as pa

    shard = t.column("shard").to_numpy().astype(np.int64)
    dn = dense_mask(t.column("term"), t.column("n").to_numpy(), sizes[shard])
    ids = t.column("ids").combine_chunks()
    off = ids.offsets.to_numpy().astype(np.int64)
    lens = np.diff(off)
    keep = ~dn
    flat = ids.values.to_numpy()[int(off[0]) : int(off[-1])]
    flat = flat[np.repeat(keep, lens)]
    new_off = np.concatenate([[0], np.cumsum(np.where(keep, lens, 0))]).astype(np.int32)
    new = pa.ListArray.from_arrays(pa.array(new_off), pa.array(flat, pa.int32()))
    return t.set_column(t.schema.get_field_index("ids"), "ids", new), dn


def rewrite_index(src: Path, dst: Path, sizes: Any) -> dict[str, Any]:
    """One index part, row group for row group; the copy is verified against ``src`` before it is kept."""
    import numpy as np
    import pyarrow.parquet as pq

    f = pq.ParquetFile(src)
    md = f.metadata
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    emptied = 0
    with pq.ParquetWriter(tmp, f.schema_arrow, compression="zstd", use_dictionary=False,
                          write_statistics=["term"],
                          column_encoding={"term": "DELTA_BYTE_ARRAY", "shard": "DELTA_BINARY_PACKED",
                                           "ids.list.element": "DELTA_BINARY_PACKED"},
                          data_page_size=1 << 18) as w:  # fmt: skip
        for g in range(md.num_row_groups):
            t, dn = empty_ids(f.read_row_group(g), sizes)
            emptied += int(dn.sum())
            w.write_table(t, row_group_size=max(1, t.num_rows))
    # verify: same row groups and columns; ids equal except where emptied (and those are exactly the dense rows)
    g2 = pq.ParquetFile(tmp)
    ok = g2.metadata.num_row_groups == md.num_row_groups and g2.metadata.num_rows == md.num_rows
    for g in range(md.num_row_groups if ok else 0):
        a, b = f.read_row_group(g), g2.read_row_group(g)
        ok &= a.num_rows == b.num_rows
        for c in ("term", "shard", "n"):
            ok &= a.column(c).equals(b.column(c))
        e, dn = empty_ids(a, sizes)
        ok &= e.column("ids").combine_chunks().equals(b.column("ids").combine_chunks())
        la = np.diff(b.column("ids").combine_chunks().offsets.to_numpy())
        ok &= bool((la[dn] == 0).all())
    tmp.replace(dst)
    return {"src": src.stat().st_size, "dst": dst.stat().st_size, "emptied": emptied, "ok": bool(ok)}


def _index(a: dict[str, Any]) -> dict[str, Any]:
    import duckdb
    import numpy as np

    sizes = np.ones(int(a["shards"]), np.int64)
    rel = duckdb.sql(f"SELECT shard, searched FROM read_parquet('{a['sizes']}')")
    assert rel is not None
    for s, n in rel.fetchall():
        sizes[s] = max(1, n)
    return rewrite_index(Path(a["src"]), Path(a["dst"]), sizes)


def build(root: Path, out: Path, workers: int = 4, level: int = LEVEL, parts: int | None = None) -> dict[str, Any]:
    t0 = time.time()
    cat = json.loads((root / "catalog.json").read_text())
    lim = guarded.Limits(budget=10 * GB, min_free=8 * GB, workers=workers, large=0.5)
    report: dict[str, Any] = {}
    for b in cat["batches"]:
        base = root / b["dir"]
        nshards = len(b["shards"])
        zdir, fdir = out / "z19" / b["dir"], out / "fc" / b["dir"]
        jobs = []
        for s in b["shards"]:
            dst = zdir / "shards" / f"{s:05d}" / "strings.parquet"
            if not dst.exists():
                jobs.append(guarded.Job(f"s{s}", {"src": str(base / "shards" / f"{s:05d}" / "strings.parquet"),
                                                  "dst": str(dst), "level": level}, 1 * GB))  # fmt: skip
        got = [r for r in guarded.run(_strings, jobs, lim)]
        bad = [r.id for r in got if r.status != "ok" or not r.value["ok"]]
        if bad:
            raise RuntimeError(f"strings failed or differ: {bad[:5]}")
        files = sorted((base / "index").glob("*.parquet"))[:parts]
        jobs = []
        for p in files:
            dst = fdir / "index" / p.name
            if not dst.exists():
                jobs.append(guarded.Job(p.stem, {"src": str(p), "dst": str(dst), "sizes": str(base / "sizes.parquet"),
                                                 "shards": nshards}, 3 * GB))  # fmt: skip
        got2 = [r for r in guarded.run(_index, jobs, lim)]
        bad = [r.id for r in got2 if r.status != "ok" or not r.value["ok"]]
        if bad:
            raise RuntimeError(f"index failed or differs: {bad[:5]}")
        for n in ("index.parquet", "sizes.parquet"):
            shutil.copyfile(base / n, fdir / n)
        report[b["dir"]] = {"strings": len(jobs), "index": len(files)}
    from trace_db.bench import footers

    footers.build_alt(out / "z19", cat, kinds=("strings",))
    for sub in ("z19", "fc"):
        write_manifest(out / sub)
    report["minutes"] = round((time.time() - t0) / 60, 1)
    return report


def write_manifest(root: Path) -> dict[str, Any]:
    """``x0026.json`` at ``root``: every file with its size (and sha256 for the small ones); written last."""
    from trace_db.bench.tool_edges import sha256

    files: dict[str, dict[str, Any]] = {}
    for p in sorted(root.rglob("*.parquet")) + sorted(root.rglob("footers.json")):
        rel = str(p.relative_to(root))
        files[rel] = {"bytes": p.stat().st_size, **({"sha256": sha256(p)} if p.stat().st_size < (64 << 20) else {})}
    man = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "level": LEVEL, "files": files,
           "bytes": sum(f["bytes"] for f in files.values())}  # fmt: skip
    (root / MANIFEST).write_text(json.dumps(man, indent=1))
    return man


def upload(out: Path, to: str) -> int:
    """Copy the tree under ``out`` to ``to``: new keys only, the manifest last."""
    from trace_db.bench import s3local

    place = s3local.Place(to)
    body = [p for p in sorted(out.rglob("*")) if p.is_file() and p.name != MANIFEST and not p.name.endswith(".tmp")]
    if place.exists(MANIFEST) or (body and place.exists(str(body[0].relative_to(out)))):
        raise RuntimeError(f"{to} already holds files; files are never replaced")
    total = place.upload(out, "", body, resume=False)
    return total + place.upload(out, "", [out / MANIFEST], resume=False)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--level", type=int, default=LEVEL)
    b.add_argument("--parts", type=int, default=None)
    u = sub.add_parser("upload")
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--to", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        print(json.dumps(build(args.root, args.out, args.workers, args.level, args.parts), indent=1))
    else:
        print(f"uploaded {upload(args.out, args.to)} bytes")


if __name__ == "__main__":
    main()
