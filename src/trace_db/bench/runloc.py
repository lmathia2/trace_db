"""The run look-up with its hints (X0011): ``runloc.parquet``.

A reader that opens a run asks ``runs.parquet`` for its shard and run number, then ``rungroups.parquet`` for the row
groups of ``records`` and ``strings`` that hold the run's texts, and only then reads them. ``runloc.parquet`` has both
in one row, so the look-up that finds the run already names everything to fetch: steps, records and strings go out in
one wave.

Per batch, additive files (never replacing one):

- ``runloc.parquet``: ``trace_id``, ``shard`` (within the batch), ``run``, ``rec`` and ``strs`` (lists of row group
  numbers of ``records.parquet`` and ``strings.parquet`` of that shard; null when ``rungroups.parquet`` has no row for
  the run, which the reader treats as "no hint"). One row for every row of ``runs.parquet``, sorted by trace id.
- ``runloc.json``: the manifest (size, rows, sha256); a reader uses the file only if every batch has it.

Build: ``python -m trace_db.bench.runloc build --root <store> --out <dir>`` (needs ``rungroups.parquet`` in the store
or in ``--extras``); upload: ``... upload --out <dir> --to s3://bucket/store`` (manifest last).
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
from trace_db.bench.tool_edges import sha256

MANIFEST = "runloc.json"
FILES = ("runloc.parquet", MANIFEST)
ROW_GROUP = 20_000  # as runs.parquet: one look-up reads one row group of five narrow columns


class Locator:
    """The whole look-up in memory (X0015): trace id (as two big-endian 64-bit halves, so an exact match, not a hash)
    to (shard, run, record groups, string groups). Rows are in (trace id, shard, run) order; the groups of every
    row are slices of two flat int32 arrays. Built from the arrow tables of the batches' ``runloc.parquet`` with the
    shard already offset (``trace_id`` as 16 raw bytes)."""

    def __init__(self, table: Any) -> None:
        import numpy as np
        import pyarrow as pa

        raw = table.column("k").combine_chunks().cast(pa.binary(16))
        keys = np.frombuffer(raw.buffers()[1], dtype=">u8", count=2 * len(raw), offset=8 * 2 * raw.offset)
        hi, lo = keys[0::2].astype("u8"), keys[1::2].astype("u8")
        shard = table.column("shard").to_numpy().astype("i4")
        run = table.column("run").to_numpy().astype("i4")
        sort = np.lexsort((run, shard, lo, hi))
        order = None if (sort == np.arange(len(sort))).all() else sort  # else: more than one batch, or unsorted
        if order is not None:
            hi, lo, shard, run = hi[order], lo[order], shard[order], run[order]
        self.hi, self.lo, self.shard, self.run = hi, lo, shard, run
        self.rec_off, self.rec = self._lists(table.column("rec"), order)
        self.strs_off, self.strs = self._lists(table.column("strs"), order)
        self.has_rec = self._valid(table.column("rec"), order)

    @staticmethod
    def _valid(col: Any, order: Any) -> Any:
        import numpy as np

        ok = np.asarray(col.is_valid().to_numpy(zero_copy_only=False), dtype=bool)
        return ok if order is None else ok[order]

    @staticmethod
    def _lists(col: Any, order: Any) -> tuple[Any, Any]:
        """(offsets, values) of a list column, null rows empty, rows in ``order``."""
        import pyarrow as pa
        import pyarrow.compute as pc

        col = pc.fill_null(col.combine_chunks().cast(pa.list_(pa.int32())), pa.scalar([], pa.list_(pa.int32())))
        if order is not None:
            col = col.take(pa.array(order))
        return col.offsets.to_numpy().astype("i8"), col.values.to_numpy()

    def __len__(self) -> int:
        return len(self.hi)

    def find(self, trace_id: str) -> list[tuple[int, int, list[int] | None, list[int]]]:
        """(shard, run, record groups or None for "no hint", string groups) of every row of the trace."""
        import numpy as np

        try:
            k = bytes.fromhex(trace_id)
        except ValueError:
            return []
        if len(k) != 16:
            return []
        h, lw = int.from_bytes(k[:8], "big"), int.from_bytes(k[8:], "big")
        a = int(np.searchsorted(self.hi, np.uint64(h), side="left"))
        b = int(np.searchsorted(self.hi, np.uint64(h), side="right"))
        out = []
        for i in range(a, b):
            if int(self.lo[i]) != lw:
                continue
            rec = self.rec[self.rec_off[i] : self.rec_off[i + 1]].tolist() if self.has_rec[i] else None
            out.append(
                (int(self.shard[i]), int(self.run[i]), rec, self.strs[self.strs_off[i] : self.strs_off[i + 1]].tolist())
            )
        return out


def _write(a: dict[str, Any]) -> dict[str, Any]:
    import duckdb

    out = Path(a["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    con = duckdb.connect(config={"memory_limit": f"{a['mem']}GB", "threads": a["threads"],
                                 "temp_directory": a["tmp"], "preserve_insertion_order": False})  # fmt: skip
    con.execute(f"""COPY (
        SELECT r.trace_id, r.shard::INTEGER AS shard, r.run::INTEGER AS run, g.rec, g.strs
        FROM read_parquet('{a["runs"]}') r
        LEFT JOIN read_parquet('{a["rungroups"]}') g ON g.key = (r.shard::BIGINT << 32) | r.run::BIGINT
        ORDER BY r.trace_id, r.shard, r.run) TO '{tmp}'
        (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {ROW_GROUP})""")
    con.close()
    os.replace(tmp, out)
    shutil.rmtree(a["tmp"], ignore_errors=True)
    return {"file": out.name}


def build(root: Path, out: Path, extras: Path | None = None, max_gb: float = 10.0, threads: int = 4,
          min_free_gb: float = 8.0) -> dict[str, Any]:  # fmt: skip
    """Write ``runloc.parquet`` and its manifest for every batch of the store at ``root`` under ``out``."""
    import duckdb

    t0 = time.time()
    cat = json.loads((root / "catalog.json").read_text())
    lim = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=1, large=0.5)
    manifests: dict[str, Any] = {}
    for b in cat["batches"]:
        dest = out / b["dir"]
        dest.mkdir(parents=True, exist_ok=True)
        cands = [(extras or root) / b["dir"] / "rungroups.parquet", root / b["dir"] / "rungroups.parquet"]
        groups = next(p for p in cands if p.exists())
        f = dest / "runloc.parquet"
        if not f.exists():
            a = {"runs": str(root / b["dir"] / "runs.parquet"), "rungroups": str(groups), "out": str(f),
                 "mem": round(max_gb * 0.6, 2), "threads": threads, "tmp": str(out / ".tmp-runloc")}  # fmt: skip
            for r in guarded.run(_write, [guarded.Job("runloc", a, int(max_gb * GB))], lim):
                if r.status != "ok":
                    raise RuntimeError(f"runloc: {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
        n = duckdb.execute(f"SELECT count(*), count(rec) FROM read_parquet('{f}')").fetchone()
        assert n is not None
        man = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "files": {"runloc.parquet": {"bytes": f.stat().st_size, "rows": int(n[0]), "hinted": int(n[1]),
                                            "sha256": sha256(f)}}}  # fmt: skip
        (dest / MANIFEST).write_text(json.dumps(man, indent=1))
        manifests[b["dir"]] = man
    return {"batches": manifests, "minutes": round((time.time() - t0) / 60, 1)}


def upload(out: Path, to: str) -> int:
    """Copy the files of every batch under ``out`` to the store ``to`` (S3 or a directory), additively: a file that
    is already there is an error. The manifest goes last, so a reader never sees it early."""
    from trace_db.bench import s3local

    place = s3local.Place(to)
    paths = sorted(
        (p for name in FILES for p in out.glob(f"batches/*/{name}")), key=lambda p: (p.name == MANIFEST, str(p))
    )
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
                raise RuntimeError(f"{rel} exists in {to}; files are never replaced")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            total += p.stat().st_size
    return total


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--extras", type=Path, default=None, help="where rungroups.parquet is, if not in the store")
    b.add_argument("--max-gb", type=float, default=10.0)
    u = sub.add_parser("upload")
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--to", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        print(json.dumps(build(args.root, args.out, args.extras, args.max_gb), indent=1))
    else:
        print(f"uploaded {upload(args.out, args.to)} bytes")


if __name__ == "__main__":
    main()
