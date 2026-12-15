"""Footer sidecar for the unnested store: ``batches/<b>/footers.parquet`` and its manifest ``footers.json``.

A text query needs the Parquet footer of the strings and records file of every candidate shard (1242 shards: about
1242 requests, a serial wave of 2-3 s) and the size of every long-word table. The sidecar holds the raw footer bytes
(thrift footer, its length and the closing magic, as ``pq.read_metadata`` reads them from a file's tail) of the
strings, records and long files, one row each, read once in one request:

``shard`` (the number in the file's directory name, ``shards/<shard:05d>``), ``kind`` (``strings`` | ``records`` |
``long``), ``size`` (bytes of the file),
``footer`` (the tail bytes). A reader uses it only if the batch lists it in ``footers.json`` (a new file, so no
existing S3 object is replaced).

Build: ``python -m trace_db.bench.footers build --root <store> --out <dir>``; upload (new keys, manifest last):
``python -m trace_db.bench.footers upload --out <dir> --to s3://bucket/store``.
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

TABLE, MANIFEST = "footers.parquet", "footers.json"
KINDS = ("strings", "records", "long")


def tail_of(path: Path) -> tuple[int, bytes]:
    """(file size, footer bytes with the 8-byte trailer) of a Parquet file."""
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        size = fh.tell()
        fh.seek(max(0, size - 8))
        trailer = fh.read(8)
        if len(trailer) != 8 or trailer[4:] != b"PAR1":
            raise ValueError(f"{path} is not a Parquet file")
        n = int.from_bytes(trailer[:4], "little") + 8
        fh.seek(size - n)
        return size, fh.read(n)


def _build(a: dict[str, Any]) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rows: dict[str, list[Any]] = {"shard": [], "kind": [], "size": [], "footer": []}
    for s in a["shards"]:
        for k in KINDS:
            size, tail = tail_of(Path(a["batch"]) / "shards" / f"{s:05d}" / f"{k}.parquet")
            rows["shard"].append(s)
            rows["kind"].append(k)
            rows["size"].append(size)
            rows["footer"].append(tail)
    t = pa.table({
        "shard": pa.array(rows["shard"], pa.int32()),
        "kind": pa.array(rows["kind"], pa.string()),
        "size": pa.array(rows["size"], pa.int64()),
        "footer": pa.array(rows["footer"], pa.binary()),
    })  # fmt: skip
    tmp = Path(a["out"]).with_suffix(".tmp")
    pq.write_table(t, tmp, compression="zstd", compression_level=9, row_group_size=1 << 20)
    tmp.replace(a["out"])
    return {"rows": t.num_rows}


def build_alt(out: Path, cat: dict[str, Any], kinds: tuple[str, ...], src_root: Path | None = None) -> None:
    """The sidecar of a mirror of the store (``out``/``batches/<b>/shards/<n>/<kind>.parquet``) that holds only
    these ``kinds``; written next to it as ``footers.parquet`` and ``footers.json`` of every batch."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    for b in cat["batches"]:
        rows: dict[str, list[Any]] = {"shard": [], "kind": [], "size": [], "footer": []}
        for s in b["shards"]:
            for k in kinds:
                size, tail = tail_of(out / b["dir"] / "shards" / f"{s:05d}" / f"{k}.parquet")
                rows["shard"].append(s)
                rows["kind"].append(k)
                rows["size"].append(size)
                rows["footer"].append(tail)
        t = pa.table({
            "shard": pa.array(rows["shard"], pa.int32()),
            "kind": pa.array(rows["kind"], pa.string()),
            "size": pa.array(rows["size"], pa.int64()),
            "footer": pa.array(rows["footer"], pa.binary()),
        })  # fmt: skip
        dest = out / b["dir"]
        pq.write_table(t, dest / TABLE, compression="zstd", compression_level=9, row_group_size=1 << 20)
        man = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "kinds": list(kinds),
               "files": {TABLE: {"bytes": (dest / TABLE).stat().st_size, "rows": t.num_rows,
                                 "sha256": sha256(dest / TABLE)}}}  # fmt: skip
        (dest / MANIFEST).write_text(json.dumps(man, indent=1))


def sha256(path: Path) -> str:
    from trace_db.bench.tool_edges import sha256 as h

    return h(path)


def build(root: Path, out: Path, max_gb: float = 2.0) -> dict[str, Any]:
    t0 = time.time()
    cat = json.loads((root / "catalog.json").read_text())
    lim = guarded.Limits(budget=int(max_gb * GB), min_free=8 * GB, workers=1, large=0.5)
    manifests = {}
    for b in cat["batches"]:
        dest = out / b["dir"]
        dest.mkdir(parents=True, exist_ok=True)
        table = dest / TABLE
        if not table.exists():
            job = guarded.Job("footers", {"batch": str(root / b["dir"]), "shards": b["shards"], "out": str(table)},
                              int(max_gb * GB))  # fmt: skip
            for r in guarded.run(_build, [job], lim):
                if r.status != "ok":
                    raise RuntimeError(f"{b['dir']}: {r.status}: {r.value}")
        import pyarrow.parquet as pq

        n = pq.read_metadata(table).num_rows
        man = {
            "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "kinds": list(KINDS),
            "files": {TABLE: {"bytes": table.stat().st_size, "rows": n, "sha256": sha256(table)}},
        }
        (dest / MANIFEST).write_text(json.dumps(man, indent=1))
        manifests[b["dir"]] = man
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


def load(place: Any, batches: list[dict[str, Any]]) -> dict[str, tuple[int, bytes]] | None:
    """{file path: (size, footer bytes)} of every batch, or None if a batch has no sidecar. Paths are as the reader
    builds them: ``<root>/<batch dir>/shards/<n>/<kind>.parquet``."""
    import io

    import pyarrow.parquet as pq

    out: dict[str, tuple[int, bytes]] = {}
    for b in batches:
        raw, _ = place.get(f"{b['dir']}/{MANIFEST}")
        if raw is None or TABLE not in json.loads(raw).get("files", {}):
            return None
    for b in batches:
        path = f"{place.root}/{b['dir']}/{TABLE}"
        data = place.fetch(path, "0-") if place.s3 else Path(path).read_bytes()
        t = pq.read_table(io.BytesIO(data))
        shard, kind, size, foot = (t.column(c).to_pylist() for c in ("shard", "kind", "size", "footer"))
        for s, k, n, f in zip(shard, kind, size, foot, strict=True):
            out[f"{place.root}/{b['dir']}/shards/{s:05d}/{k}.parquet"] = (n, f)
    return out


def load_alt(place: Any, batches: list[dict[str, Any]], root: str) -> dict[str, tuple[int, bytes]]:
    """``load`` for a mirror of the store at ``root`` (an S3 prefix or a directory): keys are paths under ``root``.
    Empty if a batch of the mirror has no sidecar."""
    import io

    import pyarrow.parquet as pq

    s3 = root.startswith("s3:")

    def read(path: str, span: str) -> bytes | None:
        try:
            return place.fetch(path, span) if s3 else Path(path).read_bytes()
        except (OSError, FileNotFoundError):
            return None

    out: dict[str, tuple[int, bytes]] = {}
    for b in batches:
        man = read(f"{root}/{b['dir']}/{MANIFEST}", "0-")
        if man is None or TABLE not in json.loads(man).get("files", {}):
            return {}
        data = read(f"{root}/{b['dir']}/{TABLE}", "0-")
        if data is None:
            return {}
        t = pq.read_table(io.BytesIO(data))
        shard, kind, size, foot = (t.column(c).to_pylist() for c in ("shard", "kind", "size", "footer"))
        for s, k, n, f in zip(shard, kind, size, foot, strict=True):
            out[f"{root}/{b['dir']}/shards/{s:05d}/{k}.parquet"] = (n, f)
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--max-gb", type=float, default=2.0)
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
