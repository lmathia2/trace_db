"""Record-level long-word index (X0044): every shard's long-word fingerprints in one file per batch.

A phrase whose first or last word may be part of a longer word must look at the strings that hold words of more
than ``MAX_TERM`` letters (mostly encoded images): their fingerprints (``long.parquet``, one small table per shard)
tell which of them may hold the word. Until now a search read every shard's table whole, one request per shard,
and tested it in Python per shard and word; on S3 that phase took 2-9 s of the slow text queries.

``longcat.parquet`` (per batch, additive, under ``<store>/x0044/<batch dir>/``) holds the same rows, keyed by
(shard, string number), sorted, in row groups of about ``GROUP_BYTES``. A search fetches the row groups of the
shards it needs in parallel range requests and tests every edge word of the phrase on each row group at once
(``passing``), with the same bit rule as ``indexed_build.long_words``, so the strings it keeps are exactly those the
per-shard tables keep. ``textidx.json`` is the manifest (rows, bytes, sha256); a reader uses the file only if every
batch has one.

Build: ``python -m trace_db.bench.textidx build --root <store>``; upload: ``... upload --root <store>``.
Engine code (pyarrow); trace text is never read, only fingerprints.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from trace_db.bench.indexed_build import gram_hashes

PREFIX = "x0044"  # directory (and S3 prefix) of the index, next to the store's batches
MANIFEST = "textidx.json"
FILE = "longcat.parquet"
GROUP_BYTES = 2 << 20  # fingerprint bytes per row group: one range request each, many in flight


def grams(word: tuple[str, bool, bool]) -> Any:
    """The gram hashes a fingerprint must hold for ``word`` (as in ``UnnestedConn._long_from``)."""
    w, before, after = word
    return np.unique(gram_hashes((("" if before else "^") + w + ("" if after else "$")).encode()))


def passing(col: Any, hashes: Any) -> Any:
    """Row numbers of a ``bits`` column (one array chunk) whose fingerprint has every bit of these hashes."""
    _, offsets, data = col.buffers()
    at = np.frombuffer(offsets, np.int64)[col.offset : col.offset + len(col) + 1]
    bits = np.frombuffer(data, np.uint8)
    size = ((at[1:] - at[:-1]) * 8).astype(np.uint64)
    keep = np.arange(len(size))
    for h in hashes:
        if not len(keep):
            break
        bit = ((h * size[keep]) >> np.uint64(32)).astype(np.int64)
        keep = keep[(bits[at[keep] + (bit >> 3)] >> (bit & 7).astype(np.uint8)) & 1 == 1]
    return keep


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(8 << 20):
            h.update(b)
    return h.hexdigest()


def build_batch(root: Path, batch: dict[str, Any], out: Path) -> dict[str, Any]:
    """``longcat.parquet`` of one batch from its shards' ``long.parquet``, written to ``out``."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([("shard", pa.int32()), ("text", pa.int32()), ("bits", pa.large_binary())])
    tmp = out / (FILE + ".tmp")
    rows = shards = 0
    pending: list[pa.Table] = []
    held = 0
    with pq.ParquetWriter(tmp, schema, compression="none", write_statistics=["shard", "text"]) as w:

        def flush() -> None:
            nonlocal pending, held
            if pending:
                w.write_table(pa.concat_tables(pending).combine_chunks(), row_group_size=1 << 30)
            pending, held = [], 0

        for i, s in enumerate(batch["shards"]):
            t = pq.read_table(root / batch["dir"] / "shards" / f"{s:05d}" / "long.parquet", use_threads=False)
            if not t.num_rows:
                continue
            t = t.sort_by("text")
            shards += 1
            t = pa.table({"shard": pa.array(np.full(t.num_rows, i, np.int32)),
                          "text": t.column("text").cast(pa.int32()),
                          "bits": t.column("bits").cast(pa.large_binary())})  # fmt: skip
            # rows go to the open group until it holds GROUP_BYTES of fingerprints; a large shard spans several
            lens = pc.binary_length(t.column("bits")).to_numpy(zero_copy_only=False).astype(np.int64)
            at = 0
            while at < t.num_rows:
                room = max(GROUP_BYTES - held, 1)
                end = at + max(1, int(np.searchsorted(np.cumsum(lens[at:]), room, side="right")))
                pending.append(t.slice(at, end - at))
                held += int(lens[at:end].sum())
                at = end
                if held >= GROUP_BYTES:
                    flush()
            rows += t.num_rows
        flush()
    tmp.rename(out / FILE)
    return {"file": FILE, "rows": rows, "shards_with_rows": shards, "bytes": (out / FILE).stat().st_size,
            "sha256": sha256(out / FILE), "row_groups": pq.ParquetFile(out / FILE).metadata.num_row_groups}  # fmt: skip


def build(root: Path) -> list[dict[str, Any]]:
    """Every batch of the store; the manifest is written last, per batch."""
    cat = json.loads((root / "catalog.json").read_text())
    done = []
    for b in cat["batches"]:
        out = root / PREFIX / b["dir"]
        t0 = time.time()
        man = build_batch(root, b, out) | {"seconds": round(time.time() - t0, 1), "group_bytes": GROUP_BYTES}
        (out / MANIFEST).write_text(json.dumps(man, indent=1))
        done.append(man)
    return done


def _build_job(root: str) -> list[dict[str, Any]]:
    return build(Path(root))


def upload(root: Path, s3_root: str) -> int:
    """Copy the index files to ``<s3_root>/x0044/`` (manifests last). Only new objects under the prefix."""
    from trace_db.bench import s3local

    place = s3local.Place(s3_root)
    base = root / PREFIX
    files = sorted(p for p in base.rglob("*") if p.is_file() and p.name != MANIFEST and not p.name.endswith(".tmp"))
    n = place.upload(base, PREFIX, files)
    return n + place.upload(base, PREFIX, sorted(base.rglob(MANIFEST)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "upload"])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--s3", default="s3://traces/unnested")
    a = ap.parse_args()
    if a.cmd == "build":  # one guarded job (nice 10 unless TRACE_DB_NICE says otherwise)
        from trace_db.bench import guarded
        from trace_db.bench.memory import GB

        (r,) = guarded.run(_build_job, [guarded.Job("textidx", str(a.root.resolve()), 2 * GB)],
                           guarded.Limits(budget=4 * GB, workers=1))  # fmt: skip
        print(r.status, f"peak {r.peak / GB:.2f} GB", f"{r.seconds:.0f} s", json.dumps(r.value, indent=1))
    else:
        print(upload(a.root.resolve(), a.s3), "bytes")


if __name__ == "__main__":
    main()
