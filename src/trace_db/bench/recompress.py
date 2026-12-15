"""Recompress the ``strings.parquet`` files of the unnested store at another zstd level (experiment X0006).

Every shard's file is read one row group at a time and written back with the same row groups (same rows, same
order, same options as ``unnested_build``: no dictionary, statistics on ``text``, one page per column chunk), so the
reader's row-group maps stay valid. Only the zstd level changes. Each shard is one guarded job. The step is
resumable: a shard already in ``manifest.jsonl`` whose output file still has the recorded size is skipped.

    python -m trace_db.bench.recompress build SRC_ROOT OUT_ROOT --level 9 [--link-rest]
    python -m trace_db.bench.recompress pilot SRC_ROOT OUT_ROOT [--n 20] [--levels 6 9 12 15]

Output goes to a new root; the source store is never touched. Only sizes, counts and timings are reported.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import statistics
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from trace_db.bench import guarded
from trace_db.bench.memory import GB

MANIFEST = "manifest.jsonl"
ESTIMATE = 1 * GB  # one shard's strings file is at most ~0.3 GB; a row group is ~2 MB
BUDGET = 8 * GB


def shard_files(root: Path) -> list[tuple[str, Path]]:
    """(``batches/00000/shards/00012``, strings.parquet) for every shard of the store, in order."""
    cat = json.loads((root / "catalog.json").read_text())
    return [
        (f"{b['dir']}/shards/{s:05d}", root / b["dir"] / "shards" / f"{s:05d}" / "strings.parquet")
        for b in cat["batches"]
        for s in b["shards"]
    ]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def decode_seconds(data: bytes, repeats: int = 3) -> tuple[float, int]:
    """Best time to decode all of ``data`` (a parquet file already in memory) and the uncompressed bytes."""
    import pyarrow.parquet as pq

    best = float("inf")
    raw = 0
    for _ in range(repeats):
        t = time.perf_counter()
        tbl = pq.read_table(io.BytesIO(data), use_threads=False)
        best = min(best, time.perf_counter() - t)
        raw = int(tbl.nbytes)
    return best, raw


def recompress_file(src: Path, dst: Path, level: int) -> dict[str, Any]:
    """Rewrite ``src`` at ``level`` with identical row groups; check the rows are identical; return sizes/timings."""
    import pyarrow.parquet as pq

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    f = pq.ParquetFile(src)
    t0 = time.perf_counter()
    with pq.ParquetWriter(
        tmp, f.schema_arrow, compression="zstd", compression_level=level, use_dictionary=False,
        write_statistics=["text"], data_page_size=1 << 30,
    ) as w:  # fmt: skip
        for i in range(f.num_row_groups):
            w.write_table(f.read_row_group(i), row_group_size=max(1, f.metadata.row_group(i).num_rows))
    write_s = time.perf_counter() - t0
    g = pq.ParquetFile(tmp)
    same = g.num_row_groups == f.num_row_groups and g.metadata.num_rows == f.metadata.num_rows
    for i in range(f.num_row_groups if same else 0):
        same = same and g.metadata.row_group(i).num_rows == f.metadata.row_group(i).num_rows
        same = same and g.read_row_group(i).equals(f.read_row_group(i))
    if not same:
        tmp.unlink()
        raise RuntimeError(f"row groups differ after recompress: {src.name}")
    os.replace(tmp, dst)
    return {
        "level": level, "rows": f.metadata.num_rows, "row_groups": f.num_row_groups,
        "src_bytes": src.stat().st_size, "bytes": dst.stat().st_size, "sha256": sha256(dst),
        "write_s": round(write_s, 3),
    }  # fmt: skip


def job(p: dict[str, Any]) -> dict[str, Any]:
    """Guarded target: recompress one shard; with ``decode`` also time decoding the old and the new file."""
    src, dst = Path(p["src"]), Path(p["dst"])
    r = recompress_file(src, dst, int(p["level"]))
    r["shard"] = p["shard"]
    if p.get("decode"):
        s_old, raw = decode_seconds(src.read_bytes())
        s_new, _ = decode_seconds(dst.read_bytes())
        r.update(raw_bytes=raw, decode_old_s=round(s_old, 4), decode_s=round(s_new, 4))
    return r


def _done(manifest: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:  # half-written last line
                continue
            out[r["shard"]] = r
    return out


def build(
    src_root: Path, out_root: Path, level: int, shards: Iterable[str] | None = None, decode: bool = False,
    workers: int = 3, link_rest: bool = False,
) -> list[dict[str, Any]]:  # fmt: skip
    """Recompress the strings of ``shards`` (default all) into ``out_root``; return the manifest rows."""
    out_root.mkdir(parents=True, exist_ok=True)
    manifest = out_root / MANIFEST
    done = _done(manifest)
    want = set(shards) if shards is not None else None
    jobs = []
    for name, path in shard_files(src_root):
        dst = out_root / name / "strings.parquet"
        d = done.get(name)
        if (want is not None and name not in want) or (
            d and d["level"] == level and dst.exists() and dst.stat().st_size == d["bytes"]
        ):
            continue
        payload = {"shard": name, "src": str(path), "dst": str(dst), "level": level, "decode": decode}
        jobs.append(guarded.Job(name, payload, ESTIMATE))
    lim = guarded.Limits(budget=BUDGET, workers=workers)
    with open(manifest, "a") as fh:
        for res in guarded.run(job, jobs, lim):
            if res.status != "ok":
                print(f"{res.id}: {res.status} {res.value}", flush=True)
                continue
            row = {**res.value, "peak": res.peak, "job_s": round(res.seconds, 2)}
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            done[row["shard"]] = row
    if link_rest:
        link_others(src_root, out_root)
    keep = want if want is not None else set(done)
    return [done[k] for k in sorted(done) if k in keep]


def link_others(src_root: Path, out_root: Path) -> int:
    """Hard-link every other file of the source store into the new root (strings.parquet files excluded)."""
    n = 0
    for p in src_root.rglob("*"):
        if p.is_dir() or p.name == "strings.parquet" or p.name == ".DS_Store":
            continue
        dst = out_root / p.relative_to(src_root)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(p, dst)
            n += 1
    return n


def sample(src_root: Path, n: int) -> list[str]:
    """``n`` shards spread over the size distribution (every k-th by file size), deterministic."""
    files = sorted(shard_files(src_root), key=lambda x: (x[1].stat().st_size, x[0]))
    step = len(files) / n
    return [files[int(i * step + step / 2)][0] for i in range(n)]


def pilot(src_root: Path, out_root: Path, n: int, levels: list[int]) -> dict[str, Any]:
    names = sample(src_root, n)
    per: dict[int, list[dict[str, Any]]] = {}
    for lv in levels:
        per[lv] = build(src_root, out_root / f"z{lv}", lv, names, decode=True, workers=2)
    summary: dict[str, Any] = {"shards": names, "levels": {}}
    for lv, rows in per.items():
        src = sum(r["src_bytes"] for r in rows)
        out = sum(r["bytes"] for r in rows)
        raw = sum(r["raw_bytes"] for r in rows)
        summary["levels"][str(lv)] = {
            "src_bytes": src, "bytes": out, "ratio_vs_source": round(out / src, 4),
            "compression_ratio": round(raw / out, 3), "write_s": round(sum(r["write_s"] for r in rows), 2),
            "write_mb_s": round(raw / 1e6 / sum(r["write_s"] for r in rows), 1),
            "decode_mb_s": round(raw / 1e6 / sum(r["decode_s"] for r in rows), 1),
            "source_decode_mb_s": round(raw / 1e6 / sum(r["decode_old_s"] for r in rows), 1),
            "median_shard_ratio": round(statistics.median(r["bytes"] / r["src_bytes"] for r in rows), 4),
            "raw_bytes": raw, "peak_gb": round(max(r["peak"] for r in rows) / GB, 2),
        }  # fmt: skip
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("src", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--level", type=int, required=True)
    b.add_argument("--workers", type=int, default=3)
    b.add_argument("--link-rest", action="store_true")
    q = sub.add_parser("pilot")
    q.add_argument("src", type=Path)
    q.add_argument("out", type=Path)
    q.add_argument("--n", type=int, default=20)
    q.add_argument("--levels", type=int, nargs="+", default=[6, 9, 12, 15])
    q.add_argument("--json", type=Path)
    a = ap.parse_args()
    if a.cmd == "build":
        rows = build(a.src, a.out, a.level, workers=a.workers, link_rest=a.link_rest)
        print(f"{len(rows)} shards, {sum(r['bytes'] for r in rows) / 1e9:.2f} GB from "
              f"{sum(r['src_bytes'] for r in rows) / 1e9:.2f} GB")  # fmt: skip
    else:
        s = pilot(a.src, a.out, a.n, a.levels)
        if a.json:
            a.json.write_text(json.dumps(s, indent=1))
        print(json.dumps(s["levels"], indent=1))


if __name__ == "__main__":
    main()
