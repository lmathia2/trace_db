"""Remove what finished experiments no longer need, so storage stays reasonable (run after every decision).

Each queue entry may list ``artifacts``: the files it created, as paths relative to the main checkout
(``paths.MAIN``: data/, runs/; globs allowed) and ``s3://`` keys or prefixes. After an experiment is decided, its
artifacts are removed when nothing needs them:

- kept: artifacts of the current best, of every experiment that holds the best p95 of some query class
  (``ledger.pareto``, candidates for combination), and of any experiment a queued (planned/next/running) entry
  depends on or names as its parent;
- removed: artifacts of DISCARD/CRASH/dropped experiments otherwise, and scratch folders listed in ``SCRATCH``
  (pilot ledgers, raw pilot outputs) once the experiment's summary is written.

Never removed: source data (raw, corpus, workload, labels), any store no entry lists, and the ledger folders
(rows, events, scorecard: small, and the record of every result).

    python -m trace_db.bench.cleanup            # what would be removed, with sizes
    python -m trace_db.bench.cleanup --apply    # remove it
"""

from __future__ import annotations

import argparse
import glob
import shutil
from pathlib import Path
from typing import Any

from trace_db.bench import ledger, paths

PROTECTED = ("data/raw", "data/corpus", "data/workload", "data/labels", "data/s3")
SCRATCH = ("runs/experiments/proposals/gates_work",)  # raw pilot outputs; summaries are kept beside them
PILOTS = "runs/pilots/experiments"  # pilot ledgers P####: removed once experiment X#### is decided or dropped
QUEUED = ("planned", "next", "running")


def _size(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def _local(pattern: str) -> list[Path]:
    root = paths.MAIN
    out = [Path(p) for p in glob.glob(str(root / pattern))]
    for p in out:
        rel = p.resolve().relative_to(root.resolve()).as_posix()
        if any(rel == x or rel.startswith(x + "/") for x in PROTECTED) or rel.count("/") < 2:
            raise ValueError(f"{rel} is protected")  # source data, the S3 files themselves, or a top-level folder
    return out


def needed(q: list[dict[str, Any]]) -> set[str]:
    keep = {ledger.best() or ""} | {v["id"] for v in ledger.pareto().values()}
    for e in q:
        if e.get("status") in QUEUED:
            keep |= {e["id"], *(e.get("depends_on") or []), e.get("parent") or ""}
    return keep - {""}


def plan(q: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """What would be removed: one row per artifact, with the experiment and why."""
    q = q if q is not None else ledger.queue()
    keep = needed(q)
    decided = {d["id"]: d["status"] for d in ledger._jsonl(ledger.ROOT / "decisions.jsonl")}
    out: list[dict[str, Any]] = []

    def why(e: dict[str, Any]) -> str | None:
        return decided.get(e["id"]) or ("dropped" if e.get("status") == "dropped" else None)

    def gone(e: dict[str, Any]) -> bool:
        return e["id"] not in keep and why(e) in ("DISCARD", "CRASH", "dropped")

    shared = {a for e in q if not gone(e) for a in e.get("artifacts") or []}  # still listed by a kept experiment
    for e in q:
        if not gone(e):
            continue
        status = why(e)
        for a in e.get("artifacts") or []:
            if a in shared:
                continue
            if a.startswith("s3://"):
                out.append({"id": e["id"], "why": status, "s3": a})
            else:
                out += [{"id": e["id"], "why": status, "path": p, "bytes": _size(p)} for p in _local(a)]
    for s in SCRATCH:
        p = paths.MAIN / s
        if p.exists():
            out.append({"id": "-", "why": "scratch", "path": p, "bytes": _size(p)})
    status = {e["id"]: e.get("status") for e in q}
    for p in sorted((paths.MAIN / PILOTS).glob("P*")) if (paths.MAIN / PILOTS).exists() else []:
        xid = "X" + p.name[1:5]
        if xid in decided or status.get(xid) == "dropped":
            out.append({"id": xid, "why": "pilot", "path": p, "bytes": _size(p)})
    return out


def apply(rows: list[dict[str, Any]]) -> int:
    freed = 0
    fs = None
    for r in rows:
        if "path" in r:
            p = r["path"]
            shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
            freed += r["bytes"]
        else:
            import pyarrow.fs as pafs

            from trace_db.bench import s3local

            fs = fs or s3local.filesystem()
            key = r["s3"].removeprefix("s3://")
            info = fs.get_file_info(key)
            if info.type == pafs.FileType.Directory:
                fs.delete_dir(key)
            elif info.type == pafs.FileType.File:
                fs.delete_file(key)
    return freed


def main() -> None:
    ap = argparse.ArgumentParser(description="remove artifacts finished experiments no longer need")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    rows = plan()
    for r in rows:
        where = r.get("s3") or r["path"].relative_to(paths.MAIN)
        print(f"{r['id']:6s} {r['why']:8s} {r.get('bytes', 0) / 1e9:8.2f} GB  {where}")
    print(f"total local {sum(r.get('bytes', 0) for r in rows) / 1e9:.2f} GB, {len(rows)} items")
    if a.apply and rows:
        print(f"freed {apply(rows) / 1e9:.2f} GB locally")


if __name__ == "__main__":
    main()
