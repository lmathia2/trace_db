"""Harness Leaderboard: the scored attempts of one frozen release, with their outcomes kept apart.

A public Hugging Face *bucket* (Apache-2.0), not a dataset repository: it has no commits, so the pin is the
checksum of a release's ``trials.csv.gz``, which lists every attempt the board counts. Superseded and reused attempts
are not in it. Of each attempt's folder only ``agent/trajectory.json`` (ATIF) is taken.

The verdict of an attempt never enters a run: ``write_outcomes`` puts it to ``data/labels/``, by trace id. Needs network
for ``fetch``, at bundle-build time only; no login is used.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from trace_db.bench.sources.trajectories import _hex, unit_to_otlp
from trace_db.otlp import attrs_from_mapping, canonicalize, iter_spans

BUCKET = "harness-hub/harness-leaderboard"
RELEASE = "releases/v0.1.17/20261214T200959Z"
TRIALS_SHA256 = "431d348ce593a46cd31e1bd619ca47c7aeb2d2a1931ed43b30fed2f2241aa9bd"
REVISION = f"sha256:{TRIALS_SHA256}"
SCORED = ("pass", "fail")
SETUP = ("harness", "model", "effort", "benchmark", "task")
BATCH = 1000


def trials(root: Path) -> list[dict[str, str]]:
    """The scored attempts of the pinned release, in a fixed order."""
    data = (root / "trials.csv.gz").read_bytes()
    if hashlib.sha256(data).hexdigest() != TRIALS_SHA256:
        raise ValueError("trials.csv.gz is not the pinned release")
    rows = [r for r in csv.DictReader(gzip.decompress(data).decode().splitlines()) if r["verdict"] in SCORED]
    return sorted(rows, key=lambda r: r["trial_path"])


def local(root: Path, row: dict[str, str]) -> Path:
    p = (root / row["trial_path"] / "trajectory.json").resolve()
    if root.resolve() not in p.parents:
        raise ValueError(f"path outside the folder: {row['trial_path']}")
    return p


def fetch(root: Path) -> dict[str, Any]:
    """Download what is missing, check sizes, and record what the bucket does not have."""
    from huggingface_hub import HfApi

    root.mkdir(parents=True, exist_ok=True)
    if not (root / "trials.csv.gz").exists():
        url = f"https://huggingface.co/buckets/{BUCKET}/resolve/{RELEASE}/trials.csv.gz"
        with urllib.request.urlopen(url, timeout=120) as r:
            (root / "trials.csv.gz").write_bytes(r.read())
    rows = trials(root)
    api = HfApi(token=False)
    listing = root / "files.jsonl"  # one line per attempt already settled: path, size and content hash
    known = {x["path"]: x for x in map(json.loads, listing.read_text().splitlines())} if listing.exists() else {}
    todo = [r for r in rows if r["trial_path"] not in known]
    for at in range(0, len(todo), BATCH):
        part = {r["trial_path"].rstrip("/") + "/agent/trajectory.json": r for r in todo[at : at + BATCH]}
        infos = {f.path: f for f in api.get_bucket_paths_info(BUCKET, list(part))}
        jobs: list[Any] = []
        for path, f in infos.items():
            dest = local(root, part[path])
            dest.parent.mkdir(parents=True, exist_ok=True)
            jobs.append((f, dest))
        api.download_bucket_files(BUCKET, jobs)
        for f, dest in jobs:
            if dest.stat().st_size != f.size:
                raise RuntimeError(f"{f.path}: {dest.stat().st_size} bytes instead of {f.size}")
        with listing.open("a") as out:
            for path, r in part.items():
                info = infos.get(path)
                out.write(json.dumps({"path": r["trial_path"], "bytes": info.size if info else None,
                                      "xet": info.xet_hash if info else None}) + "\n")  # fmt: skip
            out.flush()
            os.fsync(out.fileno())
        print(f"{at + len(part):,} of {len(todo):,}", flush=True)
    done = [json.loads(x) for x in listing.read_text().splitlines()]
    got = [x for x in done if x["bytes"]]
    return {"attempts": len(rows), "files": len(got), "missing": len(done) - len(got),
            "gb": round(sum(x["bytes"] for x in got) / 1e9, 2)}  # fmt: skip


def calls(steps: list[dict[str, Any]]) -> list[list[int]]:
    """An ATIF agent step is one model call with the results of its tools, unless it says that no model was called."""
    return [[i] for i, s in enumerate(steps) if s.get("source") == "agent" and s.get("llm_call_count") != 0]


def to_otlp(unit: dict[str, Any], row: dict[str, str]) -> dict[str, Any]:
    """One attempt. Its setup (task, harness, model, effort, attempt) goes on the root span, its verdict nowhere."""
    doc = unit_to_otlp(unit, source=source(row), fmt="trajectory", groups=calls(unit["steps"]))
    if doc is None:
        raise ValueError("no steps")
    setup = {"trace_db.task_id": f"{row['benchmark']}/{row['task']}", "trace_db.setup.benchmark": row["benchmark"],
             "trace_db.setup.harness": row["harness"], "trace_db.setup.harness_version": row["harness_version"],
             "trace_db.setup.model": row["model"], "trace_db.setup.effort": row["effort"],
             "trace_db.setup.attempt": int(row["attempt"])}  # fmt: skip
    for _r, _c, s in iter_spans(doc):
        if s["name"] == "trajectory":
            s["attributes"] += attrs_from_mapping(setup)
    return canonicalize(doc)


def source(row: dict[str, str]) -> dict[str, str]:
    return {"repo": BUCKET, "revision": REVISION, "path": row["trial_path"] + "trajectory.json", "unit": "0"}


def trace_id(row: dict[str, str]) -> str:
    src = source(row)
    return _hex(src["repo"], src["revision"], src["path"], src["unit"], n=32)


def tasks(root: Path, files: int = 500, size: int = 256 << 20) -> list[dict[str, Any]]:
    """Conversion tasks in the form of ``pool.plan``."""
    out: list[dict[str, Any]] = []
    now: list[tuple[str, str, int]] = []

    def close() -> None:
        if now:
            key = hashlib.sha256(json.dumps([f[0] for f in now]).encode()).hexdigest()[:12]
            out.append({"repo": BUCKET, "revision": REVISION, "dir": root.name, "root": "leaderboard",
                        "files": list(now), "id": f"board-{key}"})  # fmt: skip
            now.clear()

    for r in trials(root):
        p = local(root, r)
        if not p.exists():
            continue
        n = p.stat().st_size
        if len(now) >= files or sum(f[2] for f in now) + n > size:
            close()
        rel = r["trial_path"] + "trajectory.json"
        now.append((rel, rel, n))
    close()
    return out


def write_outcomes(root: Path, out: Path) -> dict[str, Any]:
    """The verdicts, by trace id, of the attempts that have a trajectory."""
    rows = [r for r in trials(root) if local(root, r).exists()]
    keep = (*SETUP, "attempt", "verdict", "verdict_reason", "reward")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps({"trace_id": trace_id(r), **{k: r[k] for k in keep}}) + "\n" for r in rows))
    os.replace(tmp, out)
    return {"outcomes": dict(Counter(r["verdict"] for r in rows)), **setups(rows)}


def setups(rows: list[dict[str, str]]) -> dict[str, int]:
    """How many setups both passed and failed: the comparisons this source is here for."""
    by: dict[tuple[str, ...], Counter[str]] = {}
    for r in rows:
        by.setdefault(tuple(r[k] for k in SETUP), Counter())[r["verdict"]] += 1
    mixed = [c for c in by.values() if len(c) > 1]
    return {"setups": len(by), "mixed": len(mixed), "attempts_in_mixed": sum(sum(c.values()) for c in mixed)}


if __name__ == "__main__":
    from trace_db.bench import paths

    where = paths.SHARED / "raw" / "leaderboard"
    print(fetch(where), setups(trials(where)))
