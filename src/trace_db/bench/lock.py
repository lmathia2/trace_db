"""Reproducibility lock: content digests of every benchmark input, committed as ``bench.lock.json``.

A result is reproducible only if it was computed from exactly these inputs. The lock pins:

shards    sha256 of each pinned source Parquet shard (Exgentic traces-v2 at SOURCE_REVISION)
corpus    per tier: trace count, span count and a digest over the sorted (trace_id, canonical sha256)
          pairs, so a rebuilt corpus is the same corpus byte for byte
workload  per tier: sha256 of the frozen ``queries.json`` and ``expected.json`` (oracle answers)

Only content-derived values are locked (no timestamps, paths or hostnames). ``trace-bench lock``
writes entries on purpose; every ``corpus``, ``workload`` and ``run`` checks them, and a run whose
inputs differ from the lock is marked invalid (gate ``inputs_locked``).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from trace_db.bench import paths

LOCK_FILE = paths.ROOT / "bench.lock.json"
SCHEMA = "trace-bench/lock/v1"


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load() -> dict[str, Any]:
    if LOCK_FILE.exists():
        lock: dict[str, Any] = json.loads(LOCK_FILE.read_text())
        return lock
    return {"schema": SCHEMA, "shards": {}, "tiers": {}}


def save(lock: dict[str, Any]) -> None:
    LOCK_FILE.write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n")


def shard_digests() -> dict[str, str]:
    files = sorted(paths.RAW_EXGENTIC.glob("*.parquet"))
    return {f.name: _sha256_file(f) for f in files}


def corpus_digest(tier: str) -> dict[str, Any]:
    m = json.loads((paths.corpus_dir(tier) / "manifest.json").read_text())
    pairs = "\n".join(f"{t['trace_id']} {t['sha256']}" for t in sorted(m["traces"], key=lambda t: t["trace_id"]))
    return {
        "seed": m["seed"],
        "traces": m["totals"]["traces"],
        "spans": m["totals"]["spans"],
        "canonical_bytes": m["totals"]["canonical_bytes"],
        "digest": hashlib.sha256(pairs.encode()).hexdigest(),
    }


def workload_digest(tier: str) -> dict[str, Any] | None:
    """None for a tier with no query workload (e.g. s10k, used for corpus analysis only)."""
    w = paths.workload_dir(tier)
    if not (w / "queries.json").exists():
        return None
    return {"queries_sha256": _sha256_file(w / "queries.json"), "expected_sha256": _sha256_file(w / "expected.json")}


def current(tier: str, *, shards: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"tier": {"corpus": corpus_digest(tier), "workload": workload_digest(tier)}}
    if shards:
        out["shards"] = shard_digests()
    return out


def write(tier: str) -> dict[str, Any]:
    """Record the current inputs of ``tier`` (and the shards) in the lock file."""
    lock = load()
    cur = current(tier)
    lock["shards"] = cur["shards"]
    lock["tiers"][tier] = cur["tier"]
    save(lock)
    return lock


def check(tier: str, *, shards: bool = False) -> dict[str, Any]:
    """Compare current inputs with the lock. Status: pass, fail, or unlocked (no entry yet)."""
    lock = load()
    want = lock["tiers"].get(tier)
    if want is None:
        return {"status": "unlocked", "note": f"no entry for tier {tier!r} in {LOCK_FILE.name}; run `trace-bench lock`"}
    cur = current(tier, shards=shards)
    diffs = [f"{part}.{k}" for part in ("corpus", "workload") for k, v in (want[part] or {}).items()
             if (cur["tier"][part] or {}).get(k) != v]  # fmt: skip
    if (want["workload"] is None) != (cur["tier"]["workload"] is None):
        diffs.append("workload (present in one of lock/current only)")
    if shards:
        diffs += [f"shard {n}" for n, d in lock["shards"].items() if cur["shards"].get(n) != d]
    return {"status": "pass" if not diffs else "fail", "mismatched": diffs, "lock_file": LOCK_FILE.name}


def check_shards() -> None:
    """Raise if any locked source shard is missing or differs (called before building a corpus)."""
    lock = load()
    if not lock["shards"]:
        return
    cur = shard_digests()
    bad = [n for n, d in lock["shards"].items() if cur.get(n) != d]
    if bad:
        raise RuntimeError(f"source shards differ from {LOCK_FILE.name}: {bad}; run `trace-bench fetch`")
