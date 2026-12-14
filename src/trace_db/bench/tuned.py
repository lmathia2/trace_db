"""The final comparison: plain Parquet, indexed Parquet and LanceDB, each with the settings that tuning chose
(``docs/reports/v3/TUNING.md``), under one memory limit.

queries   every frozen query twice in a row on one connection; the second time counts. Every answer is checked.
users     1, 4 and 8 users on one process, three repetitions: look-ups only, and a mix with text searches.

A query or case that goes over the limit is reported as such, never left out. For ``--s3`` the local server must be
running (``python -m trace_db.bench.s3local serve DIR --delay-ms 30``).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths, workload_pool
from trace_db.bench.memory import GB
from trace_db.bench.pool_serving import tasks
from trace_db.bench.workload import digest

SYSTEMS = ("plain", "indexed", "lance")
STORES = {"plain": "parquet_pool", "indexed": "parquet_indexed", "lance": "lance_indexed"}
S3 = {"plain": "s3://traces/plain", "indexed": "s3://traces/full", "lance": "s3://traces/lance"}
TEXT = ("Q4", "Q8", "Q16")
LIMIT_GB = 14.4
FOOTERS = "SET GLOBAL parquet_metadata_cache = true"


@dataclass(frozen=True)
class Settings:
    memory_gb: float  # of DuckDB; the process as a whole has LIMIT_GB
    threads: int = 12
    sql: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)  # set before Lance is loaded
    classes: tuple[str, ...] = ()  # the query classes these settings are for; none: all the others


# on plain files a text search reads everything, and more threads than these run out of memory
CHOSEN: dict[tuple[str, bool], tuple[Settings, ...]] = {
    ("plain", False): (Settings(10, sql=(FOOTERS,)), Settings(10, 6, (FOOTERS,), classes=TEXT)),
    ("plain", True): (
        Settings(10, 32, (FOOTERS,)),
        Settings(10, 6, (FOOTERS,), classes=("Q13",)),
        Settings(10, 4, (FOOTERS,), classes=TEXT),
    ),
    ("indexed", False): (Settings(6, sql=(FOOTERS,)),),
    ("indexed", True): (Settings(5),),
    ("lance", False): (Settings(6, env={"LANCE_IO_THREADS": "32"}),),
    ("lance", True): (Settings(4),),
}


def settings_for(system: str, s3: bool, cls: str) -> Settings:
    short = cls.split("_")[0]
    parts = CHOSEN[system, s3]
    return next((p for p in parts if short in p.classes), parts[0])


def connect(system: str, s: Settings, store: Path, s3: bool = False, cache: Path | None = None) -> Any:
    from trace_db.bench import s3local

    os.environ.update(s.env)
    port = s3local.PROXY if s3 else None
    root: Path | str = S3[system] if s3 else store
    conn: Any
    if system == "plain":
        from trace_db.bench.adapters import parquet_pool

        pool = parquet_pool.ParquetPool(store)
        if s3:
            top = store.resolve()
            names = [str(f.resolve().relative_to(top)) for f in pool.files(workload_pool.TIER)]
            conn = parquet_pool.S3PoolConn(str(root), names, "warm", s.threads, s.memory_gb, s3local.PROXY)
        else:
            conn = pool.connect(workload_pool.TIER, "warm", s.threads, s.memory_gb)
    elif system == "indexed":
        from trace_db.bench.adapters.parquet_indexed import IndexedConn

        conn = IndexedConn(root, "warm", s.threads, s.memory_gb, port, cache)
    else:
        from trace_db.bench.adapters.lance_indexed import LanceConn

        conn = LanceConn(root, "warm", s.threads, s.memory_gb, port)
    for x in s.sql:
        conn.con.execute(x)
    return conn


def _right(q: dict[str, Any], raw: Any) -> bool:
    return bool(digest(workload_pool.normalize(q["class"], raw)) == q["expected"]["digest"])


def _queries_job(a: dict[str, Any]) -> list[dict[str, Any]]:
    from trace_db.bench import s3local

    conn = connect(a["system"], a["settings"], Path(a["store"]), a["s3"], a["cache"])
    out = []
    for q in a["queries"]:
        if a["s3"]:
            s3local.counts(reset=True)
        row: dict[str, Any] = {"qid": q["qid"], "class": q["class"], "ok": True, "ms": [], "error": None}
        for _ in range(2):
            t0 = time.perf_counter()
            try:
                raw = conn.run(q)
                row["ms"].append(round((time.perf_counter() - t0) * 1e3, 2))
                row["ok"] &= _right(q, raw)
            except Exception as e:  # an engine's own out-of-memory error is a result, not the end of the run
                row["ms"].append(round((time.perf_counter() - t0) * 1e3, 2))
                row |= {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
        if a["s3"]:
            n = s3local.counts()
            row |= {"requests": n["requests"] // 2, "bytes": n["bytes_out"] // 2}
        out.append(row)
    conn.close()
    return out


def _load(queries: Path | None) -> list[dict[str, Any]]:
    path = queries or paths.workload_dir(workload_pool.TIER) / "queries.json"
    qs: list[dict[str, Any]] = json.loads(path.read_text())["queries"]
    return qs


def _out(kind: str) -> Path:
    out = paths.RUNS / workload_pool.TIER / "final" / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}_{kind}"
    out.mkdir(parents=True)
    return out


def summary(rows: list[dict[str, Any]], target_s: float = 5.0) -> dict[str, Any]:
    """Over the second time of every query that was answered; the others are counted as not answered."""
    t = sorted(r["ms"][-1] / 1e3 for r in rows if r["ok"])
    if not t:
        return {"queries": len(rows), "right": 0}
    return {"queries": len(rows), "right": len(t), "over_target": sum(x > target_s for x in t),
            "median_s": round(t[len(t) // 2], 4), "max_s": round(t[-1], 2), "total_s": round(sum(t), 1)}  # fmt: skip


def queries(system: str, *, s3: bool = False, store: Path | None = None, frozen: Path | None = None,
            cache: Path | None = None, out: Path | None = None, limit_gb: float = LIMIT_GB,
            min_free_gb: float = 8.0) -> Path:  # fmt: skip
    """One run of all queries, one process for every group of classes that has its own settings."""
    qs = _load(frozen)
    store = store or paths.store_dir(workload_pool.TIER, STORES[system])
    rows: list[dict[str, Any]] = []
    peak = 0
    for s in CHOSEN[system, s3]:
        mine = [q for q in qs if settings_for(system, s3, q["class"]) is s]
        if not mine:
            continue
        a = {"system": system, "settings": s, "store": str(store), "s3": s3, "cache": cache, "queries": mine}
        limits = guarded.Limits(budget=int(limit_gb * GB), min_free=int(min_free_gb * GB), workers=1)
        (r,) = guarded.run(_queries_job, [guarded.Job("queries", a, int(0.9 * limit_gb * GB))], limits)
        peak = max(peak, r.peak)
        if r.status == "ok":
            rows += r.value
        else:
            why = f"{r.status}: {r.value}"[:300]
            rows += [{"qid": q["qid"], "class": q["class"], "ok": False, "ms": [], "error": why} for q in mine]
    out = out or _out(f"{system}{'-s3' if s3 else ''}{'-cache' if cache else ''}")
    used = [s.__dict__ for s in CHOSEN[system, s3]]
    result = {"system": system, "s3": s3, "cache": str(cache) if cache else None, "peak_gb": round(peak / GB, 2),
              "settings": used, "summary": summary(rows), "queries": rows}  # fmt: skip
    (out / "queries.json").write_text(json.dumps(result, indent=1))
    return out


# ---------------------------------------------------------------- several users
MIXES = {
    "lookups": {"Q1_trace_open": 0.70, "Q3_filter": 0.15, "Q7_reconstruct": 0.15},
    "with_scans": {"Q1_trace_open": 0.70, "Q3_filter": 0.15, "Q4_text_search": 0.10, "Q6_cohort": 0.05},
}


def _users_job(a: dict[str, Any]) -> dict[str, Any]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in a["queries"]:
        by[q["class"]].append(q)
    base = connect(a["system"], a["settings"], Path(a["store"]))
    for q in by["Q1_trace_open"][:20] + by["Q3_filter"][:20]:
        base.run(q)
    todo = tasks(by, MIXES[a["mix"]], a["ops"], f"{a['mix']}:{a['rep']}")
    local, done = threading.local(), []

    def work(q: dict[str, Any]) -> None:
        if not hasattr(local, "conn"):
            local.conn = base.cursor()
        t0 = time.perf_counter()
        try:
            raw, error = local.conn.run(q), ""
        except Exception as e:
            raw, error = None, f"{type(e).__name__}: {e}"[:200]
        ms = (time.perf_counter() - t0) * 1e3
        done.append((q["class"], ms, not error and _right(q, raw), error))

    t0 = time.perf_counter()
    with ThreadPoolExecutor(a["workers"]) as ex:
        list(ex.map(work, todo))
    wall = time.perf_counter() - t0

    def at(v: list[float], p: float) -> float:
        return round(sorted(v)[min(len(v) - 1, int(p * len(v)))], 1)

    ms = [x[1] for x in done]
    return {"n": len(done), "wrong": sum(not x[2] for x in done), "errors": sorted({x[3] for x in done if x[3]})[:3],
            "qps": round(len(done) / wall, 2), "p50": at(ms, 0.5), "p95": at(ms, 0.95), "max": round(max(ms), 1),
            "by": {c: [at([x[1] for x in done if x[0] == c], p) for p in (0.5, 0.95)]
                   for c in sorted({x[0] for x in done})}}  # fmt: skip


def users(system: str, *, store: Path | None = None, frozen: Path | None = None, out: Path | None = None,
          repeats: int = 3, levels: tuple[int, ...] = (1, 4, 8), ops: dict[str, int] | None = None,
          limit_gb: float = 14.0, min_free_gb: float = 8.0) -> Path:  # fmt: skip
    qs = _load(frozen)
    store = store or paths.store_dir(workload_pool.TIER, STORES[system])
    chosen = CHOSEN[system, False][0]
    # the same limit for everyone: room for several text searches next to the engine's own memory
    s = Settings(chosen.memory_gb if system == "plain" else 5, chosen.threads, chosen.sql, chosen.env)
    out = out or _out(f"{system}-users")
    for rep in range(repeats):
        for mix, n in (ops or {"lookups": 400, "with_scans": 60}).items():
            if system == "plain" and mix == "with_scans":
                continue  # one text search at a time already takes all the memory allowed
            for workers in levels:
                a = {"engine": system, "mix": mix, "workers": workers, "rep": rep, "ops": n}
                job = {**a, "system": system, "settings": s, "store": str(store), "queries": qs}
                limits = guarded.Limits(budget=int(limit_gb * GB), min_free=int(min_free_gb * GB), workers=1)
                (r,) = guarded.run(_users_job, [guarded.Job("users", job, int(0.85 * limit_gb * GB))], limits)
                got = r.value if r.status == "ok" else {"status": r.status, "value": str(r.value)[:300]}
                with (out / "users.jsonl").open("a") as f:
                    f.write(json.dumps({**a, **got, "peak_gb": round(r.peak / GB, 1)}) + "\n")
    return out
