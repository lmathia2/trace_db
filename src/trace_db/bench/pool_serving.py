"""Serving experiments on the full store (E4): concurrent queries, and small appends under a polling reader.

mixes    ``with_scans`` is the first paper's mix (70% open a trace, 15% filter, 10% text search, 5% cohort).
         One text search takes over a minute here, so it runs few operations, in exact proportions.
         ``lookups`` is the same mix without the two full scans. Every answer is checked.
append   100 stored runs get new trace ids and are committed in 10 batches to a clone of the store (the
         file system shares the unchanged blocks), while another process polls for the last run of each
         batch on a fresh connection.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import resource
import shutil
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, loadtest, paths, runner, workload_pool
from trace_db.bench.adapters import parquet_pool
from trace_db.bench.adapters import parquet_spans as b1
from trace_db.bench.memory import GB
from trace_db.bench.workload import digest
from trace_db.otlp import trace_digest

LOOKUPS = {c: w for c, w in loadtest.MIX.items() if c in ("Q1_trace_open", "Q3_filter")}
SLO_P95_MS = loadtest.SLO_P95_MS
RUNS, BATCH = loadtest.APPEND_HELD_OUT, loadtest.APPEND_BATCH


def tasks(by: dict[str, list[dict[str, Any]]], mix: dict[str, float], ops: int, seed: str) -> list[dict[str, Any]]:
    """``ops`` queries in the mix's proportions (exactly, by largest remainder), shuffled."""
    mix = {c: w for c, w in mix.items() if by.get(c)}
    total = sum(mix.values())
    want = {c: ops * w / total for c, w in mix.items()}
    n = {c: int(x) for c, x in want.items()}
    for c in sorted(mix, key=lambda c: (n[c] - want[c], c))[: ops - sum(n.values())]:
        n[c] += 1
    rng = random.Random(seed)
    out = []
    for c in sorted(mix):
        pool = rng.sample(by[c], len(by[c]))
        out += [pool[i % len(pool)] for i in range(n[c])]
    rng.shuffle(out)
    return out


def _cpu_s() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def _mix_job(a: dict[str, Any]) -> dict[str, Any]:
    qs = json.loads(Path(a["queries"]).read_text())["queries"]
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in qs:
        by[q["class"]].append(q)
    store = parquet_pool.ParquetPool(Path(a["store"]))
    base = store.connect(workload_pool.TIER, "warm", a["threads"], a["memory_gb"])
    for q in by["Q1_trace_open"][:20] + by["Q3_filter"]:  # warm the footer cache
        base.run(q)
    out: dict[str, Any] = {"threads": a["threads"], "levels": []}
    local, lock = threading.local(), threading.Lock()
    done: list[tuple[str, float, bool]] = []

    def work(q: dict[str, Any]) -> None:
        if not hasattr(local, "conn"):
            local.conn = base.cursor()
        t0 = time.perf_counter()
        raw = local.conn.run(q)
        ms = (time.perf_counter() - t0) * 1e3
        ok = digest(workload_pool.normalize(q["class"], raw)) == q["expected"]["digest"]
        with lock:
            done.append((q["class"], ms, ok))

    for n in a["levels"]:
        local, done = threading.local(), []
        todo = tasks(by, a["mix"], a["ops"], f"{a['seed']}:{n}")
        c0, t0 = _cpu_s(), time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as ex:
            list(ex.map(work, todo))
        wall = time.perf_counter() - t0
        out["levels"].append({
            "workers": n, "ops": len(todo), "qps": round(len(todo) / wall, 3), "wall_s": round(wall, 1),
            "cores_used": round((_cpu_s() - c0) / wall, 2), "latency_ms": loadtest._lat([x[1] for x in done]),
            "by_class": {c: loadtest._lat([x[1] for x in done if x[0] == c]) for c in sorted({x[0] for x in done})},
            "wrong": sum(not x[2] for x in done)})  # fmt: skip
        print(json.dumps({k: v for k, v in out["levels"][-1].items() if k != "by_class"}), flush=True)
    base.close()
    if a["count_io"]:  # reads per operation with the engine's caches warm, one worker
        conn = store.connect(workload_pool.TIER, "warm_counted", a["threads"], a["memory_gb"])
        for q in by["Q1_trace_open"][:20] + by["Q3_filter"]:
            conn.run(q)
        assert conn.fs
        conn.fs.reset()
        todo = tasks(by, a["mix"], a["count_io"], f"{a['seed']}:io")
        for q in todo:
            conn.run(q)
        out["warm_io_per_op"] = {k: round(v / len(todo)) for k, v in (conn.io() or {}).items()}
        conn.close()
    return out


# --------------------------------------------------------------------------- append


def new_id(trace_id: str) -> str:
    return hashlib.sha256(f"append:{trace_id}".encode()).hexdigest()[:32]


def renamed(doc: dict[str, Any], trace_id: str) -> dict[str, Any]:
    """The same run under another trace id."""
    for rs in doc["resourceSpans"]:
        for ss in rs["scopeSpans"]:
            for s in ss["spans"]:
                if s["traceId"] == trace_id:
                    s["traceId"] = new_id(trace_id)
    return doc


def append(store: Path, runs: list[tuple[str, dict[str, Any]]], batch: int) -> dict[str, int]:
    """Commit (day, document) pairs: one new file per day touched, written aside, synced, then renamed."""
    import pyarrow.parquet as pq

    days: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)
    for day, doc in runs:
        days[day].append(sorted(b1.span_rows(doc, parquet_pool.PROMOTED_POOL), key=parquet_pool._order))
    size = 0
    for day, traces in sorted(days.items()):
        traces.sort(key=lambda rows: rows[0]["trace_id"])
        dst = store / f"date={day}" / f"part-append-{batch:05d}.parquet"
        dst.parent.mkdir(exist_ok=True)
        tmp = dst.with_suffix(".parquet.tmp")
        rows = [r for t in traces for r in t]
        table = b1.to_table(rows, parquet_pool.SCHEMA_POOL, parquet_pool.PROMOTED_POOL)
        pq.write_table(table, tmp, row_group_size=len(rows), compression="zstd", compression_level=b1.ZSTD_LEVEL)
        with open(tmp, "rb") as fh:
            os.fsync(fh.fileno())
        os.replace(tmp, dst)
        size += dst.stat().st_size
    return {"files": len(days), "bytes": size}


def _wait(path: Path, timeout_s: float) -> str:
    """Content of ``path`` once it exists (it is put there by a rename)."""
    end = time.monotonic() + timeout_s
    while not path.exists():
        if time.monotonic() > end:
            raise TimeoutError(path.name)
        time.sleep(0.001)
    return path.read_text()


def _put(path: Path, text: str) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _poll_job(a: dict[str, Any]) -> None:
    """The reader: for each batch, query its last run on fresh connections until it is found."""
    ad, desk = parquet_pool.ParquetPool(Path(a["store"])), Path(a["desk"])
    for b in range(a["batches"]):
        tid = _wait(desk / f"want-{b}", a["patience_s"])
        polls, seen, start = 0, None, 0
        deadline = time.monotonic() + loadtest.VISIBLE_TIMEOUT_S
        while seen is None and time.monotonic() < deadline:
            polls += 1
            start = time.monotonic_ns()
            conn = ad.connect(workload_pool.TIER, "cold", a["threads"], 2.0)
            rows = conn.run({"class": "Q1_trace_open", "params": {"trace_id": tid}})
            conn.close()
            seen = time.monotonic_ns() if rows else None
        _put(desk / f"seen-{b}", json.dumps([polls, start, seen]))


def _point_io(store: Path, qs: list[dict[str, Any]], threads: int) -> tuple[dict[str, Any], list[str]]:
    ad = parquet_pool.ParquetPool(store)
    got, bad = defaultdict(list), []
    for q in qs:
        conn = ad.connect(workload_pool.TIER, "accounting", 1, 2.0)
        raw = conn.run(q)
        for k, v in (conn.io() or {}).items():
            got[k].append(float(v))
        conn.close()
        if digest(workload_pool.normalize(q["class"], raw)) != q["expected"]["digest"]:
            bad.append(q["qid"])
    conn = ad.connect(workload_pool.TIER, "warm", threads, 2.0)
    ms = []
    for t in range(4):
        for q in qs:
            t0 = time.perf_counter()
            conn.run(q)
            if t:
                ms.append((time.perf_counter() - t0) * 1e3)
    conn.close()
    return {**{k: runner._median(v) for k, v in got.items()}, "warm_ms": round(runner._median(ms), 1)}, bad


def _append_job(a: dict[str, Any]) -> dict[str, Any]:
    import duckdb
    import zstandard

    store, pool = Path(a["store"]), Path(a["pool"])
    con = duckdb.connect(config={"memory_limit": "2GB", "threads": 4, "temp_directory": str(store / ".spill")})
    keys = ("trace_id", "day", "file", "offset", "length", "n_spans")
    picked = [dict(zip(keys, r, strict=True)) for r in con.execute(
        f"""SELECT trace_id, day, file, "offset", length, n_spans FROM read_parquet('{store}/traces.parquet')
            WHERE canonical_bytes < 50000000 ORDER BY md5('append:{a["seed"]}:' || trace_id) LIMIT {a["runs"]}"""
    ).fetchall()]  # fmt: skip
    con.close()
    d = zstandard.ZstdDecompressor()
    docs = []
    for m, frame in zip(picked, parquet_pool._frames(pool, picked), strict=True):
        docs.append((m["day"], renamed(json.loads(d.decompress(frame)), m["trace_id"])))
    want = {new_id(m["trace_id"]): trace_digest(doc) for m, (_day, doc) in zip(picked, docs, strict=True)}
    qs = [q for q in json.loads(Path(a["queries"]).read_text())["queries"]
          if q["class"] in ("Q1_trace_open", "Q2_call_input", "Q5_retry_chain", "Q7_reconstruct")]  # fmt: skip
    opens = [q for q in qs if q["class"] == "Q1_trace_open" and q["stratum"]][: a["probe"]]
    ad = parquet_pool.ParquetPool(store)
    files_before = len(ad.files(workload_pool.TIER))
    before, _ = _point_io(store, opens, a["threads"])
    desk = Path(a["desk"])
    batches = []
    for b in range(0, len(docs), a["batch"]):
        k = b // a["batch"]
        _put(desk / f"want-{k}", new_id(picked[min(b + a["batch"], len(docs)) - 1]["trace_id"]))
        time.sleep(a["lead_s"])  # the reader is polling before the commit
        t0 = time.monotonic_ns()
        info = append(store, docs[b : b + a["batch"]], k)
        t1 = time.monotonic_ns()
        polls, start, seen = json.loads(_wait(desk / f"seen-{k}", loadtest.VISIBLE_TIMEOUT_S + 60))
        batches.append({**info, "spans": sum(m["n_spans"] for m in picked[b : b + a["batch"]]),
                        "commit_ms": round((t1 - t0) / 1e6, 1), "polls": polls,
                        "visible_ms": round((seen - t1) / 1e6, 1) if seen else None,
                        "poll_ms": round((seen - start) / 1e6, 1) if seen else None})  # fmt: skip
    after, _ = _point_io(store, opens, a["threads"])
    conn = ad.connect(workload_pool.TIER, "warm", a["threads"], 2.0)
    wrong = []
    for tid, sha in want.items():
        r = conn.run({"class": "Q7_reconstruct", "params": {"trace_id": tid}})
        if not r or r["sha256"] != sha:
            wrong.append(tid)
    bad = [q["qid"] for q in qs if digest(workload_pool.normalize(q["class"], conn.run(q))) != q["expected"]["digest"]]
    conn.close()
    return {"runs": len(docs), "batch_runs": a["batch"], "batches": batches, "files_before": files_before,
            "files_after": len(ad.files(workload_pool.TIER)), "open_before": before, "open_after": after,
            "commit_ms": loadtest._lat([b["commit_ms"] for b in batches]),
            "visible_ms": loadtest._lat([b["visible_ms"] for b in batches if b["visible_ms"] is not None]),
            "poll_ms": loadtest._lat([b["poll_ms"] for b in batches if b["poll_ms"] is not None]),
            "not_visible": sum(b["visible_ms"] is None for b in batches),
            "appended_wrong": wrong, "point_queries": {"checked": len(qs), "wrong": bad},
            "note": "the trace list (traces.parquet) is not updated: filters by source miss appended runs"}  # fmt: skip


def _job(a: dict[str, Any]) -> Any:
    return {"mix": _mix_job, "append": _append_job, "reader": _poll_job}[a["job"]](a)


def clone(store: Path, dst: Path) -> None:
    """A copy that shares unchanged blocks with ``store`` (APFS); a plain copy elsewhere."""
    shutil.rmtree(dst, ignore_errors=True)
    if subprocess.run(["cp", "-cR", str(store), str(dst)], capture_output=True).returncode:
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(store, dst)


def run(store: Path | None = None, pool: Path | None = None, queries: Path | None = None,
        out_root: Path | None = None, ops: int = 500, scan_ops: int = 40, levels: tuple[int, ...] = (1, 2, 4, 8, 16),
        seed: int = 0, max_gb: float = 15.0, min_free_gb: float = 8.0, memory_gb: float = parquet_pool.MEMORY_GB,
        threads: tuple[int, ...] = (parquet_pool.THREADS, 16), lead_s: float = 1.0) -> Path:  # fmt: skip
    import pyarrow.parquet as pq

    from trace_db.bench.pool import POOL

    store = store or parquet_pool.store_dir()
    qfile = str(queries or workload_pool.workload_dir() / "queries.json")
    lim = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=2)
    peaks: dict[str, int] = {}

    def together(*todo: tuple[str, dict[str, Any], float]) -> Any:
        """Run the jobs at the same time; returns the first one's value."""
        got = {}
        jobs = [guarded.Job(what, a, int(min(gb, max_gb * 0.75) * GB)) for what, a, gb in todo]
        for r in guarded.run(_job, jobs, lim):
            if r.status != "ok":
                raise RuntimeError(f"{r.id} {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
            peaks[r.id], got[r.id] = r.peak, r.value
        return got[todo[0][0]]

    common = {"store": str(store), "queries": qfile, "seed": seed, "memory_gb": memory_gb}
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = (out_root or paths.RUNS / workload_pool.TIER / "serving") / f"{stamp}_{paths.EXPERIMENT}"
    out.mkdir(parents=True)
    sc: dict[str, Any] = {"schema": "trace-bench/pool-serving/v1", "slo_p95_ms": SLO_P95_MS, "lookups": []}
    for t in threads:
        a = {**common, "mix": LOOKUPS, "ops": ops, "levels": levels, "threads": t,
             "count_io": 100 if t == threads[0] else 0}  # fmt: skip
        sc["lookups"].append(together((f"lookups-{t}", {**a, "job": "mix"}, memory_gb + 1.5)))
    a = {**common, "mix": loadtest.MIX, "ops": scan_ops, "levels": (1,), "threads": threads[0], "count_io": 0}
    sc["with_scans"] = together(("with-scans", {**a, "job": "mix"}, memory_gb + 1.5))
    copy = store.parent / f"{store.name}__append"
    clone(store, copy)
    try:
        desk = copy / "desk"
        desk.mkdir()
        shared = {"store": str(copy), "desk": str(desk), "threads": threads[0]}
        writer = {**common, **shared, "job": "append", "pool": str(pool or POOL), "runs": RUNS, "batch": BATCH,
                  "probe": 30, "lead_s": lead_s}  # fmt: skip
        n_runs = min(RUNS, pq.read_metadata(store / "traces.parquet").num_rows)
        reader = {**shared, "job": "reader", "batches": -(-n_runs // BATCH), "patience_s": 1800}
        sc["append"] = together(("append", writer, 4.5), ("reader", reader, 2.5))
    finally:
        shutil.rmtree(copy, ignore_errors=True)
    levels_ok = [x["qps"] for m in sc["lookups"] for x in m["levels"] if x["latency_ms"].get("p95", 1e9) <= SLO_P95_MS]
    sc["qps_at_target"] = max(levels_ok, default=0.0)
    sc["manifest"] = {"peak_bytes": peaks, "git": runner._git(), "hardware": runner._hardware()}
    (out / "scorecard.json").write_text(json.dumps(sc, indent=1))
    return out
