"""X0015 pilot: profile run reads, and A/B the reader on the look-up classes (one repetition).

    python scripts/x0015_pilot.py profile --out FILE [--n 60]
    python scripts/x0015_pilot.py ab --label NAME --out FILE [--classes Q1,Q2,...]

Runs through ``guarded`` on its own claimed proxy port (8740+); writes timings and digests only, never answers.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, ports, s3local, suite, workload_pool
from trace_db.bench.memory import GB
from trace_db.bench.workload import digest

CLASSES = ["Q1_trace_open", "Q2_call_input", "Q5_retry_chain", "Q7_reconstruct", "Q11_window"]
OWNER = "X0015-pilot"


def _timers() -> dict[str, float]:
    """Wrap the pieces of a run read with inclusive timers (main thread only for waits)."""
    import threading

    from trace_db.bench.adapters import parquet_indexed as pi
    from trace_db.bench.adapters import parquet_unnested as pu

    acc: dict[str, float] = defaultdict(float)
    main = threading.get_ident()

    def wrap(cls: Any, name: str, key: str) -> None:
        raw = cls.__dict__[name]
        static = isinstance(raw, staticmethod)
        f = raw.__func__ if static else raw

        def g(*a: Any, **k: Any) -> Any:
            t = time.perf_counter()
            try:
                return f(*a, **k)
            finally:
                if threading.get_ident() == main:
                    acc[key] += time.perf_counter() - t

        setattr(cls, name, staticmethod(g) if static else g)

    for n in ("_locate", "_hinted", "_assemble", "_read_texts", "_run_steps", "run_rel"):
        if hasattr(pu.UnnestedConn, n):
            wrap(pu.UnnestedConn, n, n)
    wrap(pi.IndexedConn, "one_run", "one_run")
    wrap(pi.IndexedConn, "_rebuild", "_rebuild")
    wrap(Future, "result", "wait")
    return acc


def _profile(a: dict[str, Any]) -> list[dict[str, Any]]:
    acc = _timers()
    conn = suite._connect(a["spec"], a["port"])
    out = []
    for q in a["queries"]:
        conn.run(q)
        acc.clear()
        s3local.counts(reset=True, port=a["port"])
        t0 = time.perf_counter()
        conn.run(q)
        wall = time.perf_counter() - t0
        n = s3local.counts(port=a["port"])
        out.append({"class": q["class"], "wall": wall, "requests": n["requests"], **dict(acc)})
    conn.close()
    return out


def _ab(a: dict[str, Any]) -> list[dict[str, Any]]:
    conn = suite._connect(a["spec"], a["port"])
    out = []
    for q in a["queries"]:
        row: dict[str, Any] = {"qid": q["qid"], "class": q["class"]}
        for k in ("s_first", "s"):
            s3local.counts(reset=True, port=a["port"])
            t0 = time.perf_counter()
            try:
                d = digest(workload_pool.normalize(q["class"], conn.run(q)))
                err = None
            except Exception as e:
                d, err = None, type(e).__name__
            row[k] = time.perf_counter() - t0
            n = s3local.counts(port=a["port"])
        row |= {"right": err is None and d == q["expected"]["digest"], "error": err, "requests": n["requests"],
                "mb": n["bytes_out"] / 1e6}  # fmt: skip
        out.append(row)
    conn.close()
    return out


def _run(fn: Any, qs: list[dict[str, Any]], port: int, gb: float) -> tuple[list[dict[str, Any]], float]:
    spec = {"reader": "unnested", "root": "s3://traces/unnested"}
    limits = guarded.Limits(budget=int(14.4 * GB), min_free=8 * GB, workers=1)
    rows: list[dict[str, Any]] = []
    peak = 0.0
    for i in range(0, len(qs), suite.CHUNK):
        (r,) = guarded.run(fn, [guarded.Job(f"x0015-{i}", {"spec": spec, "port": port, "queries": qs[i : i + suite.CHUNK]},
                                            int(gb * GB))], limits)  # fmt: skip
        if r.status != "ok":
            raise SystemExit(f"job {r.status}")
        rows += r.value
        peak = max(peak, r.peak / GB)
    return rows, peak


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "ab"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--label", default="")
    ap.add_argument("--classes", default=",".join(CLASSES))
    ap.add_argument("--port", type=int, default=8740)
    a = ap.parse_args()
    want = a.classes.split(",")
    qs = [q for q in suite.queries() if q["class"] in want or q["class"].split("_")[0] in want]
    if a.cmd == "profile":
        qs = [q for c in want for q in [x for x in qs if x["class"].startswith(c.split("_")[0] + "_")][: a.n]]
    proxy, port = suite._proxy(OWNER, a.port, strict=False)
    try:
        rows, peak = _run(_profile if a.cmd == "profile" else _ab, qs, port, 4.0)
    finally:
        if proxy:
            proxy.terminate()
            ports.release(port, OWNER)
    a.out.write_text(json.dumps({"label": a.label, "peak_gb": peak, "rows": rows}))
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["class"]].append(r)
    for c, rs in by.items():
        keys = sorted({k for r in rs for k in r if k not in ("class", "qid", "right", "error")})
        print(c, len(rs), {k: round(statistics.median(r.get(k, 0.0) for r in rs) * (1 if k in ("requests", "mb") else 1000), 1)
                           for k in keys}, file=sys.stdout)  # fmt: skip
    print("peak_gb", round(peak, 2))


if __name__ == "__main__":
    main()
