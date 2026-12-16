"""Concurrent clients against one long-running service process (simulated S3 only).

One guarded process holds one open connection (the design under test: store and reader from an experiment spec).
For each client level (1, 2, 4, 8) that many closed-loop client threads, each with its own DuckDB cursor on the shared
connection, drain a fixed seeded task list drawn from the frozen queries in their class proportions. Every client
asks for its next query as soon as its last answer is in. Before the first level the service runs one untimed query
of each class (the warm start). All clients share one claimed proxy (s3-v5, 30 ms a request).

Latency is the client's: from taking the task to its answer, including any wait for admission. Admission control:
queries of the scan classes (``HEAVY``, the classes that read GBs on either design) run one at a time, so a few
concurrent scans cannot take the process past its memory limit; every other query is admitted at once.

Nothing but ids, classes, times and counts is written: no query text or answers.

    python -m trace_db.bench.service baseline|final [--n 200] [--levels 1,2,4,8] [--port 8420]
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths, peaks, s3local, suite
from trace_db.bench.memory import GB

HEAVY = frozenset({"Q4_text_search", "Q12_structure", "Q13_conjunction", "Q16_pattern"})
LOOKUPS = frozenset({"Q1_trace_open", "Q2_call_input", "Q7_reconstruct"})
OUT = paths.RUNS / "service"
EXPERIMENTS = paths.RUNS / "experiments"


def spec_of(exp_id: str) -> dict[str, Any]:
    """The store/reader spec an experiment was scored with (its main arm, without the size notes)."""
    arm = json.loads((EXPERIMENTS / exp_id / "experiment.json").read_text())["arms"]["main"]
    return {k: v for k, v in arm.items() if k not in ("store_gb", "index_gb")}


def tasks(qs: list[dict[str, Any]], n: int, seed: str) -> list[dict[str, Any]]:
    """``n`` queries in the class proportions of the frozen set (largest remainder, so every class gets its exact
    share), instances drawn without replacement within a class where it has enough, in a seeded order."""
    rng = random.Random(seed)
    by: dict[str, list[dict[str, Any]]] = {}
    for q in qs:
        by.setdefault(q["class"], []).append(q)
    share = {c: n * len(v) / len(qs) for c, v in by.items()}
    got = {c: math.floor(s) for c, s in share.items()}
    for c in sorted(share, key=lambda c: (-(share[c] - got[c]), c))[: n - sum(got.values())]:
        got[c] += 1
    out: list[dict[str, Any]] = []
    for c, k in sorted(got.items()):
        pool = by[c]
        out += rng.sample(pool, k) if k <= len(pool) else rng.choices(pool, k=k)
    rng.shuffle(out)
    return out


def _cursor(conn: Any) -> Any:
    """A client's own cursor, of the connection's own class (``IndexedConn.cursor`` builds the base class)."""
    c = object.__new__(type(conn))
    c.__dict__.update(conn.__dict__)
    c.con, c.answer = conn.con.cursor(), None
    return c


def _pct(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))]


def _lat(xs: list[float]) -> dict[str, Any]:
    if not xs:
        return {"n": 0}
    s = sorted(xs)
    m = len(s) // 2
    return {"n": len(s), "median_s": round(s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2, 4),
            "p95_s": round(_pct(s, 0.95) or 0, 4), "max_s": round(s[-1], 4)}  # fmt: skip


def _service(a: dict[str, Any]) -> dict[str, Any]:
    """The service process: connect, warm start, then every level in turn (runs in a guarded child)."""
    from trace_db.bench import workload_pool
    from trace_db.bench.workload import digest

    port, out = a["port"], Path(a["out"])
    qs = suite.queries()
    t0 = time.perf_counter()
    conn = suite._connect(a["spec"], port)
    connect_s = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    warm = 0
    for c in sorted({q["class"] for q in qs}):  # untimed start: the first instance of every class, one client
        q = next(x for x in qs if x["class"] == c)
        try:
            conn.run(q)
            warm += 1
        except Exception:  # noqa: BLE001 - warm-up results are not used
            pass
    warm_s = round(time.perf_counter() - t0, 2)
    heavy = threading.Semaphore(1)
    levels: dict[str, Any] = {}
    for n in a["levels"]:
        todo = deque(tasks(qs, a["n"], f"{a['seed']}:{n}"))
        rows: list[dict[str, Any]] = []
        lock = threading.Lock()
        s3local.counts(reset=True, port=port)

        def client(todo: deque[dict[str, Any]] = todo, rows: list[dict[str, Any]] = rows,
                   lock: threading.Lock = lock, n: int = n) -> None:  # fmt: skip
            cur = _cursor(conn)
            while True:
                with lock:
                    if not todo:
                        return
                    q = todo.popleft()
                t = time.perf_counter()
                err = None
                ok = False
                waited = 0.0
                gate = q["class"] in HEAVY
                if gate:
                    heavy.acquire()
                    waited = time.perf_counter() - t
                try:
                    ok = digest(workload_pool.normalize(q["class"], cur.run(q))) == q["expected"]["digest"]
                except Exception as e:  # noqa: BLE001 - an engine error is a result
                    err = f"{type(e).__name__}"
                finally:
                    if gate:
                        heavy.release()
                row = {
                    "level": n,
                    "qid": q["qid"],
                    "class": q["class"],
                    "s": round(time.perf_counter() - t, 4),
                    "wait_s": round(waited, 4),
                    "right": ok,
                    "error": err,
                }
                with lock:
                    rows.append(row)

        t0 = time.perf_counter()
        with peaks.Sampler() as sm:
            threads = [threading.Thread(target=client) for _ in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        wall = time.perf_counter() - t0
        net = s3local.counts(port=port)
        with out.open("a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        look = [r["s"] for r in rows if r["class"] in LOOKUPS and r["error"] is None]
        levels[str(n)] = {
            "clients": n, "queries": len(rows), "wall_s": round(wall, 2), "qps": round(len(rows) / wall, 3),
            "all": _lat([r["s"] for r in rows if r["error"] is None]), "lookups": _lat(look),
            "heavy": _lat([r["s"] for r in rows if r["class"] in HEAVY and r["error"] is None]),
            "heavy_wait_median_s": _lat([r["wait_s"] for r in rows if r["class"] in HEAVY]).get("median_s"),
            "right": sum(r["right"] for r in rows), "wrong": sum(not r["right"] and r["error"] is None for r in rows),
            "errors": sum(r["error"] is not None for r in rows),
            "requests": net["requests"], "gb_read": round(net["bytes_out"] / 1e9, 2),
            "peak_gb": round(sm.peak_bytes / GB, 2),
        }  # fmt: skip
        (out.parent / "levels.json").write_text(json.dumps(levels, indent=1))
    return {"connect_s": connect_s, "warm_s": warm_s, "warm_ok": warm, "levels": levels}


def take_slot() -> Path:
    """The machine-wide timed slot (``guarded.SHARED/timed``), one run at a time: wait until no other live timed
    process (registered, or an unregistered ``trace_db.bench.suite``) exists, then register this pid. The same rule
    for every code version the bench runs on (an older checkout's own slot rule may allow two)."""
    d = guarded.SHARED / "timed"
    d.mkdir(parents=True, exist_ok=True)
    while True:
        others = set()
        for f in d.glob("*"):
            if int(f.name) != os.getpid() and guarded._alive(int(f.name)):
                others.add(int(f.name))
            elif int(f.name) != os.getpid():
                f.unlink(missing_ok=True)
        out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
        for line in out.splitlines():
            pid, _, cmd = line.strip().partition(" ")
            exe, _, rest = cmd.partition(" ")
            is_suite = "python" in exe.rsplit("/", 1)[-1] and rest.startswith("-m trace_db.bench.suite")
            if is_suite and int(pid) != os.getpid() and not (d / pid).exists():
                others.add(int(pid))
        if not others:
            f = d / str(os.getpid())
            f.write_text("")
            return f
        time.sleep(30)


DESIGNS = {"baseline": "X0033", "final": "X0043"}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("design", choices=sorted(DESIGNS))
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--levels", default="1,2,4,8")
    ap.add_argument("--port", type=int, default=8420)
    ap.add_argument("--seed", default="service-v1")
    a = ap.parse_args()
    os.environ["TRACE_DB_NICE"] = "0"  # timed: normal CPU priority
    spec = spec_of(DESIGNS[a.design])
    out_dir = OUT / a.design
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "rows.jsonl").unlink(missing_ok=True)
    slot = take_slot()
    owner = f"service-{a.design}"
    proxy: Any = None
    port = a.port
    try:
        proxy, port = suite._proxy(owner, a.port, strict=True)
        job = {"spec": spec, "port": port, "levels": [int(x) for x in a.levels.split(",")], "n": a.n,
               "seed": a.seed, "out": str(out_dir / "rows.jsonl")}  # fmt: skip
        limits = guarded.Limits(budget=int(suite.PROCESS_GB * GB), min_free=8 * GB, workers=1)
        (r,) = guarded.run(_service, [guarded.Job(owner, job, int(13 * GB))], limits)
        res = {"design": a.design, "experiment": DESIGNS[a.design], "spec": spec, "instrument": s3local.INSTRUMENT,
               "status": r.status, "guard_peak_gb": round(r.peak / GB, 2), "seconds": round(r.seconds, 1),
               "n": a.n, "seed": a.seed, "heavy_classes": sorted(HEAVY),
               "result": r.value if r.status == "ok" else str(r.value)[:300],
               "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}  # fmt: skip
        (out_dir / "concurrency.json").write_text(json.dumps(res, indent=1))
        print(r.status, "peak", res["guard_peak_gb"], "GB;", out_dir / "concurrency.json")
    finally:
        slot.unlink(missing_ok=True)
        if proxy:
            proxy.terminate()
        from trace_db.bench import ports

        if proxy is not None:
            ports.release(port, owner)


if __name__ == "__main__":
    main()
