"""X0019 pilot: replay the suite's chunks (40 queries per fresh process, every query twice, second run counted) over
the Q3 and Q8 chunks plus one chunk of Q5 and Q2 queries, with the reader of ``PYTHONPATH``.

    PYTHONPATH=SRC python scripts/x0019_pilot.py --label NAME --out FILE [--port 8860] [--digests] [--classes Q3,Q8]

Runs through ``guarded`` on its own claimed proxy port; writes timings, request counts and digest checks, never texts.
Each process also logs a fixed 50 ms CPU calibration (spins for 50 ms of wall time, counts loops) and the CPU seconds
used by every query. ``--hook NAME`` applies a patch from ``HOOKS`` to the reader (diagnosis).
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, ports, s3local, suite, workload_pool
from trace_db.bench.memory import GB
from trace_db.bench.workload import digest

OWNER = "X0019-pilot"
SPEC = {"reader": "unnested", "root": "s3://traces/unnested",
        "settings": {"pipeline": True, "errtext": True, "s3_requests": 96, "cpu_threads": 16, "pool": 32,
                     "budget_mb": 128}}  # fmt: skip


def _cpu() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def _calibrate() -> int:
    """Loops of a pure-Python spin in 50 ms of wall time: a slow or busy machine gives fewer."""
    n, end = 0, time.perf_counter() + 0.05
    while time.perf_counter() < end:
        n += 1
    return n


def chunks(classes: list[str], extra: int) -> list[tuple[str, list[dict[str, Any]]]]:
    """The suite's chunks (of 40, from the first query) that hold a query of these classes, then one chunk of
    ``extra`` Q5 and Q2 queries (half each)."""
    qs = suite.queries()
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for i in range(0, len(qs), suite.CHUNK):
        c = qs[i : i + suite.CHUNK]
        if any(q["class"].split("_")[0] in classes for q in c):
            out.append((f"c{i}", c))
    if extra:
        q5 = [q for q in qs if q["class"].startswith("Q5_")][: extra // 2]
        q2 = [q for q in qs if q["class"].startswith("Q2_")][: extra - extra // 2]
        out.append(("x", q5 + q2))
    return out


def _job(a: dict[str, Any]) -> dict[str, Any]:
    conn = suite._connect(SPEC, a["port"])
    out = []
    cal = _calibrate()
    for q in a["queries"]:
        row: dict[str, Any] = {"qid": q["qid"], "class": q["class"]}
        for k in ("s_first", "s"):
            s3local.counts(reset=True, port=a["port"])
            c0, t0 = _cpu(), time.perf_counter()
            try:
                d = digest(workload_pool.normalize(q["class"], conn.run(q)))
                err = None
            except Exception as e:
                d, err = None, type(e).__name__
            row[k] = time.perf_counter() - t0
            row["cpu_" + k] = _cpu() - c0
            n = s3local.counts(port=a["port"])
        row |= {"right": err is None and d == q["expected"]["digest"], "error": err, "requests": n["requests"],
                "mb": n["bytes_out"] / 1e6}  # fmt: skip
        out.append(row)
    cal2 = _calibrate()
    conn.close()
    return {"cal": [cal, cal2], "rows": out}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--port", type=int, default=8860)
    ap.add_argument("--classes", default="Q3,Q8")
    ap.add_argument("--extra", type=int, default=30)
    ap.add_argument("--only", default="", help="comma list of chunk names (c200, x, ...)")
    a = ap.parse_args()
    cs = chunks(a.classes.split(","), a.extra)
    if a.only:
        cs = [c for c in cs if c[0] in a.only.split(",")]
    proxy, port = suite._proxy(OWNER, a.port, strict=False)
    limits = guarded.Limits(budget=int(14.4 * GB), min_free=8 * GB, workers=1)
    res: dict[str, Any] = {"label": a.label, "chunks": {}}
    try:
        for name, qs in cs:
            (r,) = guarded.run(_job, [guarded.Job(f"x0019-{a.label}-{name}", {"port": port, "queries": qs},
                                                  int(4 * GB))], limits)  # fmt: skip
            if r.status != "ok":
                raise SystemExit(f"job {name} {r.status}")
            res["chunks"][name] = r.value | {"peak_gb": r.peak / GB}
    finally:
        if proxy:
            proxy.terminate()
            ports.release(port, OWNER)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res))
    by: dict[str, list[float]] = defaultdict(list)
    wrong = 0
    for v in res["chunks"].values():
        for r in v["rows"]:
            by[r["class"]].append(r["s"] * 1000)
            wrong += not r["right"]
    print(a.label, "wrong", wrong, {c: round(statistics.median(x), 2) for c, x in sorted(by.items())}, file=sys.stdout)


if __name__ == "__main__":
    main()
