"""X0018 pilot: per-class medians of chosen queries in one fresh process, in the order given.

    python scripts/x0018_pilot.py --plan Q5:6,Q3:all,Q8:all --label NAME --out FILE [--port 8820]

Timings and digests only; never prints queries or answers. Same settings as the X0016 arm.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, ports, suite
from trace_db.bench.memory import GB
from trace_db.bench.workload import digest

OWNER = "X0018-pilot"
SPEC = {"reader": "unnested", "root": "s3://traces/unnested",
        "settings": {"pipeline": True, "errtext": True, "s3_requests": 96, "cpu_threads": 16, "pool": 32, "budget_mb": 128}}  # fmt: skip


def _job(a: dict[str, Any]) -> list[dict[str, Any]]:
    import time

    from trace_db.bench import peaks, s3local, workload_pool

    conn = suite._connect(a["spec"], a["port"])
    out = []
    for q in a["queries"]:
        row: dict[str, Any] = {"qid": q["qid"], "class": q["class"]}
        for k in ("s_first", "s"):
            s3local.counts(reset=True, port=a["port"])
            t0 = time.perf_counter()
            with peaks.Sampler() if a.get("sampler", True) else contextlib.nullcontext():  # as the suite times it
                try:
                    d = digest(workload_pool.normalize(q["class"], conn.run(q)))
                    err = None
                except Exception as e:
                    d, err = None, type(e).__name__
            row[k] = time.perf_counter() - t0
        n = s3local.counts(port=a["port"])
        row |= {"right": err is None and d == q["expected"]["digest"], "error": err, "requests": n["requests"]}
        out.append(row)
    conn.close()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-sampler", action="store_true")
    ap.add_argument("--port", type=int, default=8820)
    a = ap.parse_args()
    allq = suite.queries()
    qs: list[dict[str, Any]] = []
    for item in a.plan.split(","):
        c, n = item.split(":")
        pick = [q for q in allq if q["class"].split("_")[0] == c]
        if n != "all":  # evenly spread sample
            m = int(n)
            pick = [pick[i * len(pick) // m] for i in range(m)] if m < len(pick) else pick
        qs += pick
    proxy, port = suite._proxy(OWNER, a.port, strict=False)
    try:
        limits = guarded.Limits(budget=int(14.4 * GB), min_free=8 * GB, workers=1)
        (r,) = guarded.run(
            _job,
            [
                guarded.Job(
                    "x0018", {"spec": SPEC, "port": port, "queries": qs, "sampler": not a.no_sampler}, int(14.4 * GB)
                )
            ],
            limits,
        )
        if r.status != "ok":
            raise SystemExit(f"job {r.status}")
    finally:
        if proxy:
            proxy.terminate()
            ports.release(port, OWNER)
    a.out.write_text(json.dumps({"label": a.label, "rows": r.value, "peak_gb": r.peak / GB}))
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in r.value:
        by[x["class"]].append(x)
    for c, rs in by.items():
        print(label := a.label, c, len(rs), "wrong", sum(not x["right"] for x in rs),
              "s_ms", round(statistics.median(x["s"] for x in rs) * 1000, 1),
              "first_ms", round(statistics.median(x["s_first"] for x in rs) * 1000, 1), file=sys.stdout)  # fmt: skip
    print("peak_gb", round(r.peak / GB, 2))


if __name__ == "__main__":
    main()
