"""Local check of a store: every frozen query run once against a store on this machine, digest against the frozen
answer. Chunks of queries run as guarded jobs (fresh process each), at nice 10. Writes one line per query (qid,
class, seconds, right) under ``runs/pilots/compact/<name>.jsonl``; never prints trace text, queries or answers.

    python -m trace_db.bench.compact_check <name> <store root> [--set key=value ...] [--classes Q4,Q8] [--gb 8]
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any

from trace_db.bench import guarded, paths
from trace_db.bench.memory import GB

CHUNK = 20
OUT = paths.RUNS / "pilots" / "compact"


def _spec(root: str, sets: list[str]) -> dict[str, Any]:
    st: dict[str, Any] = {"pipeline": True, "errtext": True, "s3_requests": 96, "cpu_threads": 16, "pool": 32,
                          "budget_mb": 128, "steps_projection": True, "eager_input": True}  # fmt: skip
    for kv in sets:
        k, _, v = kv.partition("=")
        st[k] = json.loads(v)
    return {"reader": "unnested", "root": root, "settings": st}


def _job(a: dict[str, Any]) -> list[dict[str, Any]]:
    from trace_db.bench import workload_pool
    from trace_db.bench.suite import _connect
    from trace_db.bench.workload import digest

    conn = _connect(a["spec"], 0)
    out = []
    for q in a["queries"]:
        t0 = time.perf_counter()
        err = None
        d = None
        try:
            d = digest(workload_pool.normalize(q["class"], conn.run(q)))
        except Exception as e:  # noqa: BLE001 - an engine error is a result
            err = f"{type(e).__name__}: {e}"[:160]
        out.append({"qid": q["qid"], "class": q["class"], "s": round(time.perf_counter() - t0, 3),
                    "right": err is None and d == q["expected"]["digest"], "error": err})  # fmt: skip
    conn.close()
    return out


def main(argv: list[str]) -> int:
    name, root = argv[0], argv[1]
    sets = [argv[i + 1] for i, x in enumerate(argv) if x == "--set"]
    cls = next((argv[i + 1].split(",") for i, x in enumerate(argv) if x == "--classes"), None)
    gb = float(next((argv[i + 1] for i, x in enumerate(argv) if x == "--gb"), "8"))
    from trace_db.bench.suite import queries

    qs = [q for q in queries() if cls is None or q["class"].split("_")[0] in cls]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{name}.jsonl"
    done = {json.loads(line)["qid"] for line in f.read_text().splitlines()} if f.exists() else set()
    todo = [q for q in qs if q["qid"] not in done]
    spec = _spec(root, sets)
    os.environ.setdefault("TRACE_DB_NICE", "10")
    jobs = [guarded.Job(f"{name}-{i}", {"spec": spec, "queries": todo[i : i + CHUNK]}, int(gb * GB))
            for i in range(0, len(todo), CHUNK)]  # fmt: skip
    limits = guarded.Limits(budget=int(gb * GB), min_free=8 * GB, workers=1)
    bad = 0
    with open(f, "a") as fh:
        for r in guarded.run(_job, jobs, limits):
            if r.status != "ok":
                print(f"job {r.id}: {r.status}", flush=True)
                bad += 1
                continue
            for row in r.value:
                fh.write(json.dumps(row) + "\n")
            fh.flush()
    rows = [json.loads(line) for line in f.read_text().splitlines()]
    wrong = [r["qid"] for r in rows if not r["right"]]
    print(f"{name}: {len(rows)}/{len(qs)} run, {len(wrong)} wrong, {bad} failed jobs", flush=True)
    return 1 if wrong or bad or len(rows) < len(qs) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
