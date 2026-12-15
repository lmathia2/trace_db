"""X0024 local check: run chosen queries on the local store (no S3) and compare each digest with the frozen one.

    PYTHONPATH=src python scripts/x0024_local.py settings.json Q4-000 Q13-003 ... | --classes Q4,Q8,Q10,Q13,Q16

Runs through ``guarded``. Prints qid, right, seconds only; never queries or answers.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths, suite
from trace_db.bench.memory import GB
from trace_db.bench.workload import digest

STORE = str(paths.SHARED / "stores" / "v3-full" / "parquet_unnested")


def job(a: dict[str, Any]) -> list[tuple[str, bool, float]]:
    from trace_db.bench import workload_pool

    conn = suite._connect({"reader": "unnested", "root": STORE, "settings": a["settings"]}, 0)
    out = []
    for q in a["queries"]:
        t0 = time.perf_counter()
        try:
            ok = digest(workload_pool.normalize(q["class"], conn.run(q))) == q["expected"]["digest"]
        except Exception as e:  # noqa: BLE001
            ok = False
            print(q["qid"], type(e).__name__, str(e)[:100], flush=True)
        out.append((q["qid"], ok, round(time.perf_counter() - t0, 2)))
    conn.close()
    return out


def main() -> None:
    settings = json.loads(Path(sys.argv[1]).read_text())
    args = sys.argv[2:]
    allq = suite.queries()
    if args and args[0] == "--classes":
        cls = set(args[1].split(","))
        qs = [q for q in allq if q["qid"].split("-")[0] in cls]
    else:
        qs = [q for q in allq if q["qid"] in set(args)]
    limits = guarded.Limits(budget=int(suite.PROCESS_GB * GB), min_free=8 * GB, workers=1)
    for i in range(0, len(qs), suite.CHUNK):
        a = {"settings": settings, "queries": qs[i : i + suite.CHUNK]}
        (r,) = guarded.run(job, [guarded.Job(f"x0024-local-{i}", a, int(13 * GB))], limits)
        print(r.status, round(r.peak / GB, 2), flush=True)
        for qid, ok, s in r.value if r.status == "ok" else []:
            print(f"{qid:8} right={ok} {s}s", flush=True)


if __name__ == "__main__":
    main()
