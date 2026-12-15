"""Check queries of chosen classes on a local store against the frozen digests, in guarded processes.

``python -m trace_db.bench.edges_check --reader indexed|unnested --root <store> --out <file.jsonl>
[--classes Q10,Q12,...] [--chunk 20] [--gb 10]``. Records qid, class, right, seconds of the second run (and the first);
never any answer. Run it from another checkout (``PYTHONPATH=<checkout>/src``) to measure that checkout's reader.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths
from trace_db.bench.memory import GB

QUERIES = paths.SHARED / "workload" / "v3-full" / "queries.json"


def _job(a: dict[str, Any]) -> int:
    from trace_db.bench import workload_pool
    from trace_db.bench.adapters.parquet_indexed import IndexedConn
    from trace_db.bench.adapters.parquet_unnested import UnnestedConn
    from trace_db.bench.workload import digest

    cls: Any = IndexedConn if a["reader"] == "indexed" else UnnestedConn
    conn = cls(a["root"], "warm", 12, 5.0)
    conn.con.execute("SET GLOBAL parquet_metadata_cache = true")
    with open(a["out"], "a") as f:
        for q in a["queries"]:
            row: dict[str, Any] = {"qid": q["qid"], "class": q["class"], "error": None}
            times = []
            for _ in range(2):
                t0 = time.perf_counter()
                try:
                    row["digest"] = digest(workload_pool.normalize(q["class"], conn.run(q)))
                except Exception as e:  # noqa: BLE001 - a result
                    row |= {"digest": None, "error": f"{type(e).__name__}: {e}"[:150]}
                times.append(round(time.perf_counter() - t0, 4))
            row |= {"s": times[1], "s_first": times[0], "right": row["digest"] == q["expected"]["digest"]}
            f.write(json.dumps(row) + "\n")
            f.flush()
    conn.close()
    return len(a["queries"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--classes", default="Q10,Q12,Q13,Q2,Q7,Q11")
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--gb", type=float, default=10.0)
    a = ap.parse_args()
    want = tuple(c + "_" for c in a.classes.split(","))
    qs = [q for q in json.loads(QUERIES.read_text())["queries"] if q["class"].startswith(want)]
    done = {json.loads(x)["qid"] for x in a.out.read_text().splitlines()} if a.out.exists() else set()
    qs = [q for q in qs if q["qid"] not in done]
    lim = guarded.Limits(budget=int(14.4 * GB), min_free=8 * GB, workers=1)
    jobs = [
        guarded.Job(
            f"c{i}",
            {"reader": a.reader, "root": a.root, "out": str(a.out), "queries": qs[i : i + a.chunk]},
            int(a.gb * GB),
        )
        for i in range(0, len(qs), a.chunk)
    ]
    for r in guarded.run(_job, jobs, lim):
        print(r.id, r.status, round(r.peak / GB, 1), flush=True)
    rows = [json.loads(x) for x in a.out.read_text().splitlines()]
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["class"], []).append(r)
    for c, rs in sorted(by.items()):
        print(
            c,
            f"right {sum(r['right'] for r in rs)}/{len(rs)}",
            f"median {statistics.median(r['s'] for r in rs):.3f}s",
            f"sum {sum(r['s'] for r in rs):.1f}s",
        )


if __name__ == "__main__":
    main()
