"""Check a store to which a source was added: every frozen query on the combined store.

An answer that should not change (a look-up, a question about one source) must equal the frozen one. The answers
that do change cover all runs; they are worked out a second time on the plain span files of both parts, which share
neither files nor query code with the indexed store. The timing is one pass after a first one, as in ``tuned``.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths, tuned, workload_pool
from trace_db.bench.memory import GB
from trace_db.bench.workload import digest


def combine(parts: dict[str, Path], out: Path) -> None:
    """One plain store over several, by hard links; a file keeps the name of its part."""
    import duckdb

    for name, root in parts.items():
        for f in root.glob("date=*/*.parquet"):
            to = out / f.parent.name / f"{name}-{f.name}"
            to.parent.mkdir(parents=True, exist_ok=True)
            if not to.exists():
                os.link(f, to)
    tables = [f"{root}/traces.parquet" for root in parts.values()]
    duckdb.execute(f"COPY (SELECT * FROM read_parquet({tables})) TO '{out}/traces.parquet' (FORMAT parquet)")


def _job(a: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    conn = tuned.connect(a["system"], a["settings"], Path(a["store"]))
    for q in a["queries"]:
        row: dict[str, Any] = {"qid": q["qid"], "class": q["class"], "digest": None, "error": None}
        try:
            for _ in range(a["times"]):
                t0 = time.perf_counter()
                raw = conn.run(q)
                row["s"] = round(time.perf_counter() - t0, 4)
            row["digest"] = digest(workload_pool.normalize(q["class"], raw))
        except Exception as e:  # recorded; the caller counts it as a failed check
            row["error"] = f"{type(e).__name__}: {e}"[:300]
        out.append(row)
    conn.close()
    return out


def ask(system: str, store: Path, queries: list[dict[str, Any]], times: int) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for s in tuned.CHOSEN[system, False]:
        mine = [q for q in queries if tuned.settings_for(system, False, q["class"]) is s]
        if not mine:
            continue
        a = {"system": system, "settings": s, "store": str(store), "queries": mine, "times": times}
        limits = guarded.Limits(budget=int(tuned.LIMIT_GB * GB), min_free=8 * GB, workers=1)
        (r,) = guarded.run(_job, [guarded.Job("check", a, int(0.9 * tuned.LIMIT_GB * GB))], limits)
        if r.status != "ok":
            raise RuntimeError(f"{system}: {r.status} {r.value}")
        rows |= {x["qid"]: x for x in r.value}
    return rows


def check(indexed: Path, plain: Path) -> dict[str, Any]:
    qs = tuned._load(paths.SHARED / "workload" / workload_pool.TIER / "queries.json")
    got = ask("indexed", indexed, qs, 2)
    changed = [q for q in qs if got[q["qid"]]["digest"] != q["expected"]["digest"]]
    again = ask("plain", plain, changed, 1)
    wrong = [q["qid"] for q in changed if not got[q["qid"]]["digest"]
             or got[q["qid"]]["digest"] != again[q["qid"]]["digest"]]  # fmt: skip
    t = sorted(x["s"] for x in got.values() if x["digest"])
    return {"queries": len(qs), "unchanged": len(qs) - len(changed), "changed": [q["qid"] for q in changed],
            "wrong": wrong, "over_5s": sum(x > 5 for x in t), "median_s": t[len(t) // 2], "max_s": t[-1],
            "rows": list(got.values()), "plain": list(again.values())}  # fmt: skip


if __name__ == "__main__":
    v4 = paths.SHARED / "stores" / "v4"
    combine({"v3": paths.SHARED / "stores" / "v3-full" / "parquet_pool",
             "board": paths.SHARED / "stores" / "leaderboard" / "parquet_pool"}, v4 / "parquet_pool")  # fmt: skip
    result = check(v4 / "parquet_indexed", v4 / "parquet_pool")
    (Path(paths.RUNS) / "v3-full" / "final" / "leaderboard-check.json").write_text(json.dumps(result, indent=1))
    print({k: v for k, v in result.items() if k not in ("rows", "plain")})
