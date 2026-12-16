"""Interleaved A/B pilot of the compact store (X0042) against the current best's store, on the simulated S3.

A = the best's spec on ``s3://traces/unnested``; B = the same spec plus ``compact`` on ``s3://traces/compact``. Each
side has its own experiment folder and proxy (ports 9300+); chunks of queries alternate A, B (and swap which goes
first every chunk), for ``reps`` repetitions. Rows are scored with the ledger's rules (first-run seconds, the first
query of every process and class timed on its repeat run). Run with ``TRACE_DB_RUNS=<repo>/runs/pilots``.

    python -m trace_db.bench.ab_pilot run [reps]   |   python -m trace_db.bench.ab_pilot score
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from typing import Any

from trace_db.bench import guarded, ledger, paths, ports, s3local, suite
from trace_db.bench.memory import GB

BASE = {"pipeline": True, "errtext": True, "s3_requests": 96, "cpu_threads": 16, "pool": 32, "budget_mb": 128,
        "steps_projection": True, "eager_input": True, "steps_prewarm": True}  # fmt: skip
SPECS = {"A": {"reader": "unnested", "root": "s3://traces/unnested", "settings": BASE},
         "B": {"reader": "unnested", "root": "s3://traces/compact", "settings": BASE | {"compact": True}}}  # fmt: skip
IDS = {"A": "P0042A", "B": "P0042B"}
PORTS = {"A": 9300, "B": 9320}
TEXT = ("Q4", "Q8", "Q13", "Q16")
LOOK = ("Q1", "Q2", "Q7")
SCANS = {"Q3": 10, "Q5": 10, "Q11": 10}
CH = 20


def select() -> list[dict[str, Any]]:
    qs = suite.queries()
    out = [q for q in qs if q["class"].split("_")[0] in TEXT]
    for c in LOOK:
        mine = [q for q in qs if q["class"].split("_")[0] == c]
        out += mine[:: max(1, len(mine) // 40)][:40]
    for c, n in SCANS.items():
        mine = [q for q in qs if q["class"].split("_")[0] == c]
        out += random.Random(42).sample(mine, min(n, len(mine)))
    return sorted(out, key=lambda q: q["qid"])


def run(reps: int) -> None:
    qs = select()
    os.environ["TRACE_DB_NICE"] = "0"
    for k, eid in IDS.items():
        if not (ledger.ROOT / eid / "experiment.json").exists():
            ledger.start(f"X0042 A/B pilot, side {k}", "compact store vs main store, interleaved", {"main": SPECS[k]},
                         exp_id=eid, total=reps * len(qs), queries=suite.QUERIES)  # fmt: skip
    slot = suite._take_timed_slot()
    prox: dict[str, Any] = {}
    port: dict[str, int] = {}
    for k, eid in IDS.items():
        prox[k], port[k] = suite._proxy(eid, PORTS[k])
    limits = guarded.Limits(budget=int(suite.PROCESS_GB * GB), min_free=8 * GB, workers=1)
    try:
        for rep in range(reps):
            for i in range(0, len(qs), CH):
                chunk = qs[i : i + CH]
                for k in "AB" if (i // CH + rep) % 2 == 0 else "BA":
                    exp = ledger.load(IDS[k])
                    log = exp.arm("main")
                    done = {r["qid"] for r in log.rows() if r.get("rep") == rep}
                    todo = [q for q in chunk if q["qid"] not in done]
                    if not todo:
                        continue
                    a = {"exp": IDS[k], "arm": "main", "spec": SPECS[k], "port": port[k], "rep": rep}
                    r = suite._guarded(guarded.Job(f"{IDS[k]}-{rep}-{i}", a | {"queries": todo}, int(13 * GB)), limits)
                    log.event("job", rep=rep, chunk=i, first=todo[0]["qid"], status=r.status,
                              peak_gb=round(r.peak / GB, 2), load=round(os.getloadavg()[0], 1), port=port[k],
                              instrument=s3local.INSTRUMENT, exclusive=ports.holds(port[k], IDS[k]))  # fmt: skip
                    print(time.strftime("%H:%M:%S"), k, rep, i, r.status, round(r.peak / GB, 1), flush=True)
                    if r.status == "ok":
                        continue
                    have = {x["qid"] for x in log.rows() if x.get("rep") == rep}
                    for q in (q for q in todo if q["qid"] not in have):  # as the suite does: one query per process
                        r1 = suite._guarded(guarded.Job(q["qid"], a | {"queries": [q]}, int(13 * GB)), limits)
                        log.event("job", rep=rep, qid=q["qid"], status=r1.status, peak_gb=round(r1.peak / GB, 2),
                                  port=port[k])  # fmt: skip
                        print(
                            time.strftime("%H:%M:%S"), k, rep, q["qid"], r1.status, round(r1.peak / GB, 1), flush=True
                        )
                        if r1.status != "ok":
                            log.query({"qid": q["qid"], "class": q["class"], "variant": q["params"].get("variant"),
                                       "rep": rep, "s": None, "right": False, "digest": None,
                                       "error": f"{r1.status}: {str(r1.value)[:150]}"})  # fmt: skip
    finally:
        slot.unlink(missing_ok=True)
        for k in IDS:
            if prox[k]:
                prox[k].terminate()
            ports.release(port[k], IDS[k])


def _gm(xs: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def _rows(k: str) -> dict[str, list[dict[str, Any]]]:
    exp = ledger.load(IDS[k])
    out: dict[str, list[dict[str, Any]]] = {}
    for r in ledger.mark_firsts(exp, "main", exp.arm("main").rows()):
        out.setdefault(r["qid"], []).append(r)
    return out


def score() -> dict[str, Any]:
    A, B = _rows("A"), _rows("B")
    cls = {q["qid"]: q["class"] for q in suite.queries()}
    per: dict[str, float] = {}
    wrong = {"A": 0, "B": 0}
    for qid in A:
        if qid not in B:
            continue
        for k, rows in (("A", A[qid]), ("B", B[qid])):
            wrong[k] += sum(not r.get("right") for r in rows)
        ta = [t for r in A[qid] if (t := ledger.secs(r)) is not None]
        tb = [t for r in B[qid] if (t := ledger.secs(r)) is not None]
        if ta and tb:
            per[qid] = math.log(sorted(tb)[len(tb) // 2] / sorted(ta)[len(ta) // 2])
    rng = random.Random(1)

    def ci(ids: list[str]) -> list[float]:
        v = [per[q] for q in ids]
        if not v:
            return []
        bs = sorted(math.exp(sum(rng.choice(v) for _ in v) / len(v)) for _ in range(2000))
        return [round(math.exp(sum(v) / len(v)), 3), round(bs[50], 3), round(bs[1949], 3), len(v)]

    groups = {"text (Q4,Q8,Q13,Q16)": [q for q in per if cls[q].split("_")[0] in TEXT],
              "look-ups (Q1,Q2,Q7)": [q for q in per if cls[q].split("_")[0] in LOOK],
              "scans (Q3,Q5,Q11)": [q for q in per if cls[q].split("_")[0] in SCANS], "all": list(per)}  # fmt: skip
    for c in sorted({cls[q] for q in per}):
        groups[c] = [q for q in per if cls[q] == c]
    out: dict[str, Any] = {"ratio_B_over_A [geo mean, lo, hi, n]": {g: ci(v) for g, v in groups.items()}}
    out["Q13 infix"] = {q: [round(math.exp(per[q]), 2), [ledger.secs(r) for r in A[q]], [ledger.secs(r) for r in B[q]]]
                        for q in ("Q13-002", "Q13-003") if q in per}  # fmt: skip
    pk = {k: sorted(r.get("peak_gb") or 0 for rows in (A if k == "A" else B).values() for r in rows) for k in "AB"}
    out["peak_gb p50/max"] = {k: [pk[k][len(pk[k]) // 2], pk[k][-1]] for k in pk}
    out["wrong rows"] = wrong
    # peak of the heavy classes, per class: median over queries of the repeat-run peak
    out["peak_gb by class max A/B"] = {c: [max(r.get("peak_gb") or 0 for q in groups[c] for r in A[q]),
                                           max(r.get("peak_gb") or 0 for q in groups[c] for r in B[q])]
                                       for c in groups if c[:1] == "Q"}  # fmt: skip
    return out


if __name__ == "__main__":
    assert str(ledger.ROOT).startswith(str(paths.RUNS)) and "pilots" in str(ledger.ROOT), "set TRACE_DB_RUNS"
    if sys.argv[1] == "run":
        run(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    else:
        print(json.dumps(score(), indent=1))
