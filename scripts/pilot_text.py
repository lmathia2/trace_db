"""Pilot of the text queries: the suite's chunks (cut from all 587 queries, then cut down to the chosen qids), one
repetition, S3 through a proxy of its own, into a pilot ledger (``TRACE_DB_RUNS``).

    TRACE_DB_RUNS=runs/pilots PYTHONPATH=src python scripts/pilot_text.py PX0020new 8900 settings.json Q4-000 Q13-003

Run it from the checkout whose code is measured. Prints nothing about trace content: times, requests, MB, peaks.
"""

from __future__ import annotations

import json
import os
import sys
import time

from trace_db.bench import guarded, ledger, ports, suite
from trace_db.bench.memory import GB


def main() -> None:
    name, port, settings, *qids = sys.argv[1:]
    os.environ["TRACE_DB_NICE"] = "0"
    os.environ["TRACE_DB_PHASES"] = "1"
    spec = {"reader": "unnested", "root": "s3://traces/unnested", "settings": json.loads(open(settings).read())}
    exp = ledger.start(name, "pilot", {"main": spec}, parent=None, queries=suite.QUERIES, exp_id=name, total=len(qids),
                       command=["pilot"])  # fmt: skip
    proxy, p = suite._proxy(name, int(port), strict=True)
    limits = guarded.Limits(budget=int(suite.PROCESS_GB * GB), min_free=8 * GB, workers=1)
    log = exp.arm("main")
    allq = suite.queries()
    want = set(qids)
    try:
        for i in range(0, len(allq), suite.CHUNK):
            chunk = [q for q in allq[i : i + suite.CHUNK] if q["qid"] in want]
            if not chunk:
                continue
            a = {"exp": name, "arm": "main", "spec": spec, "port": p, "rep": 0, "queries": chunk}
            r = suite._guarded(guarded.Job(f"{name}-{i}", a, int(13 * GB)), limits)
            log.event("job", chunk=i, first=chunk[0]["qid"], status=r.status, peak_gb=round(r.peak / GB, 2),
                      load=round(os.getloadavg()[0], 1), port=p, exclusive=ports.holds(p, name))  # fmt: skip
            print(i, r.status, round(r.peak / GB, 2), flush=True)
    finally:
        if proxy:
            proxy.terminate()
            ports.release(p, name)
    rows = ledger.dedupe(log.rows())
    for r in sorted(rows, key=lambda r: r["qid"]):
        print(f"{r['qid']:8} {r['s']:7.2f}s right={r['right']} req={r['requests']:6} mb={r['mb']:9.1f} "
              f"peak={r['peak_gb']:5.2f}", {k: round(v, 1) for k, v in r.get("phase_s", {}).items()})
    time.sleep(0)


if __name__ == "__main__":
    main()
