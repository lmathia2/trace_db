"""Cold-client view of finished suites (paper, Appendix E, Table 10): the same stored rows re-scored as a client that
starts fresh. Every query is timed on its first run, nothing is set aside, and start-up is reported per process.

The scorecard times the first query of each process, and of each class within a process, on its repeat run (a
long-running service pays those costs once). Here those marks are removed. Start-up of a process is the first query's
first run minus its repeat run; time to first answer is that first run.

    PYTHONPATH=src .venv/bin/python scripts/reproduce/cold_client.py \
        [--ids X0033 X0032 X0035 X0043 X0049] [--pairs X0033:X0043 X0033:X0049 X0043:X0049]

An ID is looked up in this checkout's ``runs/experiments``; a path may also name one of the paper's folders in
``results/experiments`` (see ``compare.py``; without job events there, process starts are approximated). Use
``--pairs`` with the same names. Prints ids, counts and times only.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics as st
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import folder  # noqa: E402

KEYS = ("time_all", "time_lookup", "time_scan", "p95_time", "over5")


def _q(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))]


def view(d: Path) -> dict[str, Any]:
    from trace_db.bench import ledger

    exp = ledger.Experiment(d)
    rows = ledger.effective_rows(exp, "main")
    events = ledger._events(exp.arm("main"))
    cold = [{k: v for k, v in r.items() if k not in ("process_first", "class_first")} for r in rows]
    dd = ledger.dedupe(rows)
    ok = [r for r in dd if not r.get("error") and r.get("s_first") is not None]
    firsts = [r for r in ok if r.get("process_first")]
    return {
        "rows": cold,
        "card": ledger._arm_card(cold, events, True),
        "warm": ledger._arm_card(rows, events, True),
        "startup": [r["s_first"] - r["s"] for r in firsts if r.get("s") is not None],
        "ttfa": [r["s_first"] for r in firsts],
        "all_first": [r["s_first"] for r in ok],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ids", nargs="+", default=["X0033", "X0032", "X0035", "X0043", "X0049"])
    ap.add_argument("--pairs", nargs="*", default=["X0033:X0043", "X0033:X0049", "X0043:X0049"],
                    help="BASE:CANDIDATE, compared under cold timing")  # fmt: skip
    a = ap.parse_args()
    from trace_db.bench import ledger

    res: dict[str, dict[str, Any]] = {}
    tmp = tempfile.TemporaryDirectory()
    for eid in dict.fromkeys([*a.ids, *(x for p in a.pairs for x in p.split(":"))]):
        v = res[eid] = view(folder(eid, Path(tmp.name)))
        c, w = v["card"], v["warm"]
        print(f"{eid} reps {c['reps']} | cold: median {c['median_s']:.3f} s, p95 {c['p95_s']:.3f} s, "
              f"over 5 s {c['over5_median']} [{c['over5_min']}-{c['over5_max']}], look-up median "
              f"{c['lookup_median_s']:.3f} s | service: median {w['median_s']:.3f} s, p95 {w['p95_s']:.3f} s, "
              f"over 5 s {w['over5_median']}, look-up median {w['lookup_median_s']:.3f} s")  # fmt: skip
        su, tt = v["startup"], v["ttfa"]
        if su and tt:
            print(f"  processes {len(tt)}; start-up median {st.median(su):.3f} s ({min(su):.2f}-{max(su):.2f}); "
                  f"time to first answer median {st.median(tt):.3f} s ({min(tt):.2f}-{max(tt):.2f}), "
                  f"p95 {_q(tt, 0.95):.3f} s")  # fmt: skip
    for p in a.pairs:
        b, c = p.split(":")
        cmp = ledger.compare(res[b]["rows"], res[c]["rows"], res[b]["card"], res[c]["card"])
        m = {k: cmp["metrics"][k] for k in KEYS if k in cmp["metrics"]}
        print(f"cold {c} / {b}:", json.dumps(m))
    tmp.cleanup()


if __name__ == "__main__":
    main()
