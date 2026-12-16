"""Compare two finished suites the way the search did (paper, Appendix B.5): per-query time ratios, candidate over
base, with 95% bootstrap intervals (1,000 resamples, seed 7), the verdict per measure and the keep rule.

Each side is an experiment ID (in this checkout's ``runs/experiments``) or the path of an experiment folder, either
one written by a suite (``arms/main/queries.jsonl`` and ``trace.jsonl``) or one of the paper's in
``results/experiments`` (``rows/main.jsonl.zst``)::

    PYTHONPATH=src .venv/bin/python scripts/reproduce/compare.py X0033 X0043                      # your two runs
    PYTHONPATH=src .venv/bin/python scripts/reproduce/compare.py results/experiments/X0043 X0043  # ours vs yours

The scorecard of each side is recomputed from its rows with this checkout's rules. The service timing of the
scorecard times the first query of each process on its repeat run, so it needs to know where processes started: a
suite folder records that in its job events. If a folder has no job events, processes are taken to start every
40 queries in query-file order (the suite's chunk size), which ignores chunks that were retried one query per
process; the script says so when it does this. Prints ids, counts and times only.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

HEADLINE = ("queries", "reps", "right", "over5_median", "median_s", "p95_s", "lookup_median_s", "gb_read_total",
            "requests_total", "peak_gb", "store_gb")  # fmt: skip
SHOWN = ("time_all", "time_lookup", "time_scan", "p50_time", "p95_time", "over5", "gb_read", "requests", "store_gb",
         "peak_gb")  # fmt: skip
CHUNK = 40


def _zst_lines(p: Path) -> list[str]:
    import zstandard

    with p.open("rb") as f:
        reader = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True)
        return [x for x in io.TextIOWrapper(reader, encoding="utf-8").read().splitlines() if x.strip()]


def _query_order(setup: dict[str, Any]) -> list[str]:
    from trace_db.bench import paths

    recorded = str((setup.get("queries") or {}).get("path", ""))
    tier = "v3-full-heldout" if "v3-full-heldout" in recorded else "v3-full"
    qfile = paths.SHARED / "workload" / tier / "queries.json"
    return [q["qid"] for q in json.loads(qfile.read_text())["queries"]]


def staged(src: Path, tmp: Path) -> Path:
    """A ``results/experiments/<ID>`` folder laid out as the ledger reads it, in ``tmp``."""
    d = tmp / f"{src.parent.name}-{src.name}" / src.name
    arm = d / "arms" / "main"
    arm.mkdir(parents=True)
    for name in ("experiment.json", "setup.json"):
        if (src / name).exists():
            shutil.copy2(src / name, d / name)
    rows = _zst_lines(src / "rows" / "main.jsonl.zst")
    (arm / "queries.jsonl").write_text("".join(x + "\n" for x in rows))
    for ev in (src / "rows" / "trace.jsonl.zst", src / "rows" / "main.trace.jsonl.zst"):
        if ev.exists():
            (arm / "trace.jsonl").write_text("".join(x + "\n" for x in _zst_lines(ev)))
            return d
    setup = json.loads((src / "setup.json").read_text()) if (src / "setup.json").exists() else {}
    present = {json.loads(x)["qid"] for x in rows}
    order = [q for q in _query_order(setup) if q in present]
    reps = sorted({json.loads(x).get("rep", 0) for x in rows})
    events = [{"kind": "job", "rep": r, "first": order[i]} for r in reps for i in range(0, len(order), CHUNK)]
    (arm / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    print(f"{src}: no job events; processes assumed to start every {CHUNK} queries")
    return d


def folder(side: str, tmp: Path) -> Path:
    from trace_db.bench import ledger

    p = Path(side)
    if not p.exists():
        p = ledger.ROOT / side
    if not (p / "arms" / "main" / "queries.jsonl").exists() and (p / "rows" / "main.jsonl.zst").exists():
        return staged(p, tmp)
    return p


def card(d: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from trace_db.bench import ledger

    exp = ledger.Experiment(d)
    rows = ledger.effective_rows(exp, "main")
    c = ledger._arm_card(rows, ledger._events(exp.arm("main")), ledger.counts_valid(exp, "main"))
    meta = exp.meta.get("arms", {}).get("main", {})
    return rows, c | {k: meta.get(k) for k in ("store_gb", "index_gb")}


def main() -> None:
    from trace_db.bench import ledger

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("base")
    ap.add_argument("candidate")
    ap.add_argument("--json", help="write the full comparison here")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as t:
        db, dc = folder(a.base, Path(t)), folder(a.candidate, Path(t))
        rb, cb = card(db)
        rc, cc = card(dc)
    print(f"{'':16} {'base ' + a.base:>30} {'candidate ' + a.candidate:>30}")
    for k in HEADLINE:
        print(f"{k:16} {cb.get(k)!s:>30} {cc.get(k)!s:>30}")
    v = ledger.compare(rb, rc, cb, cc)
    print(f"paired queries {v['paired']}; candidate / base, 95% interval, verdict")
    for k in SHOWN:
        if k in v["metrics"]:
            m = v["metrics"][k]
            print(f"  {k:12} {m.get('value')!s:>8} ({m.get('lo')} to {m.get('hi')}) {m.get('verdict')}")
    print("worse:", v.get("worse"), "| keep:", v.get("keep"))
    if a.json:
        Path(a.json).write_text(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
