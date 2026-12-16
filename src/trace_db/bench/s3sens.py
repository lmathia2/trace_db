"""S3-model sensitivity study: do the ranking of designs and the set of slow queries hold under other S3 models?

Every result so far uses one simulated S3 (instrument ``s3-v5``). Here a baseline design and a final design are each
measured on a fixed query subset under several models (``s3local.override_model``; each experiment carries its model
and the instrument ``s3-v5/<label>``, so ``ledger.same_instrument`` refuses to compare across models).

The subset rule was written before any run: every query of the classes in ``ALL_CLASSES`` plus ``PER_CLASS`` queries
(seeded sample of the sorted qids, seed ``SEED/<class>``) of each other class. Designs:

- ``base``: the X0033 spec (indexed reader, ``s3://traces/full``) on the reader code of X0033 (commit b0dd979), run from
  a checkout whose ``parquet_indexed.py`` is that of b0dd979;
- ``final``: the X0043 spec (unnested reader, prewarm) on the current code.

    python -m trace_db.bench.s3sens plan|all|one ID|report
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from trace_db.bench import ledger, paths, s3local

ALL_CLASSES = ("Q4_text_search", "Q6_cohort", "Q8_exact", "Q10_sequence", "Q12_structure", "Q13_conjunction",
               "Q16_pattern", "Q17_trend")  # fmt: skip
PER_CLASS = 10
SEED = "s3sens-v1"
REPS = 2
OUT = paths.RUNS / "s3sens"
WORKTREES = {
    "final": Path("/Users/mathiasl/src/trace_db-worktrees/s3sens"),
    "base": Path("/Users/mathiasl/src/trace_db-worktrees/s3sens-base"),
}
PYTHON = "/Users/mathiasl/src/trace_db-worktrees/report-v3/.venv/bin/python"

# model points: label -> override of the s3-v5 model (None: the reference itself, on the same subset)
POINTS: dict[str, dict[str, Any] | None] = {
    "ref": None,
    "lat10": {"label": "lat10", "first_byte_ms": 10},
    "lat60": {"label": "lat60", "first_byte_ms": 60},
    "tail": {"label": "tail", "first_byte_ms": 30, "tail_p99_ms": 250, "tail_seed": 1},
    "bw1": {"label": "bw1", "total_mb_s": 1000},
    "conn45": {"label": "conn45", "conn_mb_s": 45},
    "rate3k": {"label": "rate3k", "gets_per_s": 3500},
}
IDS = {(p, d): f"X{61 + 2 * i + j:04d}" for i, p in enumerate(POINTS) for j, d in enumerate(("base", "final"))}


def subset() -> list[str]:
    """The fixed query subset (qids), by the rule in the module docstring."""
    from trace_db.bench import suite

    by: dict[str, list[str]] = {}
    for q in suite.queries():
        by.setdefault(q["class"], []).append(q["qid"])
    out: list[str] = []
    for c, ids in sorted(by.items()):
        ids = sorted(ids)
        out += ids if c in ALL_CLASSES else random.Random(f"{SEED}/{c}").sample(ids, min(PER_CLASS, len(ids)))
    return sorted(out)


def spec(design: str) -> dict[str, Any]:
    """Spec, store_gb and index_gb of the design's queue entry: X0033 for base, X0043 for final."""
    e = next(x for x in ledger.queue() if x["id"] == ("X0033" if design == "base" else "X0043"))
    return {**e["spec"], "store_gb": e["store_gb"], "index_gb": e["index_gb"]}


def one(exp_id: str) -> None:
    """Run one experiment of the grid (resumes when its folder exists), in the current checkout."""
    from trace_db.bench import suite

    (point, design) = next(k for k, v in IDS.items() if v == exp_id)
    model = POINTS[point]
    sp = spec(design)
    qids = subset()
    if not (ledger.ROOT / exp_id / "experiment.json").exists():
        tag = s3local.override_tag(model) if model else s3local.INSTRUMENT
        ledger.start(
            f"S3 sensitivity {point}: {design} design on the fixed subset",
            f"Does the {design} design behave the same on {tag}?",
            {"main": sp},
            queries=suite.QUERIES,
            exp_id=exp_id,
            total=REPS * len(qids),
            command=[sys.executable, "-m", "trace_db.bench.s3sens", "one", exp_id],
            s3_model=model,
        )
    exp = ledger.load(exp_id)
    (ledger.ROOT / exp_id / "run.json").write_text(json.dumps({"pid": os.getpid(), "port": 8400, "at": time.time()}))
    suite.run(exp_id, {k: v for k, v in sp.items() if k not in ("store_gb", "index_gb")}, reps=REPS, only=qids)
    ledger.score(exp)
    info = {"point": point, "design": design, "subset": len(qids)}
    exp._write_meta(exp.meta | {"status": "done", "finished": ledger._now(), "sensitivity": info})


def all_runs() -> None:
    """Every experiment, one at a time, each from the checkout of its design."""
    for point in POINTS:
        for design in ("base", "final"):
            exp_id = IDS[(point, design)]
            done = ledger.ROOT / exp_id / "experiment.json"
            if done.exists() and ledger.load(exp_id).meta.get("status") == "done":
                continue
            env = {**os.environ, "PYTHONPATH": "src"}
            subprocess.run([PYTHON, "-m", "trace_db.bench.s3sens", "one", exp_id], cwd=WORKTREES[design], env=env,
                           check=True)  # fmt: skip


def _slow(exp: ledger.Experiment) -> tuple[set[str], dict[str, float]]:
    pq = ledger.per_query(ledger.dedupe(ledger.effective_rows(exp, "main")))
    t = {q: float(v["s"]) for q, v in pq.items()}
    return {q for q, s in t.items() if s > ledger.SLOW_S}, t


def report() -> dict[str, Any]:
    """Per model point: final / baseline ratios with intervals, slow queries per design, GB read and requests, and
    whether the decision and the slow set differ from the reference point. Written to ``runs/s3sens/report.json``."""
    out: dict[str, Any] = {"subset": len(subset()), "reps": REPS, "points": {}}
    ref_slow: dict[str, set[str]] = {}
    ref_better = False
    for point, model in POINTS.items():
        b, f = ledger.load(IDS[(point, "base")]), ledger.load(IDS[(point, "final")])
        ledger.same_instrument(b, f)
        cb = json.loads((b.dir / "scorecard.json").read_text())["arms"]["main"]
        cf = json.loads((f.dir / "scorecard.json").read_text())["arms"]["main"]
        cmp = ledger.compare(ledger.effective_rows(b, "main"), ledger.effective_rows(f, "main"), cb, cf)
        sb, tb = _slow(b)
        sf, tf = _slow(f)
        m = cmp["metrics"]
        keys = ("time_all", "time_lookup", "time_scan", "p50_time", "p95_time", "over5", "gb_read", "requests")
        row: dict[str, Any] = {
            "instrument": ledger.instrument_of(b.meta),
            "model": s3local.override_model(model),
            "experiments": {"base": b.id, "final": f.id},
            "paired": cmp["paired"],
            "ratios": {k: [m[k]["value"], m[k]["lo"], m[k]["hi"], m[k]["verdict"]] for k in keys if k in m},
            "final_better": cmp["keep"],
            "slow": {"base": sorted(sb), "final": sorted(sf)},
            "median_s": {"base": cb["median_s"], "final": cf["median_s"]},
            "p95_s": {"base": cb["p95_s"], "final": cf["p95_s"]},
            "gb_read": {"base": cb["gb_read_total"], "final": cf["gb_read_total"]},
            "requests": {"base": cb["requests_total"], "final": cf["requests_total"]},
            "right": {"base": [cb["right"], cb["queries"]], "final": [cf["right"], cf["queries"]]},
            "errors": {"base": cb["errors"], "final": cf["errors"]},
            "times": {"base": tb, "final": tf},
        }
        if point == "ref":
            ref_slow = {"base": sb, "final": sf}
            ref_better = cmp["keep"]
        else:
            row["decision_same_as_ref"] = cmp["keep"] == ref_better
            row["slow_vs_ref"] = {
                d: {"added": sorted(s - ref_slow[d]), "removed": sorted(ref_slow[d] - s)}
                for d, s in (("base", sb), ("final", sf))
            }
        out["points"][point] = row
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    if cmd == "plan":
        qs = subset()
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "subset.json").write_text(json.dumps(qs))
        print(len(qs), "queries;", {f"{p}/{d}": i for (p, d), i in IDS.items()})
    elif cmd == "all":
        all_runs()
    elif cmd == "one":
        one(sys.argv[2])
    elif cmd == "report":
        report()


if __name__ == "__main__":
    main()
