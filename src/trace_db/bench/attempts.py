"""Repeated attempts of the Harness Leaderboard: how much of the difference between setups is luck?

Two attempts *disagree* when one passed and the other failed. Three pairings on the same task: the same setup, the
same model and effort with another harness, and the same harness with another model. Intervals are 95% bootstraps over
tasks.
``python -m trace_db.bench.attempts`` writes ``runs/v3-full/final/attempts.json``. Only counts leave this module.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from trace_db.bench.sources import leaderboard as lb

PAIRINGS = ("same_setup", "other_harness", "other_model")
Task = tuple[str, str]


def disagreements(rows: list[dict[str, str]]) -> dict[Task, np.ndarray]:
    """Per task, for every pairing: (pairs that disagree, pairs)."""
    by: dict[Task, dict[tuple[str, str, str], list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for r in rows:
        c = by[r["benchmark"], r["task"]][r["harness"], r["model"], r["effort"]]
        c[0] += 1
        c[1] += r["verdict"] == "pass"
    out = {}
    for task, setups in by.items():
        m = np.zeros((len(PAIRINGS), 2))
        cells = list(setups.items())
        for i, (a, (n, p)) in enumerate(cells):
            m[0] += (p * (n - p), n * (n - 1) / 2)
            for b, (k, q) in cells[i + 1 :]:
                where = 1 if a[1:] == b[1:] else 2 if a[0] == b[0] and a[1] != b[1] else None
                if where:
                    m[where] += (p * (k - q) + q * (n - p), n * k)
        out[task] = m
    return out


def ratios(rows: list[dict[str, str]], key: str) -> dict[Task, list[float]]:
    """Per task: log of (mean over failed attempts / mean over passed ones), for each setup that has both."""
    by: dict[tuple[str, ...], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r[key] and float(r[key]) > 0:
            by[tuple(r[k] for k in lb.SETUP)][r["verdict"]].append(float(r[key]))
    out: dict[Task, list[float]] = defaultdict(list)
    for setup, v in by.items():
        if len(v) == 2:
            out[setup[3], setup[4]].append(float(np.log(np.mean(v["fail"]) / np.mean(v["pass"]))))
    return out


def _ci(values: list[float]) -> dict[str, float]:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"lo": float(lo), "hi": float(hi)}


def analyse(rows: list[dict[str, str]], samples: int = 1000, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    m = np.stack(list(disagreements(rows).values()))
    total = m.sum(0)
    draws = m[rng.integers(len(m), size=(samples, len(m)))].sum(1)
    out: dict[str, Any] = {
        "attempts": len(rows), "passed": sum(r["verdict"] == "pass" for r in rows), "tasks": len(m),
        "harnesses": len({r["harness"] for r in rows}), "models": len({r["model"] for r in rows}), **lb.setups(rows),
        "disagree": {p: {"value": float(total[i, 0] / total[i, 1]), **_ci(list(draws[:, i, 0] / draws[:, i, 1]))}
                     for i, p in enumerate(PAIRINGS)},
        "failed_to_passed": {},
    }  # fmt: skip
    for key in ("calls", "tokens"):
        per = [np.array(v) for v in ratios(rows, key).values()]
        boot = [float(np.exp(np.median(np.concatenate([per[i] for i in rng.integers(len(per), size=len(per))]))))
                for _ in range(samples)]  # fmt: skip
        every = np.concatenate(per)
        out["failed_to_passed"][key] = {"value": float(np.exp(np.median(every))), **_ci(boot),
                                        "failed_larger": float((every > 0).mean()), "setups": len(every)}  # fmt: skip
    return out


if __name__ == "__main__":
    from trace_db.bench import paths

    result = analyse(lb.trials(paths.SHARED / "raw" / "leaderboard"))
    to = Path(paths.RUNS) / "v3-full" / "final" / "attempts.json"
    to.write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
