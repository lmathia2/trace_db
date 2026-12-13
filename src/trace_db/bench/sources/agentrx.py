"""AgentRx: failed runs in which people described every failure and named the root cause.

Two parts. The 29 tau-bench retail runs join the pool. The 58 Magentic-One runs are copies of Who&When's
hand-crafted ones, so they are not loaded again: their marks point at the Who&When run, after a check that
both have the same steps.

Runs and marks are in separate files. A run row may hold only the fields in ``RUN``, so a mark cannot enter.
Step numbers count from 1: the agent a mark names speaks at that step in 331 of 334 marks, and all 28
descriptions that mention a step number mention the marked one. A description that only repeats the failure
type is dropped; the mark stays.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from trace_db.bench.sources.trajectories import _hex, otlp_to_unit, unit_to_otlp

REPO = "microsoft/AgentRx"
TAU_RUNS, TAU_MARKS = "tau_retail_dataset.jsonl", "tau_retail.jsonl"
MAG_RUNS, MAG_MARKS = "magentic_dataset.jsonl", "magentic_one.jsonl"
RUN = {"trajectory_id", "instruction", "steps"}
MARK = {"failure_id", "step_number", "step_reason", "failure_category", "category_reason", "failed_agent"}
_CATEGORY = {"instruction adherence failure": "instruction/plan adherence failure"}  # one type, two names


def rows(path: Path) -> list[dict[str, Any]]:
    """Rows of a JSONL file. Split on newlines only: texts may hold other line separators."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def run_of(row: dict[str, Any]) -> dict[str, Any]:
    """The run with a flat step list. Every step has one part, and both are numbered from 1; a row that
    differs, or has any other field, stops the import."""
    if set(row) != RUN:
        raise ValueError(f"unexpected fields {sorted(set(row) ^ RUN)}")
    steps = []
    for i, s in enumerate(row["steps"], 1):
        (part,) = s["substeps"]
        if set(s) != {"index", "substeps"} or set(part) != {"sub_index", "role", "content"}:
            raise ValueError(f"unexpected fields in step {i}")
        if (s["index"], part["sub_index"]) != (i, 1):
            raise ValueError(f"step {i} is numbered {s['index']}.{part['sub_index']}")
        steps.append({"role": part["role"], "content": part["content"]})
    return {**row, "steps": steps}


def row_of(run: dict[str, Any]) -> dict[str, Any]:
    """Inverse of ``run_of``."""
    return {**run, "steps": [{"index": i, "substeps": [{"sub_index": 1, **s}]} for i, s in enumerate(run["steps"], 1)]}


def to_otlp(row: dict[str, Any], *, source: dict[str, str]) -> dict[str, Any]:
    doc = unit_to_otlp(run_of(row), source=source, fmt="trajectory")
    if doc is None:
        raise ValueError("no steps")
    return doc


def from_otlp(doc: dict[str, Any]) -> dict[str, Any]:
    """The source row, rebuilt."""
    return row_of(otlp_to_unit(doc))


def _marks(row: dict[str, Any], trace: str | None, steps: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    for f in row["failures"]:
        if set(f) != MARK:
            raise ValueError(f"unexpected mark fields {sorted(set(f) ^ MARK)}")
        i = int(f["step_number"]) - 1
        inside = trace is not None and 0 <= i < len(steps)
        problem = None
        if trace is None:
            problem = "no identical Who&When run"
        elif not inside:
            problem = "step not in run"
        elif f["failed_agent"].lower() not in steps[i]["role"].lower():
            problem = "another agent speaks at that step"
        cat, reason = f["failure_category"].strip().lower(), f["step_reason"].strip()
        root = f["failure_id"] == row["root_cause_failure_id"]
        yield {"trace_id": trace, "span_id": _hex(str(trace), "step", str(i), n=16) if inside else None,
               "step": i if inside else None, "category": _CATEGORY.get(cat, cat), "impact": None,
               "reason": None if reason.lower() in ("", cat) else reason, "evidence": None, "agent": f["failed_agent"],
               "kind": "root_cause" if root else "error", "problem": problem, "source_step": f["step_number"],
               "category_reason": f["category_reason"],
               "root_cause_reason": row["root_cause_reason"] if root else None,
               "run_summary": row["failure_summary"]}  # fmt: skip


def labels(root: Path, revision: str, known: dict[str, tuple[str, dict[str, Any]]]) -> Iterator[dict[str, Any]]:
    """Every mark, in the layout of ``data/labels/failures.jsonl``. ``known``: the Who&When hand-crafted
    runs by question id, as (trace id, run)."""
    tau = {r["trajectory_id"]: (i, run_of(r)["steps"]) for i, r in enumerate(rows(root / TAU_RUNS))}
    for m in rows(root / TAU_MARKS):
        unit, steps = tau["tau_retail_" + m["trajectory_id"]]
        yield from _marks(m, _hex(REPO, revision, TAU_RUNS, str(unit), n=32), steps)
    mag = {r["trajectory_id"]: run_of(r)["steps"] for r in rows(root / MAG_RUNS)}
    for m in rows(root / MAG_MARKS):
        steps = mag[m["trajectory_id"]]
        trace, twin = known.get(m["trajectory_id"], ("", {"history": []}))
        same = [(s["role"], s["content"]) for s in twin["history"]] == [(s["role"], s["content"]) for s in steps]
        yield from _marks(m, trace if same else None, steps)
