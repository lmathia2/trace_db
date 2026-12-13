"""AgentRx: runs rebuild exactly, marks stay out, and Magentic-One marks land on the identical Who&When run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trace_db.bench import pool as pool_mod
from trace_db.bench.sources import agentrx as ax
from trace_db.bench.sources import labelled as lb
from trace_db.bench.sources import trajectories as tj

pytestmark = pytest.mark.engines
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
zstandard = pytest.importorskip("zstandard")

TAU = [("system", "policy"), ("user", "hi"), ("assistant", "one two"), ("tool", "{}"), ("assistant", "bye")]
MAG = [("human", "q"), ("Orchestrator (thought)", "plan"), ("WebSurfer", "clicked")]


def _row(tid: str, steps: list[tuple[str, str]]) -> dict[str, Any]:
    return {"trajectory_id": tid, "instruction": "task",
            "steps": [{"index": i, "substeps": [{"sub_index": 1, "role": r, "content": c}]}
                      for i, (r, c) in enumerate(steps, 1)]}  # fmt: skip


def _mark(tid: str, *fails: tuple[int, str]) -> dict[str, Any]:
    fs = [{"failure_id": str(i), "step_number": n, "step_reason": f"REASON-SECRET {n}", "failed_agent": a,
           "failure_category": "Instruction Adherence Failure", "category_reason": "WHY-SECRET"}
          for i, (n, a) in enumerate(fails, 1)]  # fmt: skip
    if len(fs) > 1:
        fs[1]["step_reason"] = "Instruction Adherence Failure "
    return {"trajectory_id": tid, "failure_summary": "SUM-SECRET", "failures": fs, "num_failures": len(fs),
            "root_cause": {}, "root_cause_failure_id": "1", "root_cause_reason": "ROOT-SECRET"}  # fmt: skip


def _raw(root: Path) -> Path:
    d = root / "microsoft__AgentRx"
    d.mkdir(parents=True)
    files = {
        ax.TAU_RUNS: [_row("tau_retail_7", TAU[:3]), _row("tau_retail_2", TAU)],
        ax.TAU_MARKS: [_mark("2", (5, "Assistant"), (4, "Assistant"), (9, "Assistant"))],
        ax.MAG_RUNS: [_row("same", MAG), _row("changed", MAG)],
        ax.MAG_MARKS: [_mark("same", (3, "Websurfer")), _mark("changed", (3, "WebSurfer"))],
    }
    for name, rows in files.items():
        (d / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (d / ".fetched.json").write_text("{}")
    w = root / "Kevin355__Who_and_When"
    w.mkdir()
    base = {
        "question": "q",
        "is_correct": False,
        "mistake_agent": "WebSurfer",
        "mistake_step": "2",
        "mistake_reason": "r",
    }
    hist = [{"role": r, "content": c} for r, c in MAG]
    other = [*hist[:2], {"role": "WebSurfer", "content": "typed"}]
    runs = [{**base, "question_ID": "changed", "history": other}, {**base, "question_ID": "same", "history": hist}]
    pq.write_table(pa.Table.from_pylist(runs), w / "Hand-Crafted.parquet")
    return root


def test_unknown_fields_and_numbering_stop_the_import() -> None:
    row = _row("a", TAU)
    assert ax.row_of(ax.run_of(row)) == row
    with pytest.raises(ValueError, match="unexpected"):
        ax.run_of({**row, "failures": []})
    with pytest.raises(ValueError, match="numbered"):
        ax.run_of({**row, "steps": row["steps"][1:]})
    row["steps"][0]["substeps"][0]["note"] = "x"
    with pytest.raises(ValueError, match="unexpected"):
        ax.run_of(row)


def test_pool_holds_the_tau_runs_only_and_marks_join(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _raw(tmp_path / "labelled")
    (tmp_path / "none").mkdir()
    monkeypatch.setattr(pool_mod, "RAW_HF", tmp_path / "none")
    monkeypatch.setattr(pool_mod, "RAW_URL", tmp_path / "none")
    monkeypatch.setattr(pool_mod, "RAW_LABELLED", raw)
    pool = tmp_path / "pool"
    for x in ("shards", "index", "coverage", "blobs"):
        (pool / x).mkdir(parents=True)
    (task,) = pool_mod.plan(pool, "AgentRx")
    done = pool_mod.run_task(task, pool)
    assert (done["units"], done["converted"], done["rt_fail"]) == (2, 2, 0)
    index = [json.loads(x) for x in (pool / "index" / f"{task['id']}.jsonl").read_text().splitlines()]
    data = (pool / index[0]["file"]).read_bytes()
    text = "".join(zstandard.decompress(data[r["offset"] : r["offset"] + r["length"]]).decode() for r in index)
    assert "SECRET" not in text and "failure" not in text

    out = tmp_path / "failures.jsonl"
    lb.build_labels(raw, out)
    everything = [json.loads(x) for x in out.read_text().splitlines()]
    marks = [m for m in everything if m["source"] == ax.REPO]
    assert [m["problem"] for m in marks] == [
        None,
        "another agent speaks at that step",
        "step not in run",
        None,
        "no identical Who&When run",
    ]
    tau, mag = marks[0], marks[3]
    assert (marks[1]["reason"], marks[1]["category"]) == (None, tau["category"])  # it only names the type
    second = next(r["trace_id"] for r in index if r["unit"] == 1)
    assert (tau["trace_id"], tau["step"], tau["kind"]) == (second, 4, "root_cause")
    assert tau["span_id"] == tj._hex(second, "step", "4", n=16) and tau["span_id"] in text
    assert tau["category"] == "instruction/plan adherence failure"
    (twin,) = (m for m in everything if m["source"] != ax.REPO and m["trace_id"] == mag["trace_id"])
    assert (mag["span_id"], mag["step"]) == (twin["span_id"], twin["step"])
