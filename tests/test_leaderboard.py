"""Harness Leaderboard attempts: exact conversion, one call per agent step, and no verdict inside a run."""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import pytest

from trace_db.bench.sources import leaderboard as lb
from trace_db.bench.sources.trajectories import otlp_to_unit
from trace_db.otlp import attrs_index, from_any, iter_spans

ROW = {"harness": "h", "model": "m/x", "effort": "low", "benchmark": "b", "task": "t", "attempt": "1",
       "verdict": "pass", "verdict_reason": "reward", "reward": "1.0", "harness_version": "2",
       "trial_path": "runs/r/b/t__1/"}  # fmt: skip
UNIT = {"schema_version": "ATIF-v1.7", "agent": {"name": "h", "model_name": "m/x"}, "steps": [
    {"step_id": 1, "source": "user", "message": "do it"},
    {"step_id": 2, "source": "agent", "message": "", "llm_call_count": 1, "metrics": {"prompt_tokens": 7},
     "tool_calls": [{"tool_call_id": "c", "function_name": "ls", "arguments": {}}],
     "observation": {"results": [{"source_call_id": "c", "content": "a\nb"}]}},
    {"step_id": 3, "source": "agent", "message": "compacted", "llm_call_count": 0},
    {"step_id": 4, "source": "agent", "message": "done"}]}  # fmt: skip


def _root(tmp: Path, rows: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch) -> Path:
    buf = io.StringIO()
    w = csv.DictWriter(buf, list(ROW))
    w.writeheader()
    w.writerows(rows)
    data = gzip.compress(buf.getvalue().encode(), mtime=0)
    (tmp / "trials.csv.gz").write_bytes(data)
    monkeypatch.setattr(lb, "TRIALS_SHA256", hashlib.sha256(data).hexdigest())
    for r in rows:
        if ".." not in r["trial_path"]:
            p = lb.local(tmp, r)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(UNIT))
    return tmp


def test_conversion_is_exact_and_holds_no_verdict() -> None:
    doc = lb.to_otlp(UNIT, ROW)
    assert otlp_to_unit(doc) == UNIT
    spans = [s for _r, _c, s in iter_spans(doc)]
    assert sum(s["name"].startswith("chat") for s in spans) == 2  # not the step without a model call
    root = next(s for s in spans if s["name"] == "trajectory")
    a = {k: from_any(v) for k, v in attrs_index(root["attributes"]).items()}
    assert a["trace_db.task_id"] == "b/t" and a["trace_db.setup.harness"] == "h"
    assert {s["traceId"] for s in spans} == {lb.trace_id(ROW)}
    flipped = {**ROW, "verdict": "fail", "verdict_reason": "invalid_rule", "reward": "0.0"}
    assert lb.to_otlp(UNIT, flipped) == doc


def test_outcomes_and_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [ROW, {**ROW, "attempt": "2", "verdict": "fail", "trial_path": "runs/r/b/t__2/"},
            {**ROW, "attempt": "", "verdict": "infra-excluded", "trial_path": "runs/r/b/t__3/"}]  # fmt: skip
    root = _root(tmp_path, rows, monkeypatch)
    out = tmp_path / "labels" / "outcomes.jsonl"
    assert lb.write_outcomes(root, out) == {"outcomes": {"pass": 1, "fail": 1}, "setups": 1, "mixed": 1,
                                            "attempts_in_mixed": 2}  # fmt: skip
    assert [json.loads(x)["trace_id"] for x in out.read_text().splitlines()] == [lb.trace_id(r) for r in rows[:2]]
    assert [len(t["files"]) for t in lb.tasks(root, files=1)] == [1, 1]


def test_refuses_another_release_and_paths_outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = _root(tmp_path, [ROW], monkeypatch)
    with pytest.raises(ValueError, match="outside"):
        lb.local(root, {**ROW, "trial_path": "../../x/"})
    (root / "trials.csv.gz").write_bytes(b"other")
    with pytest.raises(ValueError, match="pinned"):
        lb.trials(root)


def test_disagreement_by_pairing() -> None:
    from trace_db.bench import attempts

    def two(harness: str, model: str, *verdicts: str) -> list[dict[str, str]]:
        return [{**ROW, "harness": harness, "model": model, "verdict": v, "calls": "4"} for v in verdicts]

    rows = two("a", "m", "pass", "fail") + two("b", "m", "pass", "pass") + two("a", "n", "fail", "fail")
    (m,) = attempts.disagreements(rows).values()
    assert m.tolist() == [[1, 3], [2, 4], [2, 4]]  # b/m against a/n shares neither harness nor model
    assert {k: len(v) for k, v in attempts.ratios(rows, "calls").items()} == {("b", "t"): 1}
