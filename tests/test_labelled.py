"""Human-marked runs: exact import, labels kept apart, and appending to a loaded store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("zstandard")
pytest.importorskip("duckdb")

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from trace_db.bench import pool as pool_mod
from trace_db.bench.adapters import parquet_pool as pp
from trace_db.bench.sources import labelled as lb
from trace_db.otlp import attrs_index, from_any, iter_spans

TID = "ab" * 16


def _span(sid: str, kind: str | None, children: list[Any] | None = None, **kw: Any) -> dict[str, Any]:
    a = {"openinference.span.kind": kind} if kind else {}
    return {"timestamp": "2025-03-19T16:32:08.062589Z", "trace_id": TID, "span_id": sid, "parent_span_id": None,
            "span_name": f"n{sid}", "span_kind": "Internal", "span_attributes": {**a, **kw.pop("attrs", {})},
            "duration": "PT1M1.5S", "status_code": "Ok", "status_message": "", "events": [], "links": [],
            "logs": [{"annotations": [], "evaluations": [], "body": {}}], "child_spans": children or [], **kw}  # fmt: skip


def _trail() -> dict[str, Any]:
    llm = _span("c" * 16, "LLM", parent_span_id="a" * 16,
                attrs={"llm.model_name": "m", "llm.token_count.prompt": "12", "input.value": "q"})  # fmt: skip
    tool = _span("d" * 16, "TOOL", parent_span_id="a" * 16, status_code="Error", attrs={"tool.name": "search"})
    return {"trace_id": TID, "spans": [_span("a" * 16, None, [llm, tool, llm]), _span("e" * 16, "CHAIN")]}


def _ww() -> dict[str, Any]:
    h = [{"content": "task", "name": "Planner", "role": "assistant"}, {"content": "look", "name": "A", "role": "user"},
         {"content": "exitcode: 0", "name": "Computer_terminal", "role": "user"},
         {"content": "done", "name": "B", "role": "user"}]  # fmt: skip
    return {"question": "why?", "question_ID": "q1", "history": h, "is_correct": False, "ground_truth": "GT-SECRET",
            "mistake_agent": "B", "mistake_step": "3", "mistake_reason": "REASON-SECRET"}  # fmt: skip


def _raw(root: Path) -> Path:
    t = root / "PatronusAI__TRAIL"
    for d in ("GAIA", "processed_annotations_gaia"):
        (t / d).mkdir(parents=True)
    (t / "GAIA" / f"{TID}.json").write_text(json.dumps(_trail()))
    (t / "processed_annotations_gaia" / f"{TID}.json").write_text(
        '{"errors": [{"category": "Formatting Error", "location": "%s", "evidence": "q", "description": "DESC-SECRET",'
        ' "impact": "LOW"}, {"category": "X", "location": "nope", "description": "y"},], "scores": []}' % ("c" * 16)
    )
    w = root / "Kevin355__Who_and_When"
    w.mkdir()
    pq.write_table(pa.Table.from_pylist([_ww(), {**_ww(), "mistake_step": "9"}]), w / "Algorithm-Generated.parquet")
    for d in (t, w):
        (d / ".fetched.json").write_text("{}")
    return root


def test_trail_run_is_rebuilt_exactly_and_keeps_its_ids() -> None:
    doc = lb.trail_to_otlp(_trail(), source={"repo": "r", "revision": "v", "path": "p"})
    assert lb.otlp_to_trail(doc) == _trail()
    spans = [(s, {k: from_any(v) for k, v in attrs_index(s["attributes"]).items()}) for _r, _c, s in iter_spans(doc)]
    assert len({s["spanId"] for s, _a in spans}) == 5  # the repeated call gets its own id
    assert {"a" * 16, "c" * 16, "d" * 16, "e" * 16} <= {s["spanId"] for s, _a in spans}
    (call, a) = next(x for x in spans if x[0]["spanId"] == "c" * 16)
    assert a["gen_ai.usage.input_tokens"] == 12
    assert int(call["endTimeUnixNano"]) - int(call["startTimeUnixNano"]) == 61_500_000_000


def test_unknown_fields_stop_the_import() -> None:
    with pytest.raises(ValueError, match="unexpected"):
        lb.trail_to_otlp({**_trail(), "errors": []}, source={"repo": "r", "revision": "v", "path": "p"})
    with pytest.raises(ValueError, match="unexpected"):
        lb.ww_run({**_ww(), "new_label": 1})


def test_orchestrator_instruction_belongs_to_the_plan_before_it() -> None:
    roles = ["human", "Orchestrator (thought)", "Orchestrator (thought)", "Orchestrator (-> Web)", "Web"]
    assert lb.ww_calls([{"role": r, "content": ""} for r in roles]) == [[1], [2, 3], [4]]


def test_labels_stay_out_and_new_runs_append(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hf, raw = tmp_path / "hf" / "o__r", _raw(tmp_path / "labelled")
    hf.mkdir(parents=True)
    (hf / ".fetched.json").write_text(json.dumps({"repo": "o/r", "revision": "v"}))
    for i in range(5):
        msgs = [{"role": "user", "content": f"hi {i}"}, {"role": "assistant", "content": "yo"}]
        (hf / f"{i}.json").write_text(json.dumps({"messages": msgs}))
    monkeypatch.setattr(pool_mod, "RAW_HF", hf.parent)
    monkeypatch.setattr(pool_mod, "RAW_URL", tmp_path / "none")
    monkeypatch.setattr(pool_mod, "RAW_LABELLED", tmp_path / "none")
    pool, store = tmp_path / "pool", tmp_path / "store"
    for d in ("shards", "index", "coverage", "blobs"):
        (pool / d).mkdir(parents=True)

    def build() -> None:
        for t in pool_mod.plan(pool):
            pool_mod.run_task(t, pool)

    build()
    before = {t["id"] for t in pool_mod.plan(pool)}
    assert pp.load(pool, store, workers=1, min_free_gb=0)["plan"]["traces"] == 5
    files = {p: p.stat().st_mtime_ns for p in store.glob("date=*/*.parquet")}
    plan = json.loads((store / "plan.json").read_text())  # as written before the file list was kept
    (store / "plan.json").write_text(json.dumps({k: v for k, v in plan.items() if k != "index"}))

    monkeypatch.setattr(pool_mod, "RAW_LABELLED", raw)
    build()
    assert before < {t["id"] for t in pool_mod.plan(pool)}
    r = pp.load(pool, store, workers=1, min_free_gb=0)
    assert (r["plan"]["traces"], r["loaded_now"]["traces"], r["failed"]) == (8, 3, 0)
    assert {p: p.stat().st_mtime_ns for p in files} == files
    assert pp.load(pool, store, workers=1, min_free_gb=0)["loaded_now"] == {}

    out = tmp_path / "labels" / "failures.jsonl"
    info = lb.build_labels(raw, out)
    assert info["unusable"] == {"span not in run": 1, "step not in run": 1}
    labels = [json.loads(x) for x in out.read_text().splitlines()]
    con = duckdb.connect()
    rows = con.execute(
        f"SELECT trace_id, span_id, record, attributes::VARCHAR FROM '{store}/date=*/*.parquet'"
    ).fetchall()
    have = {(t, s) for t, s, _r, _a in rows}
    assert all((x["trace_id"], x["span_id"]) in have for x in labels if not x["problem"])
    text = json.dumps(rows) + "".join(p.read_text() for p in (pool / "index").iterdir())
    assert "SECRET" not in text and "mistake" not in text and "ground_truth" not in text
    assert out.read_text().count("SECRET") == 3
