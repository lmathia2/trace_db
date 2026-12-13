"""Failure search: the one-pass ranking equals SQL and a plain sort, and the metrics are exact."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from trace_db.bench import failure_search as fs

pytestmark = pytest.mark.engines
pytest.importorskip("polars")
duckdb = pytest.importorskip("duckdb")


def _mark(trace: str, span: str, reason: str | None, problem: str | None = None) -> dict[str, Any]:
    return {"source": "S", "trace_id": trace, "span_id": span, "reason": reason, "problem": problem}


def test_questions_group_equal_descriptions_and_drop_unusable_marks() -> None:
    marks = [_mark("a", "1", "Wrong tool "), _mark("b", "2", "Wrong tool"), _mark("a", "3", None),
             _mark("a", "4", "Other"), _mark("a", "5", "Gone", "span not in run")]  # fmt: skip
    qs = fs.questions(marks)
    assert [(q["text"], q["gold"]) for q in qs] == [("Other", [["a", "4"]]), ("Wrong tool", [["a", "1"], ["b", "2"]])]


def test_kind() -> None:
    step = "I will now open the third page of the report, then stop."
    assert fs.kind("The agent said it will open the third page of the report twice", [step]) == "quote"
    assert fs.kind("The code is incorrect.", [step]) == "vague"
    assert fs.kind("The agent never checked whether the number it had copied was right", [step]) == "described"


def test_found_spreads_ties_evenly() -> None:
    assert fs.found(0, 1, 10) == 1.0 and fs.found(9, 1, 10) == 1.0 and fs.found(10, 1, 10) == 0.0
    assert fs.found(5, 10, 10) == 0.5


def test_metrics_are_means_over_questions() -> None:
    qs = [{"qid": "a"}, {"qid": "b"}]
    golds = [{"qid": "a", "score": 1.0, "pool_above": 0, "pool_equal": 1, "run_steps": 5},
             {"qid": "a", "score": 1.0, "pool_above": 50, "pool_equal": 1, "run_steps": 5},
             {"qid": "b", "score": 0.0, "pool_above": 0, "pool_equal": 0, "run_steps": 5}]  # fmt: skip
    m = fs.metrics(qs, golds, "pool")
    assert m["recall@10"]["mean"] == 0.25 and m["mrr"] == 0.5


def test_scan_agrees_with_sql_and_plain_ranking(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = random.Random(1)
    vocab = ["Parser", "timeout", "yearbook", "Ärger", "button", "page", "search", "file", "İx"]
    store = tmp_path / "store"
    rows = []
    for f in range(4):
        part = [{"trace_id": f"t{f}{i // 6}", "span_id": f"s{i}",
                 "record": " ".join(rng.choices(vocab, k=rng.randint(1, 30))) if rng.random() > 0.2 else None,
                 "gen_ai_tool_call_result": rng.choice([None, "timeout timeout"]),
                 "status_message": None} for i in range(60)]  # fmt: skip
        d = store / f"date=2026-01-0{f + 1}"
        d.mkdir(parents=True)
        pq.write_table(pa.Table.from_pylist(part), d / "part-00000.parquet", row_group_size=25)
        rows += part
    texts = {(r["trace_id"], r["span_id"]): r for r in rows if r["record"]}
    (a, b) = sorted(texts)[5], sorted(texts)[77]
    labels = tmp_path / "labels.jsonl"
    marks = [_mark(*a, "the parser hit a timeout on the yearbook page"), _mark(*b, "button search failed badly")]
    labels.write_text("\n".join(json.dumps(m) for m in marks))
    out = fs.run(store, labels, tmp_path / "runs", workers=2, min_free_gb=0, sample_every=1)
    model, golds, top = (json.loads((out / f"{n}.json").read_text()) for n in ("model", "golds", "top"))
    files = [str(p) for p in store.glob("date=*/*.parquet")]
    for g in golds:
        sql, params = fs.top_sql(model, g["qid"])
        got = duckdb.connect().execute(sql, {**params, "files": files}).fetchall()
        assert [round(r[2], 6) for r in got] == [round(r[0], 6) for r in top[g["qid"]]]
        every = duckdb.connect().execute(sql.replace(f"LIMIT {fs.TOP}", ""), {**params, "files": files}).fetchall()
        mine = next(r[2] for r in every if (r[0], r[1]) == (g["trace_id"], g["span_id"]))
        assert g["pool_above"] == sum(r[2] > mine + 1e-7 for r in every)
        assert g["pool_equal"] == sum(abs(r[2] - mine) <= 1e-7 for r in every)
        run = [r[2] for r in every if r[0] == g["trace_id"]]
        assert g["run_above"] == sum(x > mine + 1e-7 for x in run)
