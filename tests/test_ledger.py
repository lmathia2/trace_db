import json
import random
from pathlib import Path

import pytest

from trace_db.bench import dashboard, ledger, s3local


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(ledger, "ROOT", tmp_path / "experiments")
    return tmp_path


def _suite(arm: ledger.Arm, scan_s: float, mb: float, *, seed: int = 1, fail: str | None = None) -> None:
    """20 look-ups (0.1 s) and 20 text searches (``scan_s``), 3 repetitions with 5% noise."""
    rnd = random.Random(seed)
    for rep in range(3):
        for i in range(40):
            qid, cls = (f"Q1-{i}", "Q1_trace_open") if i < 20 else (f"Q4-{i}", "Q4_text_search")
            s: float | None = (0.1 if i < 20 else scan_s * (1 + i / 40)) * rnd.uniform(0.95, 1.05)
            if qid == fail and rep == 0:
                s = None
            arm.query({"qid": qid, "class": cls, "rep": rep, "s": s, "s_first": s, "right": s is not None,
                       "error": None if s is not None else "too_big", "requests": 10 if i < 20 else 100,
                       "mb": 1.0 if i < 20 else mb})  # fmt: skip
    arm.event("job", peak_gb=3.5)


def test_scorecard_compare_decide_board(root: Path) -> None:
    a = ledger.start("base", "q", {"main": {"store_gb": 182.4, "index_gb": 60.0}}, exp_id="X0001", total=120)
    _suite(a.arm("main"), 6.0, 100.0)
    ledger.score(a)
    assert ledger.decide("X0001")["status"] == "KEEP"
    c = a.arm("main")
    card = json.loads((a.dir / "scorecard.json").read_text())["arms"]["main"]
    assert card["right"] == 40 and card["over5_median"] == 20 and card["peak_gb"] == 3.5

    # faster scans, less read, smaller store: better on most metrics, nothing worse -> KEEP
    b = ledger.start("b", "q", {"main": {"store_gb": 127.0, "index_gb": 41.0}}, parent="X0001", exp_id="X0002")
    _suite(b.arm("main"), 2.0, 50.0, seed=2)
    card_b = ledger.score(b)
    v = card_b["vs_parent"]["main"]
    assert v["metrics"]["time_scan"]["verdict"] == "better" and v["metrics"]["time_lookup"]["verdict"] == "same"
    assert v["keep"] and not v["worse"]
    d = ledger.decide("X0002")
    assert d["status"] == "KEEP" and "better on" in d["why"] and ledger.best() == "X0002"

    # only the store is smaller, scans 30% slower -> DISCARD (a class is significantly worse)
    x = ledger.start("x", "q", {"main": {"store_gb": 100.0, "index_gb": 41.0}}, parent="X0002", exp_id="X0003")
    _suite(x.arm("main"), 2.6, 50.0, seed=3)
    ledger.score(x)
    d = ledger.decide("X0003")
    assert d["status"] == "DISCARD" and "worse" in d["why"] and ledger.best() == "X0002"

    # store 10% bigger, scans 3x faster: the growth is bought with time, and the time win is decisive -> KEEP
    z = ledger.start("z", "q", {"main": {"store_gb": 140.0, "index_gb": 55.0}}, parent="X0002", exp_id="X0005")
    _suite(z.arm("main"), 0.67, 20.0, seed=5)
    ledger.score(z)
    d = ledger.decide("X0005")
    assert d["status"] == "KEEP" and "traded: store +10%" in d["why"] and "decisive" in d["why"], d
    (ledger.ROOT / "best.json").write_text(json.dumps({"id": "X0002"}))

    # a failed query -> CRASH
    y = ledger.start("y", "q", {"main": {}}, parent="X0002", exp_id="X0004")
    _suite(y.arm("main"), 1.0, 10.0, fail="Q4-30")
    ledger.score(y)
    assert ledger.decide("X0004")["status"] == "CRASH"

    assert ledger.pareto()["Q4_text_search"]["id"] == "X0005"
    (ledger.ROOT / "queue.json").write_text(
        json.dumps([{"id": "X0005", "title": "t", "question": "?", "status": "running"}])
    )
    assert [e["id"] for e in ledger.stale()] == ["X0005"]  # no run.json: its process is gone
    assert "X0002" in ledger.board(root / "b.md").read_text()
    dashboard.write()
    rows = json.loads((ledger.ROOT / "scorecards.json").read_text())["rows"]
    assert {r["key"] for r in rows} >= {"X0001/main", "X0002/main"}
    assert next(r for r in rows if r["id"] == "X0002")["vs_time_scan"].endswith("+")
    assert "Infinity" not in (ledger.ROOT / "X0004" / "scorecard.json").read_text()
    assert len(c.rows()) == 120


def test_torn_line_is_skipped_and_next_row_starts_fresh(root: Path) -> None:
    a = ledger.start("t", "q", {"main": {}}, exp_id="X0001")
    arm = a.arm("main")
    arm.query({"qid": "Q1-0", "class": "Q1_trace_open", "rep": 0, "s": 0.1, "s_first": 0.1, "right": True})
    with (arm.dir / "queries.jsonl").open("a") as f:
        f.write('{"qid": "Q1-1", "cla')  # process stopped mid-write
    arm.query({"qid": "Q1-2", "class": "Q1_trace_open", "rep": 0, "s": 0.1, "s_first": 0.1, "right": True})
    assert [r["qid"] for r in arm.rows()] == ["Q1-0", "Q1-2"]


def test_transient_rows_are_replaced_and_enough(root: Path) -> None:
    a = ledger.start("a", "q", {"main": {}}, exp_id="X0001")
    arm = a.arm("main")
    arm.query({"qid": "Q6-1", "class": "Q6_cohort", "rep": 3, "s": 30.0, "s_first": 30.0, "right": False,
               "error": "IOException: IO Error: Timeout was reached error for HTTP GET"})  # fmt: skip
    assert ledger.transient(arm.rows()[0])
    arm.query({"qid": "Q6-1", "class": "Q6_cohort", "rep": 3, "s": 1.0, "s_first": 1.0, "right": True, "error": None})
    assert ledger.per_query(arm.rows())["Q6-1"]["right"]
    assert ledger.enough("X0001")  # nothing to compare with yet
    arm.query(
        {
            "qid": "Q6-1",
            "class": "Q6_cohort",
            "rep": 4,
            "s": 9.0,
            "s_first": 9.0,
            "right": False,
            "error": "Timeout was reached",
        }
    )
    assert ledger.per_query(arm.rows())["Q6-1"]["right"]  # transient, never run again: left out


def test_store_25pc_smaller_is_kept_despite_slower_time(root: Path) -> None:
    a = ledger.start("a", "q", {"main": {"store_gb": 182.4, "index_gb": 60.6}}, exp_id="X0001")
    _suite(a.arm("main"), 2.0, 100.0)
    ledger.score(a)
    ledger.decide("X0001")
    b = ledger.start("b", "q", {"main": {"store_gb": 127.0, "index_gb": 41.3}}, parent="X0001", exp_id="X0002")
    _suite(b.arm("main"), 2.4, 90.0, seed=2)  # searches 20% slower, still under 5 s
    ledger.score(b)
    d = ledger.decide("X0002")
    assert d["status"] == "KEEP" and "store_gb" in d["why"] and "accepted" in d["why"], d


def test_class_slower_by_under_10ms_is_not_a_regression() -> None:
    def rows(q4: float, q1: float) -> list[dict[str, object]]:
        out: list[dict[str, object]] = []
        for rep in range(3):
            for i in range(40):  # 10 tiny filter queries, 30 text searches
                qid, cls, s = (f"Q3-{i}", "Q3_filter", q1) if i < 10 else (f"Q4-{i}", "Q4_text_search", q4)
                out.append({"qid": qid, "class": cls, "rep": rep, "s": s * (1 + rep / 100), "s_first": s * (1 + rep / 100), "right": True,
                            "requests": 10, "mb": 1.0})  # fmt: skip
        return out

    card = {"store_gb": 100.0, "index_gb": 10.0, "peak_gb": 5.0}
    v = ledger.compare(rows(2.0, 0.004), rows(1.0, 0.008), card, card)  # Q3 doubles, but by 4 ms
    assert v["classes"]["Q3_filter"]["verdict"] == "minor" and v["keep"], v["worse"]
    v = ledger.compare(rows(2.0, 0.04), rows(1.0, 0.08), card, card)  # Q3 doubles by 40 ms: a regression
    assert v["classes"]["Q3_filter"]["verdict"] == "worse" and not v["keep"]


def test_instrument_versions_do_not_compare(root: Path) -> None:
    a = ledger.start("old", "q", {"main": {"store_gb": 1.0, "index_gb": 1.0}}, exp_id="X0001", total=120)
    _suite(a.arm("main"), 6.0, 100.0)
    ledger.score(a)
    meta = a.meta
    meta.pop("instrument")
    meta.pop("instrument_model")  # an experiment from before the field existed
    a._write_meta(meta)
    assert ledger.instrument_of(ledger.load("X0001").meta) == "s3-v4"
    assert ledger.decide("X0001")["status"] == "KEEP"
    b = ledger.start("new", "q", {"main": {"store_gb": 1.0, "index_gb": 1.0}}, exp_id="X0002", total=120)
    assert b.meta["instrument"] == s3local.INSTRUMENT and b.meta["instrument_model"]["total_mb_s"] > 0
    _suite(b.arm("main"), 3.0, 50.0, seed=2)
    ledger.score(b)
    with pytest.raises(ledger.InstrumentMismatch):
        ledger.decide("X0002")
    assert ledger.best() == "X0001"


def test_decided_against_is_the_first_decision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    assert ledger.decided_against("X9") is None
    (tmp_path / "decisions.jsonl").write_text(
        '{"id": "X9", "status": "KEEP", "best_before": "X8"}\n{"id": "X9", "status": "KEEP", "best_before": "X9"}\n'
    )
    assert ledger.decided_against("X9") == "X8"


def test_first_of_class_in_a_process_is_timed_on_its_repeat_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    exp = ledger.start("t", "q", {"main": {}}, exp_id="X0001")
    arm = exp.arm("main")
    for qid, cls in (("Q1-0", "Q1_trace_open"), ("Q1-1", "Q1_trace_open"), ("Q5-0", "Q5_retry_chain"),
                     ("Q1-2", "Q1_trace_open"), ("Q5-1", "Q5_retry_chain")):  # fmt: skip
        arm.query({"qid": qid, "class": cls, "rep": 0, "s": 0.1, "s_first": 20.0 if qid.endswith("0") else 0.1,
                   "right": True, "error": None})  # fmt: skip
    arm.event("job", rep=0, chunk=0, first="Q1-0", status="ok")
    rows = ledger.effective_rows(exp, "main")
    marks = {r["qid"]: (bool(r.get("process_first")), bool(r.get("class_first"))) for r in rows}
    assert marks == {"Q1-0": (True, True), "Q1-1": (False, False), "Q5-0": (False, True), "Q1-2": (False, False),
                     "Q5-1": (False, False)}  # fmt: skip
    assert max(ledger.secs(r) or 0 for r in rows) == 0.1  # the 20 s warm-ups are not timed


def test_progress_counts_slow_queries_removed() -> None:
    m = {"p50_time": {"hi": 0.95}, "p95_time": {"hi": 0.99}, "store_gb": {"hi": 1.0}, "over5": {"hi": -3.0}}
    assert ledger.progress({"metrics": m}) == ["over5"]
    assert ledger.progress({"metrics": m | {"over5": {"hi": -2.0}}}) == []


def test_evaluate_never_touches_best(root: Path) -> None:
    a = ledger.start("base", "q", {"main": {"store_gb": 182.4, "index_gb": 60.0}}, exp_id="X0001", total=120)
    _suite(a.arm("main"), 6.0, 100.0)
    ledger.score(a)
    ledger.decide("X0001")
    b = ledger.start("eval", "q", {"main": {"store_gb": 182.4, "index_gb": 60.0}}, exp_id="X0002", total=120)
    _suite(b.arm("main"), 3.0, 50.0, seed=2)
    ledger.score(b)
    ev = ledger.evaluate("X0002", "X0001")
    assert ev["would_be"] in ("KEEP", "DISCARD") and (b.dir / "vs_X0001.json").exists()
    assert ledger.best() == "X0001"
    assert "decision" not in json.loads((b.dir / "experiment.json").read_text())
    assert not any('"X0002"' in line for line in (ledger.ROOT / "decisions.jsonl").read_text().splitlines())
    assert "X0002" not in {v["id"] for v in ledger.pareto().values()}


def test_experiment_query_file_is_recorded_and_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from trace_db.bench import suite

    monkeypatch.setattr(ledger, "ROOT", tmp_path / "experiments")
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"queries": [{"qid": "Q1-000", "class": "Q1_trace_open", "params": {}}]}))
    exp = ledger.start("t", "q", {"main": {}}, queries=other, exp_id="X9999")
    setup = json.loads((exp.dir / "setup.json").read_text())
    assert setup["queries"]["path"] == str(other) and len(setup["queries"]["sha256"]) == 64
    assert suite.query_path("X9999") == other and [q["qid"] for q in suite.queries("X9999")] == ["Q1-000"]
    assert suite.query_path("X0000") == suite.QUERIES and suite.query_path() == suite.QUERIES  # the default
