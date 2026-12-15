import json
from pathlib import Path

import pytest

from trace_db.bench import dashboard, ledger


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(ledger, "ROOT", tmp_path / "experiments")
    return tmp_path


def _rows(arm: ledger.Arm, times: dict[str, list[float | None]], mb: float) -> None:
    for qid, ts in times.items():
        for rep, s in enumerate(ts):
            arm.query({"qid": qid, "class": "Q1_trace_open" if qid.startswith("Q1") else "Q4_text_search",
                       "rep": rep, "s": s, "right": s is not None, "error": None if s is not None else "too_big",
                       "requests": 10, "mb": mb})  # fmt: skip
    arm.event("job", peak_gb=3.5)


def test_v4_scorecard_parent_and_board(root: Path) -> None:
    base = ledger.start("base", "q", {"main": {"store_gb": 182.4}}, exp_id="X0001", total=10)
    _rows(base.arm("main"), {"Q1-0": [0.1, 0.1], "Q4-0": [6.0, 4.0], "Q4-1": [20.0, 30.0]}, 100.0)
    ledger.score(base)
    cand = ledger.start("cand", "q", {"main": {"store_gb": 127.0}}, parent="X0001", exp_id="X0002")
    _rows(cand.arm("main"), {"Q1-0": [0.1, 0.1], "Q4-0": [1.0, 1.0], "Q4-1": [None, 3.0]}, 50.0)
    card = cand.finish("faster")
    c = card["arms"]["main"]
    assert c["queries"] == 3 and c["right"] == 2 and c["errors"] == 1
    assert (c["over5_min"], c["over5_max"]) == (0, 1)  # rep 0: Q4-1 failed counts as over; rep 1: none
    assert c["lookup_median_s"] == 0.1 and c["peak_gb"] == 3.5 and c["store_gb"] == 127.0
    v = card["vs_parent"]["main"]
    assert v["paired"] == 2 and v["time_ratio"] < 1 and v["ratio_lo"] <= v["time_ratio"] <= v["ratio_hi"]
    assert v["worst_mb_ratio"] == 0.5 and v["worst_p95_failed"] and not v["guards_ok"]  # Q4-1 failed once
    (ledger.ROOT / "queue.json").write_text(
        json.dumps([{"id": "X0003", "title": "t", "question": "?", "memory_gb": 14}])
    )
    assert "X0002" in ledger.board(root / "b.md").read_text()
    dashboard.write()
    rows = json.loads((ledger.ROOT / "scorecards.json").read_text())["rows"]
    assert {r["key"] for r in rows} == {"X0001/main", "X0002/main"}
    assert any(r["guards"] == "failed" for r in rows)
    assert "Infinity" not in (ledger.ROOT / "X0002" / "scorecard.json").read_text()
    assert any("worktree add" in x for x in ledger.replay("X0002"))


def test_keep_discard_and_pareto(root: Path) -> None:
    a = ledger.start("a", "q", {"main": {}}, exp_id="X0001")
    _rows(a.arm("main"), {"Q1-0": [0.1, 0.1], "Q4-0": [6.0, 6.0]}, 100.0)
    ledger.score(a)
    assert ledger.decide("X0001")["status"] == "KEEP" and ledger.best() == "X0001"
    b = ledger.start("b", "q", {"main": {}}, parent="X0001", exp_id="X0002")
    _rows(b.arm("main"), {"Q1-0": [0.1, 0.1], "Q4-0": [2.0, 2.0]}, 100.0)
    ledger.score(b)
    assert ledger.decide("X0002")["status"] == "KEEP" and ledger.best() == "X0002"
    c = ledger.start("c", "q", {"main": {}}, parent="X0002", exp_id="X0003")
    _rows(c.arm("main"), {"Q1-0": [0.05, 0.05], "Q4-0": [None, 3.0]}, 100.0)
    ledger.score(c)
    assert ledger.decide("X0003")["status"] == "CRASH" and ledger.best() == "X0002"
    front = ledger.pareto()
    assert front["Q4_text_search"]["id"] == "X0002" and front["Q1_trace_open"]["id"] in ("X0001", "X0002")
