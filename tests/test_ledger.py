import gzip
import json
from pathlib import Path

import pytest

from trace_db.bench import ledger


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(ledger, "ROOT", tmp_path / "experiments")
    return tmp_path


def test_experiment_records_scores_and_suggests(root: Path) -> None:
    store = root / "store"
    (store / "b").mkdir(parents=True)
    (store / "b" / "strings-0001.parquet").write_bytes(b"x" * 10)
    (store / "b" / "built.json").write_text('{"shards": 1}')
    qf = root / "queries.json"
    qf.write_text("{}")
    exp = ledger.start("t", "does b beat a?", {"a": {}, "b": {"block": 1}}, baseline="a", stores=[store], queries=qf)
    assert exp.id == "X0001"
    a, b = exp.arm("a"), exp.arm("b")
    for q, sa, sb in (("Q1-0", 0.1, 0.1), ("Q4-0", 1.0, 9.0), ("Q4-1", 2.0, 0.5)):
        a.query({"qid": q, "class": q[:2], "s": 99.0, "right": True, "digest": "d"})  # first repetition, not counted
        a.query({"qid": q, "class": q[:2], "s": sa, "right": True, "digest": "d"})
        b.query({"qid": q, "class": q[:2], "s": sb, "right": q != "Q4-1", "digest": "d" if q != "Q4-1" else "e",
                 "requests": 2000 if q == "Q4-0" else 1})  # fmt: skip
    b.event("stage", name="search")
    b.answer("Q4-0", [1, 2])
    card = exp.finish("b is slower on Q4-0")
    assert card["arms"]["a"]["max_s"] == 2.0 and card["arms"]["a"]["slow"] == 0
    assert card["arms"]["b"]["slow"] == 1 and card["arms"]["b"]["wrong"] == 1
    v = card["vs_baseline"]["b"]
    assert v["slower_2x"] == ["Q4-0"] and v["faster_2x"] == ["Q4-1"] and v["answer_changed"] == ["Q4-1"]
    arms = {n["arm"] for n in json.loads((exp.dir / "next.json").read_text())}
    assert {"fix-b", "speed-b", "fewer-requests-b", "regressions-b"} <= arms
    setup = json.loads((exp.dir / "setup.json").read_text())
    assert setup["stores"][0]["bytes_by_kind"]["strings"] == 10 and setup["stores"][0]["built"] == [{"shards": 1}]
    assert setup["queries"]["sha256"]
    with gzip.open(b.dir / "answers.jsonl.gz", "rt") as f:
        assert json.loads(f.readline())["answer"] == [1, 2]
    assert ledger.ledger()[0]["id"] == "X0001" and ledger.load("X0001").meta["status"] == "done"
    assert "| b |" in (exp.dir / "scorecard.md").read_text()
    assert ledger.start("t2", "q", {}).id == "X0002"
    assert any("worktree add" in c for c in ledger.replay("X0001"))
    (ledger.ROOT / "queue.json").write_text(json.dumps([{"id": "X0003", "title": "q", "question": "?"}]))
    text = ledger.board(root / "board.md").read_text()
    assert "| X0001 | done |" in text and "| X0002 | running |" in text and "| X0003 |" in text and "fix-b" in text
