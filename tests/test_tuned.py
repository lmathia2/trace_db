"""The final comparison: which settings go with which query, and what is reported when a query fails."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

from trace_db.bench import pool, tuned
from trace_db.bench.adapters import parquet_pool as pp
from trace_db.bench.workload import digest
from trace_db.bench.workload_pool import normalize


def _traj(i: int) -> dict[str, Any]:
    return {"model": "m", "messages": [
        {"role": "user", "content": f"task {i}"},
        {"role": "assistant", "content": "look"},
        {"role": "user", "content": "Traceback: no such file" if i % 2 else "fine"},
        {"role": "assistant", "content": f"done {i}"}]}  # fmt: skip


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    f = tmp_path / "a.jsonl"
    f.write_text("\n".join(json.dumps(_traj(i)) for i in range(8)))
    task = {
        "repo": "org/a",
        "revision": "r",
        "dir": str(tmp_path),
        "id": "a",
        "files": [(f.name, f.name, f.stat().st_size)],
    }
    monkeypatch.setattr(pool, "plan", lambda _pool, _only=None: [task])
    assert pool.build(workers=1, pool=tmp_path / "pool", min_free_gb=0)["converted"] == 8
    pp.load(tmp_path / "pool", tmp_path / "store", workers=1, min_free_gb=0)
    return tmp_path / "store"


def _frozen(store: Path, path: Path) -> Path:
    conn = pp.ParquetPool(store).connect("t", "warm", 2, 1.0)
    runs = [r[0] for r in conn.con.execute("SELECT trace_id FROM traces ORDER BY 1").fetchall()]
    qs: list[dict[str, Any]] = [{"class": "Q1_trace_open", "params": {"trace_id": t}} for t in runs]
    qs.append({"class": "Q4_text_search", "params": {"phrase": "Traceback"}})
    for i, q in enumerate(qs):
        q |= {"qid": f"{q['class'].split('_')[0]}-{i:03d}",
              "expected": {"digest": digest(normalize(q["class"], conn.run(q)))}}  # fmt: skip
    qs[0]["expected"]["digest"] = "not the answer"
    path.write_text(json.dumps({"queries": qs}))
    return path


def test_every_class_has_one_setting() -> None:
    assert tuned.settings_for("plain", False, "Q16_pattern").threads < tuned.settings_for("plain", False, "Q1").threads
    assert tuned.settings_for("plain", False, "Q1_trace_open").classes == ()
    for parts in tuned.CHOSEN.values():
        assert parts[0].classes == ()  # the first is for all classes that no other names
        named = [c for p in parts[1:] for c in p.classes]
        assert len(named) == len(set(named)) and all(p.classes for p in parts[1:])


def test_wrong_answers_do_not_count(store: Path, tmp_path: Path) -> None:
    frozen = _frozen(store, tmp_path / "queries.json")
    out = tuned.queries("plain", store=store, frozen=frozen, out=tmp_path, min_free_gb=0)
    res = json.loads((out / "queries.json").read_text())
    assert res["summary"]["queries"] == 9 and res["summary"]["right"] == 8
    assert [q["qid"] for q in res["queries"] if not q["ok"]] == ["Q1-000"]
    assert {q["qid"] for q in res["queries"]} == {f"Q1-{i:03d}" for i in range(8)} | {"Q4-008"}
    assert all(len(q["ms"]) == 2 and q["error"] is None for q in res["queries"])


def test_summary_of_nothing_answered() -> None:
    row = {"ok": False, "ms": [], "error": "too_big"}
    assert tuned.summary([row]) == {"queries": 1, "right": 0}
