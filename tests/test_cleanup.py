import json
from pathlib import Path

import pytest

from trace_db.bench import cleanup, ledger, paths


def test_removes_only_unneeded_artifacts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "MAIN", tmp_path)
    monkeypatch.setattr(ledger, "ROOT", tmp_path / "runs" / "experiments")
    for d in ("a", "b", "c", "d"):
        (tmp_path / "data" / "stores" / d).mkdir(parents=True)
        (tmp_path / "data" / "stores" / d / "f.parquet").write_bytes(b"x" * 10)
    (tmp_path / "runs" / "pilots" / "experiments" / "P0002").mkdir(parents=True)
    (tmp_path / "runs" / "pilots" / "experiments" / "P0004").mkdir(parents=True)  # X4 still planned: kept
    ledger.ROOT.mkdir(parents=True, exist_ok=True)
    (ledger.ROOT / "best.json").write_text(json.dumps({"id": "X1"}))
    (ledger.ROOT / "decisions.jsonl").write_text(
        json.dumps({"id": "X1", "status": "KEEP"}) + "\n" + json.dumps({"id": "X2", "status": "DISCARD"}) + "\n"
        + json.dumps({"id": "X3", "status": "DISCARD"}) + "\n" + json.dumps({"id": "X5", "status": "DISCARD"}) + "\n"
    )  # fmt: skip
    q = [{"id": "X0002", "status": "dropped"}, {"id": "X1", "status": "done", "artifacts": ["data/stores/a"]},
         {"id": "X2", "status": "done", "artifacts": ["data/stores/b"]},
         {"id": "X3", "status": "done", "artifacts": ["data/stores/c"]},
         {"id": "X4", "status": "planned", "depends_on": ["X3"]},
         {"id": "X5", "status": "done", "artifacts": ["data/stores/d"]},  # discarded, but X6 still lists it
         {"id": "X6", "status": "running", "artifacts": ["data/stores/d"]}]  # fmt: skip
    rows = cleanup.plan(q)
    assert {(r["id"], r["path"].name) for r in rows} == {("X2", "b"), ("X0002", "P0002")}
    cleanup.apply(rows)
    assert not (tmp_path / "data/stores/b").exists() and (tmp_path / "data/stores/c").exists()
    assert (tmp_path / "data/stores/d").exists()
    (tmp_path / "data" / "raw" / "x").mkdir(parents=True)
    for bad in ("data/raw", "data/raw/x", "data/stores"):
        with pytest.raises(ValueError):
            cleanup._local(bad)
