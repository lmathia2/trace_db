"""Loading the v3 pool into Parquet: exact, resumable, and nothing published that fails its check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

import duckdb
import pyarrow.parquet as pq
import zstandard

from trace_db.bench import pool
from trace_db.bench.adapters import parquet_pool as pp
from trace_db.bench.adapters import parquet_spans as b1
from trace_db.bench.synthetic import make_corpus
from trace_db.otlp import canonical_bytes, canonicalize, iter_spans, trace_digest

CUT = "cut \ud835"


def _pool(tmp: Path, monkeypatch: pytest.MonkeyPatch, n: int = 12) -> Path:
    (tmp / "repo").mkdir()
    lines = []
    for i in range(n):
        turns = [{"role": "user", "content": f"task {i} {CUT if i == 3 else ''}"},
                 {"role": "assistant", "content": f"answer {i} �"}] * 3  # fmt: skip
        lines.append(json.dumps({"messages": turns}))
    (tmp / "repo" / "a.jsonl").write_text("\n".join(lines))
    size = (tmp / "repo" / "a.jsonl").stat().st_size
    task = {"repo": pp.TRAINING_REPOS[0], "revision": "r", "dir": str(tmp / "repo"), "id": "t0",
            "files": [("a.jsonl", "a.jsonl", size)]}  # fmt: skip
    monkeypatch.setattr(pool, "plan", lambda _pool, _only=None: [task])
    out = tmp / "pool"
    assert pool.build(workers=1, pool=out, min_free_gb=0)["converted"] == n
    return out


def _load(src: Path, store: Path, **kw: Any) -> dict[str, Any]:
    return pp.load(src, store, workers=2, min_free_gb=0, part_bytes=8000, **kw)


def test_load_is_exact_split_into_files_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, store = _pool(tmp_path, monkeypatch), tmp_path / "store"
    res = _load(src, store)
    assert res["failed"] == 0 and res["loaded_now"]["traces"] == 12
    files = sorted(store.glob("date=*/*.parquet"))
    assert len(files) > 1
    ids = [i for f in files for i in dict.fromkeys(pq.read_table(f)["trace_id"].to_pylist())]
    assert ids == sorted(ids) and len(ids) == 12  # each file is one trace_id range
    files[0].unlink()
    again = _load(src, store)
    assert 0 < again["loaded_now"]["traces"] < 12 and files[0].exists()
    # an unpaired surrogate stays searchable in its column
    q = f"SELECT count(*) FROM read_parquet('{store}/date=*/*.parquet') WHERE contains(record, 'cut �')"
    assert duckdb.sql(q).fetchall() == [(3,)]


def test_rows_follow_the_log_order_without_timestamps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, store = _pool(tmp_path, monkeypatch), tmp_path / "store"
    _load(src, store)
    t = pq.read_table(sorted(store.glob("date=*/*.parquet"))[0]).to_pylist()
    steps = [r["step"] for r in t if r["trace_id"] == t[0]["trace_id"] and r["message_role"]]
    assert steps == sorted(steps) and len(steps) == 6


def test_labels_mark_large_files_of_training_repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = _pool(tmp_path, monkeypatch)
    _load(src, tmp_path / "s1")
    assert not any(pq.read_table(tmp_path / "s1" / "traces.parquet")["training_rows"].to_pylist())
    big = tmp_path / "big"
    big.mkdir()
    src = _pool(big, monkeypatch, n=60)
    _load(src, tmp_path / "s2")
    assert all(pq.read_table(tmp_path / "s2" / "traces.parquet")["training_rows"].to_pylist())


def test_a_wrong_trace_is_not_published(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, store = _pool(tmp_path, monkeypatch), tmp_path / "store"
    idx = src / "index" / "t0.jsonl"
    rows = [json.loads(x) for x in idx.read_text().splitlines()]
    rows[0]["sha256"] = "0" * 64
    idx.write_text("".join(json.dumps(r) + "\n" for r in rows))
    res = _load(src, store)
    assert res["failed"] == 1
    assert json.loads(next(store.glob("date=*/*.bad.json")).read_text()) == [rows[0]["trace_id"]]


def test_a_run_recorded_under_two_trace_ids_is_kept_whole(tmp_path: Path) -> None:
    doc = canonicalize(make_corpus(1)[0])
    spans = doc["resourceSpans"][0]["scopeSpans"][0]["spans"]
    main = spans[0]["traceId"]
    spans[-1]["traceId"] = "f" * 32
    data = canonical_bytes(doc)
    (tmp_path / "f").write_bytes(zstandard.compress(data))
    n = sum(1 for _ in iter_spans(doc))
    meta = {"trace_id": main, "canonical_bytes": len(data), "n_spans": n, "sha256": trace_digest(doc),
            "file": "f", "offset": 0, "length": (tmp_path / "f").stat().st_size}  # fmt: skip
    pp.write_file(tmp_path, [meta], tmp_path / "o.parquet")
    assert pp.check_file(tmp_path / "o.parquet", [meta]) == ([], {main: ["f" * 32]})


def test_another_pool_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, store = _pool(tmp_path, monkeypatch), tmp_path / "store"
    _load(src, store)
    with (src / "index" / "t0.jsonl").open("a") as f:
        f.write("\n")
    with pytest.raises(SystemExit, match="another pool"):
        _load(src, store)


@pytest.mark.parametrize("promoted", [b1.PROMOTED, pp.PROMOTED_POOL])
def test_unpaired_surrogates_round_trip_everywhere(promoted: b1.Promoted) -> None:
    doc = canonicalize(make_corpus(1)[0])
    span = doc["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    span["attributes"] = [
        {"key": "gen_ai.input.messages", "value": {"stringValue": CUT}},
        {"key": "gen_ai.output.messages", "value": {"stringValue": "plain �"}},
        {"key": "other", "value": {"stringValue": CUT}},
        {"key": "list", "value": {"arrayValue": {"values": [{"stringValue": CUT}]}}},
    ]
    span["events"] = [{"timeUnixNano": "5", "name": "e",
                       "attributes": [{"key": "a", "value": {"stringValue": CUT}}]}]  # fmt: skip
    doc = canonicalize(doc)
    cols = {c: (k, kind) for k, (c, kind) in promoted.items()}
    t = b1.to_table(b1.span_rows(doc, promoted), b1.make_schema(promoted), promoted)
    for name in ("start_time", "end_time"):
        i = t.schema.get_field_index(name)
        t = t.set_column(i, name, t.column(name).cast("int64"))
    assert trace_digest(b1.rows_to_doc(t.to_pylist(), cols)) == trace_digest(doc)
    assert "cut �" in t["gen_ai_input_messages"].to_pylist()
