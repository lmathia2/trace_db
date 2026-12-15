"""The tool-span tables answer the tool-structure queries exactly as the steps do (and as the frozen oracle)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

import duckdb

from tests.test_indexed import _whole
from tests.test_workload_search import FIXED, _write_pool
from trace_db.bench import tool_edges
from trace_db.bench import workload_pool as wp
from trace_db.bench import workload_search as ws
from trace_db.bench.adapters import parquet_pool as pp
from trace_db.bench.adapters.parquet_indexed import IndexedConn
from trace_db.bench.workload import digest

pytestmark = pytest.mark.engines


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp = tmp_path_factory.mktemp("edges")
    mp = pytest.MonkeyPatch()
    mp.setattr(ws, "FIXED", FIXED)
    src, store, wdir = _write_pool(tmp / "pool", 60), tmp / "store", tmp / "w"
    assert pp.load(src, store, workers=2, min_free_gb=0, part_bytes=400_000)["failed"] == 0
    wp.build(src, wdir, n=3, n_search=6, workers=2, min_free_gb=0)
    mp.undo()
    _whole(store, tmp / "old")
    qs = json.loads((wdir / "queries.json").read_text())["queries"]
    return {"home": tmp / "old", "tmp": tmp, "queries": qs}


def _tool_queries(qs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [q for q in qs if q["params"].get("variant") in tool_edges.VARIANTS]


def test_tables_give_the_oracle_answers(world: dict[str, Any]) -> None:
    home: Path = world["home"]
    qs = _tool_queries(world["queries"])
    assert {q["params"]["variant"] for q in qs} == set(tool_edges.VARIANTS)
    found = {q["params"]["variant"] for q in qs if q["expected"]["size"]}
    assert found == set(tool_edges.VARIANTS), set(tool_edges.VARIANTS) - found  # every variant finds something
    plain = IndexedConn(home, "warm", 2, 1.0)
    assert not plain.has_tools
    before = [digest(wp.normalize(q["class"], plain.run(q))) for q in qs]
    plain.close()
    out = world["tmp"] / "edges"
    man = tool_edges.build(home, out, max_gb=2, threads=2, min_free_gb=0, portion_rows=300)
    assert man["batches"]["batches/00000"]["files"]["tools.parquet"]["rows"] > 0
    # a second build writes nothing again
    t = out / "batches/00000/tools.parquet"
    stamp = t.stat().st_mtime_ns
    tool_edges.build(home, out, max_gb=2, threads=2, min_free_gb=0)
    assert t.stat().st_mtime_ns == stamp
    for name in tool_edges.FILES:  # the reader finds the tables in the store
        (home / "batches/00000" / name).write_bytes((out / "batches/00000" / name).read_bytes())
    conn = IndexedConn(home, "warm", 2, 1.0)
    assert conn.has_tools
    after = [digest(wp.normalize(q["class"], conn.run(q))) for q in qs]
    conn.close()
    want = [q["expected"]["digest"] for q in qs]
    assert before == want
    assert after == want


def test_tables_hold_only_tool_spans_and_know_their_parents(world: dict[str, Any]) -> None:
    home: Path = world["home"]
    out = world["tmp"] / "edges"
    tool_edges.build(home, out, max_gb=2, threads=2, min_free_gb=0)
    con = duckdb.connect()
    steps = f"read_parquet('{home}/batches/00000/shards/*/steps.parquet')"
    n = con.execute(f"SELECT count(*) FROM {steps} WHERE gen_ai_operation_name = 'execute_tool'").fetchone()
    t = f"read_parquet('{out}/batches/00000/tools.parquet')"
    assert n is not None and con.execute(f"SELECT count(*) FROM {t}").fetchone() == n
    bad = con.execute(f"""SELECT count(*) FROM {t} t WHERE parent_is_chat IS DISTINCT FROM EXISTS (
        SELECT 1 FROM {steps} s WHERE s.trace_id = t.trace_id AND s.span_id = t.parent_span_id
        AND s.gen_ai_operation_name = 'chat')""").fetchone()
    assert bad == (0,)
    first = con.execute(f"SELECT gen_ai_tool_name, trace_id, start_time, span_id FROM {t}").fetchall()
    assert first == sorted(first, key=lambda r: tuple((x is None, x) for x in r))
    man = json.loads((out / "batches/00000/edges.json").read_text())
    assert man["files"]["tools.parquet"]["sha256"] == tool_edges.sha256(out / "batches/00000/tools.parquet")


def test_upload_is_additive(world: dict[str, Any], tmp_path: Path) -> None:
    out = world["tmp"] / "edges"
    tool_edges.build(world["home"], out, max_gb=2, threads=2, min_free_gb=0)
    assert tool_edges.upload(out, str(tmp_path)) > 0
    assert (tmp_path / "batches/00000/edges.json").exists()
    (tmp_path / "batches/00000/tools.parquet").write_bytes(b"x")
    with pytest.raises(RuntimeError):
        tool_edges.upload(out, str(tmp_path))
