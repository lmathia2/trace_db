"""The summary tables of ``skip_zones``: the same answers from fewer files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

from tests.test_indexed import _whole
from tests.test_workload_search import FIXED, _write_pool
from trace_db.bench import skip_zones, tool_edges, unnested_build
from trace_db.bench import workload_pool as wp
from trace_db.bench import workload_search as ws
from trace_db.bench.adapters import parquet_pool as pp
from trace_db.bench.adapters.parquet_unnested import UnnestedConn
from trace_db.bench.workload import digest

pytestmark = pytest.mark.engines


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp = tmp_path_factory.mktemp("skip")
    mp = pytest.MonkeyPatch()
    mp.setattr(ws, "FIXED", FIXED)
    src, store, wdir = _write_pool(tmp / "pool", 60), tmp / "store", tmp / "w"
    assert pp.load(src, store, workers=2, min_free_gb=0, part_bytes=400_000)["failed"] == 0
    wp.build(src, wdir, n=3, n_search=6, workers=2, min_free_gb=0)
    mp.undo()
    _whole(store, tmp / "old")
    home = tmp / "new"
    unnested_build.run(tmp / "old/batches/00000", home / "batches/00000", max_gb=3, workers=2)
    cat = json.loads((tmp / "old/catalog.json").read_text())
    (home / "catalog.json").write_text(json.dumps({"batches": [{**cat["batches"][0], "dir": "batches/00000"}]}))
    qs = json.loads((wdir / "queries.json").read_text())["queries"]
    return {"home": home, "tmp": tmp, "queries": qs}


CLASSES = ("Q3_filter", "Q6_cohort", "Q8_exact", "Q9_range", "Q17_trend")


def _digests(home: Path, qs: list[dict[str, Any]], skip: bool = True) -> tuple[list[str], int]:
    conn = UnnestedConn(home, "warm", 2, 1.0)
    conn.no_skip = not skip
    seen = [0]
    over = conn._over

    def count(sql: str, shards: list[int]) -> str:
        seen[0] += 1
        return over(sql, shards)

    conn._over = count  # type: ignore[method-assign]
    got = [digest(wp.normalize(q["class"], conn.run(q))) for q in qs]
    conn.close()
    return got, seen[0]


def test_summary_gives_the_oracle_answers(world: dict[str, Any]) -> None:
    home, tmp = world["home"], world["tmp"]
    qs = [q for q in world["queries"] if q["class"] in CLASSES]
    assert {q["class"] for q in qs} >= {"Q3_filter", "Q8_exact"}
    want = [q["expected"]["digest"] for q in qs]
    tool_edges.build(home, tmp / "edges", max_gb=2, threads=2, min_free_gb=0)
    man = skip_zones.build(home, tmp / "skip", max_gb=2, threads=2, min_free_gb=0)["batches"]["batches/00000"]
    assert man["files"]["zones.parquet"]["rows"] > 0 and man["files"]["callids.parquet"]["rows"] > 0
    for name in (*tool_edges.FILES, *skip_zones.FILES):  # the reader finds the tables in the store
        src = tmp / ("edges" if name in tool_edges.FILES else "skip") / "batches/00000" / name
        (home / "batches/00000" / name).write_bytes(src.read_bytes())
    plain, _ = _digests(home, qs, skip=False)
    got, pruned = _digests(home, qs)
    assert plain == want
    assert got == want
    assert pruned > 0  # some queries took their files from the zones
    # the zones name the same shards as a scan of the steps
    conn = UnnestedConn(home, "warm", 2, 1.0)
    assert conn.has_skip
    every = conn.con.execute("SELECT count(DISTINCT shard) FROM zones").fetchone()
    assert every == (len(conn.shards),)
    conn.close()


def test_upload_is_additive_and_manifest_last(world: dict[str, Any], tmp_path: Path) -> None:
    out = world["tmp"] / "skip"
    skip_zones.build(world["home"], out, max_gb=2, threads=2, min_free_gb=0)
    assert skip_zones.upload(out, str(tmp_path), skip_zones.FILES) > 0
    assert (tmp_path / "batches/00000/skip.json").exists()
    (tmp_path / "batches/00000/zones.parquet").write_bytes(b"x")
    with pytest.raises(RuntimeError):
        skip_zones.upload(out, str(tmp_path), skip_zones.FILES)
