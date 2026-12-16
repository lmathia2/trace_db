"""The shared disk cache (X0082): read-through copies keyed by version, built structures shared, bounded size, and a
reader that answers the same with it, cold and warm."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest

from trace_db.bench import diskcache, s3local


def _store(tmp: Path) -> Path:
    d = tmp / "store" / "batches" / "00000"
    d.mkdir(parents=True)
    (d / "zones.parquet").write_bytes(b"z" * 1000)
    (d / "tools.parquet").write_bytes(b"t" * 3000)
    (d / "footers.parquet").write_bytes(b"f" * 500)
    return tmp / "store"


def test_read_through_hits_and_versions(tmp_path: Path) -> None:
    store = _store(tmp_path)
    place = s3local.Place(store)
    c = diskcache.DiskCache(tmp_path / "cache", place)
    a = c.file("batches/00000/zones.parquet")
    assert a is not None and Path(a).read_bytes() == b"z" * 1000
    assert c.stats["misses"] == 1 and c.stats["hits"] == 0
    c2 = diskcache.DiskCache(tmp_path / "cache", place)  # another process: a hit, same file
    assert c2.file("batches/00000/zones.parquet") == a
    assert c2.stats["hits"] == 1 and c2.stats["misses"] == 0
    assert c2.file("batches/00000/none.parquet") is None
    # a changed object has a new version, so a new entry: never stale
    time.sleep(0.01)
    (store / "batches/00000/zones.parquet").write_bytes(b"y" * 1000)
    c3 = diskcache.DiskCache(tmp_path / "cache", place)
    b = c3.file("batches/00000/zones.parquet")
    assert b != a and b is not None and Path(b).read_bytes() == b"y" * 1000


def test_size_bound_and_derived(tmp_path: Path) -> None:
    store = _store(tmp_path)
    place = s3local.Place(store)
    c = diskcache.DiskCache(tmp_path / "cache", place, max_bytes=3500)
    z = c.file("batches/00000/zones.parquet")
    assert z is not None
    os.utime(z, (1, 1))  # the oldest
    c.file("batches/00000/tools.parquet")
    assert c.size() <= 3500 and not Path(z).exists()  # least recently used went
    built: list[Path] = []

    def build(p: Path) -> None:
        built.append(p)
        p.write_text("table")

    d1 = c.derived("t v1", ["batches/00000/footers.parquet"], build, ".db")
    d2 = diskcache.DiskCache(tmp_path / "cache", place, 3500).derived("t v1", ["batches/00000/footers.parquet"],
                                                                     build, ".db")  # fmt: skip
    assert d1 == d2 and d1 is not None and d1.read_text() == "table" and len(built) == 1
    assert c.derived("t v1", ["batches/00000/none.parquet"], build) is None
    c.write_stats()
    s = diskcache.summary(tmp_path / "cache")
    assert s["processes"] == 1 and s["misses"] == 3 and s["max_size"] <= 3500


def test_cached_place_serves_whole_small_objects(tmp_path: Path) -> None:
    store = _store(tmp_path)
    place = s3local.Place(store)
    c = diskcache.DiskCache(tmp_path / "cache", place)
    calls: list[tuple[str, str]] = []

    class P:
        root, s3 = place.root, False

        def fetch(self, path: str, span: str) -> bytes:
            calls.append((path, span))
            return b"x"

    cp = diskcache.CachedPlace(P(), c)
    assert cp.fetch(f"{place.root}/batches/00000/footers.parquet", "0-") == b"f" * 500
    assert cp.fetch(f"{place.root}/batches/00000/footers.parquet", "0-99") == b"x"  # a range: not cached
    assert cp.fetch(f"{place.root}/batches/00000/shards/00000/strings.parquet", "0-") == b"x"  # bulk: not cached
    assert len(calls) == 2 and cp.root == place.root


@pytest.mark.engines
def test_reader_same_answers_cold_and_warm(world: dict[str, Any]) -> None:  # noqa: F811
    """The unnested store with every addition (hints, run locator, tool tables): the frozen answers with an empty
    cache and with a full one; the second process fills nothing and opens the run locator built by the first."""
    pytest.importorskip("duckdb")
    import shutil

    from trace_db.bench import runloc, tool_edges, unnested_extras
    from trace_db.bench import workload_pool as wp
    from trace_db.bench.adapters.parquet_unnested import UnnestedConn
    from trace_db.bench.workload import digest

    home, tmp, qs = world["home"], world["tmp"], world["queries"]
    store = tmp / "dc_store"
    shutil.copytree(home, store, copy_function=os.link)
    unnested_extras.build(home, tmp / "dc_extras", max_gb=2, workers=2, min_free_gb=0)
    runloc.build(home, tmp / "dc_loc", extras=tmp / "dc_extras", max_gb=2, min_free_gb=0)
    tool_edges.build(home, tmp / "dc_edges", max_gb=2, threads=2, min_free_gb=0)
    tool_edges.upload(tmp / "dc_edges", str(store))
    runloc.upload(tmp / "dc_loc", str(store))
    cdir = tmp / "dc_cache"
    UnnestedConn.DISK_CACHE = str(cdir)
    try:
        for _ in range(2):
            conn = UnnestedConn(store, "warm", 2, 1.0)
            assert conn.has_runloc and conn.dcache is not None
            for q in qs:
                assert digest(wp.normalize(q["class"], conn.run(q))) == q["expected"]["digest"], q["class"]
            assert conn._runloc_ready
            conn.close()
    finally:
        UnnestedConn.DISK_CACHE = None
    rows = [json.loads(x) for x in (cdir / "stats.jsonl").read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["misses"] >= 3
    assert rows[1]["misses"] == 0 and rows[1]["hits"] >= rows[0]["misses"]
    assert any(p.suffix == ".duckdb" for p in cdir.iterdir())
    s = diskcache.summary(cdir)
    assert s["hit_rate"] is not None and 0 < s["hit_rate"] < 1


from tests.test_unnested_extras import world  # noqa: E402, F401  (a fixture)
