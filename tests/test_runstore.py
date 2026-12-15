"""The run side in one DuckDB file: look-ups as SQL give the same answers as the Parquet reader."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

import duckdb

from tests.test_unnested_extras import world  # noqa: F401  (fixture)
from trace_db.bench import runloc, runstore, unnested_extras
from trace_db.bench import workload_pool as wp
from trace_db.bench.adapters.parquet_unnested import UnnestedConn
from trace_db.bench.workload import digest

pytestmark = pytest.mark.engines


def test_sql_lookups_answer_as_the_parquet_reader(world: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    home, tmp, qs = world["home"], world["tmp"], world["queries"]
    unnested_extras.build(home, tmp / "extras_rs", max_gb=2, workers=2, min_free_gb=0)
    runloc.build(home, tmp / "loc_rs", extras=tmp / "extras_rs", max_gb=2, min_free_gb=0)
    store = tmp / "with_loc"
    shutil.copytree(home, store, copy_function=os.link)
    runloc.upload(tmp / "loc_rs", str(store))
    out = tmp / "rs" / "runs.duckdb"
    man = runstore.build(store, out, small=True)
    assert man["rows"]["steps"] > 0 and man["rows"]["runloc"] > 0
    n = duckdb.execute(f"SELECT count(*) FROM '{store}/batches/00000/runs.parquet'").fetchone()
    assert n is not None and man["rows"]["runloc"] == n[0]
    db = duckdb.connect(str(out), read_only=True)
    assert db.execute("SELECT count(*) FROM runs").fetchone() == (n[0],)  # the small tables came along
    db.close()
    monkeypatch.setattr(UnnestedConn, "RUNSTORE", str(out))
    monkeypatch.setattr(UnnestedConn, "LOOKUP_SQL", True)
    conn = UnnestedConn(store, "warm", 2, 1.0)
    assert conn.sql_lookup and not conn.has_hints
    want = [q["expected"]["digest"] for q in qs]
    assert [digest(wp.normalize(q["class"], conn.run(q))) for q in qs] == want
    conn.close()
    monkeypatch.setattr(UnnestedConn, "LOOKUP_SQL", False)  # off: the reader does not attach it
    conn = UnnestedConn(store, "warm", 2, 1.0)
    assert not conn.sql_lookup
    conn.close()
    assert Path(out).exists()
