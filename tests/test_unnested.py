"""The unnested store: the same answers as the indexed store it was made from, and text found as a person reads it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

from tests.test_indexed import _whole, plain  # noqa: F401  (a fixture)
from trace_db.bench import unnested_build
from trace_db.bench.adapters import parquet_unnested as unnested
from trace_db.bench.adapters.parquet_indexed import IndexedConn
from trace_db.bench.adapters.parquet_unnested import UnnestedConn
from trace_db.bench.workload_pool import normalize

pytestmark = pytest.mark.engines


def _escaped(p: str) -> list[str]:
    """The phrase as JSON writes it, inside one, two or three strings."""
    out = set()
    for a in (False, True):
        x = p
        for _ in range(3):
            x = json.dumps(x, ensure_ascii=a)[1:-1]
            out.add(x)
    return sorted(out)


def test_same_answers_and_readable_text(plain: Path, tmp_path: Path) -> None:  # noqa: F811
    _whole(plain, tmp_path / "old")
    new_home = tmp_path / "new"
    unnested_build.run(tmp_path / "old/batches/00000", new_home / "batches/00000", max_gb=3, workers=2)
    cat = json.loads((tmp_path / "old/catalog.json").read_text())
    (new_home / "catalog.json").write_text(json.dumps({"batches": [{**cat["batches"][0], "dir": "batches/00000"}]}))
    old, new = IndexedConn(tmp_path / "old", "warm", 2, 1.0), UnnestedConn(new_home, "warm", 2, 1.0)
    qs: list[dict[str, Any]] = [{"class": "Q6_cohort", "params": {"variant": "by_source"}}]
    for (t,) in old.con.execute("SELECT DISTINCT trace_id FROM spans").fetchall():
        qs += [{"class": c, "params": {"trace_id": t}} for c in ("Q1_trace_open", "Q5_retry_chain", "Q7_reconstruct")]
    for t in ("Traceback", "exit code 0", "needle", "İst", "zzz", "e"):
        qs.append({"class": "Q4_text_search", "params": {"phrase": t}})
    for q in qs:
        assert normalize(q["class"], old.run(q)) == normalize(q["class"], new.run(q)), q
    found = 0
    for t in ('look\n"quoted"', '"quoted', "call last):\n  no such", "Traceback", "needle", "zzz"):
        q = {"class": "Q8_exact", "params": {"variant": "needle", "text": t}}
        want = set()
        for x in _escaped(t):
            want |= {tuple(r) for r in old.run({**q, "params": {**q["params"], "text": x}})}
        got = {tuple(r) for r in new.run(q)}
        assert got == want, t
        found += bool(got)
    q = {"class": "Q8_exact", "params": {"variant": "needle", "text": '\\"quoted'}}  # the encoding is not text
    assert old.run(q) and not new.run(q)
    assert found == 5
    # the window around a step: only the window's records are put together
    for t, s in old.con.execute("SELECT trace_id, span_id FROM spans WHERE record_id IS NOT NULL LIMIT 3").fetchall():
        q = {"class": "Q11_window", "params": {"variant": "around", "trace_id": t, "span_id": s, "k": 2}}
        assert normalize(q["class"], old.run(q)) == normalize(q["class"], new.run(q)), q
    # a search limited to some shards finds the same terms in their own word lists as in the vocabulary
    assert new._has_words(0)
    for t in ("Traceback", "needle", "e", "zzz"):
        for shards in ([0], list(range(len(new.shards)))):
            got = {}
            for share in (0.0, 1.0):
                unnested.OWN_LISTS_BELOW = share
                got[share] = {s: None if c is None else c.to_pylist() for s, c in new.candidates(t, shards).items()}
            unnested.OWN_LISTS_BELOW = 0.5
            assert got[0.0] == got[1.0], t
    old.close()
    new.close()


def test_projected_run_reads(plain: Path, tmp_path: Path) -> None:  # noqa: F811
    """Run reads that decode only the named steps columns answer as whole-row reads do, and every SQL has a column set."""
    _whole(plain, tmp_path / "old")
    new_home = tmp_path / "new"
    unnested_build.run(tmp_path / "old/batches/00000", new_home / "batches/00000", max_gb=3, workers=2)
    cat = json.loads((tmp_path / "old/catalog.json").read_text())
    (new_home / "catalog.json").write_text(json.dumps({"batches": [{**cat["batches"][0], "dir": "batches/00000"}]}))
    plain_conn = UnnestedConn(new_home, "warm", 2, 1.0)
    qs: list[dict[str, Any]] = []
    for t, s in plain_conn.con.execute(
        "SELECT trace_id, span_id FROM spans WHERE gen_ai_operation_name = 'chat'"
    ).fetchall():
        qs.append({"class": "Q2_call_input", "params": {"trace_id": t, "span_id": s}})
        qs.append({"class": "Q11_window", "params": {"variant": "around", "trace_id": t, "span_id": s, "k": 2}})
        qs.append({"class": "Q14_chain", "params": {"variant": "tool_result", "trace_id": t, "span_id": s}})
    for (t,) in plain_conn.con.execute("SELECT DISTINCT trace_id FROM spans").fetchall():
        qs += [{"class": c, "params": {"trace_id": t}} for c in ("Q1_trace_open", "Q5_retry_chain", "Q7_reconstruct")]
    want = {i: normalize(q["class"], plain_conn.run(q)) for i, q in enumerate(qs)}
    plain_conn.close()
    UnnestedConn.PROJECT = UnnestedConn.EAGER_INPUT = True
    try:
        conn = UnnestedConn(new_home, "warm", 2, 1.0)
        for i, q in enumerate(qs):
            assert normalize(q["class"], conn.run(q)) == want[i], q["class"]
        names = set(conn._names or [])
        assert names
        every = [*unnested.parquet_pool.SQL_POOL.values(), *unnested.pool_search.SQL.values()]
        for sql in every:
            cols = conn.step_columns(sql)
            if "SELECT *" in sql:
                assert cols is None
            else:
                assert cols is not None and set(cols) <= names and {"trace_id", "span_id", "run"} <= set(cols), sql
        conn.close()
    finally:
        UnnestedConn.PROJECT = UnnestedConn.EAGER_INPUT = False
