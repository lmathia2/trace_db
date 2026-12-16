"""The unnested store: the same answers as the indexed store it was made from, the text stored as a person reads it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

import duckdb  # noqa: E402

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
    # a needle is a part of the record's JSON text (as the oracle has it), escapes and quotes included
    found = 0
    for t in ('look\n"quoted"', '"quoted', "call last):\n  no such", "Traceback", "needle", "zzz", '\\"quoted'):
        for x in _escaped(t):
            q = {"class": "Q8_exact", "params": {"variant": "needle", "text": x}}
            mine = {tuple(r) for r in new.run(q)}
            assert mine == {tuple(r) for r in old.run(q)}, x
            found += bool(mine)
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


def _parts_of_json(records: list[str]) -> list[str]:
    """Parts of records' JSON text around quotes, escapes and separators, from every offset near them."""
    out = set()
    for r in records:
        for k in [i for i, c in enumerate(r) if c in '"\\,:'][:12]:
            for a in (0, 1, 2, 5, 9):
                for n in (3, 8, 16):
                    if k - a >= 0 and k - a + n <= len(r):
                        out.add(r[k - a : k - a + n])
    return sorted(out)


def test_needles_across_the_json_of_a_record(plain: Path, tmp_path: Path) -> None:  # noqa: F811
    """A needle cut from a record's JSON text across a string's quotes, an escape or a separator finds what the
    oracle finds (``phrase in record``): the held-out Q8 needles that the unnested reader missed."""
    _whole(plain, tmp_path / "old")
    new_home = tmp_path / "new"
    unnested_build.run(tmp_path / "old/batches/00000", new_home / "batches/00000", max_gb=3, workers=2)
    cat = json.loads((tmp_path / "old/catalog.json").read_text())
    (new_home / "catalog.json").write_text(json.dumps({"batches": [{**cat["batches"][0], "dir": "batches/00000"}]}))
    rows = duckdb.execute(f"SELECT trace_id, span_id, record FROM read_parquet('{plain}/date=*/*.parquet') "
                      "WHERE record IS NOT NULL").fetchall()  # fmt: skip
    records = sorted({r[2] for r in rows if r[2].startswith("{")})
    assert any("\\" in r for r in records)
    needles = _parts_of_json(records)
    assert len(needles) > 50 and sum('"' in t for t in needles) > 20
    old = (UnnestedConn.PIPELINE, IndexedConn.ERRTEXT)
    for flags in ((False, False), (True, True)):  # as built, and as the final design reads
        UnnestedConn.PIPELINE, IndexedConn.ERRTEXT = flags
        conn = UnnestedConn(new_home, "warm", 2, 1.0)
        try:
            for t in needles:
                want = sorted([a, b] for a, b, rec in rows if t in rec)
                got = normalize("Q8_exact", conn.run({"class": "Q8_exact", "params": {"variant": "needle", "text": t}}))
                assert got == want, (t, len(got), len(want))
        finally:
            conn.close()
            UnnestedConn.PIPELINE, IndexedConn.ERRTEXT = old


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
