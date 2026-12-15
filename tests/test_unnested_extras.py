"""Unnested store with tool tables, run hints and shard term lists: the same answers, fewer round trips."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

import duckdb

from tests.test_indexed import _whole
from tests.test_workload_search import FIXED, _write_pool
from trace_db.bench import runloc, tool_edges, unnested_build, unnested_extras
from trace_db.bench import workload_pool as wp
from trace_db.bench import workload_search as ws
from trace_db.bench.adapters import parquet_pool as pp
from trace_db.bench.adapters import parquet_unnested as unnested
from trace_db.bench.adapters.parquet_unnested import UnnestedConn
from trace_db.bench.workload import digest

pytestmark = pytest.mark.engines


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp = tmp_path_factory.mktemp("extras")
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


def _digests(home: Path, qs: list[dict[str, Any]]) -> tuple[list[str], UnnestedConn]:
    conn = UnnestedConn(home, "warm", 2, 1.0)
    return [digest(wp.normalize(q["class"], conn.run(q))) for q in qs], conn


def test_hints_cover_every_text_a_run_names(world: dict[str, Any]) -> None:
    home: Path = world["home"]
    out = world["tmp"] / "extras"
    man = unnested_extras.build(home, out, max_gb=2, workers=2, min_free_gb=0)["batches"]["batches/00000"]
    assert man["rungroups"]["rows"] > 0 and man["terms_files"] > 0
    files = f"read_parquet('{home}/batches/00000/shards/*/steps.parquet', filename = true)"
    n = duckdb.execute(f"SELECT count(DISTINCT (filename, run)) FROM {files} WHERE record_id IS NOT NULL").fetchone()
    assert n is not None and 0 < man["rungroups"]["rows"] <= n[0]
    # terms are the distinct, sorted term column of the words
    for d in sorted((home / "batches/00000/shards").iterdir())[:3]:
        want = duckdb.execute(f"SELECT DISTINCT term FROM '{d}/words.parquet' ORDER BY term").fetchall()
        got = duckdb.execute(f"SELECT term FROM '{out}/batches/00000/shards/{d.name}/terms.parquet'").fetchall()
        assert got == want
    # a second build changes nothing
    f = out / "batches/00000/rungroups.parquet"
    stamp = f.stat().st_mtime_ns
    unnested_extras.build(home, out, max_gb=2, workers=2, min_free_gb=0)
    assert f.stat().st_mtime_ns == stamp


def test_same_answers_with_all_additions(world: dict[str, Any]) -> None:
    home, tmp, qs = world["home"], world["tmp"], world["queries"]
    want = [q["expected"]["digest"] for q in qs]
    before, conn = _digests(home, qs)
    assert not conn.has_tools and not conn.has_hints
    conn.close()
    assert before == want
    mixed = tmp / "mixed"  # a copy: hard links of the store, plus the new files
    shutil.copytree(home, mixed, copy_function=os.link)
    tool_edges.build(home, tmp / "edges", max_gb=2, threads=2, min_free_gb=0)
    unnested_extras.build(home, tmp / "extras", max_gb=2, workers=2, min_free_gb=0)
    tool_edges.upload(tmp / "edges", str(mixed))
    unnested_extras.upload(tmp / "extras", str(mixed))
    after, conn = _digests(mixed, qs)
    assert conn.has_tools and conn.has_hints and all(conn.has_terms)
    conn.close()
    assert after == want
    # the reader really takes the hinted path for runs: one call per run fetches records and strings together
    conn = UnnestedConn(mixed, "warm", 2, 1.0)
    reads: list[str] = []
    real = conn.texts.read

    def spy(path: str, groups: list[int]) -> Any:
        reads.append(Path(path).name)
        return real(path, groups)

    conn.texts.read = spy  # type: ignore[method-assign]
    used = []
    real_hinted = conn._hinted
    conn._hinted = lambda s, i: used.append(real_hinted(s, i)) or used[-1]  # type: ignore[method-assign]
    q = next(q for q in qs if q["class"] == "Q7_reconstruct")
    assert digest(wp.normalize(q["class"], conn.run(q))) == q["expected"]["digest"]
    assert "rungroups.parquet" in reads and "records.parquet" in reads and "strings.parquet" in reads
    assert used and all(x is not None for x in used)  # no fallback to the two serial reads
    conn.close()


def test_shard_term_lists_replace_the_word_lists(world: dict[str, Any]) -> None:
    home, tmp = world["home"], world["tmp"]
    unnested_extras.build(home, tmp / "extras", max_gb=2, workers=2, min_free_gb=0)
    only = tmp / "only_terms"  # no words.parquet: as on S3
    shutil.copytree(home, only, ignore=shutil.ignore_patterns("words.parquet"), copy_function=shutil.copyfile)
    unnested_extras.upload(tmp / "extras", str(only))
    old, new = UnnestedConn(home, "warm", 2, 1.0), UnnestedConn(only, "warm", 2, 1.0)
    assert old._has_words(0) and new._has_words(0)
    assert not list(only.glob("**/words.parquet"))
    unnested.OWN_LISTS_BELOW = 1.0
    try:
        for t in ("Traceback", "needle", "e", "zzz"):
            for shards in ([0], list(range(len(new.shards)))):
                a = {s: None if c is None else c.to_pylist() for s, c in old.candidates(t, shards).items()}
                b = {s: None if c is None else c.to_pylist() for s, c in new.candidates(t, shards).items()}
                assert a == b, t
    finally:
        unnested.OWN_LISTS_BELOW = 0.5
    old.close()
    new.close()


def test_runloc_names_shard_run_and_hints_in_one_row(world: dict[str, Any]) -> None:
    home, tmp, qs = world["home"], world["tmp"], world["queries"]
    unnested_extras.build(home, tmp / "extras", max_gb=2, workers=2, min_free_gb=0)
    man = runloc.build(home, tmp / "loc", extras=tmp / "extras", max_gb=2, min_free_gb=0)["batches"]["batches/00000"]
    f = tmp / "loc/batches/00000/runloc.parquet"
    n = duckdb.execute(f"SELECT count(*) FROM '{home}/batches/00000/runs.parquet'").fetchone()
    assert (
        n is not None
        and man["files"]["runloc.parquet"]["rows"] == n[0]
        and man["files"]["runloc.parquet"]["hinted"] > 0
    )
    # the same (shard, run) as the runs table, sorted by trace id, with the hint of rungroups
    got = duckdb.execute(f"SELECT trace_id, shard, run FROM '{f}'").fetchall()
    want = duckdb.execute(
        f"SELECT trace_id, shard, run FROM '{home}/batches/00000/runs.parquet' ORDER BY 1, 2, 3"
    ).fetchall()
    assert got == want
    same = duckdb.execute(f"""SELECT count(*) FROM '{f}' l JOIN '{tmp}/extras/batches/00000/rungroups.parquet' g
        ON g.key = (l.shard::BIGINT << 32) | l.run WHERE l.rec = g.rec AND l.strs = g.strs""").fetchone()
    assert same is not None and same[0] == man["files"]["runloc.parquet"]["hinted"]
    # a reader with the file answers as before, and fetches records and strings from the look-up alone
    mixed = tmp / "mixed_loc"
    shutil.copytree(home, mixed, copy_function=os.link)
    tool_edges.build(home, tmp / "edges2", max_gb=2, threads=2, min_free_gb=0)
    tool_edges.upload(tmp / "edges2", str(mixed))
    runloc.upload(tmp / "loc", str(mixed))
    with pytest.raises(RuntimeError):
        runloc.upload(tmp / "loc", str(mixed))  # never replaces
    conn = UnnestedConn(mixed, "warm", 2, 1.0)
    assert conn.has_runloc and conn.has_hints and not any(conn.hint_files)
    reads: list[str] = []
    real = conn.texts.read

    def spy(path: str, groups: list[int]) -> Any:
        reads.append(Path(path).name)
        return real(path, groups)

    conn.texts.read = spy  # type: ignore[method-assign]
    used = []
    real_hinted = conn._hinted
    conn._hinted = lambda s, i: used.append(real_hinted(s, i)) or used[-1]  # type: ignore[method-assign]
    for q in qs:
        assert digest(wp.normalize(q["class"], conn.run(q))) == q["expected"]["digest"]
    assert "rungroups.parquet" not in reads and "records.parquet" in reads and "strings.parquet" in reads
    assert used and all(x is not None for x in used)
    # the in-memory look-up gives what the file says, for every run
    loc = conn._locator_table()
    rows = duckdb.execute(f"SELECT trace_id, shard, run, rec, strs FROM '{f}'").fetchall()
    assert len(loc) == len(rows)
    for tid, shard, run, rec, strs in rows:
        assert (shard, run, rec, strs or []) in loc.find(tid)
    assert loc.find("0" * 32) == [] and loc.find("not hex") == [] and loc.find("ab") == []
    conn.close()


def _old_assemble(records: Any, strings: Any) -> Any:
    import pyarrow as pa

    from trace_db.unnest import join

    parts = records.column("parts").to_pylist()
    at = dict(zip(strings.column("text").to_pylist(), strings.column("t").to_pylist(), strict=True))
    texts = [at[p[1]] if p[0] < 0 else join(at[p[0]], [at[x] for x in p[1:]]) for p in parts]
    return pa.table({"text": records.column("text"), "t": pa.array(texts, pa.large_string())})


def test_assemble_matches_the_per_record_join() -> None:
    import pyarrow as pa

    from trace_db.unnest import split

    docs = ['{"a": [1, "x"], "b": "hello"}', '["p", "q", {"k": "v"}]', "plain text", "[]"]
    strings: dict[str, int] = {}
    parts = []
    for d in docs:
        got = split(d)
        if got is None:
            continue
        shape, texts = got
        ids = [strings.setdefault(t, len(strings)) for t in texts]
        parts.append([strings.setdefault(shape, len(strings)), *ids])
    plain = [strings.setdefault(f"one string {i}", len(strings)) for i in range(3)]
    parts += [[-1, i] for i in plain]
    order = list(reversed(range(len(strings))))  # strings arrive in any order
    keys = list(strings)
    recs = pa.table({"text": pa.array(range(100, 100 + len(parts)), pa.int32()),
                     "parts": pa.array(parts, pa.list_(pa.int32()))})  # fmt: skip
    strs = pa.table({"text": pa.array(order, pa.int32()), "t": pa.array([keys[i] for i in order], pa.large_string())})
    assert len(parts) > 4
    assert unnested.UnnestedConn._assemble(recs, strs).equals(_old_assemble(recs, strs))
    with pytest.raises(KeyError):
        unnested.UnnestedConn._assemble(recs, strs.slice(1))


def test_route_overrides_one_class_and_restores() -> None:
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from trace_db.bench.adapters.parquet_unnested import UnnestedConn

    conn = object.__new__(UnnestedConn)
    conn._alt = {}
    conn.PIPELINE, conn.ERRTEXT, conn.pool = True, True, ThreadPoolExecutor(2)
    conn.texts = SimpleNamespace(requests=ThreadPoolExecutor(2), keep=32)  # type: ignore[assignment]
    seen: list[tuple[bool, bool, int, int]] = []

    def fake(q: dict[str, object]) -> str:
        seen.append((conn.PIPELINE, conn.ERRTEXT, conn.texts.keep, conn.pool._max_workers))
        return "ok"

    conn._run = fake  # type: ignore[method-assign]
    own = conn.pool
    try:
        UnnestedConn.ROUTE = {"Q1": {"pipeline": False, "errtext": False, "pool": 3, "keep": 250}}
        assert conn.run({"class": "Q1"}) == "ok" and conn.run({"class": "Q9"}) == "ok"
        assert seen == [(False, False, 250, 3), (True, True, 32, 2)]
        assert conn.pool is own and conn.texts.keep == 32
    finally:
        UnnestedConn.ROUTE = {}
        for p in (own, conn.texts.requests, *conn._alt.values()):
            p.shutdown()
