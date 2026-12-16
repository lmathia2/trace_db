"""The indexed store: same answers as the span table, whole, in daily batches, and after merging."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

import duckdb

from trace_db.bench import indexed_build, pool
from trace_db.bench import indexed_update as up
from trace_db.bench.adapters import parquet_pool as pp
from trace_db.bench.adapters.parquet_indexed import IndexedConn, literals, needles
from trace_db.bench.workload_pool import normalize

pytestmark = pytest.mark.engines
LONG_WORD = "x" * 50 + "needle" + "y" * 50
RESULTS = [
    "Traceback (most recent call last):\n  no such file",
    "fine, exit code 0",
    "İstanbul STRASSE ſet",
    LONG_WORD,
    "100%_done",
]


def _traj(i: int) -> dict[str, Any]:
    return {"model": "m", "messages": [
        {"role": "system", "content": "shared rules " * 20},
        {"role": "user", "content": f"task {i % 5}"},
        {"role": "assistant", "content": f"look\n\"quoted\" {i}"},
        {"role": "user", "content": RESULTS[i % len(RESULTS)]},
        {"role": "assistant", "content": f"done {i}"}]}  # fmt: skip


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("plain")
    tasks = []
    for n, r in (("a", range(16)), ("b", range(10, 24))):
        f = tmp / f"{n}.jsonl"
        f.write_text("\n".join(json.dumps(_traj(i)) for i in r))
        tasks.append({"repo": f"org/{n}", "revision": "r", "dir": str(tmp), "id": n,
                      "files": [(f.name, f.name, f.stat().st_size)]})  # fmt: skip
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pool, "plan", lambda _pool, _only=None: tasks)
        assert pool.build(workers=1, pool=tmp / "pool", min_free_gb=0)["converted"] == 30
    assert pp.load(tmp / "pool", tmp / "store", workers=1, min_free_gb=0, part_bytes=40_000)["failed"] == 0
    return tmp / "store"


def _landing(plain: Path, out: Path, where: str, rows: str = "true") -> Path:
    (out / "date=d").mkdir(parents=True)
    duckdb.execute(
        f"COPY (SELECT * FROM '{plain}/traces.parquet' WHERE {where}) TO '{out}/traces.parquet' (FORMAT parquet)"
    )
    duckdb.execute(f"""COPY (SELECT * EXCLUDE (file_row_number, filename) FROM
        read_parquet('{plain}/date=*/*.parquet', file_row_number = true, filename = true, hive_partitioning = false)
        WHERE trace_id IN (SELECT trace_id FROM '{out}/traces.parquet') AND ({rows}) ORDER BY filename, file_row_number)
        TO '{out}/date=d/part-00000.parquet' (FORMAT parquet)""")  # fmt: skip
    return out


def _whole(plain: Path, home: Path) -> None:
    indexed_build.run(home / "batches/00000", plain, max_gb=3, quiet=True, shard_bytes=30_000)
    up.publish(home, [up.entry(home, 0)], 0)


def _same(plain: Path, home: Path) -> int:
    old = pp.PoolConn(
        [str(f) for f in sorted(plain.glob("date=*/*.parquet"))], str(plain / "traces.parquet"), "warm", 2, 1.0
    )
    new = IndexedConn(home, "warm", 2, 1.0)
    qs: list[dict[str, Any]] = [
        {"class": "Q6_cohort", "params": {"variant": v}} for v in ("by_source", "by_outcome", "by_source_model")
    ]
    for t in (
        "Traceback",
        "traceback",
        "race",
        "look\\n",
        "exit code 0",
        "İst",
        "ſet",
        "needle",
        "xneedley",
        "%_d",
        '\\"quoted',
        "zzz",
        "e",
        ", ",
    ):
        qs.append({"class": "Q8_exact", "params": {"variant": "needle", "text": t}})
        qs.append({"class": "Q4_text_search", "params": {"phrase": t}})
    for pat, fold in (("exit code \\d", False), ("TRACEBACK|done", True), ("no such (file|dir)", False)):
        qs.append({"class": "Q16_pattern", "params": {"variant": "regex", "pattern": pat, "ignore_case": fold}})
    for (t,) in old.con.execute("SELECT DISTINCT trace_id FROM spans").fetchall():
        qs += [{"class": c, "params": {"trace_id": t}} for c in ("Q1_trace_open", "Q5_retry_chain", "Q7_reconstruct")]
    filled = 0
    for q in qs:
        a, b = normalize(q["class"], old.run(q)), normalize(q["class"], new.run(q))
        assert a == b, q
        filled += bool(a)
    old.close()
    new.close()
    return filled


def test_same_answers_as_the_span_table(plain: Path, tmp_path: Path) -> None:
    _whole(plain, tmp_path)
    assert len(up.catalog(tmp_path)["batches"][0]["shards"]) > 1
    assert _same(plain, tmp_path) > 100


def test_batches_repeats_pieces_and_merging(plain: Path, tmp_path: Path) -> None:
    h = "hash(trace_id) % 3"
    cut = duckdb.execute(f"SELECT min(trace_id) FROM '{plain}/traces.parquet' WHERE {h} = 1").fetchall()[0][0]
    indexed_build.run(tmp_path / "batches/00000", _landing(plain, tmp_path / "in0", f"{h} = 0"), max_gb=3, quiet=True)
    up.publish(tmp_path, [up.entry(tmp_path, 0)], 0)
    reader = IndexedConn(tmp_path, "warm", 1, 1.0)
    before = reader.con.execute("SELECT count(*) FROM runs").fetchall()

    first = _landing(plain, tmp_path / "in1", f"{h} = 1", f"trace_id <> '{cut}' OR step IS NULL OR step < 2")
    t = first / "traces.parquet"  # the cut run is not complete yet, so its digest differs
    duckdb.execute(
        f"COPY (SELECT * REPLACE (if(trace_id = '{cut}', 'partial', sha256) AS sha256) FROM '{t}') TO '{t}.x' (FORMAT parquet)"
    )
    shutil.move(f"{t}.x", t)
    assert up.append(tmp_path, first)["continued"] == 0
    again = up.append(tmp_path, first)
    assert again["new"] == 0 and again["version"] == 2  # nothing new, nothing published
    third = _landing(plain, tmp_path / "in2", f"{h} = 2 OR trace_id = '{cut}'")
    part = third / "date=d" / "part-00000.parquet"  # a second file in which no row lacks a name of the service
    duckdb.execute(
        f"COPY (SELECT * FROM '{part}' WHERE gen_ai_operation_name IS NOT NULL) TO '{third}/date=d/part-00001.parquet'"
    )
    duckdb.execute(f"COPY (SELECT * FROM '{part}' WHERE gen_ai_operation_name IS NULL) TO '{part}.x' (FORMAT parquet)")
    shutil.move(f"{part}.x", part)
    last = up.append(tmp_path, third)
    assert last["continued"] == 1

    assert reader.con.execute("SELECT count(*) FROM runs").fetchall() == before  # an open reader keeps its version
    reader.close()
    assert _same(plain, tmp_path) > 100
    up.merge(tmp_path, [0, 1, 2], next(plain.glob("date=*/*.parquet")), max_gb=3, shard_bytes=30_000)
    assert len(up.catalog(tmp_path)["batches"]) == 1 and up.sweep(tmp_path) == 3
    assert _same(plain, tmp_path) > 100


def test_publish_refuses_a_stale_version_and_an_unfinished_batch(plain: Path, tmp_path: Path) -> None:
    _whole(plain, tmp_path)
    done = up.catalog(tmp_path)["batches"]
    with pytest.raises(up.Conflict):
        up.publish(tmp_path, done, 0)
    with pytest.raises(RuntimeError, match="lacks shard"):
        up.publish(tmp_path, [{**done[0], "dir": "batches/00001", "shards": [99]}], 1)
    assert up.catalog(tmp_path)["version"] == 1


def test_words_and_literals() -> None:
    assert needles("exit code 0") == [("exit", True, False), ("code", False, False), ("0", False, True)]
    assert needles(" code ") == [("code", False, False)]
    assert literals("exit code \\d+") == ["exit code "]
    assert literals("a|b") == []


def test_python_and_duckdb_fold_every_character_alike() -> None:
    chars = [chr(c) for c in range(1, 0x110000) if not 0xD800 <= c < 0xE000]
    sql = f"SELECT string_agg(regexp_replace({indexed_build.FOLD_SQL}, '[^a-z0-9_]', '.', 'g'), '|' ORDER BY n) FROM x"
    con = duckdb.connect()
    con.execute("CREATE TABLE x AS SELECT unnest($1) AS t, unnest(range($2)) AS n", [chars, len(chars)])
    theirs = con.execute(sql).fetchall()[0][0].split("|")
    ours = ["".join(x if re.fullmatch("[a-z0-9_]", x) else "." for x in indexed_build.fold(c)) for c in chars]
    assert [c for c, a, b in zip(chars, ours, theirs, strict=True) if a != b and (a.strip(".") or b.strip("."))] == []


def test_steps_projection_and_prewarm_keep_the_answers(
    plain: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(IndexedConn, "PROJECT", True)
    monkeypatch.setattr(IndexedConn, "PREWARM", True)
    _whole(plain, tmp_path)
    assert _same(plain, tmp_path) > 100
