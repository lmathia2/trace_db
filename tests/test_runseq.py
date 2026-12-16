"""The run tool-sequence table (X0080) answers its queries exactly as the tool-span tables and the oracle do."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("pyarrow")

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from tests.test_tool_edges import world  # noqa: F401  (a fixture)
from trace_db.bench import runseq, tool_edges
from trace_db.bench.workload import digest

pytestmark = pytest.mark.engines

TOOLS = ["Read", "Edit", "Bash", "Write", "webfetch", None]
PARAMS: list[tuple[str, dict[str, Any]]] = [
    ("fail_streak", {"min": 2}),
    ("fail_streak", {"min": 4}),
    ("directly", {"a": "Edit", "b": "Bash"}),
    ("directly", {"a": "Bash", "b": "Bash"}),
    ("directly", {"a": "nope", "b": "Bash"}),
    ("recovery", {"tool": "Edit"}),
    ("recovery", {"tool": "webfetch"}),
    ("unverified", {"edits": ["Edit", "Write"], "runs": ["Bash"]}),
    ("bounds", {"first": "Read", "last": "Bash"}),
    ("bounds", {"first": "Edit", "last": "Write"}),
    ("child_errors", {"min": 1}),
    ("child_errors", {"min": 2}),
    ("siblings", {"a": "Read", "b": "Bash"}),
    ("siblings", {"a": "Edit", "b": "Edit"}),
    ("errors_and_tool", {"tool": "Bash"}),
    ("errors_and_tool", {"tool": "webfetch"}),
]


def _batch(tmp: Path, seed: int, runs: int = 120) -> Path:
    """A store batch with tools.parquet, errors.parquet and runs.parquet of random runs (ties in start time, steps
    without a tool name, parents that are and are not model calls, runs that arrived in two pieces)."""
    rnd = random.Random(seed)
    rows, err_rows, run_rows = [], [], []
    for r in range(runs):
        tid = f"{seed:02d}{r:030d}"
        chats = [f"c{r:05d}{k:03d}" for k in range(rnd.randint(0, 6))]
        t = 1_700_000_000_000_000_000 + r * 10**12
        for k in range(rnd.randint(1, 30)):
            t += rnd.choice([0, 0, 1000, 5000])  # equal start times: span id breaks the tie
            chat = rnd.random() < 0.6 and chats
            rows.append({"trace_id": tid, "span_id": f"s{rnd.randrange(16**8):08x}{k:04d}",
                         "parent_span_id": rnd.choice(chats) if chat else f"x{r:05d}", "start_time": t,
                         "end_time": t + 10, "status_code": rnd.choice([0, 0, 1, 2, 2]),
                         "gen_ai_tool_name": rnd.choice(TOOLS), "source": "s", "parent_is_chat": bool(chat)})  # fmt: skip
        n_err = rnd.choice([0, 0, 1, 3])
        for k in range(n_err):
            err_rows.append({"trace_id": tid, "span_id": f"e{r:05d}{k}", "parent_span_id": None, "status_code": 2,
                             "is_chat": True})  # fmt: skip
        pieces = [n_err] if rnd.random() < 0.7 else [n_err - n_err // 2, n_err // 2]
        for i, n in enumerate(pieces):
            run_rows.append({"trace_id": tid, "run": i, "call_errors": n})
    d = tmp / f"b{seed}" / "batches" / "00000"
    d.mkdir(parents=True)
    tools = pa.Table.from_pylist(rows).cast(pa.schema([
        ("trace_id", pa.string()), ("span_id", pa.string()), ("parent_span_id", pa.string()),
        ("start_time", pa.timestamp("ns")), ("end_time", pa.timestamp("ns")), ("status_code", pa.int8()),
        ("gen_ai_tool_name", pa.string()), ("source", pa.string()), ("parent_is_chat", pa.bool_())]))  # fmt: skip
    rnd.shuffle(rows)
    pq.write_table(tools, d / "tools.parquet")
    pq.write_table(pa.Table.from_pylist(err_rows or [{"trace_id": "", "span_id": "", "parent_span_id": None,
                                                       "status_code": 0, "is_chat": False}]), d / "errors.parquet")  # fmt: skip
    pq.write_table(pa.Table.from_pylist(run_rows), d / "runs.parquet")
    (tmp / f"b{seed}" / "catalog.json").write_text(json.dumps({"batches": [{"dir": "batches/00000"}]}))
    return tmp / f"b{seed}"


def _sql(con: Any, variant: str, p: dict[str, Any]) -> list[list[Any]]:
    sql = tool_edges.SQL[variant]
    rows = con.execute(sql, {k: v for k, v in p.items() if f"${k}" in sql}).fetchall()
    out = []
    for r in rows:  # epoch_ns of the SQL is an int already; times of the table are ns too
        out.append([int(x) if hasattr(x, "__int__") and not isinstance(x, str) else x for x in r])
    return sorted(out, key=json.dumps)


class _Place:
    def __init__(self, root: Path) -> None:
        self.root = str(root)

    def get(self, name: str) -> tuple[bytes | None, str]:
        p = Path(self.root, name)
        return (p.read_bytes() if p.exists() else None), str(p)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_table_matches_the_tool_span_tables(tmp_path: Path, seed: int) -> None:
    store = _batch(tmp_path, seed)
    out = tmp_path / "rs"
    res = runseq.build(store, out, max_gb=1.0, threads=1)
    assert "batches/00000" in res
    assert runseq.build(store, out, max_gb=1.0, threads=1) == {}  # written once
    man = json.loads((out / "batches/00000" / runseq.MANIFEST).read_text())
    assert man["file"]["steps"] == pq.ParquetFile(store / "batches/00000/tools.parquet").metadata.num_rows
    runseq.upload(out, str(store))
    with pytest.raises(RuntimeError):
        runseq.upload(out, str(store))  # never replaces
    con = duckdb.connect()
    d = store / "batches/00000"
    con.execute(f"CREATE VIEW tool_spans AS SELECT * FROM read_parquet('{d}/tools.parquet')")
    con.execute(f"CREATE VIEW error_spans AS SELECT * FROM read_parquet('{d}/errors.parquet')")
    reader = runseq.Reader(con, _Place(store), [{"dir": "batches/00000"}])
    assert reader.ok
    found = 0
    for variant, p in PARAMS:
        q = {"class": "Q", "params": {"variant": variant, **p}}
        got = sorted(reader.run(q), key=json.dumps)
        want = _sql(con, variant, p)
        assert got == want, (variant, p)
        found += bool(want)
    assert found >= len(PARAMS) - 4  # most cases find something


def test_batches_merge_with_one_set_of_tool_codes(tmp_path: Path) -> None:
    """Two batches with different tool names: codes are remapped, answers are those of both batches together."""
    parts, want = [], []
    for seed in (4, 5):
        store = _batch(tmp_path, seed, runs=40)
        out = tmp_path / f"rs{seed}"
        runseq.build(store, out, max_gb=1.0, threads=1)
        d = out / "batches/00000"
        names = json.loads((d / runseq.MANIFEST).read_text())["tools"]
        t = pq.read_table(d / runseq.FILE, columns=["trace_id", "tool"])
        parts.append(runseq.from_arrow(t, names[::-1] if seed == 5 else names))
        con = duckdb.connect()
        tools = f"read_parquet('{store}/batches/00000/tools.parquet')"
        if seed == 5:  # the same codes under reversed names: rename the tools of the reference to match
            con.execute(f"""CREATE VIEW tool_spans AS SELECT * REPLACE (list_extract($r, list_position($n,
                gen_ai_tool_name)) AS gen_ai_tool_name) FROM {tools}""".replace("$r", repr(names[::-1]))
                        .replace("$n", repr(names)))  # fmt: skip
        else:
            con.execute(f"CREATE VIEW tool_spans AS SELECT * FROM {tools}")
        want += _sql(con, "directly", {"a": "Edit", "b": "Bash"})
    s = runseq.merge(parts)
    got = sorted(runseq.answer(s, "directly", {"a": "Edit", "b": "Bash"}), key=json.dumps)
    assert got == sorted(want, key=json.dumps)
    assert digest(got) == digest(sorted(want, key=json.dumps))


def test_unnested_reader_gives_the_oracle_answers(world: dict[str, Any], tmp_path: Path) -> None:  # noqa: F811
    """End to end on the pool fixture: unnested store + tool-span tables + run sequences, frozen digests."""
    from trace_db.bench import unnested_build
    from trace_db.bench import workload_pool as wp
    from trace_db.bench.adapters.parquet_unnested import UnnestedConn

    old: Path = world["home"]
    home = tmp_path / "new"
    unnested_build.run(old / "batches/00000", home / "batches/00000", max_gb=3, workers=2)
    cat = json.loads((old / "catalog.json").read_text())
    (home / "catalog.json").write_text(json.dumps({"batches": [{**cat["batches"][0], "dir": "batches/00000"}]}))
    tool_edges.upload(tool_edges_out(home, tmp_path), str(home))
    runseq.build(home, tmp_path / "rs", max_gb=1.0, threads=1)
    runseq.upload(tmp_path / "rs", str(home))
    qs = [q for q in world["queries"] if q["params"].get("variant") in runseq.VARIANTS]
    assert {q["params"]["variant"] for q in qs} == set(runseq.VARIANTS)
    UnnestedConn.RUNSEQ = True
    try:
        conn = UnnestedConn(home, "warm", 2, 1.0)
        assert conn.runseq is not None and conn.runseq.ok
        got = [digest(wp.normalize(q["class"], conn.run(q))) for q in qs]
        conn.close()
    finally:
        UnnestedConn.RUNSEQ = False
    assert got == [q["expected"]["digest"] for q in qs]


def tool_edges_out(home: Path, tmp: Path) -> Path:
    out = tmp / "edges"
    tool_edges.build(home, out, max_gb=2, threads=2, min_free_gb=0, portion_rows=300)
    return out
