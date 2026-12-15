"""X0026: recompressed strings keep their row groups and content; the index copy empties exactly the dense rows."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from trace_db.bench import footers, recompress, x0026  # noqa: E402
from trace_db.bench.adapters import parquet_indexed  # noqa: E402


def _strings(path: Path) -> None:
    sizes = [7, 1, 30, 11]
    text, t = [], []
    for g, n in enumerate(sizes):
        for i in range(n):
            text.append(len(text))
            t.append(f"g{g} row {i} " + "abc " * (i + 3))
    tab = pa.table({"text": pa.array(text, pa.int32()), "t": pa.array(t, pa.large_string())})
    with pq.ParquetWriter(path, tab.schema, compression="zstd", use_dictionary=False, write_statistics=["text"]) as w:
        o = 0
        for n in sizes:
            w.write_table(tab.slice(o, n), row_group_size=n)
            o += n


def test_rewrite_keeps_row_groups_and_content(tmp_path: Path) -> None:
    src, dst = tmp_path / "a.parquet", tmp_path / "z" / "a.parquet"
    _strings(src)
    r = x0026.recompress.rewrite(src, dst, 19)
    assert r["groups"] == 4 and r["rows"] == 49
    a, b = pq.ParquetFile(src), pq.ParquetFile(dst)
    assert [a.metadata.row_group(i).num_rows for i in range(4)] == [b.metadata.row_group(i).num_rows for i in range(4)]
    assert b.metadata.row_group(0).column(0).compression == "ZSTD"
    assert a.read().equals(b.read())
    assert recompress.digest(src) == recompress.digest(dst)
    assert not list(dst.parent.glob("*.tmp"))


def test_digest_tells_a_changed_value_and_a_moved_group_boundary(tmp_path: Path) -> None:
    src = tmp_path / "a.parquet"
    _strings(src)
    t = pq.read_table(src)
    other = tmp_path / "b.parquet"
    pq.write_table(t, other, row_group_size=49)  # same rows, one group
    assert recompress.digest(src)[2] != recompress.digest(other)[2]
    c = tmp_path / "c.parquet"
    t2 = t.set_column(1, "t", pa.array([x + "!" if i == 3 else x for i, x in enumerate(t.column("t").to_pylist())]))
    pq.write_table(t2.cast(t.schema), c, row_group_size=7)
    assert recompress.digest(src)[2] != recompress.digest(c)[2]


def test_posting_share_matches_the_reader() -> None:
    assert x0026.POSTING_SHARE == parquet_indexed.POSTING_SHARE
    from trace_db.bench.indexed_build import LONG

    assert x0026.LONG == LONG


def _index(path: Path) -> tuple[Path, np.ndarray]:
    sizes = np.array([10, 100, 1000], np.int64)
    rows = [("a", 0, 2, [1, 2]), ("a", 1, 21, list(range(21))), ("b", 1, 20, list(range(20))),
            ("b", 2, 201, list(range(201))), (x0026.LONG, 0, 9, list(range(9))), ("c", 0, 3, [3, 4, 5]),
            ("c", 1, 5, [1, 2, 3, 4, 5])]  # fmt: skip
    t = pa.table({"term": [r[0] for r in rows], "shard": pa.array([r[1] for r in rows], pa.int32()),
                  "n": pa.array([r[2] for r in rows], pa.int32()),
                  "ids": pa.array([r[3] for r in rows], pa.list_(pa.int32()))})  # fmt: skip
    with pq.ParquetWriter(path, t.schema, compression="zstd") as w:
        w.write_table(t.slice(0, 4), row_group_size=4)
        w.write_table(t.slice(4), row_group_size=3)
    return path, sizes


def test_index_copy_empties_exactly_the_dense_rows(tmp_path: Path) -> None:
    src, sizes = _index(tmp_path / "000.parquet")
    dst = tmp_path / "fc" / "000.parquet"
    r = x0026.rewrite_index(src, dst, sizes)
    assert r["ok"] and r["emptied"] == 3  # limits 2, 20, 200: ("a", 1) 21, ("b", 2) 201 and ("c", 0) 3 are dense
    a, b = pq.ParquetFile(src), pq.ParquetFile(dst)
    assert b.metadata.num_row_groups == 2 and b.metadata.row_group(0).num_rows == 4
    assert b.metadata.row_group(0).column(0).encodings.count("DELTA_BYTE_ARRAY") == 1
    t = b.read()
    assert t.column("n").to_pylist() == a.read().column("n").to_pylist()
    lens = [len(x) for x in t.column("ids").to_pylist()]
    assert lens == [2, 0, 20, 0, 9, 0, 5]
    # the long-word row keeps its ids although it is dense (9 > 0.2 * 10)
    assert t.column("ids").to_pylist()[4] == list(range(9))


def test_alt_footers_are_listed_under_the_mirror_root(tmp_path: Path) -> None:
    root = tmp_path / "z19"
    cat = {"batches": [{"dir": "batches/00000", "shards": [0, 3]}]}
    for s in cat["batches"][0]["shards"]:
        p = root / "batches/00000/shards" / f"{s:05d}" / "strings.parquet"
        p.parent.mkdir(parents=True)
        _strings(p)
    footers.build_alt(root, cat, ("strings",))
    man = json.loads((root / "batches/00000/footers.json").read_text())
    assert man["kinds"] == ["strings"] and man["files"]["footers.parquet"]["rows"] == 2
    got = footers.load_alt(None, cat["batches"], str(root))
    key = f"{root}/batches/00000/shards/00003/strings.parquet"
    assert set(got) >= {key}
    size, tail = got[key]
    assert size == Path(key).stat().st_size
    assert pq.read_metadata(pa.BufferReader(tail)).num_row_groups == 4
    assert footers.load_alt(None, cat["batches"], str(tmp_path / "missing")) == {}
