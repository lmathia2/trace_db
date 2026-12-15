"""Word pairs next to the unnested store: the index holds exactly the adjacent words of every string, and phrase
searches give the same answers as without it, while looking at fewer blocks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

import numpy as np
import pyarrow.parquet as pq

from tests.test_indexed import _whole, plain  # noqa: F401  (a fixture)
from trace_db.bench import pairs_build, unnested_build
from trace_db.bench.adapters.parquet_unnested import UnnestedConn
from trace_db.bench.indexed_build import LONG, MAX_TERM, WORD, fold
from trace_db.bench.workload_pool import normalize

pytestmark = pytest.mark.engines

PHRASES = [
    "exit code 0", "code 0", "most recent call", "call last):\n  no such", 'look\n"quoted', "shared rules shared",
    "rules shared", "ules shar", "task 3", "done 1", "zzz yyy", "rules  shared", "code: 0", "x" * 50 + "needle",
    "İstanbul STRASSE", "STRASSE ſet", "fine, exit", "e, e", "Traceback (most", "100%_done",
]  # fmt: skip
OPTIONS = {"plain": {}, "sep": {"sep": True}, "sepcb": {"sep": True, "blocks": True, "min_n": 3}}


@pytest.fixture(scope="module")
def stores(plain: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:  # noqa: F811
    tmp = tmp_path_factory.mktemp("pairs")
    _whole(plain, tmp / "old")
    base = tmp / "base"
    unnested_build.run(tmp / "old/batches/00000", base / "batches/00000", max_gb=3, workers=2)
    cat = json.loads((tmp / "old/catalog.json").read_text())
    (base / "catalog.json").write_text(json.dumps({"batches": [{**cat["batches"][0], "dir": "batches/00000"}]}))
    out = {"base": base}
    for name, opt in OPTIONS.items():
        pairs_build.run(base, tmp / name, max_gb=3, workers=2, parts=3, opt=opt)
        out[name] = tmp / name
    return out


def _expected(store: Path, opt: dict[str, Any]) -> set[tuple[str, int, int]]:
    """(pair, shard, string or block) worked out in Python from the strings."""
    bd = store / "batches/00000"
    common = set(pq.read_table(bd / "common.parquet").column("term").to_pylist()) if opt.get("min_n") else None
    out = set()
    for line in (bd / "shards.jsonl").read_text().splitlines():
        v = json.loads(line)
        f = pq.ParquetFile(bd / "shards" / f"{v['shard']:05d}" / "strings.parquet")
        first = np.cumsum([0] + [f.metadata.row_group(i).num_rows for i in range(f.metadata.num_row_groups)])
        t = f.read()
        for text, s in zip(t.column("text").to_pylist(), t.column("t").to_pylist(), strict=True):
            if text >= v["searched"]:
                continue
            x = fold(s)
            ms = list(re.finditer(WORD, x))
            for m, n in zip(ms, ms[1:], strict=False):
                a, b = (w.group() if len(w.group()) <= MAX_TERM else LONG for w in (m, n))
                if common is not None and not (a in common and b in common):
                    continue
                sep = pairs_build.separator(x[m.end() : n.start()]) if opt.get("sep") else None
                at = int(np.searchsorted(first, text, side="right") - 1) if opt.get("blocks") else text
                out.add((pairs_build.pair(a, sep, b), v["shard"], at))
    return out


@pytest.mark.parametrize("name", list(OPTIONS))
def test_round_trip(stores: dict[str, Path], name: str) -> None:
    got = set()
    for f in sorted((stores[name] / "batches/00000/pairs").glob("*.parquet")):
        for r in pq.read_table(f).to_pylist():
            assert r["n"] == len(r["ids"]) == len(set(r["ids"]))
            got |= {(r["term"], r["shard"], i) for i in r["ids"]}
    assert got == _expected(stores[name], OPTIONS[name])
    groups = pq.read_table(stores[name] / "batches/00000/pairs.parquet").to_pylist()
    assert all(g["sep"] == bool(OPTIONS[name].get("sep")) for g in groups)


@pytest.mark.parametrize("name", list(OPTIONS))
def test_same_answers(stores: dict[str, Path], name: str) -> None:
    old, new = UnnestedConn(stores["base"], "warm", 2, 1.0), UnnestedConn(stores[name], "warm", 2, 1.0)
    assert "pairs" in new.ix and "pairs" not in old.ix
    fewer = 0
    for p in PHRASES:
        for q in ({"class": "Q8_exact", "params": {"variant": "needle", "text": p}},
                  {"class": "Q4_text_search", "params": {"phrase": p}}):  # fmt: skip
            assert normalize(q["class"], old.run(q)) == normalize(q["class"], new.run(q)), (name, p)
        old.run({"class": "Q8_exact", "params": {"variant": "needle", "text": p}})
        seen = old.looked_at
        new.run({"class": "Q8_exact", "params": {"variant": "needle", "text": p}})
        assert new.looked_at <= seen, p
        fewer += new.looked_at < seen
    assert fewer >= 3
    q = {"class": "Q16_pattern", "params": {"variant": "regex", "pattern": r"exit code \d", "ignore_case": True}}
    assert normalize(q["class"], old.run(q)) == normalize(q["class"], new.run(q))
    old.close()
    new.close()


def test_store_untouched(stores: dict[str, Path]) -> None:
    """The pairs are an addition: the store they were made from has no new files."""
    assert not list((stores["base"] / "batches/00000").glob("pairs*"))
    assert not list((stores["base"] / "batches/00000/shards").glob("*/pairs.parquet"))
