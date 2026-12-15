"""The partial-word lookup finds exactly the terms the vocabulary scan finds."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

from tests.test_indexed import _whole, plain  # noqa: F401  (a fixture)
from trace_db.bench import termgrams, unnested_build
from trace_db.bench.adapters.parquet_unnested import UnnestedConn
from trace_db.bench.workload_pool import normalize

pytestmark = pytest.mark.engines


def _vocab(path: Path, terms: list[str]) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rev = sorted({t[::-1] for t in terms} | {termgrams.LONG_STORED})
    pq.write_table(pa.table({"term": rev, "n": [1] * len(rev)}), path, row_group_size=37)


def test_lookup_equals_scan(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    rnd = random.Random(7)
    words = ["error", "ratelimit", "timeout", "retry", "_id", "abc", "zz9"]
    terms = []
    for _ in range(3000):
        alpha = "abcdef0123" if rnd.random() < 0.5 else termgrams.ALPHABET
        t = "".join(rnd.choice(alpha) for _ in range(rnd.randint(1, 20)))
        if rnd.random() < 0.3:
            w = rnd.choice(words)
            i = rnd.randint(0, len(t))
            t = t[:i] + w + t[i:]
        terms.append(t[:64])
    terms += ["error", "rror", "e", "ee", "eee"]
    _vocab(tmp_path / "vocab.parquet", terms)
    meta = termgrams.build(tmp_path / "vocab.parquet", tmp_path / "tg", block=4, groups_per_part=3, workers=2,
                           budget_gb=2, log=lambda _s: None)  # fmt: skip
    rows = meta["terms"]
    assert meta["blocks"] == (rows // 37) * 10 + (rows % 37 + 3) // 4  # blocks of 4 within row groups of 37
    uniq = sorted(set(terms))
    with ThreadPoolExecutor(4) as pool:
        tg = termgrams.TermGrams(str(tmp_path / "tg"), termgrams.local_read,
                                 pq.read_table, pool)  # fmt: skip
        probes = [*words, "rror", "e", "ee", "0", "~", "qqqqq", "rorr"]
        probes += [t[a : a + n] for t in rnd.sample(uniq, 150) for n in (rnd.randint(1, 6),) for a in
                   (rnd.randint(0, max(0, len(t) - n)),)]  # fmt: skip
        probes += [t[-rnd.randint(1, len(t)) :] for t in rnd.sample(uniq, 100)]
        for w in probes:
            got = tg.find(w, True)
            if len(w) < termgrams.N:
                assert got is None
            else:
                assert got == sorted(t for t in uniq if w in t), w
            assert tg.find(w, False) == sorted(t for t in uniq if t.endswith(w)), w


def test_reader_same_answers_with_grams(plain: Path, tmp_path: Path) -> None:  # noqa: F811
    _whole(plain, tmp_path / "old")
    home = tmp_path / "new"
    unnested_build.run(tmp_path / "old/batches/00000", home / "batches/00000", max_gb=3, workers=2)
    cat = json.loads((tmp_path / "old/catalog.json").read_text())
    (home / "catalog.json").write_text(json.dumps({"batches": [{**cat["batches"][0], "dir": "batches/00000"}]}))
    grams = tmp_path / "grams"
    assert termgrams.link_store(home, grams) > 0
    termgrams.build(grams / "batches/00000/vocab.parquet", grams / "batches/00000" / termgrams.DIR, block=8,
                    groups_per_part=2, workers=2, budget_gb=2, log=lambda _s: None)  # fmt: skip
    old, new = UnnestedConn(home, "warm", 2, 1.0), UnnestedConn(grams, "warm", 2, 1.0)
    assert old._grams(0) is None and new._grams(0) is not None
    for w in ("traceback", "back", "ack", "e", "needle", "dle", "zzz", "code", "xit"):
        for before, after in ((True, True), (True, False)):
            got = [(b, g, h.to_pylist()) for b, g, h in new._find((w, before, after))]
            want = [(b, g, h.to_pylist()) for b, g, h in old._find((w, before, after))]
            assert got == want, w
    qs: list[dict[str, Any]] = [{"class": "Q4_text_search", "params": {"phrase": t}}
                                for t in ("Traceback", "ceback", "exit code 0", "needle", "eedl", "zzz", "e")]  # fmt: skip
    for q in qs:
        assert normalize(q["class"], old.run(q)) == normalize(q["class"], new.run(q)), q
    old.close()
    new.close()
