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
    old.close()
    new.close()
