"""Storage and context experiments on small stores: counts checked against plain Python."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

import zstandard

from trace_db.bench import pool, pool_context, pool_storage
from trace_db.bench.adapters import parquet_pool as pp
from trace_db.bench.synthetic import make_corpus
from trace_db.otlp import attrs_index, canonical_bytes, canonicalize, iter_spans


def _traj(i: int) -> dict[str, Any]:
    return {"model": "m", "messages": [
        {"role": "system", "content": "shared rules " * 20},
        {"role": "user", "content": f"task {i}"},
        {"role": "assistant", "content": "look"},
        {"role": "user", "content": "Traceback: no such file" if i % 2 else "fine"},
        {"role": "assistant", "content": f"done {i}"}]}  # fmt: skip


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    for name, r in (("a.jsonl", range(8)), ("b.jsonl", range(6, 12))):
        (repo / name).write_text("\n".join(json.dumps(_traj(i)) for i in r))
    tasks = [{"repo": f"org/{n}", "revision": "r", "dir": str(repo), "id": n,
              "files": [(f"{n}.jsonl", f"{n}.jsonl", (repo / f"{n}.jsonl").stat().st_size)]} for n in "ab"]  # fmt: skip
    monkeypatch.setattr(pool, "plan", lambda _pool, _only=None: tasks)
    src, store = tmp_path / "pool", tmp_path / "store"
    assert pool.build(workers=1, pool=src, min_free_gb=0)["converted"] == 14
    assert pp.load(src, store, workers=1, min_free_gb=0, part_bytes=12_000)["failed"] == 0
    return src, store


def _docs(src: Path) -> list[dict[str, Any]]:
    out = []
    for p in sorted((src / "index").glob("*.jsonl")):
        for line in p.read_text().splitlines():
            m = json.loads(line)
            data = (src / m["file"]).read_bytes()[m["offset"] : m["offset"] + m["length"]]
            out.append({**m, "doc": json.loads(zstandard.ZstdDecompressor().decompress(data))})
    return out


def test_duplicates_are_counted_exactly(built: tuple[Path, Path], tmp_path: Path) -> None:
    src, store = built
    out = pool_storage.run(store, src, tmp_path / "out", sample=99, z19_mb=1, workers=1, min_free_gb=0)
    sc = json.loads((out / "scorecard.json").read_text())
    every, per_run, per_source, overall = Counter[str](), 0, set(), set()
    for m in _docs(src):
        mine = [attrs_index(s["attributes"])["trace_db.record"]["stringValue"] for _r, _c, s in iter_spans(m["doc"])
                if "trace_db.record" in attrs_index(s["attributes"])]  # fmt: skip
        every.update(mine)
        per_run += sum(len(u.encode()) for u in set(mine))
        per_source |= {(m["repo"], u) for u in mine}
        overall |= set(mine)
    got = sc["duplicates"]["all"]
    assert got["messages"] == sum(every.values())
    assert got["bytes"] == sum(n * len(u.encode()) for u, n in every.items())
    assert got["one_per_run"] == per_run
    assert got["one_per_source"] == sum(len(u.encode()) for _r, u in per_source)
    assert got["one_overall"] == pytest.approx(sum(len(u.encode()) for u in overall), abs=2)
    # over all files, the first copies are exactly the distinct messages
    rows = sc["floors"]["rows"]
    assert sum(r["messages"] for r in rows) == got["bytes"]
    assert sum(r["messages_first"] for r in rows) == sum(len(u.encode()) for u in overall)
    assert all(0 < r["stream_zstd9_long"] < r["per_run_zstd3"] for r in rows)


def test_views_of_a_run_stored_by_reference(built: tuple[Path, Path]) -> None:
    doc = next(m["doc"] for m in _docs(built[0]) if "Traceback" in json.dumps(m["doc"]))
    v = pool_context.view(doc)
    rec = {}
    for _r, _c, s in iter_spans(doc):
        a = attrs_index(s["attributes"])
        if "trace_db.step" in a:
            rec[int(a["trace_db.step"]["intValue"])] = len(a["trace_db.record"]["stringValue"].encode())
    first, second = sum(rec[i] for i in (0, 1)), sum(rec[i] for i in range(4))
    assert v["calls"] == [(first, 0), (second, first)]
    assert v["logged"] == v["stored"] + first + second
    assert v["last"] == sum(rec.values())  # the last input and its answer
    assert {q for q, *_ in v["gold"]} == {"tool_errors", "final_answer"}
    full = pool_context.survives(v, "stored_head", v["stored"])
    assert full == {"tool_errors": (1, 1), "final_answer": (1, 1)}
    assert pool_context.survives(v, "last_tail", rec[4]) == {"tool_errors": (0, 1), "final_answer": (1, 1)}
    assert pool_context.survives(v, "stored_head", 10)["final_answer"] == (0, 1)


def test_views_of_logged_inputs_match_the_first_paper() -> None:
    from trace_db.bench import analysis

    docs = [canonicalize(d) for d in make_corpus()]
    assert docs
    for doc in docs:
        spans = sorted((s for _r, _c, s in iter_spans(doc)), key=lambda s: (int(s["startTimeUnixNano"]), s["spanId"]))
        old = analysis._shape_and_dedup(spans, [attrs_index(s.get("attributes")) for s in spans])
        v = pool_context.view(doc)
        assert v["calls"] == [(n, again) for n, again, _c in old["calls"]]
        assert v["logged"] == v["stored"]


def test_estimates_weight_strata_to_their_true_size() -> None:
    import numpy as np

    groups = {"a": [(1, 1)] * 10, "b": [(0, 1)] * 10}
    r = pool_context.ratio(groups, {"a": 9.0, "b": 1.0})
    assert r and r["value"] == pytest.approx(0.9) and r["n"] == 20
    m = pool_context.median({"a": [1.0] * 10, "b": [5.0] * 10}, {"a": 1.0, "b": 9.0})
    assert m and m["value"] == 5.0
    assert pool_context.wquantile(np.array([3.0, 1.0, 2.0]), [1.0, 1.0, 1.0], 0.5) == 2.0


def test_context_run_is_weighted_and_reproducible(built: tuple[Path, Path], tmp_path: Path) -> None:
    src, store = built
    got = []
    for k in range(2):
        out = pool_context.run(store, src, tmp_path / f"o{k}", n=14, workers=1, min_free_gb=0, tokenized=0)
        sc = json.loads((out / "scorecard.json").read_text())
        got.append({k: v for k, v in sc.items() if k != "manifest"})
    assert got[0] == got[1]
    sc = got[0]
    assert sc["census"]["all"]["runs"] == 14 and sc["sampled"] == {"trajectory": 14}
    assert sc["census"]["all"]["bytes"] == sum(len(canonical_bytes(m["doc"])) for m in _docs(src))
    assert sc["fit"]["all"]["stored"]["1m"]["value"] == 1.0
    assert sc["coverage"]["all"]["stored_head"]["1m"]["tool_errors"]["items"]["value"] == 1.0
    assert "tool_errors" in sc["questions"] and "failed_calls" not in sc["coverage"]["all"]["stored_head"]["8k"]


def test_rebuilt_inputs_are_limited_to_the_provider_count() -> None:
    from trace_db.bench.pool_context import limit_inputs, survives

    r = {"calls": [(100, 0), (1000, 900)], "counts": [0, 40], "logged": 1500, "stored": 400, "last": 1010,
         "gold": [("final_answer", (0, 1), (1000, 1010), None), ("tool_errors", (0, 1), (800, 850), None)]}  # fmt: skip
    out = limit_inputs(r, 10.0)  # 40 tokens are 400 bytes: the 100 new ones and 300 sent before
    assert out["calls"] == [(100, 0), (400, 300)]
    assert out["logged"] == 900 and out["last_dropped"] == 600
    assert survives(out, "last_tail", 1e9)["tool_errors"] == (1, 1)
    assert limit_inputs({**r, "counts": [0, 10]}, 10.0)["calls"][1] == (100, 0)
    dropped = limit_inputs({**r, "counts": [0, 15]}, 10.0)
    assert survives(dropped, "last_tail", 1e9) == {"final_answer": (1, 1), "tool_errors": (0, 1)}
