"""Cross-repo duplicate labelling on a tiny synthetic pool."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("zstandard")

import pyarrow.parquet as pq  # noqa: E402
import zstandard  # noqa: E402

from trace_db.bench import dedup  # noqa: E402
from trace_db.bench.sources import trajectories as tj  # noqa: E402
from trace_db.otlp import canonical_bytes  # noqa: E402

pytestmark = pytest.mark.engines

ANSWERS = [f"I will now open the file number {i} and look at the failing test carefully" for i in range(6)]
OTHER = [f"Let me try a completely different approach to the bug, attempt {i} here" for i in range(6)]


def _openai(answers: list[str], task: str = "fix the bug in module x please") -> dict[str, Any]:
    msgs: list[dict[str, Any]] = [{"role": "system", "content": "you are a helpful agent with tools"}]
    for a in answers:
        msgs += [{"role": "user", "content": task}, {"role": "assistant", "content": a}]
    return {"messages": msgs}


def _sharegpt(answers: list[str]) -> dict[str, Any]:
    conv = []
    for a in answers:
        conv += [{"from": "human", "value": "fix the bug in module x please"}, {"from": "gpt", "value": "  " + a}]
    return {"conversations": conv, "extra": "re-encoded by an aggregator"}


def _pool(tmp: Path, units: list[tuple[str, str, Any]]) -> Path:
    for d in ("shards", "index"):
        (tmp / d).mkdir(parents=True)
    cctx = zstandard.ZstdCompressor()
    idx, off = [], 0
    with open(tmp / "shards" / "t.jsonl.zst", "wb") as f:
        for k, (repo, path, unit) in enumerate(units):
            src = {"repo": repo, "revision": "r", "path": path, "unit": "0"}
            doc = tj.unit_to_otlp(unit, source=src, fmt="trajectory")
            assert doc is not None
            frame = cctx.compress(canonical_bytes(doc) + b"\n")
            f.write(frame)
            tid = doc["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["traceId"]
            idx.append({"trace_id": tid, "repo": repo, "path": path, "unit": k, "format": "trajectory",
                        "calls": 6, "n_spans": 10, "source_digest": tj._dumps(unit), "file": "shards/t.jsonl.zst",
                        "offset": off, "length": len(frame), "canonical_bytes": len(canonical_bytes(doc))})  # fmt: skip
            off += len(frame)
    (tmp / "index" / "t.jsonl").write_text("".join(json.dumps(x) + "\n" for x in idx))
    return tmp


def test_clusters(tmp_path: Path) -> None:
    pool = _pool(
        tmp_path,
        [
            ("org/a", "run1.json", _openai(ANSWERS)),
            ("org/b", "mirror.json", _sharegpt(ANSWERS)),  # same run, re-encoded elsewhere
            ("org/c", "copy.json", _openai(ANSWERS)),  # byte-identical copy
            ("org/a", "run2.json", _openai(ANSWERS, task="fix the bug in module x please!")),  # same repo
            ("org/a", "run3.json", _openai(OTHER)),  # a different run
        ],
    )
    s = dedup.run(workers=1, pool=pool)
    t = pq.read_table(pool / "dedup" / "clusters.parquet").to_pydict()
    idx = [json.loads(x) for x in (pool / "index" / "t.jsonl").read_text().splitlines()]
    path_of = {x["trace_id"]: x["path"] for x in idx}
    cl = {
        path_of[tid]: (c, can, r)
        for tid, c, can, r in zip(t["trace_id"], t["cluster"], t["canonical"], t["rule"], strict=True)
    }
    assert cl["run1.json"][0] == cl["mirror.json"][0] == cl["copy.json"][0]
    assert cl["run2.json"][0] not in (cl["run1.json"][0], cl["run3.json"][0])  # same repo: never merged
    assert cl["run2.json"][1] and cl["run3.json"][1] and cl["run3.json"][2] == "unique"
    assert cl["run1.json"][1] and not cl["mirror.json"][1] and not cl["copy.json"][1]
    assert cl["copy.json"][2] == "exact_source" and cl["mirror.json"][2] in ("same_outputs", "near_outputs")
    assert s["traces"] == 5 and s["canonical"] == 3
    assert sum(t["canonical"]) == s["canonical"]


def test_water_fill() -> None:
    from trace_db.bench.corpus_v3 import water_fill

    assert water_fill({"a": 100, "b": 3, "c": 50}, 60) == {"a": 29, "b": 3, "c": 28}
    assert water_fill({"a": 2, "b": 3}, 100) == {"a": 2, "b": 3}
    assert water_fill({"a": 5, "b": 5}, 3) == {"a": 2, "b": 1}


def test_v3_tier_from_pool(tmp_path: Path) -> None:
    from trace_db.bench import corpus_v3

    pool = _pool(
        tmp_path / "pool",
        [
            ("org/a", "run1.json", _openai(ANSWERS)),
            ("org/b", "mirror.json", _sharegpt(ANSWERS)),
            ("org/a", "run3.json", _openai(OTHER)),
        ],
    )
    idx_p = pool / "index" / "t.jsonl"
    rows = [json.loads(x) for x in idx_p.read_text().splitlines()]
    for r in rows:
        r.update(rt_ok=True, harness="trajectory", calls_usage=0, start_ns=0, day="1970-01-01",
                 canonical_bytes=1, sha256="x")  # fmt: skip
    idx_p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    dedup.run(workers=1, pool=pool)
    chosen, info = corpus_v3.select(corpus_v3.eligible(pool), 10)
    assert sorted(r["path"] for r in chosen) == ["run1.json", "run3.json"]  # the mirror is not canonical
    out = corpus_v3.build("v3-dev", pool=pool, out_dir=tmp_path / "tier")
    m = json.loads((out / "manifest.json").read_text())
    assert m["totals"]["traces"] == 2 and m["selection"]["selected_by_stratum"] == {"trajectory": 2}
    for t in m["traces"]:
        with open(pool / t["pool_file"], "rb") as a, open(out / t["file"], "rb") as b:
            a.seek(t["pool_offset"])
            b.seek(t["offset"])
            assert a.read(t["length"]) == b.read(t["length"])  # frames copied byte for byte
