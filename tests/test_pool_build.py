"""The v3 pool build under a memory limit: estimates, resume, deferral, one build at a time."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("zstandard")

from trace_db.bench import guarded, memory, pool
from trace_db.bench.memory import GB


def _task(d: Path, name: str, data: bytes) -> dict[str, Any]:
    (d / "repo").mkdir(exist_ok=True)
    (d / "repo" / name).write_bytes(data)
    return {"repo": "org/r", "revision": "r", "dir": str(d / "repo"), "id": name.replace(".", "-"),
            "files": [(name, name, len(data))]}  # fmt: skip


def _traj(i: int) -> bytes:
    turns = [{"role": "user", "content": f"task {i}"}, {"role": "assistant", "content": f"answer {i}"}] * 3
    return json.dumps({"messages": turns}).encode()


def test_gzip_estimate_uses_the_uncompressed_size(tmp_path: Path) -> None:
    raw = b"x" * 50_000_000
    t = _task(tmp_path, "a.jsonl.gz", gzip.compress(raw))
    assert pool.estimate(t) == pool.BASE_BYTES + pool.PEAK_FACTOR["text"] * len(raw)


def test_hal_estimate_ignores_archives_that_are_skipped() -> None:
    t = {"repo": "agent-evals/hal_traces", "dir": "d", "files": [("a.zip", "a.zip", pool.HAL_MAX_ZIP + 1)]}
    assert pool.estimate(t) == pool.BASE_BYTES


def test_build_converts_then_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tasks = [_task(tmp_path, f"t{i}.json", _traj(i)) for i in range(4)]
    monkeypatch.setattr(pool, "plan", lambda _pool, _only=None: tasks)
    out = tmp_path / "pool"
    (out / "shards").mkdir(parents=True)
    (out / "shards" / "stale.jsonl.zst.tmp").write_bytes(b"left by a killed build")
    first = pool.build(workers=2, pool=out, min_free_gb=0, limit=3)
    assert first["converted"] == 3 and first["rt_fail"] == 0
    assert not list(out.glob("shards/*.tmp"))
    assert pool.build(workers=2, pool=out, min_free_gb=0)["converted"] == 1  # only the one left
    assert pool.build(workers=2, pool=out, min_free_gb=0) == {}
    peaks = [json.loads(x) for x in (out / "memory.jsonl").read_text().splitlines()]
    assert len(peaks) == 4 and all(r["status"] == "ok" for r in peaks)


def test_task_over_the_limit_is_deferred_not_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    big = _task(tmp_path, "big.json", json.dumps([{"k": i} for i in range(12_000_000)]).encode())
    tasks = [big, _task(tmp_path, "ok.json", _traj(0))]
    monkeypatch.setattr(pool, "plan", lambda _pool, _only=None: tasks)
    out = tmp_path / "pool"
    max_gb = memory.footprint(os.getpid()) / GB + 0.6
    res = pool.build(pool=out, max_gb=max_gb, min_free_gb=0)
    assert res["converted"] == 1 and res["task_too_big"] == 1
    assert [d["id"] for d in json.loads((out / "deferred.json").read_text())] == ["big-json"]
    assert not (out / "index" / "big-json.jsonl").exists()  # still to do


def test_second_build_is_refused(tmp_path: Path) -> None:
    with guarded.exclusive(tmp_path / ".build.lock"), pytest.raises(guarded.AlreadyRunning):
        pool.build(pool=tmp_path)
