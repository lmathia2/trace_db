"""The v3 pool build under a memory limit: estimates, resume, deferral, one build at a time."""

from __future__ import annotations

import gzip
import json
import os
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("zstandard")

import zstandard

from trace_db.bench import guarded, memory, pool
from trace_db.bench.memory import GB
from trace_db.bench.sources.trajectories import otlp_to_unit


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


def test_unpaired_surrogate_is_kept_exactly(tmp_path: Path) -> None:
    """A source text cut inside a character must not cost the trace, or the rest of its file."""
    rows = [json.loads(_traj(i)) for i in range(4)]
    rows[1]["messages"][1]["content"] = "cut here \ud835"
    t = _task(tmp_path, "t.jsonl", "\n".join(json.dumps(r) for r in rows).encode())
    idx = _run_one(t, tmp_path / "pool")
    assert [r["unit"] for r in idx] == [0, 1, 2, 3] and all(r["rt_ok"] for r in idx)
    for r in idx:
        doc = json.loads(_frame(tmp_path / "pool", r))
        assert otlp_to_unit(doc) == rows[r["unit"]]


def test_a_failing_unit_costs_only_itself(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    t = _task(tmp_path, "t.jsonl", b"\n".join(_traj(i) for i in range(4)))
    real = pool._write_blobs  # fails after the unit's bytes are in the shard
    calls = iter(range(4))

    def flaky(p: Path, blobs: dict[str, bytes]) -> None:
        if next(calls) == 1:
            raise OSError("disk")
        real(p, blobs)

    monkeypatch.setattr(pool, "_write_blobs", flaky)
    idx = _run_one(t, tmp_path / "pool")
    assert [r["unit"] for r in idx] == [0, 2, 3]
    for r in idx:
        assert otlp_to_unit(json.loads(_frame(tmp_path / "pool", r))) == json.loads(_traj(r["unit"]))
    cov = json.loads((tmp_path / "pool" / "coverage" / "t-jsonl.jsonl").read_text())
    assert cov["error:OSError"] == 1 and cov["units"] == 4


def _run_one(t: dict[str, Any], out: Path) -> list[dict[str, Any]]:
    for d in ("shards", "index", "coverage", "blobs"):
        (out / d).mkdir(parents=True)
    pool.run_task(t, out)
    return [json.loads(x) for x in (out / "index" / f"{t['id']}.jsonl").read_text().splitlines()]


def _frame(out: Path, r: dict[str, Any]) -> bytes:
    with open(out / r["file"], "rb") as fh:
        fh.seek(r["offset"])
        data: bytes = zstandard.ZstdDecompressor().decompress(fh.read(r["length"]))
    return data
