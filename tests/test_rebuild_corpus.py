"""Corpus shards rebuilt from the unnested store are byte-identical; a changed byte is found and located."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

import zstandard

from trace_db.bench import indexed_build, pool, unnested_build
from trace_db.bench import indexed_update as up
from trace_db.bench import rebuild_corpus as rc
from trace_db.bench.adapters import parquet_pool as pp

pytestmark = pytest.mark.engines

BIG = "x" * 200_000 + "\n" + "tail"
TEXTS = [
    "plain ascii text that is long enough to be taken out of the shape",
    "unicode é ü 日本語 𝄞 emoji \U0001f600 and   line separator, long enough to be kept as text",
    'escapes: "quoted" back\\slash \ttab \x01 control \x1f and a slash / in a long enough string',
    json.dumps({"b": 1.0, "a": [1e30, -0.0, 10**30, True, None], "c": "é\n"}, separators=(",", ":")),
    json.dumps({"z": 1, "a": {"y": 2.50, "x": [3, 4]}}, indent=2),
    "",
    " ",
    BIG,
]


def _traj(i: int) -> dict[str, Any]:
    return {"model": "m", "messages": [
        {"role": "system", "content": "shared rules " * 20},
        {"role": "user", "content": TEXTS[i % len(TEXTS)]},
        {"role": "assistant", "content": TEXTS[(i + 3) % len(TEXTS)] + f" {i}"},
        {"role": "user", "content": json.dumps({"result": TEXTS[(i + 1) % len(TEXTS)], "n": i})},
        {"role": "assistant", "content": f"done {i}"}]}  # fmt: skip


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """(corpus pool, unnested store) from 28 trajectories in two tasks."""
    tmp = tmp_path_factory.mktemp("rebuild")
    tasks = []
    for n, r in (("a", range(14)), ("b", range(10, 24))):
        f = tmp / f"{n}.jsonl"
        f.write_text("\n".join(json.dumps(_traj(i)) for i in r))
        tasks.append({"repo": f"org/{n}", "revision": "r", "dir": str(tmp), "id": n,
                      "files": [(f.name, f.name, f.stat().st_size)]})  # fmt: skip
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pool, "plan", lambda _pool, _only=None: tasks)
        assert pool.build(workers=1, pool=tmp / "pool", min_free_gb=0)["converted"] == 28
    assert pp.load(tmp / "pool", tmp / "store", workers=1, min_free_gb=0, part_bytes=400_000)["failed"] == 0
    indexed_build.run(tmp / "old/batches/00000", tmp / "store", max_gb=3, quiet=True, shard_bytes=300_000)
    up.publish(tmp / "old", [up.entry(tmp / "old", 0)], 0)
    new = tmp / "new"
    unnested_build.run(tmp / "old/batches/00000", new / "batches/00000", max_gb=3, workers=2)
    cat = json.loads((tmp / "old/catalog.json").read_text())
    (new / "catalog.json").write_text(json.dumps({"batches": [{**cat["batches"][0], "dir": "batches/00000"}]}))
    return tmp / "pool", new


def _decompressed(p: Path) -> bytes:
    with p.open("rb") as f:
        return zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True).read()


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(rc, "MIN_FREE_GB", 0.0)


def _rows(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text().splitlines()]


def test_export_is_byte_exact(built: tuple[Path, Path], tmp_path: Path) -> None:
    corpus, store = built
    info = rc.make_layout(store, corpus, tmp_path / "layout.parquet")
    assert info == {"lines": 28, "not_in_store": 0}
    out = rc.run_export(store, corpus, tmp_path, tmp_path / "out", max_gb=3, workers=1)
    assert out["exported"] == 2
    manifest = {r["file"]: r for r in _rows(tmp_path / "out/manifest.jsonl")}
    big = 0
    for n in rc.corpus_files(corpus):
        want, got = _decompressed(corpus / "shards" / n), _decompressed(tmp_path / "out" / n)
        assert got == want and want.endswith(b"\n")
        assert manifest[n]["frames_equal_index"] == manifest[n]["lines"]  # the index offsets stay valid
        assert (tmp_path / "out" / n).read_bytes() == (corpus / "shards" / n).read_bytes()
        assert manifest[n]["sha256"] == hashlib.sha256(want).hexdigest() and manifest[n]["bytes"] == len(want)
        assert manifest[n]["lines"] == want.count(b"\n") and manifest[n]["line_digest_mismatches"] == 0
        big += len(want) > 200_000
    assert big == 2  # the large payload is in both
    assert rc.run_export(store, corpus, tmp_path, tmp_path / "out", max_gb=3, workers=1)["exported"] == 0


def test_verify_all_identical_and_exact(built: tuple[Path, Path], tmp_path: Path) -> None:
    corpus, store = built
    rc.run_verify(store, corpus, tmp_path, max_gb=3, workers=2, exact=True)
    rows = _rows(tmp_path / "verify.jsonl")
    assert len(rows) == 2 and all(r["identical"] and r["exact_identical"] for r in rows)
    for r in rows:
        data = _decompressed(corpus / "shards" / r["file"])
        assert r["orig_sha256"] == r["exact_sha256"] == hashlib.sha256(data).hexdigest()
        assert r["orig_bytes"] == r["rebuilt_bytes"] == len(data) and r["orig_lines"] == r["rebuilt_lines"]
    stores = _rows(tmp_path / "store.jsonl")
    assert sum(s["runs"] for s in stores) == 28 and all(s["bad_runs"] == 0 for s in stores)
    rc.run_verify(store, corpus, tmp_path, max_gb=3, workers=2, exact=True)  # nothing left to do
    assert len(_rows(tmp_path / "verify.jsonl")) == 2


def test_a_changed_byte_is_located(built: tuple[Path, Path], tmp_path: Path) -> None:
    corpus, store = built
    name = rc.corpus_files(corpus)[0]
    data = bytearray(_decompressed(corpus / "shards" / name))
    lines = bytes(data).split(b"\n")
    start = len(lines[0]) + 1 + len(lines[1]) + 1  # start of line 2
    data[start + 40] ^= 1
    bad = tmp_path / "corpus"
    shutil.copytree(corpus, bad)
    (bad / "shards" / name).write_bytes(zstandard.ZstdCompressor().compress(bytes(data)))
    rc.run_verify(store, bad, tmp_path / "w", [name], max_gb=3, workers=1)
    (r,) = _rows(tmp_path / "w/verify.jsonl")
    assert not r["identical"] and r["kind"] == ["line_content"]
    assert (r["first_line"], r["first_offset"], r["first_byte_in_line"]) == (2, start, 40)
    assert r["orig_bytes"] == r["rebuilt_bytes"] and r["lines_differ"] == 1
