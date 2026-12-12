"""JSONL files with one trajectory per line are streamed, and split into independent parts."""

from __future__ import annotations

import gzip
import json
import tracemalloc
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("zstandard")

from trace_db.bench import pool
from trace_db.bench.sources.units import iter_units, split_lines


def _row(i: int, pad: int = 0) -> str:
    turns = [{"role": "user", "content": f"q{i} " + "x" * pad}, {"role": "assistant", "content": "a"}]
    return json.dumps({"id": i, "messages": turns}, ensure_ascii=False)


ROWS = [_row(0), "not json", "", *(_row(i) for i in range(3, 40))]
KEPT = [0, *range(3, 40)]


@pytest.mark.parametrize("gz", [False, True])
def test_streamed_units_keep_index_and_content(tmp_path: Path, gz: bool) -> None:
    data = "\n".join(ROWS).encode()  # no final newline
    p = tmp_path / ("t.jsonl.gz" if gz else "t.jsonl")
    p.write_bytes(gzip.compress(data) if gz else data)
    assert list(iter_units(p)) == [("trajectory", i, json.loads(ROWS[i])) for i in KEPT]


@pytest.mark.parametrize("part_bytes", [1, 500, 10**9])
def test_parts_together_equal_the_whole_file(tmp_path: Path, part_bytes: int) -> None:
    p = tmp_path / "t.jsonl"
    p.write_bytes("\n".join(ROWS).encode())
    parts = split_lines(p, part_bytes)
    assert [x.start for x in parts[1:]] == [x.end for x in parts[:-1]]
    assert parts[0].start == 0 and parts[-1].end == p.stat().st_size
    assert [u for x in parts for u in iter_units(p, part=x)] == list(iter_units(p))


def test_memory_follows_the_longest_line_not_the_file(tmp_path: Path) -> None:
    p = tmp_path / "t.jsonl"
    with open(p, "w") as fh:
        for i in range(300):
            fh.write(_row(i, pad=200_000) + "\n")
    tracemalloc.start()
    n = sum(1 for _ in iter_units(p))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert n == 300 and peak < p.stat().st_size / 4


def test_step_per_line_file_is_still_one_unit(tmp_path: Path) -> None:
    steps = [{"role": "user" if i % 2 == 0 else "assistant", "content": str(i)} for i in range(30)]
    p = tmp_path / "t.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in steps))
    assert list(iter_units(p)) == [("trajectory", 0, steps)]


def test_pool_splits_a_large_file_and_converts_the_same_traces(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = tmp_path / "raw"
    (raw / "org__r").mkdir(parents=True)
    (raw / "org__r" / ".fetched.json").write_text('{"repo": "org/r", "revision": "v"}')
    (raw / "org__r" / "t.jsonl").write_bytes("\n".join(ROWS).encode())
    monkeypatch.setattr(pool, "RAW_HF", raw)
    monkeypatch.setattr(pool, "RAW_URL", tmp_path / "none")
    monkeypatch.setattr(pool, "RAW_LABELLED", tmp_path / "none")

    def convert(name: str) -> tuple[int, dict[tuple[str, int], str]]:
        out = tmp_path / name
        for d in ("shards", "index", "coverage", "blobs"):
            (out / d).mkdir(parents=True)
        tasks = pool.plan(out)
        for t in tasks:
            pool.run_task(t, out)
        rows = [json.loads(x) for f in (out / "index").iterdir() for x in f.read_text().splitlines()]
        assert len({r["trace_id"] for r in rows}) == len(rows)
        return len(tasks), {(r["trace_id"], r["unit"]): r["sha256"] for r in rows}

    one, whole = convert("whole")
    monkeypatch.setattr(pool, "TASK_BYTES", 1000)
    monkeypatch.setattr(pool, "SPLIT_BYTES", 2000)
    many, parts = convert("parts")
    assert one == 1 and many > 3
    assert parts == whole and len(whole) == len(KEPT)
