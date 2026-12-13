"""CodeTraceBench: runs rebuild exactly, marks never enter them, and a mark counts only if its quote matches."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from trace_db.bench.sources import codetrace as ct
from trace_db.bench.sources import trajectories as tj

pytestmark = pytest.mark.engines
zstandard = pytest.importorskip("zstandard")
META = {"traj_id": "r", "agent": "A", "model": "m", "task_name": "t", "difficulty": "easy", "category": "c",
        "tags": ["x"], "solved": False}  # fmt: skip
SRC = {"repo": ct.REPO, "revision": "v", "path": "p", "unit": "0"}


def _messages(*texts: str) -> list[dict[str, Any]]:
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(texts)]


def _event(i: int, **kw: Any) -> bytes:
    return json.dumps({"id": i, "timestamp": f"2025-12-19T10:00:{i:02d}", **kw}).encode()


LAYOUTS: dict[str, dict[str, bytes]] = {
    "mini": {"a/mini.traj.json": json.dumps({"info": {}, "messages": _messages("go", "ls", "ok", "ls")}, indent=2).encode()},
    "events": {"a/events/0.json": _event(0, source="agent", action="system"),
               "a/events/10.json": _event(10, source="agent", action="run", message="b"),
               "a/events/2.json": _event(2, source="agent", action="run", message="a"),
               "a/events/11.json": b""},
    "episodes": {"a/episode-0/prompt.txt": b"screen", "a/episode-0/response.txt": b"do it\n",
                 "a/episode-0/debug.json": b'{"start_time": "2025-12-15 18:46:55.1", "litellm_params": {"api_key": "K"}}'},
    "completions": {
        "swe_raw/openhands__pro/x/gpt-5-1769100382.46.json": json.dumps(
            {"messages": _messages("go", "one", "seen"), "timestamp": 2e9, "kwargs": {},
             "response": {"model": "m", "usage": {"prompt_tokens": 5}, "choices": [{"message": {"role": "assistant", "content": "two"}}]}}).encode(),
        "swe_raw/openhands__pro/x/gpt-5-1769100378.21.json": json.dumps(
            {"messages": _messages("go"), "timestamp": 1.9e9, "kwargs": {},
             "response": {"model": "m", "usage": {"prompt_tokens": 3}, "choices": [{"message": {"role": "assistant", "content": "one"}}]}}).encode()},
    "swe_agent": {"a/x.traj": json.dumps(
        {"trajectory": [{"action": "ls", "observation": "f", "thought": "t", "query": ["big"]}],
         "history": [{"role": "system", "content": "s"}, {"role": "assistant", "content": "t"}], "info": {}}).encode()},
}  # fmt: skip
CALLS = {"mini": 2, "events": 2, "episodes": 1, "completions": 2, "swe_agent": 1}


@pytest.mark.parametrize("name", LAYOUTS)
def test_runs_rebuild_exactly(name: str) -> None:
    run = ct.run_of(LAYOUTS[name], dict(META))
    assert run is not None
    doc = ct.to_otlp(run, source=SRC)
    assert doc is not None and tj.otlp_to_unit(doc) == run
    spans = doc["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert sum(s["name"].startswith("chat") for s in spans) == CALLS[name]
    assert "api_key" not in json.dumps(doc) and '"query"' not in json.dumps(run)


def test_completions_hold_each_message_once() -> None:
    run = ct.run_of(LAYOUTS["completions"], dict(META))
    assert run is not None and [m["content"] for m in run["log"]["messages"]] == ["go", "one", "seen", "two"]


def test_label_fields_are_refused_and_empty_archives_give_no_run() -> None:
    with pytest.raises(ValueError, match="incorrect_stages"):
        ct.run_of(LAYOUTS["mini"], {**META, "incorrect_stages": []})
    assert ct.run_of({"a/results.json": b"{}"}, dict(META)) is None


def test_marks_count_only_where_their_quote_is(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    raw = LAYOUTS["mini"]["a/mini.traj.json"]
    lines = raw.decode().split("\n")
    starts = [i for i, line in enumerate(lines, 1) if line == "    {"]

    def ref(message: int, line: int) -> dict[str, Any]:
        text = json.dumps(_messages("go", "ls", "ok", "ls")[message])
        return {"path": "a/mini.traj.json", "content": text + ",", "line_start": line, "line_end": line}

    steps = [{"step_id": 1, "action_ref": ref(1, starts[1])}, {"step_id": 2, "action_ref": ref(3, starts[3])},
             {"step_id": 3, "action_ref": ref(1, starts[0])}, {"step_id": 4, "action_ref": None}]  # fmt: skip
    stage = {"stage_id": 1, "incorrect_step_ids": [1, 2, 3, 4], "unuseful_step_ids": [1], "steps": steps}
    (tmp_path / "x").mkdir()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        info = tarfile.TarInfo("a/mini.traj.json")
        info.size = len(raw)
        t.addfile(info, io.BytesIO(raw))
    (tmp_path / "x/r.tar.zst").write_bytes(zstandard.ZstdCompressor().compress(buf.getvalue()))
    row = {**META, "artifact_path": "x/r.tar.zst", "incorrect_stages": [stage]}
    pq.write_table(pa.Table.from_pylist([row]), tmp_path / ct.TABLE)

    got = {(m["source_step"], m["kind"]): m for m in ct.labels(tmp_path, "v")}
    # two steps have the same text; the line tells them apart
    assert got[(1, "incorrect_step")]["step"] == 1 and got[(2, "incorrect_step")]["step"] == 3
    assert got[(1, "unuseful_step")]["problem"] is None
    assert got[(3, "incorrect_step")]["problem"] == "quoted step not found in run"
    assert got[(4, "incorrect_step")]["problem"] == ct.NOT_VERIFIABLE
    ((_, _, run),) = ct.units(tmp_path, "x/r.tar.zst", ct.table(tmp_path, list(ct.META)))
    doc = ct.to_otlp(run, source={**SRC, "path": "x/r.tar.zst"})
    assert doc is not None
    ids = {s["spanId"] for s in doc["resourceSpans"][0]["scopeSpans"][0]["spans"]}
    assert got[(1, "incorrect_step")]["span_id"] in ids
