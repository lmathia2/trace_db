"""Trajectory adapter: step-list discovery, call detection, usage, lossless round trip."""

import json
from typing import Any

import pytest

from trace_db.bench.sources.trajectories import externalize_bytes, otlp_to_unit, unit_to_otlp
from trace_db.manifests import expand_manifests
from trace_db.otlp import attrs_index, from_any, iter_spans

SRC = {"repo": "fixture/traj", "revision": "0" * 40, "path": "t.parquet", "unit": "0"}


def _chats(doc: dict[str, Any]) -> list[dict[str, Any]]:
    full = expand_manifests(doc)  # chat spans get their expanded full manifest (test-only key)
    out = []
    for _r, _c, s in iter_spans(doc):
        a = {k: from_any(v) for k, v in attrs_index(s.get("attributes")).items()}
        if a.get("gen_ai.operation.name") == "chat":
            a["trace_db.input.manifest"] = json.dumps(full[s["spanId"]])
            out.append(a)
    return sorted(out, key=lambda a: len(json.loads(a["trace_db.input.manifest"])))


MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
        {"role": "assistant", "content": "a1"}, {"role": "user", "content": "u2"},
        {"role": "assistant", "content": "a2", "usage": {"prompt_tokens": 9, "completion_tokens": 2}}]  # fmt: skip

CASES = {
    "openai": {"model": "m", "messages": MSGS, "score": 1.0},
    "json_string": {"model_name": "m", "trajectory": json.dumps(MSGS)},
    "json_string_odd": {"model": "m", "messages": json.dumps(MSGS, indent=3)},
    "sharegpt": {"conversations": [{"from": "human", "value": "q"}, {"from": "gpt", "value": "a"}]},
    "atif_nested": {"trial": {"model_name": "m"}, "trajectory": {"schema_version": "ATIF-v1", "steps": [
        {"step_id": 1, "source": "user", "message": "q", "timestamp": "2026-01-01T00:00:00Z"},
        {"step_id": 2, "source": "agent", "message": "a", "timestamp": "2026-01-01T00:00:05Z",
         "metrics": {"prompt_tokens": 40, "completion_tokens": 3, "cached_tokens": 30}}]}},
    "openhands_pairs": {"metadata": {"llm_config": {"model": "m"}}, "history": [
        [{"source": "agent", "action": "run", "message": "x"}, {"source": "agent", "observation": "run", "content": "y"}],
        [{"source": "agent", "action": "finish", "message": "z"}, {"source": "user", "observation": "null", "content": ""}]]},
    "roleless_steps": {"model": "m", "steps": [{"thought": "t", "calls": [], "usage": {"prompt_tokens": 5}},
                                              {"thought": "t2", "calls": [], "usage": {"prompt_tokens": 8}}]},
    "root_list": [{"type": "message", "message": {"role": "user", "content": "q"}, "role": "user"},
                  {"type": "message", "message": {"role": "assistant", "content": "a"}, "role": "assistant"}],
}  # fmt: skip
WANT_CALLS = {"openai": 2, "json_string": 2, "json_string_odd": 2, "sharegpt": 1, "atif_nested": 1,
              "openhands_pairs": 2, "roleless_steps": 2, "root_list": 1}  # fmt: skip


@pytest.mark.parametrize("name", sorted(CASES))
def test_round_trip_and_calls(name: str) -> None:
    unit = CASES[name]
    doc = unit_to_otlp(unit, source=SRC, fmt="t")
    assert doc is not None
    assert otlp_to_unit(doc) == unit
    chats = _chats(doc)
    assert len(chats) == WANT_CALLS[name]
    # context = every earlier step, in order
    assert [len(json.loads(c["trace_db.input.manifest"])) for c in chats] == sorted(
        len(json.loads(c["trace_db.input.manifest"])) for c in chats
    )


def test_usage_and_model() -> None:
    c = _chats(unit_to_otlp(CASES["atif_nested"], source=SRC, fmt="t"))[0]  # type: ignore[arg-type]
    assert c["gen_ai.request.model"] == "m"
    assert c["gen_ai.usage.input_tokens"] == 40 and c["gen_ai.usage.cache_read_input_tokens"] == 30
    oa = _chats(unit_to_otlp(CASES["openai"], source=SRC, fmt="t"))  # type: ignore[arg-type]
    assert "gen_ai.usage.input_tokens" not in oa[0] and oa[1]["gen_ai.usage.input_tokens"] == 9


def test_no_steps_and_blobs() -> None:
    assert unit_to_otlp({"accuracy": 0.5, "stderr": 0.1}, source=SRC, fmt="t") is None
    blobs: dict[str, bytes] = {}
    u = externalize_bytes({"messages": MSGS, "images": [{"bytes": b"\x89PNG", "path": "a.png"}]}, blobs)
    assert len(blobs) == 1 and u["images"][0]["bytes"]["len"] == 4
    doc = unit_to_otlp(u, source=SRC, fmt="t")
    assert doc is not None and otlp_to_unit(doc) == u


def test_steps_inside_json_encoded_dict() -> None:
    """nebius SWE-rebench: the trajectory column is a JSON string of a dict holding the list."""
    for kw in ({}, {"indent": 1}):
        unit = {"model": "m", "trajectory": json.dumps({"info": {"x": 1}, "messages": MSGS}, **kw)}  # type: ignore[arg-type]
        doc = unit_to_otlp(unit, source=SRC, fmt="t")
        assert doc is not None and otlp_to_unit(doc) == unit
        assert len(_chats(doc)) == 2


def test_typed_event_runs_are_one_call() -> None:
    """nebius SWE-rebench events: assistant message + tool calls until the tool results = one call."""
    ev = [{"type": "prompt", "content": "p", "seq": 0},
          {"type": "assistant_message", "content": "a", "seq": 1},
          {"type": "tool_call", "tool": "bash", "input": {}, "tool_call_id": "1", "seq": 2},
          {"type": "tool_call", "tool": "bash", "input": {}, "tool_call_id": "2", "seq": 3},
          {"type": "tool_result", "content": "r", "tool_call_id": "1", "seq": 4},
          {"type": "tool_result", "content": "r", "tool_call_id": "2", "seq": 5},
          {"type": "final_message", "content": "done", "seq": 6}]  # fmt: skip
    unit = {"model": "m", "trajectory": json.dumps({"prompts": [{"role": "system", "content": "s"}], "events": ev})}
    doc = unit_to_otlp(unit, source=SRC, fmt="t")
    assert doc is not None and otlp_to_unit(doc) == unit
    chats = _chats(doc)
    assert [len(json.loads(c["trace_db.output.records"])) for c in chats] == [3, 1]
    assert [len(json.loads(c["trace_db.input.manifest"])) for c in chats] == [1, 6]
