"""Session-log adapter: lossless round trip and reconstructed call contexts (synthetic fixture)."""

import json

from trace_db.bench.sources.sessions import detect, otlp_to_lines, session_to_otlp
from trace_db.manifests import expand_manifests
from trace_db.otlp import attrs_index, from_any, iter_spans

SRC = {"repo": "fixture/sessions", "revision": "0" * 40, "path": "s.jsonl"}


def _cc(uuid: str, parent: str | None, typ: str, content: object, **kw: object) -> str:
    rec = {"uuid": uuid, "parentUuid": parent, "type": typ, "timestamp": f"2026-01-01T00:00:0{uuid[-1]}.000Z",
           "message": {"role": typ, "content": content, **kw}}  # fmt: skip
    return json.dumps(rec)


def _spans(doc: dict) -> list[tuple[dict, dict]]:
    """(span, attributes); chat spans also get their expanded full manifest (test-only key)."""
    full = expand_manifests(doc)
    out = []
    for _r, _c, s in iter_spans(doc):
        a = {k: from_any(v) for k, v in attrs_index(s.get("attributes")).items()}
        if s["spanId"] in full:
            a["trace_db.input.manifest"] = json.dumps(full[s["spanId"]])
        out.append((s, a))
    return out


def test_claude_code_round_trip_and_context() -> None:
    lines = [
        _cc("u1", None, "user", "fix the bug"),
        _cc("a2", "u1", "assistant", [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}], id="m1", model="m",
            usage={"input_tokens": 10, "output_tokens": 2, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}),
        _cc("u3", "a2", "user", [{"type": "tool_result", "tool_use_id": "t1", "content": "x", "is_error": True}]),
        _cc("a4", "u3", "assistant", "done", id="m2", model="m"),
        "not json",
    ]  # fmt: skip
    doc = session_to_otlp(lines, source=SRC)
    assert otlp_to_lines(doc) == lines
    sp = _spans(doc)
    line_span = {a["trace_db.line"]: s["spanId"] for s, a in sp if "trace_db.line" in a}
    chats = sorted(
        (a for _s, a in sp if a.get("gen_ai.operation.name") == "chat"),
        key=lambda a: len(json.loads(a["trace_db.input.manifest"])),
    )
    assert [json.loads(a["trace_db.input.manifest"]) for a in chats] == [
        [line_span[0]],
        [line_span[0], line_span[1], line_span[2]],
    ]
    assert all(a["trace_db.input.provenance"] == "reconstructed" for a in chats)
    tools = [(s, a) for s, a in sp if a.get("gen_ai.operation.name") == "execute_tool"]
    assert len(tools) == 1 and tools[0][0]["status"]["code"] == 2
    assert any(a.get("trace_db.record.parse_error") for _s, a in sp)


def test_compaction_cuts_context() -> None:
    lines = [
        json.dumps({"type": "session", "version": 3, "id": "s", "timestamp": "2026-01-01T00:00:00Z"}),
        json.dumps({"type": "message", "id": "1", "parentId": None, "timestamp": "2026-01-01T00:00:01Z", "message": {"role": "user", "content": "a"}}),
        json.dumps({"type": "compaction", "id": "2", "parentId": "1", "timestamp": "2026-01-01T00:00:02Z", "summary": "s", "firstKeptEntryId": "1"}),
        json.dumps({"type": "message", "id": "3", "parentId": "2", "timestamp": "2026-01-01T00:00:03Z", "message": {"role": "assistant", "content": [], "model": "m"}}),
    ]  # fmt: skip
    assert detect([json.loads(x) for x in lines]) == "pi"
    doc = session_to_otlp(lines, source=SRC)
    sp = _spans(doc)
    line_span = {a["trace_db.line"]: s["spanId"] for s, a in sp if "trace_db.line" in a}
    (chat,) = [a for _s, a in sp if a.get("gen_ai.operation.name") == "chat"]
    assert json.loads(chat["trace_db.input.manifest"]) == [line_span[2]]


def _cx(i: int, typ: str, payload: dict) -> str:
    return json.dumps({"timestamp": f"2026-01-01T00:00:{i:02d}.000Z", "type": typ, "payload": payload})


def test_codex_groups_usage_tools_and_compaction() -> None:
    tok = {"type": "token_count", "info": {"last_token_usage": {"input_tokens": 100, "cached_input_tokens": 80,
                                                                "output_tokens": 5, "reasoning_output_tokens": 3}}}  # fmt: skip
    lines = [
        _cx(0, "session_meta", {"id": "s", "model_provider": "openai"}),
        _cx(1, "turn_context", {"model": "gpt-x"}),
        _cx(2, "response_item", {"type": "message", "role": "user", "content": []}),
        _cx(3, "response_item", {"type": "reasoning", "summary": []}),
        _cx(4, "response_item", {"type": "function_call", "name": "shell", "arguments": "{}", "call_id": "c1"}),
        _cx(5, "event_msg", tok),
        _cx(6, "response_item", {"type": "function_call_output", "call_id": "c1", "output": "ok"}),
        _cx(7, "response_item", {"type": "message", "role": "assistant", "content": []}),
        _cx(8, "event_msg", {"type": "token_count", "info": None}),
        _cx(9, "compacted", {"message": "summary"}),
        _cx(10, "response_item", {"type": "message", "role": "user", "content": []}),
        _cx(11, "response_item", {"type": "message", "role": "assistant", "content": []}),
    ]
    doc = session_to_otlp(lines, source=SRC)
    assert detect([json.loads(x) for x in lines]) == "codex"
    assert otlp_to_lines(doc) == lines
    sp = _spans(doc)
    ls = {a["trace_db.line"]: s["spanId"] for s, a in sp if "trace_db.line" in a}
    chats = sorted((a for _s, a in sp if a.get("gen_ai.operation.name") == "chat"),
                   key=lambda a: json.loads(a["trace_db.output.records"])[0])  # fmt: skip
    order = [ls[i] for i in range(len(lines))]
    chats.sort(key=lambda a: order.index(json.loads(a["trace_db.output.records"])[0]))
    assert [json.loads(a["trace_db.output.records"]) for a in chats] == [[ls[3], ls[4]], [ls[7]], [ls[11]]]
    assert [json.loads(a["trace_db.input.manifest"]) for a in chats] == [
        [ls[2]],
        [ls[2], ls[3], ls[4], ls[6]],
        [ls[9], ls[10]],  # compaction cuts the context
    ]
    assert chats[0]["gen_ai.request.model"] == "gpt-x"
    assert chats[0]["gen_ai.usage.cache_read_input_tokens"] == 80
    assert "gen_ai.usage.input_tokens" not in chats[1]  # token_count without info: usage unknown, not zero
    tools = [a for _s, a in sp if a.get("gen_ai.operation.name") == "execute_tool"]
    assert len(tools) == 1 and tools[0]["trace_db.tool.result_record"] == ls[6]


def test_codex_tool_output_inside_a_response() -> None:
    """Codex runs tools while a response streams: an output between two calls of one response
    must not split it; the token_count event closes it."""
    tok = {"type": "token_count", "info": {"last_token_usage": {"input_tokens": 7, "output_tokens": 1}}}
    lines = [
        _cx(0, "response_item", {"type": "message", "role": "user", "content": []}),
        _cx(1, "response_item", {"type": "function_call", "name": "a", "arguments": "{}", "call_id": "c1"}),
        _cx(2, "response_item", {"type": "function_call_output", "call_id": "c1", "output": ""}),
        _cx(3, "response_item", {"type": "function_call", "name": "b", "arguments": "{}", "call_id": "c2"}),
        _cx(4, "event_msg", tok),
        _cx(5, "response_item", {"type": "function_call_output", "call_id": "c2", "output": ""}),
        _cx(6, "response_item", {"type": "message", "role": "assistant", "content": []}),
        _cx(7, "event_msg", tok),
    ]
    sp = _spans(session_to_otlp(lines, source=SRC))
    ls = {a["trace_db.line"]: s["spanId"] for s, a in sp if "trace_db.line" in a}
    chats = sorted((a for _s, a in sp if a.get("gen_ai.operation.name") == "chat"),
                   key=lambda a: len(json.loads(a["trace_db.input.manifest"])))  # fmt: skip
    assert [json.loads(a["trace_db.output.records"]) for a in chats] == [[ls[1], ls[3]], [ls[6]]]
    assert json.loads(chats[1]["trace_db.input.manifest"]) == [ls[0], ls[1], ls[2], ls[3], ls[5]]
    assert all(a["gen_ai.usage.input_tokens"] == 7 for a in chats)


def test_pi_event_stream() -> None:
    def me(i: int, role: str, **kw: object) -> str:
        return json.dumps(
            {"type": "message_end", "message": {"role": role, "content": [], "timestamp": 1767225600000 + i, **kw}}
        )

    lines = [
        json.dumps({"type": "session", "version": 3, "id": "s", "timestamp": "2026-01-01T00:00:00Z", "cwd": "/"}),
        json.dumps({"type": "agent_start"}),
        me(1, "user"),
        json.dumps({"type": "message_start", "message": {"role": "assistant"}}),
        me(2, "assistant", model="m", usage={"input": 50, "output": 4, "cacheRead": 40, "cacheWrite": 0}),
        me(3, "toolResult", toolCallId="t1"),
        me(4, "assistant", model="m"),
    ]
    doc = session_to_otlp(lines, source=SRC)
    assert detect([json.loads(x) for x in lines]) == "pi_events"
    assert otlp_to_lines(doc) == lines
    sp = _spans(doc)
    ls = {a["trace_db.line"]: s["spanId"] for s, a in sp if "trace_db.line" in a}
    chats = sorted((a for _s, a in sp if a.get("gen_ai.operation.name") == "chat"),
                   key=lambda a: len(json.loads(a["trace_db.input.manifest"])))  # fmt: skip
    assert [json.loads(a["trace_db.input.manifest"]) for a in chats] == [[ls[2]], [ls[2], ls[4], ls[5]]]
    assert chats[0]["gen_ai.usage.cache_read_input_tokens"] == 40 and chats[0]["gen_ai.request.model"] == "m"
