"""Session-log adapter: lossless round trip and reconstructed call contexts (synthetic fixture)."""

import json

from trace_db.bench.sources.sessions import detect, otlp_to_lines, session_to_otlp
from trace_db.otlp import attrs_index, from_any, iter_spans

SRC = {"repo": "fixture/sessions", "revision": "0" * 40, "path": "s.jsonl"}


def _cc(uuid: str, parent: str | None, typ: str, content: object, **kw: object) -> str:
    rec = {"uuid": uuid, "parentUuid": parent, "type": typ, "timestamp": f"2026-01-01T00:00:0{uuid[-1]}.000Z",
           "message": {"role": typ, "content": content, **kw}}  # fmt: skip
    return json.dumps(rec)


def _spans(doc: dict) -> list[tuple[dict, dict]]:
    return [(s, {k: from_any(v) for k, v in attrs_index(s.get("attributes")).items()}) for _r, _c, s in iter_spans(doc)]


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
