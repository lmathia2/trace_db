"""TraceLab sizes-only rows: session grouping, chat/tool spans, byte-exact round trip."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from trace_db.bench.sources import tracelab
from trace_db.otlp import attrs_index, from_any, iter_spans

SRC = {"repo": "uw-syfi__TraceLab-v0.0.2", "revision": "sha256:x", "path": "t.jsonl.gz", "unit": "0"}


def _row(sid: str, k: int, tools: list[dict[str, Any]] | None = None) -> str:
    return json.dumps({
        "provider": "claude", "session_id": sid, "round_index": k, "model": "m",
        "input_tokens_total": 100 + k, "prefix_tokens": 90, "newly_append_tokens": 10 + k,
        "claude_cache_read_input_tokens": 90, "claude_cache_creation_input_tokens": 0, "output_tokens": 7,
        "reasoning_output_tokens": None,
        "timing_events": [{"event_type": "user_message", "timestamp": f"2026-05-31T14:18:5{k}.000Z"},
                          {"event_type": "text", "timestamp": f"2026-05-31T14:18:5{k}.500Z"}],
        "tools": tools or [],
    })  # fmt: skip


def test_sessions_spans_round_trip(tmp_path: Path) -> None:
    tool = {"tool_name": "Read", "tool_call_id": "c1", "emitted_at": "2026-05-31T14:18:50.100Z",
            "result_at": "2026-05-31T14:18:50.200Z", "result_chars": 5, "is_error": True}  # fmt: skip
    lines = [_row("a", 0, [tool]), _row("b", 0), _row("a", 1)]
    p = tmp_path / "t.jsonl.gz"
    with gzip.open(p, "wt") as f:
        f.write("\n".join(lines) + "\n")
    units = list(tracelab.iter_sessions(p))
    assert [(i, u["session_id"], [n for n, _ in u["lines"]]) for i, u in units] == [(0, "a", [0, 2]), (1, "b", [1])]
    u = units[0][1]
    doc = tracelab.unit_to_otlp(u, source=SRC)
    assert tracelab.otlp_to_unit(doc) == u
    assert [x[1] for x in tracelab.otlp_to_unit(doc)["lines"]] == [lines[0], lines[2]]
    chats, tools = [], []
    for _r, _c, s in iter_spans(doc):
        a = {k: from_any(v) for k, v in attrs_index(s.get("attributes")).items()}
        if a.get("gen_ai.operation.name") == "chat":
            chats.append(a)
        elif a.get("gen_ai.operation.name") == "execute_tool":
            tools.append((a, s))
    assert [c["trace_db.input.appended_tokens"] for c in chats] == [10, 11]
    assert all(c["trace_db.input.provenance"] == "sizes_only" for c in chats)
    assert "gen_ai.usage.reasoning_tokens" not in chats[0]  # null stays absent, never inferred
    (ta, ts) = tools[0]
    assert ta["gen_ai.tool.name"] == "Read" and ts["status"]["code"] == 2
    assert int(ts["endTimeUnixNano"]) - int(ts["startTimeUnixNano"]) == 100_000_000
