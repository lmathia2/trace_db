"""Deterministic synthetic OTLP traces that exercise the awkward corners of the format.

Each trace: an ``invoke_agent`` root with a score evaluation event, chat spans with a
growing message history, a failed-retry group (identical inputs), tool spans (one with
a Traceback), and attribute values of every OTLP type, including a promoted key with
an unexpected type, unicode, empty strings, links, and two resources in one trace.
"""

from __future__ import annotations

import json
import random
from typing import Any

from trace_db.otlp import attrs_from_mapping, canonicalize

T0 = 1_767_225_600_000_000_000  # 2026-01-01T00:00:00Z
SEC = 1_000_000_000


def _hex(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(n))


def make_trace(i: int, seed: int = 0) -> dict[str, Any]:
    rng = random.Random(f"{seed}:{i}")
    trace_id, root_id = _hex(rng, 32), _hex(rng, 16)
    start = T0 + i * 7 * 3600 * SEC  # spreads traces over several days
    bench = ["alpha", "beta"][i % 2]
    harness = ["h1", "h2", "h3"][i % 3]
    model = ["m-small", "m-large"][i % 2]
    resource = attrs_from_mapping({
        "service.name": "agent", "exgentic.row.benchmark": bench, "exgentic.row.harness": harness,
        "exgentic.row.success": i % 3 != 0, "exgentic.row.score": round(rng.random(), 3),
        "exgentic.row.models": [model], "exgentic.row.steps": 4 + i,
    })  # fmt: skip
    spans: list[dict[str, Any]] = []
    t = start + SEC
    history: list[dict[str, Any]] = [{"role": "system", "parts": [{"type": "text", "content": "You are an agent. ✓"}]}]

    def span(name: str, kind: int, attrs: dict[str, Any], dur: int, status: int = 0, **extra: Any) -> dict[str, Any]:
        nonlocal t
        s = {"traceId": trace_id, "spanId": _hex(rng, 16), "parentSpanId": root_id, "name": name, "kind": kind,
             "startTimeUnixNano": str(t), "endTimeUnixNano": str(t + dur), "attributes": attrs_from_mapping(attrs),
             "status": {"code": status}, **extra}  # fmt: skip
        t += dur + 1000
        spans.append(s)
        return s

    for step in range(3 + i % 3):
        history.append({"role": "user", "parts": [{"type": "text", "content": f"step {step} of task {i}"}]})
        inp = json.dumps(history)
        common = {"gen_ai.operation.name": "chat", "gen_ai.request.model": model, "gen_ai.input.messages": inp,
                  "gen_ai.request.temperature": 0.7, "gen_ai.response.finish_reasons": ["stop"]}  # fmt: skip
        if step == 1:  # failed retry group: two rate-limited attempts, then success, same input
            for _ in range(2):
                span(
                    f"chat {model}",
                    3,
                    {**common, "error.type": "RateLimitError"},
                    SEC // 10,
                    status=2,
                )
        out = json.dumps([{"role": "assistant", "parts": [{"type": "text", "content": f"ok {step}"}]}])
        span(f"chat {model}", 3, {**common, "gen_ai.output.messages": out, "gen_ai.usage.input_tokens": 100 * (step + 1),
                                  "gen_ai.usage.output_tokens": 7, "flag": step % 2 == 0}, 2 * SEC, status=1)  # fmt: skip
        history.append({"role": "assistant", "parts": [{"type": "text", "content": f"ok {step}"}]})
        result = "Traceback (most recent call last): KeyError" if step == 2 else f"result {step} — naïve"
        span(f"execute_tool tool_{step % 2}", 1, {"gen_ai.operation.name": "execute_tool",
             "gen_ai.tool.name": f"tool_{step % 2}", "gen_ai.tool.call.result": result,
             "gen_ai.tool.call.arguments": "", "nested": {"a": 1, "b": [True, None]}}, SEC // 2)  # fmt: skip

    # promoted key with an unexpected type must survive in the typed map
    span(
        "chat odd",
        3,
        {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": 42,
            "gen_ai.usage.input_tokens": "n/a",
        },
        SEC,
        links=[
            {
                "traceId": _hex(rng, 32),
                "spanId": _hex(rng, 16),
                "attributes": attrs_from_mapping({"why": "x"}),
            }
        ],
    )

    root = {"traceId": trace_id, "spanId": root_id, "name": "invoke_agent", "kind": 1, "startTimeUnixNano": str(start),
            "endTimeUnixNano": str(t), "attributes": attrs_from_mapping({"gen_ai.operation.name": "invoke_agent"}),
            "status": {"code": 1},
            "events": [{"timeUnixNano": str(t), "name": "gen_ai.evaluation.result", "attributes": attrs_from_mapping(
                {"gen_ai.evaluation.name": "score", "gen_ai.evaluation.score.label": "success" if i % 3 else "failure",
                 "gen_ai.evaluation.score.value": 0.5 + i / 100})}]}  # fmt: skip
    other_resource = attrs_from_mapping({"service.name": "tool-server", "exgentic.row.benchmark": bench})
    tool_side = spans.pop()  # move the last span to a second resource
    return canonicalize({"resourceSpans": [
        {"resource": {"attributes": resource}, "scopeSpans": [{"scope": {"name": "synthetic"}, "spans": [root, *spans]}]},
        {"resource": {"attributes": other_resource}, "scopeSpans": [{"scope": {"name": "synthetic", "version": "1"},
                                                                     "spans": [tool_side]}]},
    ]})  # fmt: skip


def make_corpus(n: int = 12, seed: int = 0) -> list[dict[str, Any]]:
    return [make_trace(i, seed) for i in range(n)]
