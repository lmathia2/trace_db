"""Attribute conventions shared by the oracle and store adapters.

A "promoted" attribute is one a store may lift into a typed column. Its logical value
is defined here once, so the oracle and every adapter agree on what a query sees:
the value if the attribute is present with the expected OTLP kind, else ``None``.
"""

from __future__ import annotations

from typing import Any

from trace_db.otlp import from_any

# attribute key -> (column name, expected AnyValue kind)
PROMOTED: dict[str, tuple[str, str]] = {
    "gen_ai.operation.name": ("gen_ai_operation_name", "stringValue"),
    "gen_ai.request.model": ("gen_ai_request_model", "stringValue"),
    "gen_ai.response.model": ("gen_ai_response_model", "stringValue"),
    "gen_ai.provider.name": ("gen_ai_provider_name", "stringValue"),
    "gen_ai.conversation.id": ("gen_ai_conversation_id", "stringValue"),
    "gen_ai.usage.input_tokens": ("gen_ai_usage_input_tokens", "intValue"),
    "gen_ai.usage.output_tokens": ("gen_ai_usage_output_tokens", "intValue"),
    "gen_ai.tool.name": ("gen_ai_tool_name", "stringValue"),
    "gen_ai.tool.call.id": ("gen_ai_tool_call_id", "stringValue"),
    "error.type": ("error_type", "stringValue"),
    "gen_ai.input.messages": ("gen_ai_input_messages", "stringValue"),
    "gen_ai.output.messages": ("gen_ai_output_messages", "stringValue"),
    "gen_ai.system_instructions": ("gen_ai_system_instructions", "stringValue"),
    "gen_ai.tool.definitions": ("gen_ai_tool_definitions", "stringValue"),
    "gen_ai.tool.call.arguments": ("gen_ai_tool_call_arguments", "stringValue"),
    "gen_ai.tool.call.result": ("gen_ai_tool_call_result", "stringValue"),
}

# Large content columns, reported as "payload" in footprint breakdowns.
PAYLOAD_KEYS = (
    "gen_ai.input.messages",
    "gen_ai.output.messages",
    "gen_ai.system_instructions",
    "gen_ai.tool.definitions",
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
)

# Fields searched by the exact-substring text query (Q4): span status message plus these.
SEARCH_KEYS = ("error.type", "gen_ai.tool.call.result")

# Resource attributes the importer attaches for run-level facts.
RES_BENCHMARK = "exgentic.row.benchmark"
RES_HARNESS = "exgentic.row.harness"
RES_SUCCESS = "exgentic.row.success"

EVAL_EVENT = "gen_ai.evaluation.result"


def promoted_value(aidx: dict[str, dict[str, Any]], key: str) -> Any:
    av = aidx.get(key)
    if not av:
        return None
    kind = PROMOTED[key][1]
    if next(iter(av)) != kind:
        return None
    return from_any(av)


def score_outcome(events: list[dict[str, Any]] | None) -> dict[str, Any] | None:
    """The run outcome recorded on a root span: first ``score`` evaluation event."""
    for e in events or []:
        if e.get("name") != EVAL_EVENT:
            continue
        a = {kv["key"]: from_any(kv.get("value", {})) for kv in e.get("attributes") or []}
        if a.get("gen_ai.evaluation.name") == "score":
            return {
                "label": a.get("gen_ai.evaluation.score.label"),
                "value": a.get("gen_ai.evaluation.score.value"),
            }
    return None
