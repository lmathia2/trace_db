"""Exgentic traces-v2 session row -> canonical OTLP/JSON trace document.

Source: https://huggingface.co/datasets/Exgentic/traces-v2 (CDLA-Permissive-2.0).
Each Parquet row is one agent run with a nested ``spans`` list (one trace).

Mapping:
- span struct fields -> OTLP span fields; ISO times -> Unix nanos; kind/status as enums.
- non-null ``attributes`` struct fields -> typed span attributes.
- ``events`` (JSON string) -> OTLP span events with typed attributes.
- ``resource_attributes`` + the row-level run fields (prefixed ``exgentic.row.``)
  -> resource attributes, so the document is lossless w.r.t. the source row.
"""

from __future__ import annotations

import json
from typing import Any

from trace_db.otlp import SPAN_KIND, attrs_from_mapping, canonicalize, iso_to_unix_nano

SCOPE = {"name": "exgentic.traces-v2.import"}
ROW_FIELDS = (
    "schema_version", "config_path", "run_id", "session_id", "harness", "benchmark",
    "benchmark_subset", "models", "score", "success", "status", "steps", "action_count",
    "agent_cost", "benchmark_cost", "execution_time", "total_tokens", "max_tokens",
    "collected_at",
)  # fmt: skip


def _event(e: dict[str, Any]) -> dict[str, Any]:
    ts = e.get("timestamp")
    return {
        "timeUnixNano": str(iso_to_unix_nano(ts)) if ts else "0",
        "name": e.get("name", ""),
        "attributes": attrs_from_mapping(e.get("attributes") or {}),
    }


def _span(s: dict[str, Any]) -> dict[str, Any]:
    status = s.get("status") or {}
    out: dict[str, Any] = {
        "traceId": s["trace_id"],
        "spanId": s["span_id"],
        "parentSpanId": s.get("parent_span_id") or "",
        "name": s.get("name") or "",
        "kind": SPAN_KIND.get(s.get("kind") or "", 0),
        "startTimeUnixNano": str(iso_to_unix_nano(s["start_time"])),
        "endTimeUnixNano": str(iso_to_unix_nano(s["end_time"])),
        "attributes": attrs_from_mapping(s.get("attributes") or {}),
        "status": {"code": int(status.get("code") or 0), "message": status.get("message") or ""},
    }
    raw_events = s.get("events")
    if raw_events:
        out["events"] = [_event(e) for e in json.loads(raw_events)]
    return out


def row_to_otlp(row: dict[str, Any]) -> dict[str, Any]:
    """Convert one session row to a canonical ExportTraceServiceRequest document."""
    row_attrs = {f"exgentic.row.{k}": row.get(k) for k in ROW_FIELDS}
    by_resource: dict[str, dict[str, Any]] = {}
    for s in row["spans"]:
        res = {**(s.get("resource_attributes") or {}), **row_attrs}
        rattrs = attrs_from_mapping(res)
        key = json.dumps(rattrs, sort_keys=True)
        rs = by_resource.setdefault(
            key, {"resource": {"attributes": rattrs}, "scopeSpans": [{"scope": SCOPE, "spans": []}]}
        )
        rs["scopeSpans"][0]["spans"].append(_span(s))
    return canonicalize({"resourceSpans": list(by_resource.values())})
