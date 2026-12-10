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

from trace_db.otlp import SPAN_KIND, attrs_from_mapping, canonicalize, from_any, iso_to_unix_nano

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


# --------------------------------------------------------------------------- source fidelity
#
# The canonical OTLP document must be lossless w.r.t. the source row. ``otlp_to_row`` inverts
# ``row_to_otlp``; ``source_diff`` compares the inverse with the original row after the declared
# normalizations below, and returns the mismatching fields (empty list = faithful).

SOURCE_NORMALIZATIONS = (
    "null-valued fields are absent (Parquet struct columns are the union of all keys; null = not set)",
    "parent_span_id '' == null; status.message '' == null; events null == '[]' == []",
    "timestamps compared as integer Unix nanoseconds (ISO offset spelling is not data)",
    "spans compared as a set keyed by span_id (OTLP defines no span order; canonical form sorts)",
)
_KIND_NAME = {v: k for k, v in SPAN_KIND.items()}


def _ns(ts: Any) -> int | None:
    return iso_to_unix_nano(ts) if isinstance(ts, str) else ts


def _drop_none(m: dict[str, Any] | None) -> dict[str, Any]:
    return {k: v for k, v in (m or {}).items() if v is not None}


def _norm_events(raw: Any) -> list[dict[str, Any]]:
    evs = json.loads(raw) if isinstance(raw, str) else (raw or [])
    return [{**{k: v for k, v in e.items() if k not in ("timestamp", "attributes")},
             "timestamp": _ns(e.get("timestamp")) or 0, "attributes": _drop_none(e.get("attributes"))}
            for e in evs]  # fmt: skip


def _norm_span(s: dict[str, Any]) -> dict[str, Any]:
    st = s.get("status") or {}
    return {
        "span_id": s["span_id"], "trace_id": s["trace_id"], "parent_span_id": s.get("parent_span_id") or None,
        "name": s.get("name") or "", "kind": s.get("kind") or "SPAN_KIND_UNSPECIFIED",
        "start_time": _ns(s["start_time"]), "end_time": _ns(s["end_time"]),
        "status": {"code": int(st.get("code") or 0), "message": st.get("message") or None},
        "attributes": _drop_none(s.get("attributes")), "resource_attributes": _drop_none(s.get("resource_attributes")),
        "events": _norm_events(s.get("events")),
    }  # fmt: skip


def normalize_row(row: dict[str, Any]) -> dict[str, Any]:
    return {**{k: row.get(k) for k in ROW_FIELDS if row.get(k) is not None},
            "spans": {s["span_id"]: _norm_span(s) for s in row.get("spans") or []}}  # fmt: skip


def otlp_to_row(doc: dict[str, Any]) -> dict[str, Any]:
    """Inverse of ``row_to_otlp``: the source row (normalized form) recovered from an OTLP document."""
    row: dict[str, Any] = {}
    spans: list[dict[str, Any]] = []
    for rs in doc.get("resourceSpans", []):
        res = {kv["key"]: from_any(kv.get("value", {})) for kv in (rs.get("resource") or {}).get("attributes") or []}
        for k, v in res.items():
            if k.startswith("exgentic.row."):
                row[k.removeprefix("exgentic.row.")] = v
        span_res = {k: v for k, v in res.items() if not k.startswith("exgentic.row.")}
        for ss in rs.get("scopeSpans", []):
            for s in ss.get("spans", []):
                st = s.get("status") or {}
                spans.append({
                    "span_id": s["spanId"], "trace_id": s["traceId"], "parent_span_id": s.get("parentSpanId"),
                    "name": s.get("name"), "kind": _KIND_NAME.get(int(s.get("kind") or 0)),
                    "start_time": int(s["startTimeUnixNano"]), "end_time": int(s["endTimeUnixNano"]),
                    "status": {"code": st.get("code"), "message": st.get("message")},
                    "attributes": {kv["key"]: from_any(kv.get("value", {})) for kv in s.get("attributes") or []},
                    "resource_attributes": span_res,
                    "events": [{"name": e.get("name", ""), "timestamp": int(e.get("timeUnixNano") or 0),
                                "attributes": {kv["key"]: from_any(kv.get("value", {}))
                                               for kv in e.get("attributes") or []}}
                               for e in s.get("events") or []],
                })  # fmt: skip
    row["spans"] = spans
    return row


def source_diff(row: dict[str, Any], doc: dict[str, Any]) -> list[str]:
    """Fields where the OTLP document fails to reproduce the source row (after normalization)."""
    want, got = normalize_row(row), normalize_row(otlp_to_row(doc))
    diffs = [f"row.{k}" for k in sorted(set(want) | set(got)) if k != "spans" and want.get(k) != got.get(k)]
    ws, gs = want["spans"], got["spans"]
    diffs += ["span.missing"] * len(set(ws) - set(gs)) + ["span.extra"] * len(set(gs) - set(ws))
    for sid in set(ws) & set(gs):
        a, b = ws[sid], gs[sid]
        for k in a:
            if k == "attributes":
                keys = sorted(set(a[k]) | set(b[k]))
                diffs += [f"span.attributes.{ak}" for ak in keys if a[k].get(ak) != b[k].get(ak)]
            elif a[k] != b[k]:
                diffs.append(f"span.{k}")
    return diffs
