"""Fidelity checks must catch loss: source row -> OTLP, and OTLP -> store -> OTLP."""

from __future__ import annotations

import copy
import json

from trace_db.bench.sources.exgentic import row_to_otlp, source_diff
from trace_db.bench.synthetic import make_trace
from trace_db.otlp import canonicalize, diff


def _row() -> dict:
    span = {
        "span_id": "b" * 16, "trace_id": "a" * 32, "parent_span_id": None, "name": "chat m", "kind": "SPAN_KIND_CLIENT",
        "start_time": "2026-04-12T07:27:33.073590+00:00", "end_time": "2026-04-12T07:27:34.000001+00:00",
        "status": {"code": 2, "message": "boom"},
        "attributes": {"gen_ai.usage.input_tokens": 12, "gen_ai.request.temperature": 0.5, "error.type": None,
                       "gen_ai.response.finish_reasons": ["stop"]},
        "resource_attributes": {"service.name": "svc", "service.version": None},
        "events": json.dumps([{"name": "gen_ai.evaluation.result", "timestamp": "2026-04-12T07:27:34+00:00",
                               "attributes": {"gen_ai.evaluation.name": "score", "x": None}}]),
    }  # fmt: skip
    return {"run_id": "r", "session_id": "s", "benchmark": "b", "success": True, "score": 0.25, "spans": [span]}


def test_source_roundtrip_is_exact() -> None:
    row = _row()
    assert source_diff(row, row_to_otlp(row)) == []


def test_source_diff_detects_loss() -> None:
    row = _row()
    doc = row_to_otlp(row)
    lossy = copy.deepcopy(doc)
    span = lossy["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    span["attributes"] = [kv for kv in span["attributes"] if kv["key"] != "gen_ai.request.temperature"]
    span["events"] = []
    span["endTimeUnixNano"] = str(int(span["endTimeUnixNano"]) - 1000)  # microsecond truncation
    d = source_diff(row, lossy)
    assert "span.attributes.gen_ai.request.temperature" in d and "span.events" in d and "span.end_time" in d


def test_otlp_diff_classifies() -> None:
    want = canonicalize(make_trace(0))
    s = want["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    s["attributes"] = [*s.get("attributes", []), {"key": "zz.count", "value": {"intValue": "5"}}]
    s["startTimeUnixNano"] = str(int(s["startTimeUnixNano"]) + 123)
    want = canonicalize(want)
    assert diff(want, copy.deepcopy(want)) == {}
    got = copy.deepcopy(want)
    spans = got["resourceSpans"][0]["scopeSpans"][0]["spans"]
    g0 = next(x for x in spans if x["spanId"] == s["spanId"])
    for kv in g0["attributes"]:
        if kv["key"] == "zz.count":
            kv["value"] = {"stringValue": "5"}  # int coerced to string: a type loss
    g0["startTimeUnixNano"] = str(int(g0["startTimeUnixNano"]) // 1000 * 1000)  # ns -> us truncation
    spans.remove(next(x for x in spans if x["spanId"] != s["spanId"]))  # drop another span
    d = diff(want, got)
    assert d == {"span.missing": 1, "attr.type": 1, "span.startTimeUnixNano": 1}, d
