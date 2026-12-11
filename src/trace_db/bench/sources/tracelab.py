"""TraceLab (uw-syfi/TraceLab v0.0.2) sizes-only coding-agent traces -> canonical OTLP/JSON.

Source: one JSONL row per model call ("round") of Claude Code and Codex sessions, with token
accounting (total input, prefix reused from the previous round, newly appended, cache
creation/read, output), timing events and per-tool latencies, but no message text.

Mapping (stdlib only):
- one trace per ``session_id``; the unit is that session's rows in file order, each kept
  verbatim with its line number (``trace_db.record``, ``trace_db.line``), so the unit is
  rebuilt byte for byte;
- one ``chat`` span per round: observed usage, ``trace_db.input.prefix_tokens`` /
  ``trace_db.input.appended_tokens``, and start/end from the round's earliest/latest timing
  event (``trace_db.time.basis = "timing_events"``). Inputs are not recorded:
  ``trace_db.input.provenance = "sizes_only"``;
- one ``execute_tool`` span per tool call (emitted_at -> result_at, observed), under its round.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from trace_db.otlp import attrs_from_mapping, canonicalize, iso_to_unix_nano

SCOPE = {"name": "trace_db.tracelab.import"}
INTERNAL, CLIENT = 1, 3


def _hex(*parts: str, n: int) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:n]


def _ns(v: Any) -> int | None:
    try:
        return iso_to_unix_nano(v) if isinstance(v, str) else None
    except ValueError:
        return None


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def iter_sessions(p: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """(unit index, {"session_id", "lines": [[line_no, raw line], ...]}) in order of first row."""
    groups: dict[str, list[list[Any]]] = {}
    with gzip.open(p, "rt", encoding="utf-8", errors="surrogateescape", newline="") as fh:
        for i, line in enumerate(fh):
            raw = line.removesuffix("\n")
            sid = str(json.loads(raw)["session_id"])
            groups.setdefault(sid, []).append([i, raw])
    for u, (sid, lines) in enumerate(groups.items()):
        yield u, {"session_id": sid, "lines": lines}


def unit_to_otlp(unit: dict[str, Any], *, source: dict[str, str]) -> dict[str, Any]:
    trace_id = _hex(source["repo"], source["revision"], source["path"], unit["session_id"], n=32)
    root_id = _hex(trace_id, "root", n=16)
    spans: list[dict[str, Any]] = []
    all_t: list[int] = []
    provider = ""
    for k, (line_no, raw) in enumerate(unit["lines"]):
        r = json.loads(raw)
        provider = provider or str(r.get("provider") or "")
        ts = [t for t in (_ns(e.get("timestamp")) for e in r.get("timing_events") or [] if isinstance(e, dict)) if t]
        st, en = (min(ts), max(ts)) if ts else (0, 0)
        all_t += ts
        model = str(r.get("model") or "")
        a: dict[str, Any] = {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": model,
            "trace_db.harness": "tracelab",
            "trace_db.step": k,
            "trace_db.line": line_no,
            "trace_db.record": raw,
            "trace_db.input.provenance": "sizes_only",
            "trace_db.time.start": "observed" if ts else "unknown",
            "trace_db.time.basis": "timing_events",
        }
        for src_k, dst in (
            ("input_tokens_total", "gen_ai.usage.input_tokens"),
            ("output_tokens", "gen_ai.usage.output_tokens"),
            ("claude_cache_read_input_tokens", "gen_ai.usage.cache_read_input_tokens"),
            ("claude_cache_creation_input_tokens", "gen_ai.usage.cache_creation_input_tokens"),
            ("reasoning_output_tokens", "gen_ai.usage.reasoning_tokens"),
            ("prefix_tokens", "trace_db.input.prefix_tokens"),
            ("newly_append_tokens", "trace_db.input.appended_tokens"),
        ):
            if _int(r.get(src_k)):
                a[dst] = r[src_k]
        chat_id = _hex(trace_id, "chat", str(k), n=16)
        spans.append(
            {
                "traceId": trace_id,
                "spanId": chat_id,
                "parentSpanId": root_id,
                "name": f"chat {model}".strip(),
                "kind": CLIENT,
                "startTimeUnixNano": str(st),
                "endTimeUnixNano": str(en),
                "attributes": attrs_from_mapping(a),
                "status": {"code": 0, "message": ""},
            }
        )
        for j, t in enumerate(r.get("tools") or []):
            if not isinstance(t, dict):
                continue
            ts0, ts1 = _ns(t.get("emitted_at")), _ns(t.get("result_at"))
            ta: dict[str, Any] = {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": str(t.get("tool_name") or ""),
                "gen_ai.tool.call.id": str(t.get("tool_call_id") or ""),
                "trace_db.time.start": "observed" if ts0 else "unknown",
                "trace_db.time.end": "observed" if ts1 else "unknown",
            }
            for src_k in ("input_chars", "result_chars", "tool_wall_latency_ms"):
                if _int(t.get(src_k)):
                    ta[f"trace_db.tool.{src_k}"] = t[src_k]
            spans.append(
                {
                    "traceId": trace_id,
                    "spanId": _hex(trace_id, "tool", str(k), str(j), n=16),
                    "parentSpanId": chat_id,
                    "name": f"execute_tool {ta['gen_ai.tool.name']}".strip(),
                    "kind": INTERNAL,
                    "startTimeUnixNano": str(ts0 or ts1 or st),
                    "endTimeUnixNano": str(ts1 or ts0 or st),
                    "attributes": attrs_from_mapping(ta),
                    "status": {"code": 2, "message": "is_error"} if t.get("is_error") else {"code": 0, "message": ""},
                }
            )
    t0, t1 = (min(all_t), max(all_t)) if all_t else (0, 0)
    root = {
        "traceId": trace_id,
        "spanId": root_id,
        "parentSpanId": "",
        "name": "session",
        "kind": INTERNAL,
        "startTimeUnixNano": str(t0),
        "endTimeUnixNano": str(t1),
        "attributes": attrs_from_mapping(
            {
                "trace_db.harness": "tracelab",
                "trace_db.session_id": unit["session_id"],
                "trace_db.tracelab.provider": provider,
                "trace_db.model_calls": len(unit["lines"]),
            }
        ),
        "status": {"code": 0, "message": ""},
    }
    resource = attrs_from_mapping(
        {
            "trace_db.source.repo": source["repo"],
            "trace_db.source.revision": source["revision"],
            "trace_db.source.path": source["path"],
            "trace_db.source.unit": int(source.get("unit", 0)),
            "trace_db.source.format": "tracelab",
        }
    )
    return canonicalize(
        {
            "resourceSpans": [
                {"resource": {"attributes": resource}, "scopeSpans": [{"scope": SCOPE, "spans": [root, *spans]}]}
            ]
        }
    )


def otlp_to_unit(doc: dict[str, Any]) -> dict[str, Any]:
    from trace_db.otlp import attrs_index, from_any, iter_spans

    rows: dict[int, list[Any]] = {}
    sid = ""
    for _r, _sc, s in iter_spans(doc):
        a = {k: from_any(v) for k, v in attrs_index(s.get("attributes")).items()}
        if "trace_db.step" in a:
            rows[int(a["trace_db.step"])] = [int(a["trace_db.line"]), a["trace_db.record"]]
        elif s.get("name") == "session":
            sid = str(a["trace_db.session_id"])
    return {"session_id": sid, "lines": [rows[i] for i in range(len(rows))]}
