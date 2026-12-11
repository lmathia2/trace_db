"""Agent session logs (JSONL, one record per line) -> canonical OTLP/JSON trace document.

Covers the Hugging Face ``format:agent-traces`` family and similar dumps: Claude Code
(``uuid``/``parentUuid`` records), pi (``id``/``parentId`` records) and Codex rollouts
(``{timestamp, type, payload}`` records); other JSONL logs are kept losslessly as generic records.

Mapping (stdlib only):
- one root span per session file;
- one span per source line, carrying the raw line verbatim in ``trace_db.record`` (so the
  document is lossless byte for byte) and promoted scalars (record id, parent id, role, model,
  token usage) as attributes;
- one ``chat`` span per model response, grouping the lines of that response. Its input is not
  materialized: the sources keep each message once, so the call's context is recorded as an
  ordered manifest of record span ids (``trace_db.input.manifest``), rebuilt from the parent
  chain and cut at compaction, with ``trace_db.input.provenance = "reconstructed"``. Observed
  token usage (incl. cache reads) is kept so the reconstruction can be checked;
- one ``execute_tool`` span per tool call, linking the calling and the result record.

Timestamps come from the records (observed); a chat span starts at the timestamp of the last
context record before it, flagged ``trace_db.time.start = "inferred"``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from trace_db.otlp import attrs_from_mapping, canonicalize, iso_to_unix_nano

SCOPE = {"name": "trace_db.sessions.import"}
INTERNAL, CLIENT = 1, 3


def _hex(*parts: str, n: int) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:n]


def _ns(ts: Any) -> int | None:
    if isinstance(ts, str):
        try:
            return iso_to_unix_nano(ts)
        except ValueError:
            return None
    if isinstance(ts, (int, float)) and ts > 0:  # epoch ms (pi message timestamps)
        return int(ts * 1_000_000) if ts < 1e14 else int(ts)
    return None


def detect(records: list[dict[str, Any] | None]) -> str:
    if any(r and r.get("type") in PI_EVENTS for r in records[:50]):
        return "pi_events"
    for r in records[:50]:
        if not r:
            continue
        if "uuid" in r and ("parentUuid" in r or r.get("type") in ("user", "assistant")):
            return "claude_code"
        if r.get("type") == "session" and "version" in r and "id" in r:
            return "pi"
        if r.get("type") in ("message", "model_change") and "parentId" in r:
            return "pi"
        if r.get("type") in ("session_meta", "response_item", "turn_context") and isinstance(r.get("payload"), dict):
            return "codex"
    return "generic"


PI_EVENTS = {"agent_start", "turn_start", "message_start", "message_update", "message_end"}
CODEX_OUT = {"reasoning", "function_call", "custom_tool_call", "local_shell_call", "web_search_call", "agent_message"}
CODEX_CALL = {"function_call", "custom_tool_call", "local_shell_call"}
CODEX_RESULT = {"function_call_output", "custom_tool_call_output", "local_shell_call_output"}


def _pl(r: dict[str, Any] | None) -> dict[str, Any]:
    p = (r or {}).get("payload")
    return p if isinstance(p, dict) else {}


def _codex_out(r: dict[str, Any] | None) -> bool:
    if not r or r.get("type") != "response_item":
        return False
    p = _pl(r)
    return p.get("type") in CODEX_OUT or (p.get("type") == "message" and p.get("role") == "assistant")


def _pi_event_groups(recs: list[dict[str, Any] | None]) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
    """pi's event stream (``--mode json``): each assistant ``message_end`` is one model response;
    its context is every earlier ``message_end`` (system, user, assistant, tool results)."""
    groups: dict[str, list[int]] = {}
    manifests: dict[str, list[int]] = {}
    ctx: list[int] = []
    for i, r in enumerate(recs):
        if not r or r.get("type") != "message_end":
            continue
        if _msg(r).get("role") == "assistant":
            k = f"pe:{i}"
            groups[k], manifests[k] = [i], list(ctx)
        ctx.append(i)
    return groups, manifests


def _codex_groups(
    recs: list[dict[str, Any] | None],
) -> tuple[dict[str, list[int]], dict[str, list[int]], dict[str, dict[str, Any]], dict[str, str]]:
    """Codex logs are linear: a response is the output items up to the ``token_count`` event the
    harness writes after each API response (tool outputs can interleave: tools run while the
    response streams), or up to a new user/developer message. The context of a response is
    every ``response_item`` before its first output item, since the last ``compacted`` record."""
    groups: dict[str, list[int]] = {}
    manifests: dict[str, list[int]] = {}
    usage: dict[str, dict[str, Any]] = {}
    models: dict[str, str] = {}
    ctx: list[int] = []
    cur: str | None = None
    model = ""
    keys = {
        "input_tokens": "gen_ai.usage.input_tokens",
        "output_tokens": "gen_ai.usage.output_tokens",
        "cached_input_tokens": "gen_ai.usage.cache_read_input_tokens",
        "cache_write_input_tokens": "gen_ai.usage.cache_creation_input_tokens",
        "reasoning_output_tokens": "gen_ai.usage.reasoning_tokens",
    }
    for i, r in enumerate(recs):
        if not r:
            continue
        t, p = r.get("type"), _pl(r)
        if t == "turn_context" and isinstance(p.get("model"), str):
            model = p["model"]
        if t == "compacted":
            cur, ctx = None, [i]
            continue
        if t == "event_msg" and p.get("type") == "token_count":
            if cur is not None and cur not in usage:
                last = (p.get("info") or {}).get("last_token_usage") if isinstance(p.get("info"), dict) else None
                if isinstance(last, dict):
                    usage[cur] = {a: last[k] for k, a in keys.items() if isinstance(last.get(k), int)}
            cur = None
            continue
        if t != "response_item":
            continue
        if _codex_out(r):
            if cur is None:
                cur = f"cx:{i}"
                groups[cur], manifests[cur], models[cur] = [], list(ctx), model
            groups[cur].append(i)
        elif p.get("type") == "message" and p.get("role") in ("user", "developer", "system"):
            cur = None  # a new turn; tool outputs do not end a response (tools run while it streams)
        ctx.append(i)
    return groups, manifests, usage, models


def _rid(h: str, r: dict[str, Any] | None) -> str | None:
    if not r:
        return None
    v = r.get("uuid") if h == "claude_code" else r.get("id")
    return v if isinstance(v, str) else None


def _pid(h: str, r: dict[str, Any] | None) -> str | None:
    if not r:
        return None
    v = r.get("parentUuid") if h == "claude_code" else r.get("parentId")
    return v if isinstance(v, str) else None


def _msg(r: dict[str, Any] | None) -> dict[str, Any]:
    m = (r or {}).get("message")
    return m if isinstance(m, dict) else {}


def _response_key(h: str, r: dict[str, Any] | None) -> str | None:
    """Lines that belong to one model response (Claude Code splits a response into blocks)."""
    if not r:
        return None
    m = _msg(r)
    if h == "claude_code" and r.get("type") == "assistant":
        return f"cc:{m.get('id') or r.get('requestId') or r.get('uuid')}"
    if h == "pi" and r.get("type") == "message" and m.get("role") == "assistant":
        return f"pi:{r.get('id')}"
    return None


def _usage(h: str, m: dict[str, Any]) -> dict[str, Any]:
    u = m.get("usage")
    if not isinstance(u, dict):
        return {}
    if h == "claude_code":
        keys = {
            "input_tokens": "gen_ai.usage.input_tokens",
            "output_tokens": "gen_ai.usage.output_tokens",
            "cache_read_input_tokens": "gen_ai.usage.cache_read_input_tokens",
            "cache_creation_input_tokens": "gen_ai.usage.cache_creation_input_tokens",
        }
    else:
        keys = {
            "input": "gen_ai.usage.input_tokens",
            "output": "gen_ai.usage.output_tokens",
            "cacheRead": "gen_ai.usage.cache_read_input_tokens",
            "cacheWrite": "gen_ai.usage.cache_creation_input_tokens",
        }
    return {a: u[k] for k, a in keys.items() if isinstance(u.get(k), int)}


def _blocks(m: dict[str, Any]) -> list[dict[str, Any]]:
    c = m.get("content")
    return [b for b in c if isinstance(b, dict)] if isinstance(c, list) else []


def _is_cut(h: str, r: dict[str, Any]) -> bool:
    """A record that replaces everything before it in the model's context."""
    if h == "codex":
        return r.get("type") == "compacted"
    if h == "claude_code":
        return bool(r.get("isCompactSummary")) or (r.get("type") == "system" and r.get("subtype") == "compact_boundary")
    return r.get("type") in ("compaction", "branch_summary")


def _in_context(h: str, r: dict[str, Any]) -> bool:
    """Records the harness sends to the model (others are UI or bookkeeping)."""
    if h == "claude_code":
        return r.get("type") in ("user", "assistant") or _is_cut(h, r)
    if h == "codex":
        return r.get("type") in ("response_item", "compacted")
    if h == "pi_events":
        return r.get("type") == "message_end"
    if r.get("type") in ("compaction", "branch_summary", "custom_message"):
        return True
    if r.get("type") != "message":
        return False
    return not bool(_msg(r).get("excludeFromContext"))


def session_to_otlp(lines: list[str], *, source: dict[str, str]) -> dict[str, Any]:
    """``lines``: the file's lines without trailing newlines. ``source``: repo, revision, path."""
    recs: list[dict[str, Any] | None] = []
    for ln in lines:
        try:
            v = json.loads(ln)
            recs.append(v if isinstance(v, dict) else None)
        except ValueError:
            recs.append(None)
    h = detect(recs)
    trace_id = _hex(source["repo"], source["revision"], source["path"], n=32)
    root_id = _hex(trace_id, "root", n=16)
    span_of = [_hex(trace_id, "line", str(i), n=16) for i in range(len(lines))]
    times = [_ns((r or {}).get("timestamp")) or _ns(_msg(r).get("timestamp")) for r in recs]
    known = [t for t in times if t]
    t0, t1 = (min(known), max(known)) if known else (0, 0)
    # carry the last known time forward so every span has a time
    filled, last = [], t0
    for t in times:
        last = t or last
        filled.append(last)

    by_id: dict[str, int] = {}
    for i, r in enumerate(recs):
        rid = _rid(h, r)
        if rid is not None:
            by_id.setdefault(rid, i)

    spans: list[dict[str, Any]] = []
    for i, (ln, r) in enumerate(zip(lines, recs, strict=True)):
        m = _pl(r) if h == "codex" else _msg(r)
        role = m.get("role")
        rtype = (r or {}).get("type") if r else None
        if h == "codex" and isinstance(m.get("type"), str):
            rtype = f"{rtype}.{m['type']}"
        a: dict[str, Any] = {"trace_db.line": i, "trace_db.record": ln}
        if r is None:
            a["trace_db.record.parse_error"] = True
        if rtype is not None:
            a["trace_db.record.type"] = str(rtype)
        if (rid := _rid(h, r)) is not None:
            a["trace_db.record.id"] = rid
        if (pid := _pid(h, r)) is not None:
            a["trace_db.record.parent_id"] = pid
            if pid in by_id:
                a["trace_db.record.parent_span"] = span_of[by_id[pid]]
        if isinstance(role, str):
            a["trace_db.message.role"] = role
        if r and r.get("isSidechain"):
            a["trace_db.record.sidechain"] = True
        if times[i] is None:
            a["trace_db.time"] = "inferred"
        name = f"message {role}" if isinstance(role, str) else f"record {rtype or 'unknown'}"
        spans.append(
            {
                "traceId": trace_id,
                "spanId": span_of[i],
                "parentSpanId": root_id,
                "name": name,
                "kind": INTERNAL,
                "startTimeUnixNano": str(filled[i]),
                "endTimeUnixNano": str(filled[i]),
                "attributes": attrs_from_mapping(a),
                "status": {"code": 0, "message": ""},
            }
        )

    # model calls: group response lines, rebuild context from the parent chain
    groups: dict[str, list[int]] = {}
    cx_ctx: dict[str, list[int]] = {}
    cx_usage: dict[str, dict[str, Any]] = {}
    cx_model: dict[str, str] = {}
    if h == "codex":
        groups, cx_ctx, cx_usage, cx_model = _codex_groups(recs)
    elif h == "pi_events":
        groups, cx_ctx = _pi_event_groups(recs)
    else:
        for i, r in enumerate(recs):
            k = _response_key(h, r)
            if k is not None:
                groups.setdefault(k, []).append(i)
    tool_calls: dict[str, tuple[int, str]] = {}
    for k, idx in groups.items():
        first = recs[idx[0]] or {}
        m = _msg(first)
        if h in ("codex", "pi_events"):
            manifest = [span_of[j] for j in cx_ctx[k]]
            prev_i = cx_ctx[k][-1] if cx_ctx[k] else -1
        else:
            manifest = []
            cur, seen = _pid(h, first), set()
            while cur is not None and cur in by_id and cur not in seen:
                seen.add(cur)
                j = by_id[cur]
                rj = recs[j] or {}
                if _response_key(h, rj) is None or _response_key(h, rj) != k:
                    if _in_context(h, rj):
                        manifest.append(span_of[j])
                    if _is_cut(h, rj):
                        break
                cur = _pid(h, rj)
            manifest.reverse()
            prev_i = int(by_id.get(_pid(h, first) or "", -1))
        start = filled[prev_i] if prev_i >= 0 else filled[idx[0]]
        end = max(filled[j] for j in idx)
        model = cx_model.get(k, "") if h == "codex" else (m.get("model") if isinstance(m.get("model"), str) else "")
        err = (
            first.get("isApiErrorMessage")
            or first.get("error")
            or m.get("errorMessage")
            or m.get("stopReason") == "error"
        )
        a = {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": model,
            "trace_db.input.manifest": json.dumps(manifest),
            "trace_db.input.provenance": "reconstructed",
            "trace_db.output.records": json.dumps([span_of[j] for j in idx]),
            "trace_db.time.start": "inferred",
            "trace_db.harness": h,
            **(cx_usage.get(k, {}) if h == "codex" else _usage(h, m)),
        }
        if isinstance(m.get("provider"), str):
            a["gen_ai.provider.name"] = m["provider"]
        if err:
            a["error.type"] = str(first.get("error") or m.get("errorMessage") or "api_error")[:200]
        cid = _hex(trace_id, "chat", k, n=16)
        spans.append(
            {
                "traceId": trace_id,
                "spanId": cid,
                "parentSpanId": root_id,
                "name": f"chat {model}".strip(),
                "kind": CLIENT,
                "startTimeUnixNano": str(min(start, end)),
                "endTimeUnixNano": str(end),
                "attributes": attrs_from_mapping(a),
                "status": {"code": 2 if err else 0, "message": ""},
            }
        )
        for j in idx:
            pj = _pl(recs[j])
            if h == "codex" and pj.get("type") in CODEX_CALL and isinstance(pj.get("call_id"), str):
                tool_calls[pj["call_id"]] = (j, str(pj.get("name") or pj.get("type")))
            for b in _blocks(_msg(recs[j])):
                if b.get("type") in ("tool_use", "toolCall") and isinstance(b.get("id"), str):
                    tool_calls[b["id"]] = (j, str(b.get("name") or ""))

    results: dict[str, tuple[int, bool]] = {}
    for i, r in enumerate(recs):
        pr = _pl(r)
        if h == "codex" and pr.get("type") in CODEX_RESULT and isinstance(pr.get("call_id"), str):
            results[pr["call_id"]] = (i, False)
        m = _msg(r)
        if m.get("role") == "toolResult" and isinstance(m.get("toolCallId"), str):
            results[m["toolCallId"]] = (i, bool(m.get("isError")))
        for b in _blocks(m):
            if b.get("type") == "tool_result" and isinstance(b.get("tool_use_id"), str):
                results[b["tool_use_id"]] = (i, bool(b.get("is_error")))
    for call_id, (j, tname) in tool_calls.items():
        res = results.get(call_id)
        a = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tname,
            "gen_ai.tool.call.id": call_id,
            "trace_db.tool.call_record": span_of[j],
        }
        if res:
            a["trace_db.tool.result_record"] = span_of[res[0]]
        else:
            a["trace_db.tool.result"] = "missing"
        failed = bool(res and res[1])
        end = filled[res[0]] if res else filled[j]
        spans.append(
            {
                "traceId": trace_id,
                "spanId": _hex(trace_id, "tool", call_id, n=16),
                "parentSpanId": root_id,
                "name": f"execute_tool {tname}".strip(),
                "kind": INTERNAL,
                "startTimeUnixNano": str(filled[j]),
                "endTimeUnixNano": str(max(end, filled[j])),
                "attributes": attrs_from_mapping(a),
                "status": {"code": 2 if failed else 0, "message": ""},
            }
        )

    root = {
        "traceId": trace_id,
        "spanId": root_id,
        "parentSpanId": "",
        "name": "session",
        "kind": INTERNAL,
        "startTimeUnixNano": str(t0),
        "endTimeUnixNano": str(t1),
        "attributes": attrs_from_mapping(
            {"trace_db.harness": h, "trace_db.lines": len(lines), "trace_db.model_calls": len(groups)}
        ),
        "status": {"code": 0, "message": ""},
    }
    resource = attrs_from_mapping(
        {
            "trace_db.source.repo": source["repo"],
            "trace_db.source.revision": source["revision"],
            "trace_db.source.path": source["path"],
            "trace_db.source.format": "session_jsonl",
        }
    )
    return canonicalize(
        {
            "resourceSpans": [
                {"resource": {"attributes": resource}, "scopeSpans": [{"scope": SCOPE, "spans": [root, *spans]}]}
            ]
        }
    )


def otlp_to_lines(doc: dict[str, Any]) -> list[str]:
    """Inverse of ``session_to_otlp``: the source lines, in order."""
    from trace_db.otlp import attrs_index, from_any, iter_spans

    out: dict[int, str] = {}
    for _r, _sc, s in iter_spans(doc):
        a = attrs_index(s.get("attributes"))
        if "trace_db.record" in a:
            out[int(from_any(a["trace_db.line"]))] = str(from_any(a["trace_db.record"]))
    return [out[i] for i in range(len(out))]
