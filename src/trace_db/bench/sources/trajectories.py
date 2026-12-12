"""Agent trajectories stored as step or message lists -> canonical OTLP/JSON trace document.

Covers benchmark dumps whose unit (a Parquet row, a JSON document, a JSONL line, or a whole
JSONL file of steps) holds an ordered list of steps somewhere inside it: OpenAI-style
``messages`` (role/content), ShareGPT ``conversations`` (from/value), ATIF ``steps``
(source/message), OpenHands ``history`` (action/observation pairs), and agent step lists
(thought/calls/usage). The list may be nested or stored as a JSON-encoded string.

Mapping (stdlib only):
- a root span per unit carries the unit with the step list cut out (``trace_db.record``),
  plus where the list was (``trace_db.steps.path``) and how it was encoded, so the unit is
  rebuilt exactly (JSON value equality; JSON-string lists also byte-equal when a standard
  encoding reproduces them, else the original string is kept);
- one span per step carries the step verbatim (``trace_db.record``);
- one ``chat`` span per model call (an assistant/agent step, or in role-less step lists each
  step with a thought, tool calls or usage). Its input is the ordered manifest of the step
  spans before it, stored as a delta on the previous call (``trace_db.manifests``;
  ``trace_db.input.provenance = "reconstructed"``); per-step token usage,
  when the source has it, is kept as observed ``gen_ai.usage.*``.
- bytes values (e.g. screenshots in Parquet) become ``{"$blob": sha256, "len": n}`` and are
  returned separately, content-addressed.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from trace_db.manifests import attributes
from trace_db.otlp import attrs_from_mapping, canonicalize, iso_to_unix_nano

SCOPE = {"name": "trace_db.trajectories.import"}
INTERNAL, CLIENT = 1, 3
ROLE_KEYS = ("role", "from", "source", "speaker", "author")
ASSISTANT = {"assistant", "gpt", "model", "agent", "ai", "bot", "chatbot", "llm"}
STEP_HINTS = {
    "role", "from", "source", "content", "value", "message", "thought", "action", "observation",
    "calls", "tool_calls", "command", "reasoning", "response", "state", "text", "parts",
    "tool", "tool_name", "tool_call_id", "input", "output", "delta",
}  # fmt: skip
CALL_HINTS = {"thought", "calls", "tool_calls", "action", "command", "reasoning", "response", "usage", "metrics"}
MODEL_KEYS = ("model", "model_name", "model_id", "canonical_model", "agent_model", "llm_model")
USAGE_KEYS = {
    "prompt_tokens": "gen_ai.usage.input_tokens",
    "input_tokens": "gen_ai.usage.input_tokens",
    "completion_tokens": "gen_ai.usage.output_tokens",
    "output_tokens": "gen_ai.usage.output_tokens",
    "cached_tokens": "gen_ai.usage.cache_read_input_tokens",
    "cache_read_input_tokens": "gen_ai.usage.cache_read_input_tokens",
    "cache_creation_input_tokens": "gen_ai.usage.cache_creation_input_tokens",
    "reasoning_tokens": "gen_ai.usage.reasoning_tokens",
}
_ENCODINGS: dict[str, dict[str, Any]] = {
    "json": {},
    "json_utf8": {"ensure_ascii": False},
    "json_compact": {"separators": (",", ":")},
    "json_compact_utf8": {"separators": (",", ":"), "ensure_ascii": False},
    "json_indent2": {"indent": 2},
    "json_indent2_utf8": {"indent": 2, "ensure_ascii": False},
}


def _hex(*parts: str, n: int) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:n]


def _dumps(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def externalize_bytes(v: Any, blobs: dict[str, bytes]) -> Any:
    """Replace bytes with content-addressed references (so units are JSON)."""
    if isinstance(v, (bytes, bytearray)):
        b = bytes(v)
        h = hashlib.sha256(b).hexdigest()
        blobs[h] = b
        return {"$blob": h, "len": len(b)}
    if isinstance(v, dict):
        return {k: externalize_bytes(x, blobs) for k, x in v.items()}
    if isinstance(v, list):
        return [externalize_bytes(x, blobs) for x in v]
    return v


# --- finding the step list -------------------------------------------------------------------


def _role(step: Any) -> str | None:
    if not isinstance(step, dict):
        return None
    for k in ROLE_KEYS:
        v = step.get(k)
        if isinstance(v, str):
            return v.lower()
    m = step.get("message")
    if isinstance(m, dict) and isinstance(m.get("role"), str):
        return str(m["role"]).lower()
    return None


def _stepness(lst: list[Any]) -> float:
    if not lst:
        return 0.0
    hit = 0
    for x in lst[:200]:
        if isinstance(x, dict) and STEP_HINTS & set(x):
            hit += 1
        elif isinstance(x, list) and x and all(isinstance(y, dict) for y in x[:2]) and STEP_HINTS & set(x[0]):
            hit += 1  # OpenHands (action, observation) pairs
    return hit / min(len(lst), 200)


def _decode(v: Any) -> tuple[Any, str | None]:
    """A JSON-encoded list/dict inside a string -> (value, 'json_string'); else (v, None)."""
    if isinstance(v, str) and len(v) > 2 and v.lstrip()[:1] in ("[", "{"):
        try:
            return json.loads(v), "json_string"
        except ValueError:
            return v, None
    return v, None


def find_steps(unit: Any, max_depth: int = 3) -> tuple[list[str | int], list[Any], int | None] | None:
    """Longest step-like list inside ``unit``: (path, steps, decode_at) or None.

    ``decode_at``: the path length at which a JSON-encoded string was decoded on the way to the
    list (one level at most), or None. The steps are at ``path`` inside the decoded value."""
    best: tuple[float, list[str | int], list[Any], int | None] | None = None
    frontier: list[tuple[list[str | int], Any, int | None]] = [([], unit, None)]
    for _ in range(max_depth + 1):
        nxt: list[tuple[list[str | int], Any, int | None]] = []
        for path, v, dec in frontier:
            if dec is None and path:
                v2, e2 = _decode(v)
                if e2:
                    v, dec = v2, len(path)
            if isinstance(v, list):
                s = _stepness(v)
                if s >= 0.6 and (best is None or len(v) * s > best[0]):
                    best = (len(v) * s, path, v, dec)
            elif isinstance(v, dict):
                for k, x in v.items():
                    nxt.append(([*path, k], x, dec))
        frontier = nxt
    if best is None:
        return None
    return best[1], best[2], best[3]


def _set(unit: Any, path: list[str | int], value: Any) -> Any:
    """``unit`` with ``value`` at ``path`` (in place; returns the new root)."""
    if not path:
        return value
    _get(unit, path[:-1])[path[-1]] = value
    return unit


def _get(unit: Any, path: list[str | int]) -> Any:
    for k in path:
        unit = unit[k]
    return unit


def _cut(unit: Any, path: list[str | int]) -> Any:
    """Copy of ``unit`` with the value at ``path`` replaced by None."""
    if not path:
        return None
    unit = json.loads(_dumps(unit))
    parent = _get(unit, path[:-1])
    parent[path[-1]] = None
    return unit


def _flatten(steps: list[Any]) -> tuple[list[Any], list[int]]:
    """OpenHands-style [[action, observation], ...] -> flat steps + group sizes."""
    if steps and all(isinstance(x, list) for x in steps):
        flat, sizes = [], []
        for x in steps:
            flat.extend(x)
            sizes.append(len(x))
        return flat, sizes
    return steps, []


# --- calls and usage -------------------------------------------------------------------------


def _usage(step: Any, depth: int = 0) -> dict[str, int]:
    if not isinstance(step, dict) or depth > 3:
        return {}
    out = {a: step[k] for k, a in USAGE_KEYS.items() if isinstance(step.get(k), int) and not isinstance(step[k], bool)}
    if "gen_ai.usage.input_tokens" in out:
        return out
    for k in ("usage", "metrics", "llm_metrics", "token_usage", "model_response", "tool_call_metadata"):
        u = _usage(step.get(k), depth + 1)
        if u:
            return u
    return {}


def _model(unit: Any) -> str:
    if not isinstance(unit, dict):
        return ""
    for d in (unit, *(v for v in unit.values() if isinstance(v, dict))):
        for k in MODEL_KEYS:
            if isinstance(d.get(k), str):
                return str(d[k])
        for v in d.values():
            if isinstance(v, dict) and isinstance(v.get("model"), str):
                return str(v["model"])
    return ""


OUT_TYPE_WORDS = ("assistant", "tool_call", "function_call", "reasoning", "final_message", "llm", "model_response")


def _out_type(step: Any) -> bool:
    t = step.get("type") if isinstance(step, dict) else None
    return isinstance(t, str) and any(w in t.lower() for w in OUT_TYPE_WORDS)


def call_groups(steps: list[Any]) -> list[list[int]]:
    """Model calls as lists of step indices (the steps that are that call's output).

    - role lists (chat messages, ATIF, OpenHands): each assistant/agent step is one call;
    - typed event lists without roles: a maximal run of assistant-type events (message,
      tool calls, reasoning) is one call, closed by any other event (a tool result, a prompt);
    - other role-less step lists: each step with a thought, tool calls or usage is one call.
    """
    roles = [_role(s) for s in steps]
    if any(r is not None for r in roles):
        return [
            [i]
            for i, (s, r) in enumerate(zip(steps, roles, strict=True))
            if r in ASSISTANT and not (isinstance(s, dict) and "observation" in s and "action" not in s)
        ]
    if any(_out_type(s) for s in steps):
        groups: list[list[int]] = []
        run: list[int] = []
        for i, s in enumerate(steps):
            if _out_type(s):
                run.append(i)
            elif run:
                groups.append(run)
                run = []
        if run:
            groups.append(run)
        return groups
    return [[i] for i, s in enumerate(steps) if isinstance(s, dict) and CALL_HINTS & set(s)]


def _ns(step: Any) -> int | None:
    if not isinstance(step, dict):
        return None
    for k in ("timestamp", "time", "created_at", "start_time"):
        v = step.get(k)
        if isinstance(v, str):
            try:
                return iso_to_unix_nano(v)
            except ValueError:
                continue
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 1e9:
            return int(v * 1e9) if v < 1e11 else int(v * 1e6) if v < 1e14 else int(v)
    return None


# --- conversion ------------------------------------------------------------------------------


def unit_to_otlp(unit: Any, *, source: dict[str, str], fmt: str,
                 groups: list[list[int]] | None = None) -> dict[str, Any] | None:  # fmt: skip
    """One trajectory unit (JSON value, bytes already externalized) -> OTLP doc, or None if no
    step list is found. ``source``: repo, revision, path, unit (index within the file).
    ``groups``: the model calls, for sources whose roles ``call_groups`` cannot read."""
    found = find_steps(unit)
    if found is None:
        return None
    path, nested, dec_at = found
    steps, pairs = _flatten(nested)
    enc_name = "list"
    keep_original = None
    if dec_at is None:
        shell = _cut(unit, path) if path else None
    else:  # the list sits inside a JSON-encoded string at path[:dec_at]
        outer, inner_path = path[:dec_at], path[dec_at:]
        original = _get(unit, outer)
        inner = json.loads(original)
        enc_name = next((n for n, kw in _ENCODINGS.items() if json.dumps(inner, **kw) == original), "verbatim")
        if enc_name == "verbatim":
            keep_original = original
        shell = _set(json.loads(_dumps(unit)), outer, _cut(inner, inner_path) if inner_path else None)
    trace_id = _hex(source["repo"], source["revision"], source["path"], str(source.get("unit", 0)), n=32)
    root_id = _hex(trace_id, "root", n=16)
    sid = [_hex(trace_id, "step", str(i), n=16) for i in range(len(steps))]
    times = [_ns(s) for s in steps]
    known = [t for t in times if t]
    t0, t1 = (min(known), max(known)) if known else (0, 0)
    filled, last = [], t0
    for t in times:
        last = t or last
        filled.append(last)

    spans: list[dict[str, Any]] = []
    for i, s in enumerate(steps):
        a: dict[str, Any] = {"trace_db.step": i, "trace_db.record": _dumps(s)}
        r = _role(s)
        if r is not None:
            a["trace_db.message.role"] = r
        if times[i] is None:
            a["trace_db.time"] = "inferred" if known else "unknown"
        spans.append(
            {
                "traceId": trace_id,
                "spanId": sid[i],
                "parentSpanId": root_id,
                "name": f"message {r}" if r else "step",
                "kind": INTERNAL,
                "startTimeUnixNano": str(filled[i]),
                "endTimeUnixNano": str(filled[i]),
                "attributes": attrs_from_mapping(a),
                "status": {"code": 0, "message": ""},
            }
        )
    model = _model(unit)
    calls = call_groups(steps) if groups is None else groups
    prev_span, prev_i = "", 0
    for g in calls:
        i, j = g[0], g[-1]
        chat_span = _hex(trace_id, "chat", str(i), n=16)
        manifest = attributes(prev_span, prev_i, sid[prev_i:i]) if i >= prev_i else attributes("", 0, sid[:i])
        prev_span, prev_i = chat_span, i
        usage: dict[str, int] = {}
        for k in g:
            usage = usage or _usage(steps[k])
        a = {
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": model,
            **manifest,
            "trace_db.input.provenance": "reconstructed",
            "trace_db.output.records": json.dumps([sid[k] for k in g]),
            "trace_db.time.start": "inferred" if known else "unknown",
            "trace_db.harness": fmt,
            **usage,
        }
        spans.append(
            {
                "traceId": trace_id,
                "spanId": chat_span,
                "parentSpanId": root_id,
                "name": f"chat {model}".strip(),
                "kind": CLIENT,
                "startTimeUnixNano": str(filled[i - 1] if i else filled[i]),
                "endTimeUnixNano": str(filled[j]),
                "attributes": attrs_from_mapping(a),
                "status": {"code": 0, "message": ""},
            }
        )
    ra: dict[str, Any] = {
        "trace_db.harness": fmt,
        "trace_db.steps": len(steps),
        "trace_db.model_calls": len(calls),
        "trace_db.steps.path": json.dumps(path),
        "trace_db.steps.decode_at": -1 if dec_at is None else dec_at,
        "trace_db.steps.encoding": enc_name,
        "trace_db.record": _dumps(shell),
    }
    if pairs:
        ra["trace_db.steps.pairs"] = json.dumps(pairs)
    if keep_original is not None:
        ra["trace_db.steps.original"] = keep_original
    root = {
        "traceId": trace_id,
        "spanId": root_id,
        "parentSpanId": "",
        "name": "trajectory",
        "kind": INTERNAL,
        "startTimeUnixNano": str(t0),
        "endTimeUnixNano": str(t1),
        "attributes": attrs_from_mapping(ra),
        "status": {"code": 0, "message": ""},
    }
    resource = attrs_from_mapping(
        {
            "trace_db.source.repo": source["repo"],
            "trace_db.source.revision": source["revision"],
            "trace_db.source.path": source["path"],
            "trace_db.source.unit": int(source.get("unit", 0)),
            "trace_db.source.format": fmt,
        }
    )
    return canonicalize(
        {
            "resourceSpans": [
                {"resource": {"attributes": resource}, "scopeSpans": [{"scope": SCOPE, "spans": [root, *spans]}]}
            ]
        }
    )


def otlp_to_unit(doc: dict[str, Any]) -> Any:
    """Inverse of ``unit_to_otlp``: the unit (JSON value)."""
    from trace_db.otlp import attrs_index, from_any, iter_spans

    steps: dict[int, Any] = {}
    ra: dict[str, Any] = {}
    for _r, _sc, s in iter_spans(doc):
        a = {k: from_any(v) for k, v in attrs_index(s.get("attributes")).items()}
        if "trace_db.step" in a:
            steps[int(a["trace_db.step"])] = json.loads(a["trace_db.record"])
        elif s.get("name") == "trajectory":
            ra = a
    flat = [steps[i] for i in range(len(steps))]
    if "trace_db.steps.pairs" in ra:
        nested, k = [], 0
        for n in json.loads(ra["trace_db.steps.pairs"]):
            nested.append(flat[k : k + n])
            k += n
        value: Any = nested
    else:
        value = flat
    enc = ra["trace_db.steps.encoding"]
    path = json.loads(ra["trace_db.steps.path"])
    dec_at = int(ra["trace_db.steps.decode_at"])
    shell = json.loads(ra["trace_db.record"])
    if dec_at < 0:
        return _set(shell, path, value)
    outer, inner_path = path[:dec_at], path[dec_at:]
    if enc == "verbatim":
        return _set(shell, outer, ra["trace_db.steps.original"])
    inner = _set(_get(shell, outer), inner_path, value)
    return _set(shell, outer, json.dumps(inner, **_ENCODINGS[enc]))
