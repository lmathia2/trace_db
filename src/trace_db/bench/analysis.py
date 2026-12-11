"""Store-independent corpus analysis: workload shape, dedup ceilings, context headroom.

Everything here is computed from the canonical B0 corpus and is deterministic. It sets
the *headroom* that store candidates are scored against:

shape     calls per trace, retries, how each LLM call's input relates to earlier calls
          (new / identical retry / extends a prior input / mutated = shares a prefix but
          rewrites history, e.g. compaction), fork count.
dedup     payload bytes raw vs. exact-value dedup vs. message-level dedup (per trace and
          global), each also zstd-compressed: the floor for payload storage.
corpus    per-benchmark characterization (runs, spans, calls, bytes, success, models,
          harnesses, time span) so a report can describe its data exactly.
calib     the token estimate (UTF-8 bytes / 4) checked against provider-reported
          ``gen_ai.usage.input_tokens`` / ``output_tokens`` on every LLM call.
context   for structural diagnostic questions with gold evidence derived from the trace
          itself, how much of the evidence survives a token budget under different
          context representations (raw head / raw tail / skinny timeline), versus the
          size of the gold evidence alone.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import zstandard

from trace_db.bench import corpus, paths
from trace_db.bench.semconv import PAYLOAD_KEYS, promoted_value, score_outcome
from trace_db.otlp import attrs_index, from_any, iter_spans, unix_nano_to_day

SCHEMA = "trace-bench/analysis/v4"
ZSTD_LEVEL = 3
BYTES_PER_TOKEN = 4  # naive estimate, reported for comparison; budgets use the calibrated value
TOKENIZER = "utf8_bytes/4 estimate"
BUDGETS = {"8k": 8_000, "32k": 32_000, "128k": 128_000}
QUESTIONS = {
    "CQ1_outcome": "What was the run's outcome? (root span score event)",
    "CQ2_failed_calls": "Which LLM calls failed, and with what error? (chat spans with status ERROR)",
    "CQ3_tool_errors": "Which tool calls errored? (tool spans with ERROR status or Traceback/Error in result)",
    "CQ4_final_answer": "What did the agent finally answer? (output of the last successful chat call)",
}
REPRESENTATIONS = ("raw_head", "raw_tail", "skinny_head", "final_head", "final_tail")
B0_VARIANTS = {
    "per_trace_zstd19_long": "each trace its own frame, zstd-19, long-distance matching, 128 MiB window",
    "per_file_zstd9_long": "each day file one stream (cross-trace), zstd-9, long-distance matching, 128 MiB window",
}
SUBSET_FRACTIONS = (0.125, 0.25, 0.5, 1.0)  # nested subsets for dedup-ceiling scaling
SKINNY_OUTPUT_CAP = 1000
SKINNY_RESULT_CAP = 300


def _dumps(v: Any) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _h(s: str | bytes) -> str:
    return hashlib.sha256(s.encode() if isinstance(s, str) else s).hexdigest()


def _messages(s: str | None) -> list[str] | None:
    """Canonical JSON of each message in a GenAI messages JSON array, or None if not a list."""
    if not s:
        return None
    try:
        v = json.loads(s)
    except ValueError:
        return None
    return [_dumps(m) for m in v] if isinstance(v, list) else None


# --------------------------------------------------------------------------- per trace


def _shape_and_dedup(spans: list[dict[str, Any]], aidx: list[dict[str, Any]]) -> dict[str, Any]:
    raw_payload = 0
    exact: dict[str, int] = {}  # whole field values
    units: dict[str, bytes] = {}  # message-level units (+ non-message payload values)
    classes = {"new": 0, "identical": 0, "extends": 0, "mutated": 0}
    full_inputs: dict[str, int] = {}  # chain hash -> call index
    all_prefixes: set[str] = set()
    children: dict[int, set[str]] = defaultdict(set)
    lcp_bytes = 0
    input_bytes = 0
    calls: list[tuple[int, int, str]] = []
    by_key: dict[str, int] = defaultdict(int)  # payload bytes per attribute
    seen_static: dict[str, set[str]] = defaultdict(set)  # tool definitions / system instructions already sent in run
    resent_static: dict[str, int] = defaultdict(int)
    seq: list[
        dict[str, Any]
    ] = []  # per span, sizes and status only (no content), for the example run  # per model call in time order: (input bytes, bytes already sent, class)
    n_chat = n_tool = n_err = n_unclassified = 0
    err_types: dict[str, int] = defaultdict(int)
    tool_err_types: dict[str, int] = defaultdict(int)
    for s, a in zip(spans, aidx, strict=True):
        op = promoted_value(a, "gen_ai.operation.name")
        failed = (s.get("status") or {}).get("code") == 2
        n_chat += op == "chat"
        n_tool += op == "execute_tool"
        n_err += op == "chat" and failed
        et = None
        if failed:
            et = promoted_value(a, "error.type") or "(none)"
            (err_types if op == "chat" else tool_err_types)[str(et)] += 1
        item: dict[str, Any] = {"op": op or "other", "name": promoted_value(a, "gen_ai.tool.name") if op == "execute_tool"
                                else promoted_value(a, "gen_ai.request.model") if op == "chat" else s.get("name"),
                                "failed": failed, "error_type": et, "bytes": {}}  # fmt: skip
        seq.append(item)
        for key in PAYLOAD_KEYS:
            v = promoted_value(a, key)
            if not isinstance(v, str) or not v:
                continue
            b = len(v.encode())
            raw_payload += b
            by_key[key] += b
            item["bytes"][key] = b
            if key in ("gen_ai.tool.definitions", "gen_ai.system_instructions"):
                hv = _h(v)
                if hv in seen_static[key]:
                    resent_static[key] += b
                seen_static[key].add(hv)
            exact.setdefault(_h(v), b)
            msgs = _messages(v) if key in ("gen_ai.input.messages", "gen_ai.output.messages") else None
            for m in msgs if msgs is not None else [v]:
                units.setdefault(_h(m), m.encode())
        inp = promoted_value(a, "gen_ai.input.messages")
        msgs = _messages(inp) if op == "chat" else None
        if msgs is None:
            n_unclassified += op == "chat"
            continue
        input_bytes += len(inp.encode())
        chain, prefixes, cum, best_parent, best_len, lcp = "", [], 0, None, -1, 0
        sizes = [len(m.encode()) for m in msgs]
        for i, m in enumerate(msgs):
            chain = _h(chain + _h(m))
            prefixes.append(chain)
            cum += sizes[i]
            if chain in all_prefixes:
                lcp = cum
            if i < len(msgs) - 1 and chain in full_inputs and i > best_len:
                best_parent, best_len = full_inputs[chain], i
        lcp_bytes += lcp
        idx = len(full_inputs)
        if prefixes and prefixes[-1] in full_inputs:
            cls = "identical"
        elif best_parent is not None:
            cls = "extends"
            children[best_parent].add(prefixes[-1])
        elif prefixes and prefixes[0] in all_prefixes:
            cls = "mutated"
        else:
            cls = "new"
        classes[cls] += 1
        calls.append((sum(sizes), lcp, cls))  # message bytes, same measure as lcp, so identical => lcp == total
        item["input_message_bytes"] = sum(sizes)
        item["repeated_bytes"], item["class"] = lcp, cls
        if prefixes:
            full_inputs.setdefault(prefixes[-1], idx)
            all_prefixes.update(prefixes)
    return {
        "n_chat": n_chat,
        "n_tool": n_tool,
        "n_chat_err": n_err,
        "n_chat_unclassified": n_unclassified,
        "err_types": dict(err_types),
        "tool_err_types": dict(tool_err_types),
        "classes": classes,
        "forks": sum(1 for c in children.values() if len(c) >= 2),
        "payload_raw": raw_payload,
        "payload_exact_dedup": sum(exact.values()),
        "unit_bytes": units,
        "input_bytes": input_bytes,
        "lcp_bytes": lcp_bytes,
        "calls": calls,
        "payload_by_key": dict(by_key),
        "resent_static": dict(resent_static),
        "seq": seq,
    }


def _final_call_text(spans: list[dict[str, Any]], aidx: list[dict[str, Any]]) -> tuple[str, int | None]:
    """The last LLM call's input + output: what a practitioner would hand a model. (text, output offset)"""
    for a in reversed(aidx):
        if promoted_value(a, "gen_ai.operation.name") == "chat":
            inp = promoted_value(a, "gen_ai.input.messages") or ""
            out = promoted_value(a, "gen_ai.output.messages") or ""
            return f"{inp}\n{out}", len(f"{inp}\n".encode()) if out else None
    return "", None


def _context(spans: list[dict[str, Any]], aidx: list[dict[str, Any]]) -> dict[str, Any]:
    """Gold evidence units per question, located in each representation (byte intervals).

    Gold evidence is the *full* evidence item (no caps), so a representation that truncates a
    field (the skinny timeline caps tool results and outputs) only covers the item when the whole
    item survives. Coverage at a token budget is computed in ``analyze`` with calibrated tokens.
    """
    order = sorted(range(len(spans)), key=lambda i: (int(spans[i]["startTimeUnixNano"]), spans[i]["spanId"]))
    t0 = int(spans[order[0]]["startTimeUnixNano"]) if spans else 0
    final_text, final_out_at = _final_call_text([spans[i] for i in order], [aidx[i] for i in order])
    final_bytes = len(final_text.encode())
    raw_pos = skinny_pos = 0
    gold: dict[str, list[dict[str, Any]]] = {q: [] for q in QUESTIONS}
    last_ok: dict[str, Any] | None = None

    def locate(text: str, base: int, needle: str) -> tuple[int, int] | None:
        k = text.find(needle)
        if k < 0:
            return None
        start = base + len(text[:k].encode())
        return start, start + len(needle.encode())

    def in_final(value: str) -> tuple[int, int] | None:
        # values sit JSON-escaped inside the messages JSON; try the escaped form first
        for needle in (json.dumps(value, ensure_ascii=False)[1:-1], value):
            iv = locate(final_text, 0, needle) if needle else None
            if iv:
                return iv
        return None

    for i in order:
        s, a = spans[i], aidx[i]
        status = (s.get("status") or {}).get("code", 0)
        op = promoted_value(a, "gen_ai.operation.name")
        raw_text = _dumps(s)
        line: dict[str, Any] = {
            "t_ms": (int(s["startTimeUnixNano"]) - t0) // 1_000_000,
            "id": s["spanId"][:8],
            "parent": s.get("parentSpanId", "")[:8],
            "name": s.get("name", ""),
            "status": status,
        }
        for key, short in (("gen_ai.request.model", "model"), ("gen_ai.usage.input_tokens", "in"),
                           ("gen_ai.usage.output_tokens", "out"), ("gen_ai.tool.name", "tool"),
                           ("error.type", "err")):  # fmt: skip
            v = promoted_value(a, key)
            if v is not None:
                line[short] = v
        result = promoted_value(a, "gen_ai.tool.call.result")
        if isinstance(result, str):
            line["result"] = result[:SKINNY_RESULT_CAP]
        output = promoted_value(a, "gen_ai.output.messages")
        if op == "chat" and isinstance(output, str):
            line["output"] = output[:SKINNY_OUTPUT_CAP]
        outcome = score_outcome(s.get("events")) if not s.get("parentSpanId") else None
        if outcome:
            line["outcome"] = outcome
        skinny_text = _dumps(line)
        skinny_iv = (skinny_pos, skinny_pos + len(skinny_text.encode()))

        def unit(q: str, needle: str | None, minimal: str, skinny_ok: bool = True,
                 final: tuple[int, int] | None = None, raw_text: str = raw_text, raw_pos: int = raw_pos,
                 skinny_iv: tuple[int, int] = skinny_iv) -> None:  # fmt: skip
            raw_iv = locate(raw_text, raw_pos, needle) if needle else None
            if raw_iv is None:  # fall back to the whole span
                raw_iv = (raw_pos, raw_pos + len(raw_text.encode()))
            gold[q].append({"raw": raw_iv, "skinny": skinny_iv if skinny_ok else None, "final": final,
                            "minimal": len(minimal.encode())})  # fmt: skip

        if outcome:
            unit("CQ1_outcome", _dumps(s.get("events")), _dumps(outcome))
        if op == "chat" and status == 2:
            err = a.get("error.type")
            needle = _dumps({"key": "error.type", "value": err}) if err else None
            unit("CQ2_failed_calls", needle, _dumps([s["spanId"][:8], line.get("model"), line.get("err")]))
        if op == "execute_tool" and (
            status == 2 or (isinstance(result, str) and ("Traceback" in result or "Error" in result))
        ):
            rv = a.get("gen_ai.tool.call.result")
            needle = _dumps({"key": "gen_ai.tool.call.result", "value": rv}) if rv else None
            full = result or ""
            unit("CQ3_tool_errors", needle, _dumps([line.get("tool"), full]),
                 skinny_ok=len(full) <= SKINNY_RESULT_CAP, final=in_final(full) if full else None)  # fmt: skip
        if op == "chat" and status != 2 and isinstance(output, str):
            out_kv = a.get("gen_ai.output.messages")
            last_ok = {
                "raw": locate(raw_text, raw_pos, _dumps({"key": "gen_ai.output.messages", "value": out_kv})),
                "skinny": skinny_iv if len(output) <= SKINNY_OUTPUT_CAP else None,
                "span": s["spanId"],
                "minimal": len(output.encode()),
                "bytes": len(output.encode()),
            }
        raw_pos += len(raw_text.encode()) + 1
        skinny_pos += len(skinny_text.encode()) + 1
    if last_ok:
        # the final call's output is the final answer only if the last call succeeded
        last_chat = next((spans[i] for i in reversed(order)
                          if promoted_value(aidx[i], "gen_ai.operation.name") == "chat"), None)  # fmt: skip
        final_iv = None
        if last_chat is not None and last_chat["spanId"] == last_ok["span"] and final_out_at is not None:
            final_iv = (final_out_at, final_out_at + last_ok["bytes"])
        gold["CQ4_final_answer"] = [{"raw": last_ok["raw"], "skinny": last_ok["skinny"], "final": final_iv,
                                     "minimal": last_ok["minimal"]}]  # fmt: skip
    return {
        "raw_bytes": raw_pos,
        "skinny_bytes": skinny_pos,
        "final_bytes": final_bytes,
        "gold_minimal_bytes": sum(u["minimal"] for us in gold.values() for u in us),
        "gold": {q: [(u["raw"], u["skinny"], u["final"]) for u in us] for q, us in gold.items() if us},
    }


def _meta(doc: dict[str, Any], spans: list[dict[str, Any]], aidx: list[dict[str, Any]]) -> dict[str, Any]:
    """Run-level facts for corpus characterization (from resource attributes and spans)."""
    res: dict[str, Any] = {}
    for rs in doc.get("resourceSpans", []):
        for kv in (rs.get("resource") or {}).get("attributes") or []:
            res.setdefault(kv["key"], from_any(kv.get("value", {})))
    models = sorted({m for a in aidx if isinstance(m := promoted_value(a, "gen_ai.request.model"), str)})
    starts = [int(s["startTimeUnixNano"]) for s in spans]
    ends = [int(s.get("endTimeUnixNano") or s["startTimeUnixNano"]) for s in spans]

    def flag(a: dict[str, Any], key: str) -> bool:
        v = from_any(a[key]) if key in a else None
        return v is True or (isinstance(v, str) and v.lower() in ("true", "1", "yes"))

    chats = [a for a in aidx if promoted_value(a, "gen_ai.operation.name") == "chat"]
    quality = {
        "spans_rebuilt": sum(flag(a, "exgentic.rebuilt") for a in aidx),
        "spans_parent_synthetic": sum(flag(a, "exgentic.rebuilt.parent_synthetic") for a in aidx),
        "spans_timestamps_backfilled": sum(flag(a, "exgentic.rebuilt.timestamps.backfilled") for a in aidx),
        "spans_zero_duration": sum(
            1 for s in spans if int(s.get("endTimeUnixNano") or 0) <= int(s["startTimeUnixNano"])
        ),
        "chat_tokens_estimated": sum(flag(a, "exgentic.usage.tokens_estimated") for a in chats),
        "chat_missing_input_tokens": sum(promoted_value(a, "gen_ai.usage.input_tokens") is None for a in chats),
        "chat_missing_input_messages": sum(not promoted_value(a, "gen_ai.input.messages") for a in chats),
    }
    return {
        "quality": quality,
        "status": str(res.get("exgentic.row.status")),
        "benchmark": str(res.get("exgentic.row.benchmark")),
        "harness": str(res.get("exgentic.row.harness")),
        "success": res.get("exgentic.row.success"),
        "models": models,
        "n_spans": len(spans),
        "day": unix_nano_to_day(min(starts)) if starts else None,
        "duration_s": (max(ends) - min(starts)) / 1e9 if starts else 0.0,
    }


def _calib(aidx: list[dict[str, Any]]) -> list[tuple[str, int, int, int, int, bool]]:
    """Per LLM call: (model, input bytes, input tokens, output bytes, output tokens, tokens estimated?).

    Input bytes count every field the provider tokenizes as input here: messages, system
    instructions and tool definitions."""
    out = []
    for a in aidx:
        if promoted_value(a, "gen_ai.operation.name") != "chat":
            continue
        tin, tout = promoted_value(a, "gen_ai.usage.input_tokens"), promoted_value(a, "gen_ai.usage.output_tokens")
        bin_ = sum(len(v.encode()) for k in ("gen_ai.input.messages", "gen_ai.system_instructions",
                                              "gen_ai.tool.definitions")
                   if isinstance(v := promoted_value(a, k), str))  # fmt: skip
        out_v = promoted_value(a, "gen_ai.output.messages")
        bout = len(out_v.encode()) if isinstance(out_v, str) else 0
        model = promoted_value(a, "gen_ai.request.model") or "unknown"
        v = from_any(a["exgentic.usage.tokens_estimated"]) if "exgentic.usage.tokens_estimated" in a else None
        est = v is True or (isinstance(v, str) and v.lower() == "true")
        out.append((model, bin_, tin if isinstance(tin, int) else 0, bout, tout if isinstance(tout, int) else 0, est))
    return out


def _trace(doc: dict[str, Any]) -> dict[str, Any]:
    spans = [s for _, _, s in iter_spans(doc)]
    spans.sort(key=lambda s: (int(s["startTimeUnixNano"]), s["spanId"]))
    aidx = [attrs_index(s.get("attributes")) for s in spans]
    return {"trace_id": spans[0]["traceId"] if spans else "", "meta": _meta(doc, spans, aidx),
            "calib": _calib(aidx), **_shape_and_dedup(spans, aidx), **_context(spans, aidx)}  # fmt: skip


def _zstd_long(level: int) -> zstandard.ZstdCompressor:
    params = zstandard.ZstdCompressionParameters.from_level(level, window_log=27, enable_ldm=True)
    return zstandard.ZstdCompressor(compression_params=params)


def _file(path: str) -> dict[str, Any]:
    from trace_db.otlp import canonical_bytes

    cctx = zstandard.ZstdCompressor(level=ZSTD_LEVEL)
    c19 = _zstd_long(19)
    file_stream = _zstd_long(9).compressobj()
    b0 = {"per_trace_zstd19_long": 0, "per_file_zstd9_long": 0}
    traces = []
    units: dict[str, bytes] = {}
    per_trace_unique = per_trace_unique_zstd = 0
    for doc in corpus.iter_file_traces(Path(path)):
        data = canonical_bytes(doc, already_canonical=True) + b"\n"
        b0["per_trace_zstd19_long"] += len(c19.compress(data))
        b0["per_file_zstd9_long"] += len(file_stream.compress(data))
        t = _trace(doc)
        u = t.pop("unit_bytes")
        t["unit_keys"] = list(u)
        stream = b"\n".join(u.values())
        per_trace_unique += len(stream)
        per_trace_unique_zstd += len(cctx.compress(stream))
        for k, v in u.items():
            units.setdefault(k, v)
        traces.append(t)
    b0["per_file_zstd9_long"] += len(file_stream.flush())
    return {"traces": traces, "units": units, "per_trace_unique": per_trace_unique,
            "per_trace_unique_zstd": per_trace_unique_zstd, "b0": b0}  # fmt: skip


# --------------------------------------------------------------------------- aggregate


def _pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, int(-(-p * len(s) // 1)) - 1))] if s else float("nan")


def _dist(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 2), "p10": _pct(xs, 0.1), "p50": _pct(xs, 0.5), "p90": _pct(xs, 0.9),
            "p99": _pct(xs, 0.99), "max": max(xs)}  # fmt: skip


def _corpus(traces: list[dict[str, Any]]) -> dict[str, Any]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in traces:
        by[t["meta"]["benchmark"]].append(t)

    def summarize(ts: list[dict[str, Any]]) -> dict[str, Any]:
        succ = [t["meta"]["success"] for t in ts if isinstance(t["meta"]["success"], bool)]
        models: dict[str, int] = defaultdict(int)
        harness: dict[str, int] = defaultdict(int)
        for t in ts:
            harness[t["meta"]["harness"]] += 1
            for m in t["meta"]["models"]:
                models[m] += 1
        return {
            "runs": len(ts),
            "spans": sum(t["meta"]["n_spans"] for t in ts),
            "spans_per_run": _dist([t["meta"]["n_spans"] for t in ts]),
            "chat_calls_per_run": _dist([t["n_chat"] for t in ts]),
            "tool_calls_per_run": _dist([t["n_tool"] for t in ts]),
            "raw_mb_per_run": _dist([round(t["raw_bytes"] / 1e6, 3) for t in ts]),
            "duration_s": _dist([round(t["meta"]["duration_s"], 1) for t in ts]),
            "success_rate": round(sum(succ) / len(succ), 4) if succ else None,
            "harnesses": dict(sorted(harness.items(), key=lambda kv: -kv[1])),
            "run_status": dict(sorted(_count(t["meta"]["status"] for t in ts).items(), key=lambda kv: -kv[1])),
            "quality": _quality(ts),
            "chat_error_types": _merge_counts(t["err_types"] for t in ts),
            "tool_error_types": _merge_counts(t["tool_err_types"] for t in ts),
            "chat_calls_unclassified": sum(t["n_chat_unclassified"] for t in ts),
            "models": dict(sorted(models.items(), key=lambda kv: -kv[1])),
        }

    days = sorted(d for t in traces if (d := t["meta"]["day"]))
    return {"overall": summarize(traces), "by_benchmark": {b: summarize(ts) for b, ts in sorted(by.items())},
            "days": {"first": days[0] if days else None, "last": days[-1] if days else None,
                     "distinct": len(set(days))}}  # fmt: skip


def _count(xs: Any) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for x in xs:
        out[x] += 1
    return out


def _merge_counts(ds: Any) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for d in ds:
        for k, v in d.items():
            out[k] += v
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _quality(ts: list[dict[str, Any]]) -> dict[str, Any]:
    """Data-quality flags: how much of the source is reconstructed, estimated or missing."""
    spans = sum(t["meta"]["n_spans"] for t in ts) or 1
    chats = sum(t["n_chat"] for t in ts) or 1
    q = _merge_counts(t["meta"]["quality"] for t in ts)
    out: dict[str, Any] = {k: v for k, v in q.items()}
    for k in ("spans_rebuilt", "spans_parent_synthetic", "spans_timestamps_backfilled", "spans_zero_duration"):
        out[f"{k}_share"] = round(q.get(k, 0) / spans, 4)
    for k in ("chat_tokens_estimated", "chat_missing_input_tokens", "chat_missing_input_messages"):
        out[f"{k}_share"] = round(q.get(k, 0) / chats, 4)
    out["runs_with_rebuilt_spans_share"] = round(
        sum(1 for t in ts if t["meta"]["quality"]["spans_rebuilt"]) / len(ts), 4
    )
    return out


def _calibration(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Bytes per token on calls with provider-reported usage (source-estimated counts excluded).

    The calibration constant is the **median per-call** input bytes/token: the aggregate ratio is
    dominated by a few calls whose reported tokens include context the trace does not record
    (cached or hidden system prompts), so it is reported but not used.
    """
    calls = [c for t in traces for c in t["calib"]]
    res: dict[str, Any] = {"naive_bytes_per_token": BYTES_PER_TOKEN,
                           "calls_source_estimated": sum(1 for c in calls if c[5])}  # fmt: skip
    for side, bi, ti in (("input", 1, 2), ("output", 3, 4)):
        ok = [c for c in calls if c[ti] > 0 and c[bi] > 0 and not c[5]]
        by_model: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for c in ok:
            by_model[c[0]].append((c[bi], c[ti]))
        res[side] = {
            "calls_with_usage": len(ok),
            "calls_total": len(calls),
            "bytes_per_token": _dist([round(c[bi] / c[ti], 3) for c in ok]),
            "aggregate_bytes_per_token": round(sum(c[bi] for c in ok) / max(1, sum(c[ti] for c in ok)), 3),
            "median_bytes_per_token": round(_pct([c[bi] / c[ti] for c in ok], 0.5), 3) if ok else None,
            "by_model": {m: {"calls": len(v), "aggregate_bytes_per_token": round(sum(b for b, _ in v) / sum(t for _, t in v), 3)}
                         for m, v in sorted(by_model.items(), key=lambda kv: -len(kv[1]))[:10]},
        }  # fmt: skip
    return res


def _coverage(traces: list[dict[str, Any]], bpt: float) -> dict[str, Any]:
    """Share of evidence items (unit_recall) and of traces (complete_rate) that survive each budget."""
    out: dict[str, Any] = {}
    totals = {"raw": "raw_bytes", "skinny": "skinny_bytes", "final": "final_bytes"}
    slot = {"raw": 0, "skinny": 1, "final": 2}
    for rep in REPRESENTATIONS:
        kind, end = rep.rsplit("_", 1)
        for bname, btok in BUDGETS.items():
            window = btok * bpt
            for q in QUESTIONS:
                rows = []
                for t in traces:
                    units = t["gold"].get(q)
                    if not units:
                        continue
                    total = t[totals[kind]]
                    lo, hi = (0, window) if end == "head" else (max(0, total - window), total)
                    ok = sum(1 for u in units if (iv := u[slot[kind]]) and lo <= iv[0] and iv[1] <= hi)
                    rows.append((ok, len(units)))
                if rows:
                    ok_n, tot = sum(r[0] for r in rows), sum(r[1] for r in rows)
                    out.setdefault(rep, {}).setdefault(bname, {})[q] = {
                        "unit_recall": round(ok_n / tot, 4),
                        "complete_rate": round(sum(1 for r in rows if r[0] == r[1]) / len(rows), 4),
                        "traces": len(rows),
                    }
    return out


def _dedup_scaling(traces: list[dict[str, Any]], units: dict[str, bytes]) -> list[dict[str, Any]]:
    """Global message-dedup ceiling on nested subsets (stable order by sha256(trace_id))."""
    order = sorted(traces, key=lambda t: _h(t["trace_id"]))
    rows = []
    for frac in SUBSET_FRACTIONS:
        sub = order[: max(1, round(frac * len(order)))]
        keys: dict[str, None] = {}
        for t in sub:
            keys.update(dict.fromkeys(t["unit_keys"]))
        stream = b"\n".join(units[k] for k in keys)
        z = len(zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(stream))
        rows.append({"traces": len(sub), "unique_bytes_per_trace": round(len(stream) / len(sub)),
                     "unique_zstd_bytes_per_trace": round(z / len(sub))})  # fmt: skip
    return rows


def _slope(xs: list[float], ys: list[float]) -> float:
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / den if den else float("nan")


def _growth(traces: list[dict[str, Any]], min_calls: int = 5) -> dict[str, Any]:
    """How recorded model-input bytes grow with the number of model calls in a run.

    Per run with >= min_calls classified calls: the exponent b in cumulative_input_bytes(k) ~ k^b, fitted by least
    squares on log-log over k = 1..n (b = 1 linear, b = 2 quadratic). Also the share of input bytes that repeat a
    prefix already sent earlier in the run, and one example run (median call count, then median input size,
    ties broken by trace id) with its per-call series for illustration."""
    exps, rep = [], []
    by: dict[str, dict[str, Any]] = defaultdict(lambda: {"runs": 0, "input_bytes": 0, "repeated_bytes": 0, "exps": []})
    for t in traces:
        b = by[t["meta"]["benchmark"]]
        b["runs"] += 1
        b["input_bytes"] += sum(x for x, _, _ in t["calls"])
        b["repeated_bytes"] += sum(lcp for _, lcp, _ in t["calls"])
        c = t["calls"]
        if len(c) < min_calls:
            continue
        cum, acc = [], 0
        for b, _, _ in c:
            acc += b
            cum.append(acc)
        if cum[0] <= 0:
            continue
        exps.append(_slope([math.log(k) for k in range(1, len(c) + 1)], [math.log(v) for v in cum]))
        by[t["meta"]["benchmark"]]["exps"].append(exps[-1])
        rep.append(sum(lcp for _, lcp, _ in c) / max(1, acc))
    eligible = [t for t in traces if len(t["calls"]) >= min_calls]
    n_med = _pct([len(t["calls"]) for t in eligible], 0.5)
    at_med = sorted(
        (t for t in eligible if len(t["calls"]) == n_med),
        key=lambda t: (sum(b for b, _, _ in t["calls"]), t["trace_id"]),
    )
    ex = at_med[len(at_med) // 2] if at_med else None
    example = None
    if ex is not None:
        example = {
            "trace_id": ex["trace_id"],
            "benchmark": ex["meta"].get("benchmark"),
            "calls": [
                {"call": i + 1, "input_bytes": b, "repeated_bytes": lcp, "new_bytes": b - lcp, "class": cls}
                for i, (b, lcp, cls) in enumerate(ex["calls"])
            ],
        }
    by_benchmark = {
        k: {
            "runs": v["runs"],
            "input_bytes": v["input_bytes"],
            "repeated_bytes": v["repeated_bytes"],
            "repeated_share": round(v["repeated_bytes"] / max(1, v["input_bytes"]), 4),
            "exponent_p50": round(_pct(v["exps"], 0.5), 3) if v["exps"] else None,
        }
        for k, v in sorted(by.items())
    }
    tot_in = sum(v["input_bytes"] for v in by.values())
    return {"runs": len(exps), "min_calls": min_calls, "exponent": _dist(exps),
            "repeated_input_share_bytes": round(sum(v["repeated_bytes"] for v in by.values()) / max(1, tot_in), 4),
            "input_bytes_total": tot_in, "by_benchmark": by_benchmark,
            "repeated_input_share_per_run": _dist(rep), "example": example}  # fmt: skip


def _composition(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Where a run's bytes go, per benchmark: each payload attribute, the model-input bytes that repeat earlier
    input in the run, and everything else (span structure and metadata = canonical bytes - payload)."""
    out: dict[str, Any] = {}
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in traces:
        by[t["meta"]["benchmark"]].append(t)
    for b, ts in [*sorted(by.items()), ("all", traces)]:
        tot = sum(t["raw_bytes"] for t in ts)
        keys = {k: sum(t["payload_by_key"].get(k, 0) for t in ts) for k in PAYLOAD_KEYS}
        rep = sum(lcp for t in ts for _, lcp, _ in t["calls"])
        static = {
            k: sum(t["resent_static"].get(k, 0) for t in ts)
            for k in ("gen_ai.tool.definitions", "gen_ai.system_instructions")
        }
        out[b] = {"runs": len(ts), "bytes": tot, "metadata_bytes": tot - sum(keys.values()), "payload_bytes": keys,
                  "input_repeated_bytes": rep, "resent_static_bytes": static,
                  "resent_share": round((rep + sum(static.values())) / tot, 4),
                  "share": {**{k: round(v / tot, 4) for k, v in keys.items()},
                            "metadata": round((tot - sum(keys.values())) / tot, 4)},
                  "chat_calls": _dist([t["n_chat"] for t in ts]), "tool_calls": _dist([t["n_tool"] for t in ts]),
                  "raw_mb": _dist([t["raw_bytes"] / 1e6 for t in ts])}  # fmt: skip
    return out


def _example(traces: list[dict[str, Any]], bpt: float) -> dict[str, Any] | None:
    """One small, typical run to illustrate the data: 6-12 model calls, at least one tool call, a failed model call
    retried with an identical input, and no rewritten history. Among those, the median by raw size (ties by trace id).
    Sizes and statuses only; no message content."""

    def ok(t: dict[str, Any]) -> bool:
        cls = [c for _, _, c in t["calls"]]
        return (
            6 <= len(cls) <= 12
            and t["n_tool"] >= 1
            and "mutated" not in cls
            and "identical" in cls
            and t["n_chat_err"] >= 1
        )

    pool = sorted((t for t in traces if ok(t)), key=lambda t: (t["raw_bytes"], t["trace_id"]))
    if not pool:
        return None
    t = pool[len(pool) // 2]
    steps = []
    for i, it in enumerate(it for it in t["seq"] if it["op"] in ("chat", "execute_tool")):
        bb = it["bytes"]
        inp = it.get("input_message_bytes", 0)
        steps.append({"step": i + 1, "kind": "model call" if it["op"] == "chat" else "tool call", "name": it["name"],
                      "failed": it["failed"], "error_type": it["error_type"], "class": it.get("class"),
                      "input_tokens": round(inp / bpt), "repeated_tokens": round(it.get("repeated_bytes", 0) / bpt),
                      "new_tokens": round((inp - it.get("repeated_bytes", 0)) / bpt),
                      "output_tokens": round((bb.get("gen_ai.output.messages", 0) + bb.get("gen_ai.tool.call.result", 0)) / bpt),
                      "args_tokens": round(bb.get("gen_ai.tool.call.arguments", 0) / bpt)})  # fmt: skip
    return {"trace_id": t["trace_id"], "benchmark": t["meta"]["benchmark"], "candidates": len(pool),
            "success": t["meta"].get("success"), "harness": t["meta"]["harness"], "models": t["meta"]["models"], "raw_tokens": round(t["raw_bytes"] / bpt),
            "gold_tokens": round(t["gold_minimal_bytes"] / bpt), "steps": steps}  # fmt: skip


def analyze(tier: str, workers: int | None = None) -> dict[str, Any]:
    files = sorted(str(p) for p in (paths.corpus_dir(tier) / "otlp").glob("*.jsonl.zst"))
    traces: list[dict[str, Any]] = []
    units: dict[str, bytes] = {}
    ptu = ptuz = 0
    b0: dict[str, int] = defaultdict(int)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_file, files):
            traces.extend(res["traces"])
            for k, v in res["units"].items():
                units.setdefault(k, v)
            ptu += res["per_trace_unique"]
            ptuz += res["per_trace_unique_zstd"]
            for k, v in res["b0"].items():
                b0[k] += v
    traces.sort(key=lambda t: t["trace_id"])  # deterministic regardless of worker scheduling
    global_stream = b"\n".join(units.values())
    global_zstd = len(zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(global_stream))

    classes: dict[str, int] = defaultdict(int)
    for t in traces:
        for k, v in t["classes"].items():
            classes[k] += v
    n_calls = sum(classes.values()) or 1
    raw = sum(t["payload_raw"] for t in traces)
    shape = {
        "traces": len(traces),
        "chat_calls_per_trace": _dist([t["n_chat"] for t in traces]),
        "tool_calls_per_trace": _dist([t["n_tool"] for t in traces]),
        "chat_error_rate": round(sum(t["n_chat_err"] for t in traces) / max(1, sum(t["n_chat"] for t in traces)), 4),
        "call_input_classes": {k: classes[k] for k in ("new", "identical", "extends", "mutated")},
        "call_input_class_share": {k: round(classes[k] / n_calls, 4) for k in ("new", "identical", "extends", "mutated")},
        "traces_with_mutation": round(sum(1 for t in traces if t["classes"]["mutated"]) / len(traces), 4),
        "traces_with_fork": round(sum(1 for t in traces if t["forks"]) / len(traces), 4),
        "prefix_shared_input_share": round(sum(t["lcp_bytes"] for t in traces) / max(1, sum(t["input_bytes"] for t in traces)), 4),
    }  # fmt: skip
    dedup = {
        "payload_raw_bytes": raw,
        "exact_value_dedup_bytes": sum(t["payload_exact_dedup"] for t in traces),
        "message_dedup_per_trace_bytes": ptu,
        "message_dedup_per_trace_zstd_bytes": ptuz,
        "message_dedup_global_bytes": len(global_stream),
        "message_dedup_global_zstd_bytes": global_zstd,
        "unit": "input/output messages split per message; other payload fields as whole values",
        "global_scaling": _dedup_scaling(traces, units),
    }
    calib = _calibration(traces)
    bpt = calib["input"]["median_bytes_per_token"] or BYTES_PER_TOKEN
    context: dict[str, Any] = {
        "tokenizer": f"calibrated: UTF-8 bytes / {bpt} (median per-call bytes per provider-reported input token)",
        "bytes_per_token": bpt,
        "questions": QUESTIONS,
        "tokens": {
            "raw": _dist([t["raw_bytes"] / bpt for t in traces]),
            "skinny_timeline": _dist([t["skinny_bytes"] / bpt for t in traces]),
            "final_call": _dist([t["final_bytes"] / bpt for t in traces]),
            "gold_minimal": _dist([t["gold_minimal_bytes"] / bpt for t in traces]),
        },
        "tokens_naive_bytes4": {"raw": _dist([t["raw_bytes"] / BYTES_PER_TOKEN for t in traces])},
        "raw_to_gold_ratio": _dist([t["raw_bytes"] / max(1, t["gold_minimal_bytes"]) for t in traces]),
        "fit_rate": {
            rep: {b: round(sum(1 for t in traces if t[f"{rep}_bytes"] <= n * bpt) / len(traces), 4)
                  for b, n in BUDGETS.items()}
            for rep in ("raw", "skinny", "final")
        },
        "coverage": _coverage(traces, bpt),
        "raw_quantiles": [{"q": q / 100, "tokens": round(_pct([t["raw_bytes"] / bpt for t in traces], q / 100))}
                          for q in range(2, 101, 2)],
        "note": "gold evidence is the full item (uncapped); skinny covers an item only if the whole item is in "
                "its line, so skinny coverage is an upper bound for structure-only views, not a model result",
    }  # fmt: skip
    canonical = sum(t["raw_bytes"] for t in traces)
    out_example = _example(traces, bpt)
    out = {
        "schema": SCHEMA,
        "tier": tier,
        "corpus": _corpus(traces),
        "token_calibration": calib,
        "b0_floor": {"variants": B0_VARIANTS, "bytes": dict(b0), "canonical_bytes_approx": canonical},
        "shape": shape,
        "growth": _growth(traces),
        "composition": _composition(traces),
        "dedup": dedup,
        "context": context,
        "example": out_example,
    }
    wdir = paths.workload_dir(tier)
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "analysis.json").write_text(json.dumps(out, indent=1))
    return out


def load(tier: str) -> dict[str, Any] | None:
    p = paths.workload_dir(tier) / "analysis.json"
    return json.loads(p.read_text()) if p.exists() else None
