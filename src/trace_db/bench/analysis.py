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
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import zstandard

from trace_db.bench import corpus, paths
from trace_db.bench.semconv import PAYLOAD_KEYS, promoted_value, score_outcome
from trace_db.otlp import attrs_index, from_any, iter_spans, unix_nano_to_day

SCHEMA = "trace-bench/analysis/v2"
ZSTD_LEVEL = 3
BYTES_PER_TOKEN = 4  # estimate; see TOKENIZER
TOKENIZER = "utf8_bytes/4 estimate"
BUDGETS = {"8k": 8_000, "32k": 32_000, "128k": 128_000}
QUESTIONS = {
    "CQ1_outcome": "What was the run's outcome? (root span score event)",
    "CQ2_failed_calls": "Which LLM calls failed, and with what error? (chat spans with status ERROR)",
    "CQ3_tool_errors": "Which tool calls errored? (tool spans with ERROR status or Traceback/Error in result)",
    "CQ4_final_answer": "What did the agent finally answer? (output of the last successful chat call)",
}
REPRESENTATIONS = ("raw_head", "raw_tail", "skinny_head")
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
    n_chat = n_tool = n_err = 0
    for s, a in zip(spans, aidx, strict=True):
        op = promoted_value(a, "gen_ai.operation.name")
        n_chat += op == "chat"
        n_tool += op == "execute_tool"
        n_err += op == "chat" and (s.get("status") or {}).get("code") == 2
        for key in PAYLOAD_KEYS:
            v = promoted_value(a, key)
            if not isinstance(v, str) or not v:
                continue
            b = len(v.encode())
            raw_payload += b
            exact.setdefault(_h(v), b)
            msgs = _messages(v) if key in ("gen_ai.input.messages", "gen_ai.output.messages") else None
            for m in msgs if msgs is not None else [v]:
                units.setdefault(_h(m), m.encode())
        inp = promoted_value(a, "gen_ai.input.messages")
        msgs = _messages(inp) if op == "chat" else None
        if msgs is None:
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
            classes["identical"] += 1
        elif best_parent is not None:
            classes["extends"] += 1
            children[best_parent].add(prefixes[-1])
        elif prefixes and prefixes[0] in all_prefixes:
            classes["mutated"] += 1
        else:
            classes["new"] += 1
        if prefixes:
            full_inputs.setdefault(prefixes[-1], idx)
            all_prefixes.update(prefixes)
    return {
        "n_chat": n_chat,
        "n_tool": n_tool,
        "n_chat_err": n_err,
        "classes": classes,
        "forks": sum(1 for c in children.values() if len(c) >= 2),
        "payload_raw": raw_payload,
        "payload_exact_dedup": sum(exact.values()),
        "unit_bytes": units,
        "input_bytes": input_bytes,
        "lcp_bytes": lcp_bytes,
    }


def _context(spans: list[dict[str, Any]], aidx: list[dict[str, Any]]) -> dict[str, Any]:
    """Gold evidence intervals per question, in raw and skinny serializations."""
    order = sorted(range(len(spans)), key=lambda i: (int(spans[i]["startTimeUnixNano"]), spans[i]["spanId"]))
    t0 = int(spans[order[0]]["startTimeUnixNano"]) if spans else 0
    raw_parts: list[str] = []
    skinny_parts: list[str] = []
    raw_pos = skinny_pos = 0
    gold: dict[str, list[dict[str, Any]]] = {q: [] for q in QUESTIONS}
    last_ok_chat: tuple[int, int] | None = None  # (order position, span index)

    def locate(text: str, base: int, needle: str) -> tuple[int, int] | None:
        k = text.find(needle)
        if k < 0:
            return None
        start = base + len(text[:k].encode())
        return start, start + len(needle.encode())

    for pos, i in enumerate(order):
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

        def unit(q: str, needle: str | None, minimal: str, raw_text: str = raw_text, raw_pos: int = raw_pos,
                 skinny_iv: tuple[int, int] = skinny_iv) -> None:  # fmt: skip
            raw_iv = locate(raw_text, raw_pos, needle) if needle else None
            if raw_iv is None:  # fall back to the whole span
                raw_iv = (raw_pos, raw_pos + len(raw_text.encode()))
            gold[q].append({"raw": raw_iv, "skinny": skinny_iv, "minimal": len(minimal.encode())})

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
            unit("CQ3_tool_errors", needle, _dumps([line.get("tool"), (result or "")[:SKINNY_RESULT_CAP]]))
        if op == "chat" and status != 2 and isinstance(output, str):
            last_ok_chat = (pos, i)
        raw_parts.append(raw_text)
        skinny_parts.append(skinny_text)
        raw_pos += len(raw_text.encode()) + 1
        skinny_pos += len(skinny_text.encode()) + 1
        if last_ok_chat and last_ok_chat[0] == pos:
            out_kv = a.get("gen_ai.output.messages")
            gold_final = {
                "raw": locate(raw_text, raw_pos - len(raw_text.encode()) - 1,
                              _dumps({"key": "gen_ai.output.messages", "value": out_kv})),
                "skinny": skinny_iv,
                "minimal": len((output or "")[:SKINNY_OUTPUT_CAP].encode()),
            }  # fmt: skip
    if last_ok_chat:
        gold["CQ4_final_answer"] = [gold_final]
    raw_total, skinny_total = raw_pos, skinny_pos
    cov: dict[str, Any] = {}
    for rep in REPRESENTATIONS:
        total = skinny_total if rep.startswith("skinny") else raw_total
        key = "skinny" if rep.startswith("skinny") else "raw"
        for bname, btok in BUDGETS.items():
            window = btok * BYTES_PER_TOKEN
            lo, hi = (0, window) if rep.endswith("head") else (max(0, total - window), total)
            for q, units in gold.items():
                if not units:
                    continue
                ok = sum(1 for u in units if u[key] and lo <= u[key][0] and u[key][1] <= hi)
                cov[f"{rep}|{bname}|{q}"] = (ok, len(units))
    return {
        "raw_bytes": raw_total,
        "skinny_bytes": skinny_total,
        "gold_minimal_bytes": sum(u["minimal"] for us in gold.values() for u in us),
        "gold_units": {q: len(us) for q, us in gold.items()},
        "coverage": cov,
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
    return {
        "benchmark": str(res.get("exgentic.row.benchmark")),
        "harness": str(res.get("exgentic.row.harness")),
        "success": res.get("exgentic.row.success"),
        "models": models,
        "n_spans": len(spans),
        "day": unix_nano_to_day(min(starts)) if starts else None,
        "duration_s": (max(ends) - min(starts)) / 1e9 if starts else 0.0,
    }


def _calib(aidx: list[dict[str, Any]]) -> list[tuple[str, int, int, int, int]]:
    """Per LLM call: (model, input bytes, reported input tokens, output bytes, reported output tokens).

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
        out.append((model, bin_, tin if isinstance(tin, int) else 0, bout, tout if isinstance(tout, int) else 0))
    return out


def _trace(doc: dict[str, Any]) -> dict[str, Any]:
    spans = [s for _, _, s in iter_spans(doc)]
    spans.sort(key=lambda s: (int(s["startTimeUnixNano"]), s["spanId"]))
    aidx = [attrs_index(s.get("attributes")) for s in spans]
    return {"trace_id": spans[0]["traceId"] if spans else "", "meta": _meta(doc, spans, aidx),
            "calib": _calib(aidx), **_shape_and_dedup(spans, aidx), **_context(spans, aidx)}  # fmt: skip


def _file(path: str) -> dict[str, Any]:
    cctx = zstandard.ZstdCompressor(level=ZSTD_LEVEL)
    traces = []
    units: dict[str, bytes] = {}
    per_trace_unique = per_trace_unique_zstd = 0
    for doc in corpus.iter_file_traces(Path(path)):
        t = _trace(doc)
        u = t.pop("unit_bytes")
        stream = b"\n".join(u.values())
        per_trace_unique += len(stream)
        per_trace_unique_zstd += len(cctx.compress(stream))
        for k, v in u.items():
            units.setdefault(k, v)
        traces.append(t)
    return {"traces": traces, "units": units, "per_trace_unique": per_trace_unique,
            "per_trace_unique_zstd": per_trace_unique_zstd}  # fmt: skip


# --------------------------------------------------------------------------- aggregate


def _pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, int(-(-p * len(s) // 1)) - 1))] if s else float("nan")


def _dist(xs: list[float]) -> dict[str, float]:
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 2), "p50": _pct(xs, 0.5), "p90": _pct(xs, 0.9),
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
            "models": dict(sorted(models.items(), key=lambda kv: -kv[1])),
        }

    days = sorted(d for t in traces if (d := t["meta"]["day"]))
    return {"overall": summarize(traces), "by_benchmark": {b: summarize(ts) for b, ts in sorted(by.items())},
            "days": {"first": days[0] if days else None, "last": days[-1] if days else None,
                     "distinct": len(set(days))}}  # fmt: skip


def _calibration(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Bytes per provider-reported token; the estimate assumes BYTES_PER_TOKEN."""
    calls = [c for t in traces for c in t["calib"]]
    res: dict[str, Any] = {"assumed_bytes_per_token": BYTES_PER_TOKEN}
    for side, bi, ti in (("input", 1, 2), ("output", 3, 4)):
        ok = [c for c in calls if c[ti] > 0 and c[bi] > 0]
        by_model: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for c in ok:
            by_model[c[0]].append((c[bi], c[ti]))
        res[side] = {
            "calls_with_usage": len(ok),
            "calls_total": len(calls),
            "bytes_per_token": _dist([round(c[bi] / c[ti], 3) for c in ok]),
            "aggregate_bytes_per_token": round(sum(c[bi] for c in ok) / max(1, sum(c[ti] for c in ok)), 3),
            "by_model": {m: {"calls": len(v), "aggregate_bytes_per_token": round(sum(b for b, _ in v) / sum(t for _, t in v), 3)}
                         for m, v in sorted(by_model.items(), key=lambda kv: -len(kv[1]))[:10]},
        }  # fmt: skip
    return res


def analyze(tier: str, workers: int | None = None) -> dict[str, Any]:
    files = sorted(str(p) for p in (paths.corpus_dir(tier) / "otlp").glob("*.jsonl.zst"))
    traces: list[dict[str, Any]] = []
    units: dict[str, bytes] = {}
    ptu = ptuz = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_file, files):
            traces.extend(res["traces"])
            for k, v in res["units"].items():
                units.setdefault(k, v)
            ptu += res["per_trace_unique"]
            ptuz += res["per_trace_unique_zstd"]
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
    }
    context: dict[str, Any] = {
        "tokenizer": TOKENIZER,
        "questions": QUESTIONS,
        "tokens": {
            "raw": _dist([t["raw_bytes"] / BYTES_PER_TOKEN for t in traces]),
            "skinny_timeline": _dist([t["skinny_bytes"] / BYTES_PER_TOKEN for t in traces]),
            "gold_minimal": _dist([t["gold_minimal_bytes"] / BYTES_PER_TOKEN for t in traces]),
        },
        "raw_to_gold_ratio": _dist([t["raw_bytes"] / max(1, t["gold_minimal_bytes"]) for t in traces]),
        "fit_rate": {
            rep: {b: round(sum(1 for t in traces if t[f"{rep}_bytes"] <= n * BYTES_PER_TOKEN) / len(traces), 4)
                  for b, n in BUDGETS.items()}
            for rep in ("raw", "skinny")
        },
        "coverage": {},
    }  # fmt: skip
    for rep in REPRESENTATIONS:
        for b in BUDGETS:
            for q in QUESTIONS:
                k = f"{rep}|{b}|{q}"
                rows = [t["coverage"][k] for t in traces if k in t["coverage"]]
                if not rows:
                    continue
                ok, tot = sum(r[0] for r in rows), sum(r[1] for r in rows)
                context["coverage"].setdefault(rep, {}).setdefault(b, {})[q] = {
                    "unit_recall": round(ok / tot, 4),
                    "complete_rate": round(sum(1 for r in rows if r[0] == r[1]) / len(rows), 4),
                    "traces": len(rows),
                }
    out = {
        "schema": SCHEMA,
        "tier": tier,
        "corpus": _corpus(traces),
        "token_calibration": _calibration(traces),
        "shape": shape,
        "dedup": dedup,
        "context": context,
    }
    wdir = paths.workload_dir(tier)
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "analysis.json").write_text(json.dumps(out, indent=1))
    return out


def load(tier: str) -> dict[str, Any] | None:
    p = paths.workload_dir(tier) / "analysis.json"
    return json.loads(p.read_text()) if p.exists() else None
