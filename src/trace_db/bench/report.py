"""Generate report artifacts from scorecards only: ``trace-bench report RUN_DIR [RUN_DIR ...]``.

Outputs, under ``runs/<tier>/report/<stamp>_<experiment>/``:

datasets/*.json   chart/table data as ``{rows, meta}``; meta names this module (with its source) and the
                  exact scorecards used, so every figure traces back to a run
numbers.json      every scorecard, the analysis and the sensitivity sweep flattened to ``alias.path`` keys
paper.md          the paper template rendered with ``{{alias.path|format}}`` placeholders resolved from
                  numbers.json; an unresolved placeholder is an error, so the paper cannot carry a stale
                  or hand-typed figure

Aliases: ``b1`` = parquet_spans, ``b1t`` = the B1' layout variant (``parquet_spans@...``), ``an`` = the
store-independent analysis, ``sens`` = the sensitivity sweep, ``corpus`` = the corpus manifest summary.
"""

from __future__ import annotations

import json
import math
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import analysis, corpus, paths

MB = 1e6
PRICE_GET_PER_1K = 0.0004  # same list price as runner.PRICES
CLASS_LABELS = {
    "Q1_trace_open": "Q1 open trace", "Q2_call_input": "Q2 one LLM input", "Q3_filter": "Q3 filter",
    "Q4_text_search": "Q4 text search", "Q5_retry_chain": "Q5 retry chain", "Q6_cohort": "Q6 cohort",
    "Q7_reconstruct": "Q7 reconstruct trace",
}  # fmt: skip
TEMPLATE = paths.ROOT / "docs" / "reports" / "paper.md.tmpl"


def _alias(adapter: str) -> str:
    return "b1" if adapter == "parquet_spans" else "b1t" if adapter.startswith("parquet_spans@") else adapter


def flatten(d: Any, prefix: str = "", out: dict[str, Any] | None = None) -> dict[str, Any]:
    out = {} if out is None else out
    if isinstance(d, dict):
        for k, v in d.items():
            flatten(v, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(d, list):
        for i, v in enumerate(d):
            flatten(v, f"{prefix}[{i}]", out)
    else:
        out[prefix] = d
    return out


def _spread(sc: dict[str, Any], path: str) -> tuple[Any, Any]:
    s = sc.get("repeats", {}).get("spread", {}).get(path)
    v = flatten(sc).get(path)
    return (s["min"], s["max"]) if s else (v, v)


_PLACEHOLDER = re.compile(r"\{\{\s*([^}|]+?)\s*(?:\|\s*([^}]+?)\s*)?\}\}")


def _cell(v: Any) -> str:
    if isinstance(v, bool):
        return "yes" if v else ""
    if isinstance(v, float):
        return f"{v:,.3g}" if abs(v) < 1000 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return "" if v is None else str(v)


def md_table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols)
    return head + "".join("\n| " + " | ".join(_cell(r.get(c)) for c in cols) + " |" for r in rows)


def render_template(text: str, numbers: dict[str, Any], tables: dict[str, list[dict[str, Any]]] | None = None) -> str:
    """Replace ``{{key|fmt}}`` with a value from numbers.json, and ``{{table:name|col,col}}`` with a
    markdown table of a generated dataset (optionally ``{{table:name|cols|col=value}}`` to filter rows).

    fmt is a Python format spec, or: mb (bytes→MB), x[spec] (ratio×), pct (share→%), int."""
    missing: list[str] = []
    tables = tables or {}

    def sub(m: re.Match[str]) -> str:
        key, fmt = m.group(1), m.group(2) or ""
        if key.startswith("table:"):
            name = key[6:]
            if name not in tables:
                missing.append(key)
                return "??"
            cols, _, flt = fmt.partition("|")
            rows = tables[name]
            if flt:
                fk, _, fv = flt.partition("=")
                rows = [r for r in rows if str(r.get(fk)) == fv]
            return md_table(rows, [c.strip() for c in cols.split(",")] if cols else list(rows[0]) if rows else [])
        if key not in numbers or numbers[key] is None:
            missing.append(key)
            return "??"
        v = numbers[key]
        if fmt == "mb":
            return f"{v / MB:,.1f} MB"
        if fmt == "mib":
            return f"{v / 2**20:,.0f} MiB"
        if fmt == "pct":
            return f"{v * 100:.1f}%"
        if fmt.startswith("x"):
            return f"{v:{fmt[1:] or ',.1f'}}×"
        if fmt == "int":
            return f"{round(v):,}"
        return f"{v:{fmt}}" if fmt else str(v)

    out = _PLACEHOLDER.sub(sub, text)
    if missing:
        raise SystemExit(f"paper template references values not in numbers.json: {sorted(set(missing))[:20]}")
    return out


def derived(scs: dict[str, dict[str, Any]], an: dict[str, Any], sens: dict[str, Any] | None) -> dict[str, Any]:
    """Ratios and conversions the paper quotes, computed here (never by hand)."""
    d: dict[str, Any] = {}
    for a, sc in scs.items():
        fp, q = sc["footprint"], sc["queries"]
        d[f"{a}.d.store_vs_canonical_x"] = fp["canonical_otlp_bytes"] / fp["store_bytes"]
        d[f"{a}.d.peak_rss_gib"] = sc["ingest"]["peak_rss_mb"] / 1024
        for c in q:
            lo, hi = _spread(sc, f"queries.{c}.warm_ms.p50")
            d[f"{a}.d.{c}.warm_p50_min"], d[f"{a}.d.{c}.warm_p50_max"] = lo, hi
            lo, hi = _spread(sc, f"queries.{c}.io_engine_default.bytes_read.p50")
            d[f"{a}.d.{c}.prefetch_bytes_p50_min"], d[f"{a}.d.{c}.prefetch_bytes_p50_max"] = lo, hi
        m = sc.get("mixed", {})
        if "levels" in m:
            best = max(m["levels"].values(), key=lambda v: v["qps"])
            d[f"{a}.d.peak_qps"], d[f"{a}.d.peak_workers"] = best["qps"], best["workers"]
            lo, hi = _spread(sc, "mixed.max_qps_at_slo")
            d[f"{a}.d.max_qps_at_slo_min"], d[f"{a}.d.max_qps_at_slo_max"] = lo, hi
        ap = sc.get("append", {})
        if "files_before" in ap:
            d[f"{a}.d.append_files_x"] = ap["files_after"] / ap["files_before"]
            d[f"{a}.d.q1_files_after_append_x"] = ap["q1_io_after"]["files_opened"] / ap["q1_io_before"]["files_opened"]
            d[f"{a}.d.q1_bytes_after_append_x"] = ap["q1_io_after"]["bytes_read"] / ap["q1_io_before"]["bytes_read"]
    if "b1" in scs and "b1t" in scs:
        q0, q1 = scs["b1"]["queries"], scs["b1t"]["queries"]
        for c in q0:
            if c in q1:
                b0_, b1_ = q0[c]["io"]["bytes_read"]["p50"], q1[c]["io"]["bytes_read"]["p50"]
                d[f"b1t.d.vs_b1.{c}.bytes_x"] = b0_ / b1_ if b1_ else None
                for k in ("read_calls",):
                    v0, v1 = q0[c]["io"][k]["p50"], q1[c]["io"][k]["p50"]
                    d[f"b1t.d.vs_b1.{c}.{k}_x"] = v1 / v0 if v0 else None  # >1 = B1' needs more
                p0 = q0[c].get("io_engine_default", {})
                p1 = q1[c].get("io_engine_default", {})
                if p0 and p1:
                    d[f"b1t.d.vs_b1.{c}.prefetch_bytes_x"] = p0["bytes_read"]["p50"] / max(1, p1["bytes_read"]["p50"])
                    d[f"b1t.d.vs_b1.{c}.prefetch_read_calls_x"] = p1["read_calls"]["p50"] / max(
                        1, p0["read_calls"]["p50"]
                    )
                w0, w1 = q0[c]["warm_ms"].get("p50"), q1[c]["warm_ms"].get("p50")
                d[f"b1t.d.vs_b1.{c}.warm_x"] = w0 / w1 if w0 and w1 else None
        d["b1t.d.mixed_get_cost_x"] = (
            scs["b1t"]["cost"]["get_usd_per_1m_mixed_queries"] / scs["b1"]["cost"]["get_usd_per_1m_mixed_queries"]
        )
        d["b1t.d.footprint_vs_b1_x"] = scs["b1t"]["footprint"]["store_bytes"] / scs["b1"]["footprint"]["store_bytes"]
    cal = an["token_calibration"]["input"]
    d["an.d.calls_with_usage_share"] = cal["calls_with_usage"] / max(1, cal["calls_total"])
    b0 = an.get("b0_floor", {}).get("bytes", {})
    tot = an["corpus"]["overall"]
    if "b1" in scs:
        fp = scs["b1"]["footprint"]
        for k, v in b0.items():
            d[f"an.d.b0.{k}_mb"] = v / MB
            d[f"an.d.b1_vs_{k}_x"] = fp["store_bytes"] / v
        dd = an["dedup"]
        payload = fp["by_category"]["payload"]
        d["an.d.payload_vs_per_trace_floor_x"] = payload / dd["message_dedup_per_trace_zstd_bytes"]
        d["an.d.payload_vs_global_floor_x"] = payload / dd["message_dedup_global_zstd_bytes"]
    cx = an["context"]["tokens"]
    d["an.d.raw_over_gold_medians_x"] = cx["raw"]["p50"] / max(1, cx["gold_minimal"]["p50"])
    d["an.d.runs"] = tot["runs"]
    if sens:
        d["sens.d.variants"] = len(sens["variants"])
    return {k: (round(v, 6) if isinstance(v, float) and math.isfinite(v) else v) for k, v in d.items()}


BENCH_NAMES = {"appworld": "AppWorld", "browsecompplus": "BrowseCompPlus", "swebench": "SWE-bench Verified",
               "tau2_airline": "τ²-bench airline", "tau2_retail": "τ²-bench retail", "tau2_telecom": "τ²-bench telecom",
               "all": "All runs"}  # fmt: skip


def data_views(an: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Datasets describing the corpus itself (the paper's introduction and data section)."""
    ds: dict[str, list[dict[str, Any]]] = {}
    bpt = an["context"]["bytes_per_token"]
    rows = []
    for b, v in an["composition"].items():
        tot = v["bytes"]
        hist = v["input_repeated_bytes"] / tot
        static = sum(v["resent_static_bytes"].values()) / tot
        meta = v["metadata_bytes"] / tot
        rows.append({"benchmark": BENCH_NAMES.get(b, b), "key": b, "runs": v["runs"], "resent_history": round(hist, 4),
                     "resent_definitions": round(static, 4), "first_time": round(1 - hist - static - meta, 4),
                     "metadata": round(meta, 4), "resent_total": v["resent_share"],
                     "tool_definitions": v["share"]["gen_ai.tool.definitions"], "input_messages": v["share"]["gen_ai.input.messages"],
                     "tool_results": v["share"]["gen_ai.tool.call.result"], "outputs": v["share"]["gen_ai.output.messages"],
                     "system_instructions": v["share"]["gen_ai.system_instructions"],
                     "calls_p10": v["chat_calls"]["p10"], "calls_p50": v["chat_calls"]["p50"], "calls_p90": v["chat_calls"]["p90"],
                     "tokens_p10": round(v["raw_mb"]["p10"] * 1e6 / bpt), "tokens_p50": round(v["raw_mb"]["p50"] * 1e6 / bpt),
                     "tokens_p90": round(v["raw_mb"]["p90"] * 1e6 / bpt),
                     "growth_exponent_p50": an["growth"]["by_benchmark"].get(b, {}).get("exponent_p50")})  # fmt: skip
    ds["resent"] = rows
    ds["token_cdf"] = an["context"]["raw_quantiles"]
    ex = an.get("example")
    if ex:
        ds["example_run"] = [{**st, "benchmark": BENCH_NAMES.get(ex["benchmark"], ex["benchmark"]), "harness": ex["harness"],
                              "success": ex["success"], "raw_tokens": ex["raw_tokens"], "gold_tokens": ex["gold_tokens"]}
                             for st in ex["steps"]]  # fmt: skip
    return ds


def datasets(
    scs: dict[str, dict[str, Any]], an: dict[str, Any], sens: dict[str, Any] | None
) -> dict[str, list[dict[str, Any]]]:
    ds: dict[str, list[dict[str, Any]]] = {}
    ds["corpus_by_benchmark"] = [
        {"benchmark": b, "runs": v["runs"], "spans": v["spans"], "chat_calls_p50": v["chat_calls_per_run"]["p50"],
         "tool_calls_p50": v["tool_calls_per_run"]["p50"], "raw_mb_p50": v["raw_mb_per_run"]["p50"],
         "raw_mb_max": v["raw_mb_per_run"]["max"], "duration_s_p50": v["duration_s"]["p50"],
         "success_rate": v["success_rate"], "harnesses": len(v["harnesses"]), "models": len(v["models"]),
         "rebuilt_span_share": v["quality"]["spans_rebuilt_share"],
         "zero_duration_share": v["quality"]["spans_zero_duration_share"]}
        for b, v in an["corpus"]["by_benchmark"].items()
    ]  # fmt: skip
    q = an["corpus"]["overall"]["quality"]
    ds["data_quality"] = [{"flag": k.removesuffix("_share"), "share": v} for k, v in q.items() if k.endswith("_share")]
    ds["gates"] = [
        {"system": a, "gate": g, "status": v["status"]} for a, sc in scs.items() for g, v in sc["gates"].items()
    ]
    ds["fidelity"] = [
        {"system": a, "source_exact_rate": sc["fidelity"]["source"].get("exact_rate"),
         "store_exact_rate": sc["fidelity"]["store"].get("exact_rate"),
         "store_traces": sc["fidelity"]["store"].get("traces"),
         "after_append_mismatched": sc["fidelity"]["after_append"].get("mismatched"),
         "bulk_traces_per_s": sc["fidelity"]["store"].get("traces_per_s"),
         "q7_bytes_read_mb_p50": sc["queries"].get("Q7_reconstruct", {}).get("io", {}).get("bytes_read", {}).get("p50", 0) / MB,
         "q7_warm_ms_p50": sc["queries"].get("Q7_reconstruct", {}).get("warm_ms", {}).get("p50")}
        for a, sc in scs.items()
    ]  # fmt: skip
    fp_rows = [
        {
            "system": "B0 OTLP JSON + zstd-3 per trace",
            "mb": scs[next(iter(scs))]["footprint"]["otlp_zstd_bytes"] / MB,
            "kind": "floor",
        }
    ]
    for k, v in an.get("b0_floor", {}).get("bytes", {}).items():
        fp_rows.append({"system": f"B0 {k}", "mb": v / MB, "kind": "floor"})
    for a, sc in scs.items():
        fp_rows.append({"system": f"{a} store", "mb": sc["footprint"]["store_bytes"] / MB, "kind": "store"})
        fp_rows.append(
            {"system": f"{a} payload columns", "mb": sc["footprint"]["by_category"]["payload"] / MB, "kind": "payload"}
        )
    dd = an["dedup"]
    fp_rows += [{"system": "payload floor: per-run message dedup + zstd", "mb": dd["message_dedup_per_trace_zstd_bytes"] / MB, "kind": "ceiling"},
                {"system": "payload floor: global message dedup + zstd", "mb": dd["message_dedup_global_zstd_bytes"] / MB, "kind": "ceiling"}]  # fmt: skip
    ds["footprint"] = [{**r, "mb": round(r["mb"], 2)} for r in fp_rows]
    ds["dedup_scaling"] = dd.get("global_scaling", [])
    rows = []
    for a, sc in scs.items():
        for c, r in sc["queries"].items():
            lo, hi = _spread(sc, f"queries.{c}.warm_ms.p50")
            rows.append({
                "system": a, "query": CLASS_LABELS.get(c, c), "instances": r["instances"],
                "warm_p50_ms": r["warm_ms"].get("p50"), "warm_p50_ms_min": lo, "warm_p50_ms_max": hi,
                "warm_p95_ms": r["warm_ms"].get("p95"), "cpu_ms_p50": r["cpu_ms_per_query"].get("p50"),
                "bytes_read_mb_p50": round(r["io"].get("bytes_read", {}).get("p50", 0) / MB, 3),
                "read_calls_p50": r["io"].get("read_calls", {}).get("p50"),
                "files_opened_p50": r["io"].get("files_opened", {}).get("p50"),
                "read_amp_vs_zstd_p50": r.get("read_amplification_vs_zstd", {}).get("p50"),
                "prefetch_mb_p50": round(r.get("io_engine_default", {}).get("bytes_read", {}).get("p50", 0) / MB, 3),
                "prefetch_read_calls_p50": r.get("io_engine_default", {}).get("read_calls", {}).get("p50"),
                "store_fraction_read_p50": r.get("store_fraction_read", {}).get("p50"),
                "usd_per_1m": sc["cost"]["get_usd_per_1m_queries"].get(c),
                "usd_per_1m_prefetch": round(r.get("io_engine_default", {}).get("read_calls", {}).get("mean", 0)
                                             * PRICE_GET_PER_1K / 1000 * 1e6, 2),  # fmt: skip
            })  # fmt: skip
    ds["queries"] = rows
    ds["mixed"] = [
        {"system": a, "workers": v["workers"], "qps": v["qps"], "p50_ms": v["latency_ms"]["p50"], "p95_ms": v["latency_ms"].get("p95"),
         "p99_ms": v["latency_ms"].get("p99"), "cpu_utilization": v.get("cpu_utilization"),
         "qps_min": _spread(sc, f"mixed.levels.{k}.qps")[0], "qps_max": _spread(sc, f"mixed.levels.{k}.qps")[1]}
        for a, sc in scs.items() if "levels" in sc.get("mixed", {}) for k, v in sc["mixed"]["levels"].items()
    ]  # fmt: skip
    ds["append_io"] = [
        {"system": a, "query": CLASS_LABELS.get(c, c), "files_bulk": sc["queries"][c]["io"]["files_opened"]["mean"],
         "files_after_append": v["files_opened"], "mb_bulk": round(sc["queries"][c]["io"]["bytes_read"]["mean"] / MB, 3),
         "mb_after_append": round(v["bytes_read"] / MB, 3)}
        for a, sc in scs.items() for c, v in sc.get("append", {}).get("io_after_append_by_class", {}).items() if c in sc["queries"]
    ]  # fmt: skip
    cx = an["context"]
    ds["context_tokens"] = [
        {"representation": k, **{p: round(v[p]) for p in ("p50", "p90", "p99")}} for k, v in cx["tokens"].items()
    ]
    ds["context_cov"] = [
        {"representation": rep, "budget": b, "question": qq, "complete_rate": v["complete_rate"],
         "unit_recall": v["unit_recall"], "traces": v["traces"]}
        for rep, bs in cx["coverage"].items() for b, qs in bs.items() for qq, v in qs.items()
    ]  # fmt: skip
    sh = an["shape"]
    ds["shape"] = [{"class": k, "calls": sh["call_input_classes"][k], "share": sh["call_input_class_share"][k]}
                   for k in ("extends", "identical", "new", "mutated")]  # fmt: skip
    ds["error_types"] = [{"side": side, "type": k, "count": v}
                         for side in ("chat_error_types", "tool_error_types")
                         for k, v in list(an["corpus"]["overall"][side].items())[:8]]  # fmt: skip
    if sens:
        ds["sensitivity"] = [
            {"variant": r["adapter"].split("@", 1)[1], "chosen": r["adapter"] == sens["chosen"],
             "footprint_mb": round(r["footprint_bytes"] / MB, 2), "row_groups": r["row_groups"],
             "point_bytes_geomean_kb": round(r["point_bytes_geomean"] / 1e3, 1),
             **{f"{c.split('_')[0]}_mb": round(r["p50"].get(c, {}).get("bytes_read", 0) / MB, 3) for c in CLASS_LABELS},
             "parity_mismatches": r["parity_mismatches"]}
            for r in sens["variants"]
        ]  # fmt: skip
    return ds


HEADLINE = {  # page field -> numbers.json key (one row, for figures quoted in sentences)
    "runs": "an.corpus.overall.runs", "spans": "an.corpus.overall.spans", "repeats": "b1.repeats.n",
    "chosen": "sens.chosen", "store_mb": "b1.footprint.store_bytes", "canonical_mb": "b1.footprint.canonical_otlp_bytes",
    "b0_mb": "b1.footprint.otlp_zstd_bytes", "store_vs_canonical_x": "b1.d.store_vs_canonical_x",
    "store_vs_b0_x": "b1.footprint.ratio_vs_otlp_zstd", "vs_zstd19_x": "an.d.b1_vs_per_trace_zstd19_long_x",
    "vs_stream_x": "an.d.b1_vs_per_file_zstd9_long_x", "payload_mb": "b1.footprint.by_category.payload",
    "payload_floor_run_x": "an.d.payload_vs_per_trace_floor_x", "payload_floor_global_x": "an.d.payload_vs_global_floor_x",
    "exact_rate": "b1.fidelity.store.exact_rate", "traces_checked": "b1.fidelity.store.traces",
    "source_rows_exact": "corpus.source_fidelity.rows_exact", "q1_files": "b1.queries.Q1_trace_open.io.files_opened.p50",
    "q1_mb": "b1.queries.Q1_trace_open.io.bytes_read.p50", "q2_mb": "b1.queries.Q2_call_input.io.bytes_read.p50",
    "q2_result_kb": "b1.queries.Q2_call_input.result_bytes.p50", "q2_amp": "b1.queries.Q2_call_input.read_amplification_vs_zstd.p50",
    "q2_prefetch_mb": "b1.queries.Q2_call_input.io_engine_default.bytes_read.p50",
    "q2_prefetch_amp": "b1.queries.Q2_call_input.read_amplification_vs_zstd_engine_default.p50",
    "b1t_q2_prefetch_x": "b1t.d.vs_b1.Q2_call_input.prefetch_bytes_x", "b1t_q1_calls_x": "b1t.d.vs_b1.Q1_trace_open.read_calls_x",
    "b1t_q7_calls_x": "b1t.d.vs_b1.Q7_reconstruct.read_calls_x", "b1t_q2_bytes_x": "b1t.d.vs_b1.Q2_call_input.bytes_x",
    "b1t_cost_x": "b1t.d.mixed_get_cost_x", "max_qps_slo": "b1.mixed.max_qps_at_slo", "peak_qps": "b1.d.peak_qps",
    "peak_workers": "b1.d.peak_workers", "cpu_util_peak": "b1.mixed.io_density.cpu_utilization_at_peak",
    "commit_ms": "b1.append.commit_ms.p50", "visible_ms": "b1.append.visible_after_commit_ms.p50", "poll_ms": "b1.append.poll_ms.p50",
    "files_before": "b1.append.files_before", "files_after": "b1.append.files_after",
    "q1_files_after_x": "b1.d.q1_files_after_append_x", "q1_bytes_after_x": "b1.d.q1_bytes_after_append_x",
    "raw_tokens_p50": "an.context.tokens.raw.p50", "final_tokens_p50": "an.context.tokens.final_call.p50",
    "skinny_tokens_p50": "an.context.tokens.skinny_timeline.p50", "gold_tokens_p50": "an.context.tokens.gold_minimal.p50",
    "raw_fit_128k": "an.context.fit_rate.raw.128k", "raw_fit_32k": "an.context.fit_rate.raw.32k",
    "bytes_per_token": "an.token_calibration.input.median_bytes_per_token",
    "skinny_cq3_32k": "an.context.coverage.skinny_head.32k.CQ3_tool_errors.complete_rate",
    "extends_share": "an.shape.call_input_class_share.extends", "identical_share": "an.shape.call_input_class_share.identical",
    "mutated_share": "an.shape.call_input_class_share.mutated", "chat_error_rate": "an.shape.chat_error_rate",
    "zero_duration_share": "an.corpus.overall.quality.spans_zero_duration_share",
    "usd_month_per_1m": "b1.cost.storage_usd_month_per_1m_traces", "usd_per_1m_mixed": "b1.cost.get_usd_per_1m_mixed_queries",
    "days": "an.corpus.days.distinct", "b1t_q5_bytes_x": "b1t.d.vs_b1.Q5_retry_chain.bytes_x",
    "ingest_peak_rss_mb": "b1.ingest.peak_rss_mb", "duckdb": "b1.manifest.engine.duckdb", "commit": "b1.manifest.git.commit",
    "cpu": "b1.manifest.hardware.cpu", "cpus": "b1.manifest.hardware.cpus", "revision": "corpus.source.revision",
    "full_runs": "full.corpus.overall.runs", "full_rows_exact": "fullcorpus.source_fidelity.rows_exact",
    "full_raw_mb_max": "full.corpus.overall.raw_mb_per_run.max",
    "resent_share": "an.composition.all.resent_share", "metadata_share": "an.composition.all.share.metadata",
    "tool_def_share": "an.composition.all.share.gen_ai.tool.definitions",
    "input_msg_share": "an.composition.all.share.gen_ai.input.messages",
    "tool_result_share": "an.composition.all.share.gen_ai.tool.call.result",
    "output_share": "an.composition.all.share.gen_ai.output.messages",
    "input_repeat_share": "an.growth.repeated_input_share_bytes", "growth_exp": "an.growth.exponent.p50",
    "growth_runs": "an.growth.runs", "calls_p50": "an.shape.chat_calls_per_trace.p50",
    "calls_p90": "an.shape.chat_calls_per_trace.p90", "raw_tokens_p90": "an.context.tokens.raw.p90",
    "fork_share": "an.shape.traces_with_fork", "mutation_runs_share": "an.shape.traces_with_mutation",
    "example_candidates": "an.example.candidates", "raw_mb_p50": "an.corpus.overall.raw_mb_per_run.p50",
}  # fmt: skip
_HEADLINE_MB = {"store_mb", "canonical_mb", "b0_mb", "payload_mb", "q1_mb", "q2_mb", "q2_prefetch_mb"}


def headline(numbers: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for f, k in HEADLINE.items():
        v = numbers.get(k)
        if v is None and f.startswith("full_"):
            continue  # full-corpus figures exist only once `analyze --tier s10k` has run
        if v is None:
            raise SystemExit(f"headline field {f}: {k} not in numbers.json")
        row[f] = round(v / MB, 3) if f in _HEADLINE_MB else v
    row["q2_result_kb"] = round(row["q2_result_kb"] / 1e3, 1)
    row["slo_p95_ms"] = 50
    return row


def key_results(n: dict[str, Any]) -> list[dict[str, Any]]:
    """The short paper's results table: B1, the reference it is compared with, and the gap."""
    store, best = n["b1.footprint.store_bytes"] / MB, n["an.d.b0.per_file_zstd9_long_mb"]
    raw, gold = n["an.context.tokens.raw.p50"], n["an.context.tokens.gold_minimal.p50"]
    rows = [
        ("storage", "Store size, MB", store, best, "best generic compression (built)", store / best),
        (
            "storage",
            "Traces reconstructed byte-exact, %",
            n["b1.fidelity.store.exact_rate"] * 100,
            100,
            "lossless",
            1.0,
        ),
        (
            "reads",
            "Q1 open a trace: files opened",
            n["b1.queries.Q1_trace_open.io.files_opened.p50"],
            1,
            "one file (a locator)",
            n["b1.queries.Q1_trace_open.io.files_opened.p50"],
        ),
        (
            "reads",
            "Q2 fetch one model input: bytes read ÷ compressed answer",
            n["b1.queries.Q2_call_input.read_amplification_vs_zstd.p50"],
            1,
            "read only the answer (bound)",
            n["b1.queries.Q2_call_input.read_amplification_vs_zstd.p50"],
        ),
        (
            "reads",
            "Q2 with DuckDB's default prefetching",
            n["b1.queries.Q2_call_input.read_amplification_vs_zstd_engine_default.p50"],
            1,
            "read only the answer (bound)",
            n["b1.queries.Q2_call_input.read_amplification_vs_zstd_engine_default.p50"],
        ),
        (
            "serving",
            "Q1 files opened after 10 append batches, × bulk",
            n["b1.d.q1_files_after_append_x"],
            1,
            "no fragmentation",
            n["b1.d.q1_files_after_append_x"],
        ),
        ("context", "Tokens per run, median", raw, gold, "gold evidence only (constructed)", raw / gold),
    ]
    return [
        {
            "area": a,
            "result": r,
            "b1": round(v, 3),
            "reference": round(ref, 3),
            "reference_is": what,
            "gap_x": round(g, 2),
        }
        for a, r, v, ref, what, g in rows
    ]


def representativeness(n: dict[str, Any]) -> list[dict[str, Any]]:
    """Sample tier vs the whole corpus on the statistics that drive storage, reads and context."""
    rows = [
        ("Runs", "an.corpus.overall.runs", "full.corpus.overall.runs", 1),
        (
            "Model calls per run, median",
            "an.corpus.overall.chat_calls_per_run.p50",
            "full.corpus.overall.chat_calls_per_run.p50",
            1,
        ),
        (
            "Canonical MB per run, median",
            "an.corpus.overall.raw_mb_per_run.p50",
            "full.corpus.overall.raw_mb_per_run.p50",
            1,
        ),
        (
            "Inputs extending an earlier input, %",
            "an.shape.call_input_class_share.extends",
            "full.shape.call_input_class_share.extends",
            100,
        ),
        (
            "Inputs repeating one exactly (retries), %",
            "an.shape.call_input_class_share.identical",
            "full.shape.call_input_class_share.identical",
            100,
        ),
        (
            "Inputs rewriting history, %",
            "an.shape.call_input_class_share.mutated",
            "full.shape.call_input_class_share.mutated",
            100,
        ),
        ("Model calls that fail, %", "an.shape.chat_error_rate", "full.shape.chat_error_rate", 100),
        ("Raw tokens per run, median", "an.context.tokens.raw.p50", "full.context.tokens.raw.p50", 1),
        (
            "Unique payload per run after global dedup, KB",
            "an.dedup.global_scaling[3].unique_zstd_bytes_per_trace",
            "full.dedup.global_scaling[3].unique_zstd_bytes_per_trace",
            1e-3,
        ),
    ]
    return [
        {"statistic": lbl, "sample": round(n[a] * k, 2), "full_corpus": round(n[b] * k, 2)} for lbl, a, b, k in rows
    ]


def build(run_dirs: list[str], *, tier: str, sensitivity_dir: str | None = None, template: Path | None = None) -> Path:
    scs, dirs = {}, {}
    for rd in run_dirs:
        sc = json.loads((Path(rd) / "scorecard.json").read_text())
        scs[_alias(sc["adapter"])] = sc
        dirs[_alias(sc["adapter"])] = Path(rd)
    an = analysis.load(tier)
    if an is None:
        raise SystemExit(f"no analysis for {tier}; run `trace-bench analyze --tier {tier}`")
    sdir = (
        Path(sensitivity_dir) if sensitivity_dir else paths.RUNS / tier / "sensitivity" / f"latest_{paths.EXPERIMENT}"
    )
    sens = json.loads((sdir / "sensitivity.json").read_text()) if (sdir / "sensitivity.json").exists() else None
    man = corpus.load_manifest(tier)

    numbers: dict[str, Any] = {}
    for a, sc in scs.items():
        flatten(sc, a, numbers)
    flatten(an, "an", numbers)
    flatten({k: v for k, v in man.items() if k != "traces"}, "corpus", numbers)
    if sens:
        flatten({k: v for k, v in sens.items() if k != "variants"}, "sens", numbers)
    full = analysis.load("s10k") if tier != "s10k" else None
    if full is not None:  # the whole corpus, to check that the sampled tier is representative
        flatten(full, "full", numbers)
        fm = corpus.load_manifest("s10k")
        flatten({k: v for k, v in fm.items() if k != "traces"}, "fullcorpus", numbers)
    numbers.update(derived(scs, an, sens))
    from trace_db.bench.runner import _git

    numbers.update({f"report.git.{k}": v for k, v in _git().items()})

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = paths.RUNS / tier / "report" / f"{stamp}_{paths.EXPERIMENT}"
    (out / "datasets").mkdir(parents=True)
    meta = [
        {"label": "report.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
        {"label": "Scorecards", "value": ", ".join(f"{a}: {sc['run_id']}" for a, sc in scs.items())},
        {"label": "Tier", "value": tier},
    ]
    tables = datasets(scs, an, sens)
    tables.update(data_views(an))
    tables["headline"] = [headline(numbers)]
    tables["key_results"] = key_results(numbers)
    if "full.corpus.overall.runs" in numbers:
        tables["representativeness"] = representativeness(numbers)
    if "b1" in dirs:
        from trace_db.bench import scorecard

        tables["scorecard"] = scorecard.dataset(dirs["b1"], dirs.get("b1t"))
        if "b1t" in dirs:
            (out / "scorecard.md").write_text(
                "## Dimensions\n\n"
                + scorecard.markdown(scorecard.compare_dims(dirs["b1"], dirs["b1t"]), "B1", "B1′")
                + "\n\n## Per-query detail\n\n"
                + scorecard.markdown(scorecard.compare(dirs["b1"], dirs["b1t"]), "B1", "B1′")
            )
    for name, rows in tables.items():
        (out / "datasets" / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}))
    (out / "numbers.json").write_text(json.dumps(numbers, indent=1, sort_keys=True, default=str))
    tmpl = template or TEMPLATE
    invalid = [a for a, sc in scs.items() if not sc["valid"]]
    if invalid:  # the paper's prose asserts that every gate passed
        print(f"[report] not rendering paper.md: invalid runs {invalid}")
    elif tmpl.exists():
        (out / "paper.md").write_text(render_template(tmpl.read_text(), numbers, tables))
    latest = paths.RUNS / tier / "report" / f"latest_{paths.EXPERIMENT}"
    latest.unlink(missing_ok=True)
    latest.symlink_to(out.name)
    print(f"[report] wrote {out}")
    return out
