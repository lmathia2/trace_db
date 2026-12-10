"""Turn a trace-bench scorecard into small JSON datasets ({rows, meta}) for the report page.

Usage: uv run python scripts/report_data.py <scorecard.json> <out_dir>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

MB = 1e6


def main(scorecard_path: str, out_dir: str) -> None:
    sc = json.loads(Path(scorecard_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).read_text()
    meta = [
        {"label": "report_data.py", "value": code, "type": "code", "lang": "python"},
        {"label": "Input", "value": f"scorecard.json, run {sc['run_id']} ({sc['adapter']}, tier {sc['tier']})"},
    ]
    fp, q, m, a, cx, sh, d, co = (sc[k] for k in ("footprint", "queries", "mixed", "append", "context", "shape",
                                                   "dedup", "cost"))  # fmt: skip
    best = max(m["levels"].values(), key=lambda v: v["qps"])
    tot = sc["manifest"]["corpus"]["totals"]

    def write(name: str, rows: list[dict]) -> None:
        (out / f"{name}.json").write_text(json.dumps({"rows": rows, "meta": meta}))

    write("headline", [{
        "traces": tot["traces"], "spans": tot["spans"],
        "store_mb": round(fp["store_bytes"] / MB, 1), "floor_mb": round(fp["otlp_zstd_bytes"] / MB, 1),
        "canonical_mb": round(fp["canonical_otlp_bytes"] / MB, 1), "ratio_vs_floor": fp["ratio_vs_otlp_zstd"],
        "compression_vs_canonical": round(fp["canonical_otlp_bytes"] / fp["store_bytes"]),
        "payload_mb": round(fp["by_category"]["payload"] / MB, 1),
        "payload_gap_per_trace": fp["payload_vs_dedup_ceiling"]["message_dedup_per_trace_zstd_bytes"],
        "payload_gap_global": fp["payload_vs_dedup_ceiling"]["message_dedup_global_zstd_bytes"],
        "q2_read_amp": q["Q2_call_input"]["read_amplification"]["p50"],
        "q2_bytes_read_mb": round(q["Q2_call_input"]["io"]["bytes_read"]["p50"] / MB, 1),
        "q2_prompt_kb": round(q["Q2_call_input"]["result_bytes"]["p50"] / 1e3, 1),
        "q1_files_opened": q["Q1_trace_open"]["io"]["files_opened"]["p50"],
        "store_files": sc["ingest"]["counts"]["files"],
        "max_qps_at_slo": m["max_qps_at_slo"], "slo_p95_ms": m["slo_p95_ms"], "peak_workers": best["workers"],
        "peak_p95_ms": best["latency_ms"]["p95"],
        "gb_read_per_s_at_peak": m["io_density"]["gb_read_per_s_at_peak"],
        "raw_tokens_p50": round(cx["tokens"]["raw"]["p50"]), "skinny_tokens_p50": round(cx["tokens"]["skinny_timeline"]["p50"]),
        "gold_tokens_p50": round(cx["tokens"]["gold_minimal"]["p50"]),
        "raw_fit_128k": cx["fit_rate"]["raw"]["128k"], "skinny_fit_32k": cx["fit_rate"]["skinny"]["32k"],
        "commit_p50_ms": a["commit_ms"]["p50"], "visible_p50_ms": a["visible_after_commit_ms"]["p50"],
        "visible_max_ms": a["visible_after_commit_ms"]["max"],
        "files_before": a["files_before"], "files_after": a["files_after"], "held_out": a["held_out_traces"],
        "q1_files_after_append": a["q1_io_after"]["files_opened"],
        "q1_bytes_growth": round(a["q1_io_after"]["bytes_read"] / a["q1_io_before"]["bytes_read"], 2),
        "usd_month_per_1m_traces": co["storage_usd_month_per_1m_traces"],
        "usd_per_1m_mixed": co["get_usd_per_1m_mixed_queries"],
        "ingest_spans_per_s": sc["ingest"]["spans_per_s"], "ingest_peak_rss_gb": round(sc["ingest"]["peak_rss_mb"] / 1024, 1),
        "identical_share": sh["call_input_class_share"]["identical"], "extends_share": sh["call_input_class_share"]["extends"],
        "mutated_share": sh["call_input_class_share"]["mutated"], "traces_with_mutation": sh["traces_with_mutation"],
        "chat_error_rate": sh["chat_error_rate"],
    }])  # fmt: skip
    write("gates", [{"gate": k, "status": v["status"]} for k, v in sc["gates"].items()])
    write("footprint", [
        {"stage": "OTLP JSON + zstd (B0 floor)", "mb": round(fp["otlp_zstd_bytes"] / MB, 1), "kind": "whole store"},
        {"stage": "Parquet span table (B1)", "mb": round(fp["store_bytes"] / MB, 1), "kind": "whole store"},
        {"stage": "B1 payload columns", "mb": round(fp["by_category"]["payload"] / MB, 1), "kind": "payload"},
        {"stage": "Payload, per-run message dedup + zstd", "mb": round(d["message_dedup_per_trace_zstd_bytes"] / MB, 1), "kind": "payload ceiling"},
        {"stage": "Payload, global message dedup + zstd", "mb": round(d["message_dedup_global_zstd_bytes"] / MB, 1), "kind": "payload ceiling"},
    ])  # fmt: skip
    write(
        "dedup",
        [
            {"stage": "Raw payload", "mb": round(d["payload_raw_bytes"] / MB)},
            {"stage": "Exact-value dedup", "mb": round(d["exact_value_dedup_bytes"] / MB)},
            {"stage": "Message dedup, per run", "mb": round(d["message_dedup_per_trace_bytes"] / MB)},
            {"stage": "Message dedup, global", "mb": round(d["message_dedup_global_bytes"] / MB)},
        ],
    )
    labels = {"Q1_trace_open": "Q1 open trace", "Q2_call_input": "Q2 one LLM input", "Q3_filter": "Q3 filter",
              "Q4_text_search": "Q4 text search", "Q5_retry_chain": "Q5 retry chain", "Q6_cohort": "Q6 cohort"}  # fmt: skip
    write("queries", [{
        "query": labels[c], "instances": r["instances"],
        "warm_p50_ms": r["warm_ms"]["p50"], "warm_p95_ms": r["warm_ms"]["p95"], "warm_p99_ms": r["warm_ms"].get("p99"),
        "cpu_ms_p50": r["cpu_ms_per_query"]["p50"],
        "bytes_read_mb_p50": round(r["io"]["bytes_read"]["p50"] / MB, 2),
        "result_kb_p50": round(r["result_bytes"]["p50"] / 1e3, 1),
        "read_amp_p50": r["read_amplification"]["p50"],
        "read_calls_p50": r["io"]["read_calls"]["p50"], "files_opened_p50": r["io"]["files_opened"]["p50"],
        "usd_per_1m": co["get_usd_per_1m_queries"].get(c),
    } for c, r in q.items()])  # fmt: skip
    write("mixed", [{"workers": v["workers"], "qps": v["qps"], "p50_ms": v["latency_ms"]["p50"],
                     "p95_ms": v["latency_ms"]["p95"], "p99_ms": v["latency_ms"].get("p99")}
                    for v in m["levels"].values()])  # fmt: skip
    write("append_io", [{
        "query": labels[c], "files_compacted": q[c]["io"]["files_opened"]["mean"],
        "files_after_append": a["io_after_append_by_class"][c]["files_opened"],
        "mb_compacted": round(q[c]["io"]["bytes_read"]["mean"] / MB, 2),
        "mb_after_append": round(a["io_after_append_by_class"][c]["bytes_read"] / MB, 2),
    } for c in q if c in a["io_after_append_by_class"]])  # fmt: skip
    rep_names = {
        "raw": "Raw trace (OTLP JSON)",
        "skinny_timeline": "Skinny timeline",
        "gold_minimal": "Gold evidence only",
    }
    write("context_tokens", [{"representation": rep_names[k], "p50": round(v["p50"]), "p90": round(v["p90"]),
                              "p99": round(v["p99"])} for k, v in cx["tokens"].items()])  # fmt: skip
    rn = {"raw_head": "Raw, first N tokens", "raw_tail": "Raw, last N tokens", "skinny_head": "Skinny timeline"}
    qn = {"CQ1_outcome": "Outcome", "CQ2_failed_calls": "Failed LLM calls", "CQ3_tool_errors": "Tool errors",
          "CQ4_final_answer": "Final answer"}  # fmt: skip
    write("context_cov", [{"representation": rn[rep], "budget": b, "question": qn[qq], "complete_rate": v["complete_rate"],
                           "unit_recall": v["unit_recall"], "traces": v["traces"]}
                          for rep, bs in cx["coverage"].items() for b, qs in bs.items() for qq, v in qs.items()])  # fmt: skip
    write("shape", [{"class": k, "calls": sh["call_input_classes"][k], "share": sh["call_input_class_share"][k]}
                    for k in ("extends", "identical", "new", "mutated")])  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
