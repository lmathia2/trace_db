"""Hill-climbing scorecard: the metrics a candidate design is judged on, with confidence intervals.

Every run of ``trace-bench run`` keeps one scorecard per repetition (``rep-NN/scorecard.json``), each from a
fresh ingest. For each metric this module collects the per-repetition values and reports their median with
a distribution-free confidence interval for the median (order statistics of the binomial, no bootstrap and no
normality assumption; with n = 10 it is [x(2), x(9)], coverage 97.9%).

Two kinds of metric:

- ``exact``: deterministic counts (bytes, read calls, files, footprint). They must be identical in every
  repetition (the determinism gate checks this), so the interval collapses and any change is real.
- ``measured``: timing and engine-default I/O, which vary between repetitions. A candidate is better or worse
  only when its interval does not overlap the baseline's; otherwise the verdict is "no detectable change".

``compare(base, cand)`` applies these rules; ``trace-bench compare BASE CAND`` prints the result.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

# id, group, label, unit, path in a per-repetition scorecard, scale, better ("lower"/"higher"), kind
METRICS: tuple[tuple[str, str, str, str, str, float, str, str], ...] = (
    ("store_mb", "Storage", "Store size", "MB", "footprint.store_bytes", 1e-6, "lower", "exact"),
    ("exact_rebuild", "Storage", "Runs rebuilt byte-exact", "%", "fidelity.store.exact_rate", 100, "higher", "exact"),
    ("q1_files", "Point reads", "Q1 open a run: files opened", "files", "queries.Q1_trace_open.io.files_opened.p50", 1, "lower", "exact"),
    ("q1_calls", "Point reads", "Q1 open a run: read requests", "calls", "queries.Q1_trace_open.io.read_calls.p50", 1, "lower", "exact"),
    ("q1_kb", "Point reads", "Q1 open a run: bytes read", "KB", "queries.Q1_trace_open.io.bytes_read.p50", 1e-3, "lower", "exact"),
    ("q2_calls", "Point reads", "Q2 one model input: read requests", "calls", "queries.Q2_call_input.io.read_calls.p50", 1, "lower", "exact"),
    ("q2_kb", "Point reads", "Q2 one model input: bytes read", "KB", "queries.Q2_call_input.io.bytes_read.p50", 1e-3, "lower", "exact"),
    ("q2_amp", "Point reads", "Q2 bytes read ÷ compressed answer", "×", "queries.Q2_call_input.read_amplification_vs_zstd.p50", 1, "lower", "exact"),
    ("q5_kb", "Point reads", "Q5 retry chain: bytes read", "KB", "queries.Q5_retry_chain.io.bytes_read.p50", 1e-3, "lower", "exact"),
    ("q7_kb", "Point reads", "Q7 rebuild a run: bytes read", "KB", "queries.Q7_reconstruct.io.bytes_read.p50", 1e-3, "lower", "exact"),
    ("get_usd", "Point reads", "Mixed workload, request cost per 1M queries", "$", "cost.get_usd_per_1m_mixed_queries", 1, "lower", "exact"),
    ("q2_kb_prefetch", "Engine default", "Q2 bytes read with prefetching", "KB", "queries.Q2_call_input.io_engine_default.bytes_read.p50", 1e-3, "lower", "measured"),
    ("q1_kb_prefetch", "Engine default", "Q1 bytes read with prefetching", "KB", "queries.Q1_trace_open.io_engine_default.bytes_read.p50", 1e-3, "lower", "measured"),
    ("q1_ms", "Latency", "Q1 warm latency, median", "ms", "queries.Q1_trace_open.warm_ms.p50", 1, "lower", "measured"),
    ("q2_ms", "Latency", "Q2 warm latency, median", "ms", "queries.Q2_call_input.warm_ms.p50", 1, "lower", "measured"),
    ("q4_ms", "Latency", "Q4 text search latency, median", "ms", "queries.Q4_text_search.warm_ms.p50", 1, "lower", "measured"),
    ("q7_ms", "Latency", "Q7 rebuild latency, median", "ms", "queries.Q7_reconstruct.warm_ms.p50", 1, "lower", "measured"),
    ("qps", "Serving", "Throughput within 50 ms p95", "queries/s", "mixed.max_qps_at_slo", 1, "higher", "measured"),
    ("visible_ms", "Serving", "Append visible after commit", "ms", "append.visible_after_commit_ms.p50", 1, "lower", "measured"),
    ("files_after_append", "Serving", "Files after 10 append batches", "files", "append.files_after", 1, "lower", "exact"),
    ("q1_files_after_append", "Serving", "Q1 files opened after appends", "files", "append.io_after_append_by_class.Q1_trace_open.files_opened", 1, "lower", "exact"),
    ("ingest_s", "Ingest", "Bulk ingest time", "s", "ingest.wall_s", 1, "lower", "measured"),
    ("ingest_rss_mb", "Ingest", "Bulk ingest peak memory", "MB", "ingest.peak_rss_mb", 1, "lower", "measured"),
)  # fmt: skip


POINT = ("Q1_trace_open", "Q2_call_input", "Q5_retry_chain", "Q7_reconstruct")
SCAN = ("Q3_filter", "Q4_text_search", "Q6_cohort")


def _geomean_q(sc: dict[str, Any], classes: tuple[str, ...], leaf: str) -> float | None:
    vals = [_get(sc, f"queries.{c}.{leaf}") for c in classes]
    good = [v for v in vals if v is not None and v > 0]
    if len(good) != len(vals):
        return None
    return math.exp(sum(math.log(v) for v in good) / len(good))


def _ratio(a: float | None, b: float | None) -> float | None:
    return a / b if a is not None and b else None


def _scaled(v: float | None, k: float) -> float | None:
    return v * k if v is not None else None


P, S = "Point lookups (Q1, Q2, Q5, Q7)", "Search and analytics (Q3, Q4, Q6)"
# Headline dimensions, aggregated over query classes per repetition (geometric mean: scale-free, so no single
# query dominates), then summarized over repetitions. id, group, label, unit, better, kind, value(rep scorecard)
DIMENSIONS: tuple[tuple[str, str, str, str, str, str, Callable[[dict[str, Any]], float | None]], ...] = (
    ("storage", "Storage", "Store size", "MB", "lower", "exact", lambda sc: _scaled(_get(sc, "footprint.store_bytes"), 1e-6)),
    ("fidelity", "Storage", "Runs rebuilt byte-exact", "%", "higher", "exact", lambda sc: _scaled(_get(sc, "fidelity.store.exact_rate"), 100)),
    ("point_bytes", P, "Bytes read", "KB", "lower", "exact", lambda sc: _scaled(_geomean_q(sc, POINT, "io.bytes_read.p50"), 1e-3)),
    ("point_amp", P, "Bytes read ÷ compressed answer", "×", "lower", "exact", lambda sc: _geomean_q(sc, POINT, "read_amplification_vs_zstd.p50")),
    ("point_calls", P, "Read requests", "calls", "lower", "exact", lambda sc: _geomean_q(sc, POINT, "io.read_calls.p50")),
    ("point_files", P, "Files opened", "files", "lower", "exact", lambda sc: _geomean_q(sc, POINT, "io.files_opened.p50")),
    ("point_prefetch", P, "Bytes read, engine default", "KB", "lower", "measured", lambda sc: _scaled(_geomean_q(sc, POINT, "io_engine_default.bytes_read.p50"), 1e-3)),
    ("point_ms", P, "Latency, median", "ms", "lower", "measured", lambda sc: _geomean_q(sc, POINT, "warm_ms.p50")),
    ("scan_bytes", S, "Bytes read", "KB", "lower", "exact", lambda sc: _scaled(_geomean_q(sc, SCAN, "io.bytes_read.p50"), 1e-3)),
    ("scan_calls", S, "Read requests", "calls", "lower", "exact", lambda sc: _geomean_q(sc, SCAN, "io.read_calls.p50")),
    ("scan_ms", S, "Latency, median", "ms", "lower", "measured", lambda sc: _geomean_q(sc, SCAN, "warm_ms.p50")),
    ("qps", "Serving", "Throughput within 50 ms p95", "queries/s", "higher", "measured", lambda sc: _get(sc, "mixed.max_qps_at_slo")),
    ("get_usd", "Serving", "Request cost per 1M mixed queries", "$", "lower", "exact", lambda sc: _get(sc, "cost.get_usd_per_1m_mixed_queries")),
    ("visible_ms", "Appends", "Visible after commit", "ms", "lower", "measured", lambda sc: _get(sc, "append.visible_after_commit_ms.p50")),
    ("fragmentation", "Appends", "Q1 files opened after ÷ before appends", "×", "lower", "exact",
     lambda sc: _ratio(_get(sc, "append.q1_io_after.files_opened"), _get(sc, "append.q1_io_before.files_opened"))),
    ("ingest_s", "Ingest", "Bulk ingest time", "s", "lower", "measured", lambda sc: _get(sc, "ingest.wall_s")),
    ("ingest_mb", "Ingest", "Bulk ingest peak memory", "MB", "lower", "measured", lambda sc: _get(sc, "ingest.peak_rss_mb")),
)  # fmt: skip


EXACT_MATERIAL = 0.005  # exact metrics: changes under 0.5% are reported as "same"


def _get(d: Any, path: str) -> float | None:
    for k in path.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    if isinstance(d, (int, float)) and not isinstance(d, bool):
        return float(d)
    return None


def _binom_cdf(k: int, n: int) -> float:
    return float(sum(math.comb(n, i) for i in range(k + 1))) / float(2**n)


def median_ci(xs: list[float], level: float = 0.95) -> dict[str, Any]:
    """Median and a distribution-free CI for the median: [x(k), x(n-k+1)] with the largest k (1-indexed)
    such that coverage = 1 - 2 * P(Binom(n, 1/2) <= k-1) >= level. Too few values: the full range."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return {"n": 0}
    med = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    k = 0
    while k + 1 <= n // 2 and 1 - 2 * _binom_cdf(k, n) >= level:
        k += 1
    lo, hi = (s[k - 1], s[n - k]) if k else (s[0], s[-1])
    cov = 1 - 2 * _binom_cdf(k - 1, n) if k else 1.0
    return {
        "n": n,
        "median": med,
        "lo": lo,
        "hi": hi,
        "coverage": round(cov, 4),
        "min": s[0],
        "max": s[-1],
        "values": [round(v, 6) for v in s],
    }


def rep_scorecards(run_dir: Path) -> list[dict[str, Any]]:
    reps = sorted(run_dir.glob("rep-*/scorecard.json"))
    if not reps:  # a single-repetition run keeps its scorecard at the top level
        reps = [run_dir / "scorecard.json"]
    return [json.loads(p.read_text()) for p in reps]


def summarize(run_dir: Path) -> dict[str, dict[str, Any]]:
    scs = rep_scorecards(run_dir)
    out: dict[str, dict[str, Any]] = {}
    for mid, _g, _l, _u, path, scale, _b, _k in METRICS:
        vals = [v * scale for sc in scs if (v := _get(sc, path)) is not None]
        out[mid] = median_ci(vals)
    return out


def summarize_dims(run_dir: Path) -> dict[str, dict[str, Any]]:
    scs = rep_scorecards(run_dir)
    out: dict[str, dict[str, Any]] = {}
    for did, *_rest, fn in DIMENSIONS:
        out[did] = median_ci([v for sc in scs if (v := fn(sc)) is not None])
    return out


def ratio_ci(base: dict[str, Any], cand: dict[str, Any]) -> dict[str, float] | None:
    """Candidate ÷ baseline, with a conservative interval from the two medians' intervals."""
    if not base.get("n") or not cand.get("n") or not base["lo"] or not base["hi"] or not base["median"]:
        return None
    return {"ratio": cand["median"] / base["median"], "lo": cand["lo"] / base["hi"], "hi": cand["hi"] / base["lo"]}


def compare_dims(base_dir: Path, cand_dir: Path | None) -> list[dict[str, Any]]:
    b = summarize_dims(base_dir)
    c = summarize_dims(cand_dir) if cand_dir else {}
    rows = []
    for did, group, label, unit, better, kind, _fn in DIMENSIONS:
        bb, cc = b[did], c.get(did, {"n": 0})
        rc = ratio_ci(bb, cc)
        rows.append({"metric": did, "group": group, "label": label, "unit": unit, "better": better, "kind": kind,
                     "base": bb, "cand": cc, "ratio": rc["ratio"] if rc else None, "ratio_ci": rc,
                     "verdict": verdict(bb, cc, better, kind) if cand_dir else ""})  # fmt: skip
    return rows


def verdict(base: dict[str, Any], cand: dict[str, Any], better: str, kind: str) -> str:
    if not base.get("n") or not cand.get("n"):
        return "missing"
    lower_is_better = better == "lower"
    if kind == "exact":
        if cand["median"] == base["median"] or (
            base["median"] and abs(cand["median"] - base["median"]) / abs(base["median"]) < EXACT_MATERIAL
        ):
            return "same"
        improved = cand["median"] < base["median"] if lower_is_better else cand["median"] > base["median"]
        return "better" if improved else "worse"
    if cand["hi"] < base["lo"]:
        return "better" if lower_is_better else "worse"
    if cand["lo"] > base["hi"]:
        return "worse" if lower_is_better else "better"
    return "no detectable change"


def compare(base_dir: Path, cand_dir: Path) -> list[dict[str, Any]]:
    b, c = summarize(base_dir), summarize(cand_dir)
    rows = []
    for mid, group, label, unit, _p, _s, better, kind in METRICS:
        bb, cc = b[mid], c[mid]
        ratio = cc["median"] / bb["median"] if bb.get("n") and cc.get("n") and bb["median"] else None
        rows.append({"metric": mid, "group": group, "label": label, "unit": unit, "better": better, "kind": kind,
                     "base": bb, "cand": cc, "ratio": ratio, "verdict": verdict(bb, cc, better, kind)})  # fmt: skip
    return rows


def _fmt(v: float) -> str:
    if float(v).is_integer():
        return f"{v:,.0f}"
    return f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.2f}" if abs(v) < 10 else f"{v:,.1f}"


def _cell(s: dict[str, Any], kind: str) -> str:
    if not s.get("n"):
        return "–"
    if kind == "exact" or s["lo"] == s["hi"]:
        return _fmt(s["median"])
    return f"{_fmt(s['median'])} [{_fmt(s['lo'])}, {_fmt(s['hi'])}]"


def markdown(rows: list[dict[str, Any]], base_name: str, cand_name: str) -> str:
    out = [
        f"| Group | {'Dimension' if rows and 'ratio_ci' in rows[0] else 'Metric'} | Unit | Better | {base_name} | {cand_name} | ratio | verdict |",
        "|---|---|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        rc = r.get("ratio_ci")
        ratio = (
            "–" if r["ratio"] is None
            else f"{r['ratio']:.2f}×" if not rc or r["kind"] == "exact" or rc["lo"] == rc["hi"]
            else f"{rc['ratio']:.2f}× [{rc['lo']:.2f}, {rc['hi']:.2f}]"
        )  # fmt: skip
        out.append(f"| {r['group']} | {r['label']} | {r['unit']} | {r['better']} | {_cell(r['base'], r['kind'])} | "
                   f"{_cell(r['cand'], r['kind'])} | {ratio} | {r['verdict']} |")  # fmt: skip
    n = rows[0]["base"].get("n") if rows else 0
    cov = rows[0]["base"].get("coverage") if rows else None
    out.append(f"\nMedians over {n} repetitions; brackets give a {cov:.1%} distribution-free interval for the median. "
               "Exact metrics are deterministic: any change of 0.5% or more counts. Measured metrics count only when the intervals do not overlap.")  # fmt: skip
    return "\n".join(out)


def dataset(base_dir: Path, cand_dir: Path | None) -> list[dict[str, Any]]:
    """Flat rows for the report page: one per headline dimension, baseline and candidate with intervals."""
    rows = compare_dims(base_dir, cand_dir)
    flat = []
    for r in rows:
        b, c = r["base"], r["cand"]
        flat.append({"metric": r["metric"], "group": r["group"], "label": r["label"], "unit": r["unit"],
                     "better": r["better"], "kind": r["kind"], "n": b.get("n"), "coverage": b.get("coverage"),
                     "b1": b.get("median"), "b1_lo": b.get("lo"), "b1_hi": b.get("hi"),
                     "b1t": c.get("median"), "b1t_lo": c.get("lo"), "b1t_hi": c.get("hi"), "b1_values": b.get("values"), "b1t_values": c.get("values"),
                     "ratio": round(r["ratio"], 4) if r["ratio"] is not None else None,
            "ratio_lo": round(r["ratio_ci"]["lo"], 4) if r.get("ratio_ci") else None,
            "ratio_hi": round(r["ratio_ci"]["hi"], 4) if r.get("ratio_ci") else None, "verdict": r["verdict"]})  # fmt: skip
    return flat
