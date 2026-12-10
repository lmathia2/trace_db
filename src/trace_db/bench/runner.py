"""Benchmark runner: gates, footprint, ingest, queries, load, cost, headroom -> scorecard.

Scorecard sections (schema ``trace-bench/scorecard/v2``):
  gates      fidelity, parity (single, concurrent, after append), visibility must pass
  footprint  retained bytes vs the B0 OTLP-zstd floor and the dedup ceilings
  ingest     throughput and resources of the adapter's bulk build
  queries    per class: warm/cold latency (p99 when n >= 1000), CPU per query,
             deterministic IO (bytes, read calls, files) and read amplification
  mixed      closed-loop concurrency sweep: QPS, latency, max QPS at SLO, IO density
  append     small-batch commits: commit latency, commit-to-visible, fragmentation cost
  cost       S3 list-price model from stored bytes and read calls
  shape / dedup / context   store-independent corpus analysis (see analysis.py)
  headroom   baseline vs ideal per axis
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import analysis, corpus, loadtest, paths, workload
from trace_db.bench.adapters import get_adapter

SCORECARD_SCHEMA = "trace-bench/scorecard/v2"
# S3 Standard, us-east-1 list prices (fixed inputs so cost is reproducible).
PRICES = {"storage_gb_month": 0.023, "get_per_1k": 0.0004, "put_per_1k": 0.005}


def _peak_rss_mb() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1 << 20) if sys.platform == "darwin" else r / 1024, 1)


def _cpu_s() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_utime + ru.ru_stime


def _pct(xs: list[float], p: float) -> float:
    """Nearest-rank percentile."""
    s = sorted(xs)
    if not s:
        return float("nan")
    k = max(0, min(len(s) - 1, int(-(-p * len(s) // 1)) - 1))
    return s[k]


def _dist(xs: list[float], digits: int = 3) -> dict[str, Any]:
    """Distribution summary; p99 only with >= 1000 observations (else it is noise)."""
    if not xs:
        return {"n": 0}
    out = {"n": len(xs), "mean": round(sum(xs) / len(xs), digits), "p50": round(_pct(xs, 0.5), digits),
           "p95": round(_pct(xs, 0.95), digits), "max": round(max(xs), digits)}  # fmt: skip
    if len(xs) >= 1000:
        out["p99"] = round(_pct(xs, 0.99), digits)
    return out


def _git() -> dict[str, Any]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=paths.ROOT, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], cwd=paths.ROOT, capture_output=True,
                                    text=True).stdout.strip())  # fmt: skip
        return {"commit": sha, "dirty_src": dirty}
    except OSError:
        return {}


def _hardware() -> dict[str, Any]:
    hw: dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
    }
    if sys.platform == "darwin":
        for key, name in (("machdep.cpu.brand_string", "cpu"), ("hw.memsize", "mem_bytes")):
            out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
            hw[name] = int(out) if out.isdigit() else out
    return hw


# --------------------------------------------------------------------------- ingest


def ingest(adapter_name: str, tier: str) -> dict[str, Any]:
    adapter = get_adapter(adapter_name)
    manifest = corpus.load_manifest(tier)
    t0, c0 = time.perf_counter(), _cpu_s()
    counts = adapter.ingest(tier)
    wall, cpu = time.perf_counter() - t0, _cpu_s() - c0
    tot = manifest["totals"]
    stats = {
        "counts": counts,
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "spans_per_s": round(tot["spans"] / wall, 1),
        "traces_per_s": round(tot["traces"] / wall, 2),
        "canonical_mb_per_s": round(tot["canonical_bytes"] / wall / 1e6, 2),
        "peak_rss_mb": _peak_rss_mb(),
        "note": "single-process batch build from the B0 corpus, including OTLP/JSON decode",
        "at": datetime.now(UTC).isoformat(),
    }
    out = paths.store_dir(tier, adapter_name) / "_ingest.json"
    out.write_text(json.dumps(stats, indent=1))
    return stats


# --------------------------------------------------------------------------- run


def _check(q: dict[str, Any], raw: Any, expected: dict[str, Any], bad: dict[str, str]) -> None:
    d = workload.digest(workload.normalize(q["class"], raw))
    if d != expected[q["qid"]]["digest"]:
        bad[q["qid"]] = d


def _cost(store_bytes: int, traces: int, io_by_class: dict[str, dict[str, list[float]]],
          mix: dict[str, float]) -> dict[str, Any]:  # fmt: skip
    p = PRICES
    per_class = {
        c: round(sum(m["read_calls"]) / len(m["read_calls"]) * 1e6 / 1000 * p["get_per_1k"], 4)
        for c, m in io_by_class.items() if m.get("read_calls")
    }  # fmt: skip
    mixed = sum(per_class.get(c, 0.0) * w for c, w in mix.items()) / max(1e-9, sum(mix.values()))
    return {
        "prices": p,
        "storage_usd_month": round(store_bytes / 1e9 * p["storage_gb_month"], 6),
        "storage_usd_month_per_1m_traces": round(store_bytes / traces * 1e6 / 1e9 * p["storage_gb_month"], 4),
        "get_usd_per_1m_queries": per_class,
        "get_usd_per_1m_mixed_queries": round(mixed, 4),
        "note": "each local read call priced as one S3 range GET (upper bound; S3 readers coalesce)",
    }


def _headroom(fp: dict[str, Any], analysis_: dict[str, Any] | None, qreport: dict[str, Any],
              cost: dict[str, Any]) -> list[dict[str, Any]]:  # fmt: skip
    """Baseline value vs. a computed floor/ceiling for each axis. ratio = how far from ideal."""
    rows: list[dict[str, Any]] = []
    if analysis_:
        d = analysis_["dedup"]
        payload = fp["by_category"].get("payload", 0)
        for name, key in (("payload vs per-trace message dedup + zstd", "message_dedup_per_trace_zstd_bytes"),
                          ("payload vs global message dedup + zstd", "message_dedup_global_zstd_bytes")):  # fmt: skip
            rows.append({"axis": "footprint", "metric": name, "baseline": payload, "ideal": d[key],
                         "ratio": round(payload / max(1, d[key]), 2), "unit": "bytes"})  # fmt: skip
        cx = analysis_["context"]
        rows.append({"axis": "context", "metric": "raw trace tokens vs gold-evidence tokens (p50)",
                     "baseline": cx["tokens"]["raw"]["p50"], "ideal": cx["tokens"]["gold_minimal"]["p50"],
                     "ratio": round(cx["tokens"]["raw"]["p50"] / max(1, cx["tokens"]["gold_minimal"]["p50"]), 1),
                     "unit": "tokens"})  # fmt: skip
        rows.append({"axis": "context", "metric": "complete-evidence rate @32K, raw head vs skinny timeline (CQ2)",
                     "baseline": cx["coverage"]["raw_head"]["32k"].get("CQ2_failed_calls", {}).get("complete_rate"),
                     "ideal": cx["coverage"]["skinny_head"]["32k"].get("CQ2_failed_calls", {}).get("complete_rate"),
                     "ratio": None, "unit": "share"})  # fmt: skip
    for c, r in qreport.items():
        ra = r.get("read_amplification", {})
        if ra.get("p50") is not None:
            rows.append({"axis": "read", "metric": f"{c} read amplification (p50, bytes read / bytes returned)",
                         "baseline": ra["p50"], "ideal": 1.0, "ratio": ra["p50"], "unit": "x"})  # fmt: skip
    q1 = qreport.get("Q1_trace_open", {}).get("io", {}).get("files_opened", {})
    if q1:
        rows.append({"axis": "read", "metric": "Q1 files opened per trace lookup (p50)", "baseline": q1["p50"],
                     "ideal": 1, "ratio": q1["p50"], "unit": "files"})  # fmt: skip
    return rows


def run(adapter_name: str, tier: str, *, trials: int = 10, threads: int = 8, fidelity: bool = True,
        classes: list[str] | None = None, mixed: bool = True, append: bool = True) -> Path:  # fmt: skip
    adapter = get_adapter(adapter_name)
    manifest = corpus.load_manifest(tier)
    queries, expected = workload.load(tier)
    if classes:
        queries = [q for q in queries if q["class"] in classes]
    tot = manifest["totals"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = paths.RUNS / tier / adapter_name / f"{stamp}_{paths.EXPERIMENT}"
    out_dir.mkdir(parents=True)
    log = print
    analysis_ = analysis.load(tier)
    if analysis_ is None:
        log("[analysis] computing corpus shape / dedup / context headroom ...")
        analysis_ = analysis.analyze(tier)

    # ---------------- gates: fidelity
    gates: dict[str, Any] = {}
    if fidelity:
        log("[gate] fidelity: reconstructing every trace ...")
        want = {t["trace_id"]: t["sha256"] for t in manifest["traces"]}
        got: dict[str, str] = {}
        t0 = time.perf_counter()
        for tid, dg in adapter.reconstruct(tier):
            got[tid] = dg
        mism = sorted(t for t in want if got.get(t) != want[t])
        extra = sorted(set(got) - set(want))
        gates["fidelity"] = {"status": "pass" if not mism and not extra else "fail", "traces": len(want),
                             "mismatched": len(mism), "extra": len(extra), "examples": (mism + extra)[:5],
                             "wall_s": round(time.perf_counter() - t0, 2)}  # fmt: skip
    else:
        gates["fidelity"] = {"status": "skipped"}

    # ---------------- footprint
    fp = adapter.footprint(tier)
    footprint = {
        "store_bytes": fp["total_bytes"],
        "by_category": fp["by_category"],
        "otlp_zstd_bytes": tot["otlp_zstd_bytes"],
        "canonical_otlp_bytes": tot["canonical_bytes"],
        "ratio_vs_otlp_zstd": round(fp["total_bytes"] / tot["otlp_zstd_bytes"], 4),
        "ratio_vs_canonical": round(fp["total_bytes"] / tot["canonical_bytes"], 6),
        "bytes_per_span": round(fp["total_bytes"] / tot["spans"], 1),
        "bytes_per_trace": round(fp["total_bytes"] / tot["traces"], 1),
        "payload_vs_dedup_ceiling": {
            k: round(fp["by_category"].get("payload", 0) / max(1, analysis_["dedup"][k]), 2)
            for k in ("message_dedup_per_trace_zstd_bytes", "message_dedup_global_zstd_bytes")
        },
    }
    ingest_path = paths.store_dir(tier, adapter_name) / "_ingest.json"
    ingest_stats = json.loads(ingest_path.read_text()) if ingest_path.exists() else {"status": "missing"}

    # ---------------- queries
    samples: list[dict[str, Any]] = []
    bad: dict[str, str] = {}
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in queries:
        by_class[q["class"]].append(q)

    log(f"[queries] accounting pass ({len(queries)} instances, fresh connection each) ...")
    io: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    amp: dict[str, list[float]] = defaultdict(list)
    for q in queries:
        conn = adapter.connect(tier, "accounting", threads)
        raw = conn.run(q)
        counters = conn.io() or {}
        conn.close()
        _check(q, raw, expected, bad)
        for k, v in counters.items():
            io[q["class"]][k].append(v)
        rb = expected[q["qid"]].get("result_bytes", 0)
        if rb > 0 and counters.get("bytes_read"):
            amp[q["class"]].append(counters["bytes_read"] / rb)
        samples.append({"qid": q["qid"], "class": q["class"], "mode": "accounting", "result_bytes": rb, **counters})

    log(f"[queries] warm pass: 1 warmup + {trials} trials on one connection ...")
    warm: dict[str, list[float]] = defaultdict(list)
    cpu: dict[str, list[float]] = defaultdict(list)
    conn = adapter.connect(tier, "warm", threads)
    for q in queries:
        _check(q, conn.run(q), expected, bad)
    for trial in range(trials):
        for q in queries:
            c0 = _cpu_s()
            t0 = time.perf_counter()
            conn.run(q)
            ms = (time.perf_counter() - t0) * 1e3
            cpu_ms = (_cpu_s() - c0) * 1e3
            warm[q["class"]].append(ms)
            cpu[q["class"]].append(cpu_ms)
            samples.append({"qid": q["qid"], "class": q["class"], "mode": "warm", "trial": trial,
                            "ms": round(ms, 3), "cpu_ms": round(cpu_ms, 3)})  # fmt: skip
    conn.close()

    log("[queries] cold pass: fresh DuckDB instance per query (OS page cache may be warm) ...")
    cold: dict[str, list[float]] = defaultdict(list)
    for q in queries:
        conn = adapter.connect(tier, "cold", threads)
        t0 = time.perf_counter()
        conn.run(q)
        ms = (time.perf_counter() - t0) * 1e3
        conn.close()
        cold[q["class"]].append(ms)
        samples.append({"qid": q["qid"], "class": q["class"], "mode": "cold", "ms": round(ms, 3)})

    qreport: dict[str, Any] = {}
    for c in workload.QUERY_CLASSES:
        if c not in by_class:
            continue
        sizes = [expected[q["qid"]]["size"] for q in by_class[c]]
        rbytes = [expected[q["qid"]].get("result_bytes", 0) for q in by_class[c]]
        qreport[c] = {
            "instances": len(by_class[c]),
            "result_size": _dist([float(s) for s in sizes], 1),
            "result_bytes": _dist([float(b) for b in rbytes], 1),
            "warm_ms": _dist(warm[c]),
            "cold_ms": _dist(cold[c]),
            "cpu_ms_per_query": _dist(cpu[c]),
            "io": {k: _dist(v, 1) for k, v in io[c].items()},
            "read_amplification": _dist(amp[c], 1),
        }

    # ---------------- load experiments
    mixed_report: dict[str, Any] = {"status": "skipped"}
    if mixed:
        log(f"[mixed] closed-loop concurrency {loadtest.LEVELS} x {loadtest.OPS_PER_LEVEL} ops ...")
        mixed_report = loadtest.mixed(
            adapter, tier, queries, expected, threads=threads, levels=loadtest.LEVELS, ops=loadtest.OPS_PER_LEVEL
        )
        mb = {c: sum(m["bytes_read"]) / len(m["bytes_read"]) for c, m in io.items() if m.get("bytes_read")}
        best = max(mixed_report["levels"].values(), key=lambda v: v["qps"])
        w = sum(mixed_report["mix"].values())
        bytes_per_query = sum(mb.get(c, 0) * wt / w for c, wt in mixed_report["mix"].items())
        mixed_report["io_density"] = {
            "bytes_per_query_mean": round(bytes_per_query),
            "gb_read_per_s_at_peak": round(best["qps"] * bytes_per_query / 1e9, 4),
            "read_per_s_per_gb_stored": round(best["qps"] * bytes_per_query / max(1, fp["total_bytes"]), 2),
            "note": "derived: accounting bytes per class x achieved peak QPS",
        }
    append_report: dict[str, Any] = {"status": "skipped"}
    if append:
        log("[append] held-out traces committed in small batches; independent reader polls ...")
        append_report = loadtest.append_freshness(adapter_name, tier, queries, expected)

    gates["parity"] = {"status": "pass" if not bad else "fail", "instances": len(queries), "mismatched": len(bad),
                       "examples": sorted(bad)[:10]}  # fmt: skip
    if mixed:
        gates["parity_under_concurrency"] = {
            "status": "pass" if mixed_report["parity_mismatches"] == 0 else "fail",
            "ops": loadtest.OPS_PER_LEVEL * len(loadtest.LEVELS), "mismatched": mixed_report["parity_mismatches"],
        }  # fmt: skip
    if append:
        pa_ = append_report["parity_after_append"]
        gates["parity_after_append"] = {"status": "pass" if pa_["mismatched"] == 0 else "fail", **pa_}
        gates["visibility"] = {
            "status": "pass" if append_report["not_visible_within_timeout"] == 0 else "fail",
            "batches": len(append_report["batches"]),
            "not_visible_within_timeout": append_report["not_visible_within_timeout"],
        }
    gates["durability"] = {"status": "not_tested", "note": "crash/partial-publish fixtures not yet implemented"}
    gates["access"] = {"status": "not_tested", "note": "scoped access fixtures not yet implemented"}

    cost = _cost(fp["total_bytes"], tot["traces"], io, loadtest.MIX)
    qfile = paths.workload_dir(tier) / "queries.json"
    required = ("fidelity", "parity", "parity_under_concurrency", "parity_after_append", "visibility")
    scorecard = {
        "schema": SCORECARD_SCHEMA,
        "adapter": adapter_name,
        "description": adapter.description,
        "experiment": paths.EXPERIMENT,
        "tier": tier,
        "run_id": f"{stamp}_{paths.EXPERIMENT}",
        "valid": all(gates[g]["status"] in ("pass", "skipped") for g in required if g in gates),
        "gates": gates,
        "footprint": footprint,
        "ingest": ingest_stats,
        "queries": qreport,
        "mixed": mixed_report,
        "append": append_report,
        "cost": cost,
        "shape": analysis_["shape"],
        "dedup": analysis_["dedup"],
        "context": analysis_["context"],
        "headroom": _headroom(fp, analysis_, qreport, cost),
        "manifest": {
            "corpus": {
                "source": manifest["source"],
                "seed": manifest["seed"],
                "totals": tot,
                "eligible_by_benchmark": manifest["selection"]["eligible_by_benchmark"],
            },  # fmt: skip
            "workload": {"queries_sha256": hashlib.sha256(qfile.read_bytes()).hexdigest(), "instances": len(queries)},
            "engine": adapter.settings(),
            "threads": threads,
            "trials": trials,
            "cache_modes": {
                "warm": "one connection, 1 unmeasured warmup pass; engine caches on (DuckDB external file cache)",
                "cold": "new in-process DuckDB instance per query; OS page cache NOT dropped",
                "accounting": "new instance per query, 1 thread, external file cache off, "
                "reads via counting fsspec layer",
            },
            "python": sys.version.split()[0],
            "hardware": _hardware(),
            "git": _git(),
        },
    }
    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=1))
    with open(out_dir / "samples.jsonl", "w") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")
    (out_dir / "summary.md").write_text(render(scorecard))
    latest = paths.RUNS / tier / adapter_name / f"latest_{paths.EXPERIMENT}"
    latest.unlink(missing_ok=True)
    latest.symlink_to(out_dir.name)
    log(render(scorecard))
    log(f"\nwrote {out_dir}")
    return out_dir


def _mb(b: float) -> str:
    return f"{b / 1e6:,.1f} MB"


def _g(d: dict[str, Any], k: str) -> Any:
    return d.get(k, "–")


def render(sc: dict[str, Any]) -> str:
    fp, ing, g = sc["footprint"], sc["ingest"], sc["gates"]
    gate_txt = " · ".join(f"{k} {v['status']}" for k, v in g.items())
    lines = [
        f"# {sc['adapter']} · tier {sc['tier']} · {sc['run_id']}",
        "",
        f"valid: **{sc['valid']}** · {gate_txt}",
        "",
        "## Footprint",
        f"- store {_mb(fp['store_bytes'])} · OTLP+zstd floor {_mb(fp['otlp_zstd_bytes'])}"
        f" · canonical OTLP {_mb(fp['canonical_otlp_bytes'])} · ratio vs floor **{fp['ratio_vs_otlp_zstd']}**",
        "- by category: " + ", ".join(f"{k} {_mb(v)}" for k, v in fp["by_category"].items()),
        f"- payload vs dedup ceilings: {fp.get('payload_vs_dedup_ceiling')}",
        "",
        "## Ingest",
        f"- {_g(ing, 'wall_s')} s · {_g(ing, 'spans_per_s')} spans/s · {_g(ing, 'canonical_mb_per_s')} MB/s"
        f" · peak RSS {_g(ing, 'peak_rss_mb')} MB",
        "",
        "## Queries (single client)",
        "| class | n | warm p50/p95/p99 ms | cold p50/p95 | CPU ms p50 | bytes read p50/p95 | read amp p50 "
        "| read calls p50 | files p50 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c, r in sc["queries"].items():
        io, w = r["io"], r["warm_ms"]
        br = io.get("bytes_read", {})
        lines.append(
            f"| {c} | {r['instances']} | {_g(w, 'p50')} / {_g(w, 'p95')} / {_g(w, 'p99')}"
            f" | {_g(r['cold_ms'], 'p50')} / {_g(r['cold_ms'], 'p95')} | {_g(r['cpu_ms_per_query'], 'p50')}"
            f" | {_mb(br.get('p50', 0))} / {_mb(br.get('p95', 0))} | {_g(r['read_amplification'], 'p50')}x"
            f" | {_g(io.get('read_calls', {}), 'p50')} | {_g(io.get('files_opened', {}), 'p50')} |"
        )
    m = sc["mixed"]
    if "levels" in m:
        lines += ["", f"## Mixed workload (closed loop, mix {m['mix']}, SLO p95 ≤ {m['slo_p95_ms']} ms)",
                  "| workers | QPS | p50 | p95 | p99 |", "|---|---|---|---|---|"]  # fmt: skip
        for v in m["levels"].values():
            lat = v["latency_ms"]
            lines.append(f"| {v['workers']} | {v['qps']} | {lat['p50']} | {lat['p95']} | {_g(lat, 'p99')} |")
        lines.append(f"- max QPS at SLO: **{m['max_qps_at_slo']}** · IO density {m.get('io_density')}")
    a = sc["append"]
    if "batches" in a:
        lines += ["", "## Append + freshness",
                  f"- {a['held_out_traces']} held-out traces in batches of {a['batch_traces']}: commit p50"
                  f" {a['commit_ms']['p50']} ms · visible-after-commit p50 {a['visible_after_commit_ms'].get('p50')} /"
                  f" max {a['visible_after_commit_ms'].get('max')} ms",
                  f"- files {a['files_before']} → {a['files_after']} · Q1 files opened {a['q1_io_before'].get('files_opened')}"
                  f" → {a['q1_io_after'].get('files_opened')} · Q1 bytes {a['q1_io_before'].get('bytes_read')} →"
                  f" {a['q1_io_after'].get('bytes_read')}"]  # fmt: skip
    co = sc["cost"]
    lines += ["", "## Cost model (S3 Standard list prices)",
              f"- storage ${co['storage_usd_month']}/month (this tier) · ${co['storage_usd_month_per_1m_traces']}/month"
              f" per 1M traces · GET ${co['get_usd_per_1m_mixed_queries']} per 1M mixed queries"]  # fmt: skip
    sh, cx = sc["shape"], sc["context"]
    lines += ["", "## Workload shape",
              f"- chat calls/trace p50 {sh['chat_calls_per_trace']['p50']} · chat error rate {sh['chat_error_rate']}"
              f" · call input classes {sh['call_input_class_share']} · traces with mutation {sh['traces_with_mutation']}"
              f" · with fork {sh['traces_with_fork']}",
              "", "## Context",
              f"- tokens p50: raw {cx['tokens']['raw']['p50']:,.0f} · skinny {cx['tokens']['skinny_timeline']['p50']:,.0f}"
              f" · gold {cx['tokens']['gold_minimal']['p50']:,.0f} · fit rate {cx['fit_rate']}",
              "", "## Headroom (baseline vs ideal)", "| axis | metric | baseline | ideal | gap |", "|---|---|---|---|---|"]  # fmt: skip
    for h in sc["headroom"]:
        lines.append(f"| {h['axis']} | {h['metric']} | {h['baseline']} | {h['ideal']} | {h['ratio']} |")
    return "\n".join(lines) + "\n"
