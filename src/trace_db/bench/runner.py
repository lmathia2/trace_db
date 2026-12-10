"""Benchmark runner: gates, footprint, ingest, query timing/IO, context -> scorecard.

Scorecard sections (schema ``trace-bench/scorecard/v1``):
  gates      fidelity + parity must pass or the run is invalid; others are reported
  footprint  retained bytes vs the B0 OTLP-zstd floor, by category
  ingest     throughput and resources of the adapter's build from the corpus
  queries    per class: warm/cold latency, deterministic IO (bytes, read calls, files)
  context    size of the raw-trace LLM context the baseline would hand a model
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

from trace_db.bench import corpus, paths, workload
from trace_db.bench.adapters import get_adapter

SCORECARD_SCHEMA = "trace-bench/scorecard/v1"
TOKEN_EST = "utf8_bytes/4 (estimate; swap for a pinned tokenizer)"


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
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), digits), "p50": round(_pct(xs, 0.5), digits),
            "p95": round(_pct(xs, 0.95), digits), "max": round(max(xs), digits)}  # fmt: skip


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


def _check(qs: dict[str, Any], q: dict[str, Any], raw: Any, expected: dict[str, Any], bad: dict[str, str]) -> None:
    d = workload.digest(workload.normalize(q["class"], raw))
    if d != expected[q["qid"]]["digest"]:
        bad[q["qid"]] = d


def run(adapter_name: str, tier: str, *, trials: int = 3, threads: int = 8, fidelity: bool = True,
        classes: list[str] | None = None) -> Path:  # fmt: skip
    adapter = get_adapter(adapter_name)
    manifest = corpus.load_manifest(tier)
    queries, expected = workload.load(tier)
    if classes:
        queries = [q for q in queries if q["class"] in classes]
    tot = manifest["totals"]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = paths.RUNS / tier / adapter_name / stamp
    out_dir.mkdir(parents=True)
    log = print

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
    for q in queries:
        conn = adapter.connect(tier, "accounting", threads)
        raw = conn.run(q)
        counters = conn.io() or {}
        conn.close()
        _check({}, q, raw, expected, bad)
        for k, v in counters.items():
            io[q["class"]][k].append(v)
        samples.append({"qid": q["qid"], "class": q["class"], "mode": "accounting", **counters})

    log(f"[queries] warm pass: 1 warmup + {trials} trials on one connection ...")
    warm: dict[str, list[float]] = defaultdict(list)
    conn = adapter.connect(tier, "warm", threads)
    for q in queries:
        _check({}, q, conn.run(q), expected, bad)
    for trial in range(trials):
        for q in queries:
            t0 = time.perf_counter()
            conn.run(q)
            ms = (time.perf_counter() - t0) * 1e3
            warm[q["class"]].append(ms)
            samples.append(
                {
                    "qid": q["qid"],
                    "class": q["class"],
                    "mode": "warm",
                    "trial": trial,
                    "ms": round(ms, 3),
                }
            )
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

    gates["parity"] = {"status": "pass" if not bad else "fail", "instances": len(queries), "mismatched": len(bad),
                       "examples": sorted(bad)[:10]}  # fmt: skip
    gates["durability"] = {
        "status": "not_tested",
        "note": "batch build; publish/crash fixtures not yet implemented",
    }
    gates["access"] = {"status": "not_tested", "note": "scoped access fixtures not yet implemented"}

    qreport: dict[str, Any] = {}
    for c in workload.QUERY_CLASSES:
        if c not in by_class:
            continue
        sizes = [expected[q["qid"]]["size"] for q in by_class[c]]
        qreport[c] = {
            "instances": len(by_class[c]),
            "result_size": _dist([float(s) for s in sizes], 1),
            "warm_ms": _dist(warm[c]),
            "cold_ms": _dist(cold[c]),
            "io": {k: _dist(v, 1) for k, v in io[c].items()},
        }

    # ---------------- context (baseline: hand the model the raw trace)
    tok = [t["canonical_bytes"] / 4 for t in manifest["traces"]]
    context = {
        "representation": "raw canonical OTLP/JSON of the whole trace",
        "tokenizer": TOKEN_EST,
        "tokens_per_trace": _dist(tok, 0),
        "share_over_128k": round(sum(x > 128_000 for x in tok) / len(tok), 4),
        "share_over_1m": round(sum(x > 1_000_000 for x in tok) / len(tok), 4),
        "decisive_evidence_recall": "1.0 by construction (everything included); budgeted variants come later",
    }

    qfile = paths.workload_dir(tier) / "queries.json"
    scorecard = {
        "schema": SCORECARD_SCHEMA,
        "adapter": adapter_name,
        "description": adapter.description,
        "tier": tier,
        "run_id": stamp,
        "valid": gates["fidelity"]["status"] in ("pass", "skipped") and gates["parity"]["status"] == "pass",
        "gates": gates,
        "footprint": footprint,
        "ingest": ingest_stats,
        "queries": qreport,
        "context": context,
        "manifest": {
            "corpus": {
                "source": manifest["source"],
                "seed": manifest["seed"],
                "totals": tot,
                "eligible_by_benchmark": manifest["selection"]["eligible_by_benchmark"],
            },  # fmt: skip
            "workload": {
                "queries_sha256": hashlib.sha256(qfile.read_bytes()).hexdigest(),
                "instances": len(queries),
            },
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
    latest = paths.RUNS / tier / adapter_name / "latest"
    latest.unlink(missing_ok=True)
    latest.symlink_to(stamp)
    log(render(scorecard))
    log(f"\nwrote {out_dir}")
    return out_dir


def _mb(b: float) -> str:
    return f"{b / 1e6:,.1f} MB"


def render(sc: dict[str, Any]) -> str:
    fp, ing = sc["footprint"], sc["ingest"]
    g = sc["gates"]
    lines = [
        f"# {sc['adapter']} · tier {sc['tier']} · {sc['run_id']}",
        "",
        f"valid: **{sc['valid']}** · fidelity {g['fidelity']['status']} · parity {g['parity']['status']}"
        f" ({g['parity']['mismatched']}/{g['parity']['instances']} mismatched)",
        "",
        "## Footprint",
        f"- store {_mb(fp['store_bytes'])} · OTLP+zstd floor {_mb(fp['otlp_zstd_bytes'])}"
        f" · canonical OTLP {_mb(fp['canonical_otlp_bytes'])}",
        f"- ratio vs OTLP+zstd **{fp['ratio_vs_otlp_zstd']}** · {fp['bytes_per_span']:,} B/span",
        "- by category: " + ", ".join(f"{k} {_mb(v)}" for k, v in fp["by_category"].items()),
        "",
        "## Ingest",
        f"- {ing.get('wall_s')} s wall · {ing.get('spans_per_s')} spans/s · {ing.get('canonical_mb_per_s')} MB/s"
        f" canonical · peak RSS {ing.get('peak_rss_mb')} MB",
        "",
        "## Queries",
        "| class | n | warm p50 / p95 ms | cold p50 / p95 ms | bytes read p50 / p95 | read calls p50 | files p50 |",
        "|---|---|---|---|---|---|---|",
    ]
    for c, r in sc["queries"].items():
        io = r["io"]
        br = io.get("bytes_read", {})
        lines.append(
            f"| {c} | {r['instances']} | {r['warm_ms'].get('p50')} / {r['warm_ms'].get('p95')}"
            f" | {r['cold_ms'].get('p50')} / {r['cold_ms'].get('p95')}"
            f" | {_mb(br.get('p50', 0))} / {_mb(br.get('p95', 0))}"
            f" | {io.get('read_calls', {}).get('p50')} | {io.get('files_opened', {}).get('p50')} |"
        )
    cx = sc["context"]["tokens_per_trace"]
    lines += [
        "",
        "## Raw-trace LLM context (est. tokens)",
        f"- p50 {cx['p50']:,.0f} · p95 {cx['p95']:,.0f} · max {cx['max']:,.0f}"
        f" · over 128K: {sc['context']['share_over_128k']:.1%} · over 1M: {sc['context']['share_over_1m']:.1%}",
    ]
    return "\n".join(lines) + "\n"
