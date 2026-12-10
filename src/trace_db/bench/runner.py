"""Benchmark runner: gates, footprint, ingest, queries, load, cost, headroom -> scorecard.

A run is ``repeats`` independent repetitions (default 5). Each repetition rebuilds the
store from the corpus (fresh ingest) and measures everything. The top-level scorecard is
the per-leaf **median** across repetitions, with min/max/CV for every metric that varied
under ``repeats.spread``. Metrics that must be deterministic (footprint, I/O counts, read
amplification, cost) are checked to be identical across repetitions (gate
``determinism``). Each repetition's own scorecard and samples are kept under ``rep-NN/``.

Scorecard sections (schema ``trace-bench/scorecard/v3``):
  gates      fidelity, parity (single, concurrent, after append), visibility must pass
  footprint  retained bytes vs the B0 OTLP-zstd floor and the dedup ceilings
  ingest     throughput and resources of the adapter's bulk build
  queries    per class: warm / fresh-connection latency, CPU per query,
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

from trace_db.bench import analysis, corpus, loadtest, lock, paths, workload
from trace_db.bench.adapters import get_adapter

SCORECARD_SCHEMA = "trace-bench/scorecard/v3"
REPEATS = 5
TRIALS = 10
THREADS = 8
# Percentiles are reported only with enough observations to mean anything.
MIN_N_P95 = 20
MIN_N_P99 = 1000
# Scorecard paths (dotted, '*' = any key) that must not vary across repetitions.
DETERMINISTIC = (
    "footprint.*", "ingest.counts.*", "queries.*.instances", "queries.*.result_size.*", "queries.*.result_bytes.*",
    "queries.*.io.*", "queries.*.read_amplification.*", "queries.*.read_amplification_vs_zstd.*",
    "queries.*.store_fraction_read.*", "cost.*", "append.files_before", "append.files_after",
    "fidelity.store.traces", "fidelity.store.exact", "fidelity.store.mismatched", "fidelity.source.*",
    "fidelity.after_append.mismatched",
    "append.q1_io_before.*", "append.q1_io_after.*", "append.io_after_append_by_class.*",
)  # fmt: skip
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
    """Distribution summary; p95 only with >= MIN_N_P95 and p99 with >= MIN_N_P99 observations."""
    if not xs:
        return {"n": 0}
    out = {"n": len(xs), "mean": round(sum(xs) / len(xs), digits), "p50": round(_pct(xs, 0.5), digits),
           "max": round(max(xs), digits)}  # fmt: skip
    if len(xs) >= MIN_N_P95:
        out["p95"] = round(_pct(xs, 0.95), digits)
    if len(xs) >= MIN_N_P99:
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


def _storage(path: Path) -> dict[str, Any]:
    """Filesystem and device backing ``path`` (stores live here)."""
    out: dict[str, Any] = {}
    try:
        df = subprocess.run(["df", "-P", str(path)], capture_output=True, text=True).stdout.splitlines()[-1].split()
        out["device"], out["mount"] = df[0], df[-1]
        for line in subprocess.run(["mount"], capture_output=True, text=True).stdout.splitlines():
            if line.startswith(df[0] + " on " + df[-1]):
                out["fs"] = line.split("(", 1)[1].split(",", 1)[0]
        if sys.platform == "darwin":
            info = subprocess.run(["diskutil", "info", df[0]], capture_output=True, text=True).stdout
            for line in info.splitlines():
                k, _, v = line.strip().partition(":")
                if k in ("Solid State", "Device / Media Name", "Protocol", "File System Personality"):
                    out[k.lower().replace(" / ", "_").replace(" ", "_")] = v.strip()
    except (OSError, IndexError):
        pass
    return out


def _env_lock() -> dict[str, Any]:
    p = paths.ROOT / "uv.lock"
    return {"uv_lock_sha256": hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None}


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


def _diff_classes(adapter: Any, tier: str, manifest: dict[str, Any], mism: list[str],
                  limit: int = 50) -> dict[str, int]:  # fmt: skip
    """Classify up to ``limit`` fidelity mismatches with a structural OTLP diff."""
    from trace_db.otlp import diff

    if not mism or not hasattr(adapter, "reconstruct_doc"):
        return {}
    by_id = {t["trace_id"]: t for t in manifest["traces"]}
    cdir = paths.corpus_dir(tier)
    classes: dict[str, int] = defaultdict(int)
    for tid in mism[:limit]:
        got = adapter.reconstruct_doc(tier, tid)
        for k, v in (diff(corpus.read_trace(cdir, by_id[tid]), got) if got else {"trace.missing": 1}).items():
            classes[k] += v
    return dict(classes)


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


def run(adapter_name: str, tier: str, *, repeats: int = REPEATS, trials: int = TRIALS, threads: int = THREADS,
        fidelity: bool = True, classes: list[str] | None = None, mixed: bool = True, append: bool = True,
        reingest: bool = True, require_clean: bool = False) -> Path:  # fmt: skip
    """Run ``repeats`` independent repetitions (fresh ingest each) and write the aggregate scorecard."""
    if require_clean and _git().get("dirty_src", True):
        raise SystemExit("refusing to run: uncommitted changes under src/ (results must map to a commit)")
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_{paths.EXPERIMENT}"
    out_dir = paths.RUNS / tier / adapter_name / run_id
    out_dir.mkdir(parents=True)
    analysis_ = analysis.load(tier)
    if analysis_ is None or analysis_.get("schema") != analysis.SCHEMA:
        print("[analysis] computing corpus characterization / shape / dedup / context ...")
        analysis_ = analysis.analyze(tier)
    reps: list[dict[str, Any]] = []
    for i in range(repeats):
        print(f"\n===== repetition {i + 1}/{repeats} =====")
        if reingest or i > 0 or not (paths.store_dir(tier, adapter_name) / "_ingest.json").exists():
            print("[ingest] rebuilding the store from the corpus ...")
            ingest(adapter_name, tier)
        rep_dir = out_dir / f"rep-{i + 1:02d}"
        rep_dir.mkdir()
        sc = _run_once(adapter_name, tier, rep_dir, analysis_, trials=trials, threads=threads, fidelity=fidelity,
                       classes=classes, mixed=mixed, append=append)  # fmt: skip
        sc["run_id"] = f"{run_id}/rep-{i + 1:02d}"
        (rep_dir / "scorecard.json").write_text(json.dumps(sc, indent=1))
        reps.append(sc)
    scorecard = aggregate(reps)
    scorecard["run_id"] = run_id
    inputs = lock.check(tier, shards=bool(lock.load()["shards"]) and paths.RAW_EXGENTIC.exists())
    scorecard["gates"]["inputs_locked"] = inputs
    if inputs["status"] == "fail":
        scorecard["valid"] = False
    scorecard["manifest"]["lock"] = lock.load()["tiers"].get(tier)
    scorecard["manifest"]["repeats"] = repeats
    scorecard["manifest"]["command"] = " ".join(["trace-bench", *sys.argv[1:]]) if sys.argv[0].endswith(
        "trace-bench") else None  # fmt: skip
    (out_dir / "scorecard.json").write_text(json.dumps(scorecard, indent=1))
    (out_dir / "summary.md").write_text(render(scorecard))
    latest = paths.RUNS / tier / adapter_name / f"latest_{paths.EXPERIMENT}"
    latest.unlink(missing_ok=True)
    latest.symlink_to(out_dir.name)
    print(render(scorecard))
    print(f"\nwrote {out_dir}")
    return out_dir


# --------------------------------------------------------------------------- aggregate


def _num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _merge(vals: list[Any], path: str, spread: dict[str, Any]) -> Any:
    """Per-leaf median across repetitions; record min/max/CV of leaves that vary."""
    first = vals[0]
    if isinstance(first, dict):
        keys = [k for k in first if all(isinstance(v, dict) and k in v for v in vals)]
        return {k: _merge([v[k] for v in vals], f"{path}.{k}" if path else k, spread) for k in keys}
    if isinstance(first, list) and all(isinstance(v, list) and len(v) == len(first) for v in vals):
        return [_merge([v[i] for v in vals], f"{path}[{i}]", spread) for i in range(len(first))]
    if _num(first) and all(_num(v) for v in vals):
        xs = [float(v) for v in vals]
        med = _median(xs)
        lo, hi = min(xs), max(xs)
        if hi != lo:
            mean = sum(xs) / len(xs)
            sd = (sum((x - mean) ** 2 for x in xs) / max(1, len(xs) - 1)) ** 0.5
            spread[path] = {"median": round(med, 4), "min": lo, "max": hi, "cv": round(sd / mean, 4) if mean else None}
        return round(med, 4) if isinstance(med, float) and not med.is_integer() else (int(med) if all(
            isinstance(v, int) for v in vals) else med)  # fmt: skip
    return first


def _matches(path: str, pattern: str) -> bool:
    import re

    rx = "^" + re.escape(pattern).replace(r"\*", r"[^.\[]+(\[\d+\])?") + r"(\..*|\[\d+\].*)?$"
    return re.match(rx, path) is not None


def aggregate(reps: list[dict[str, Any]]) -> dict[str, Any]:
    spread: dict[str, Any] = {}
    sc: dict[str, Any] = _merge(reps, "", spread)
    nondet = sorted(p for p in spread if any(_matches(p, pat) for pat in DETERMINISTIC))
    gates = sc["gates"]
    for g in gates:
        statuses = {r["gates"][g]["status"] for r in reps if g in r["gates"]}
        gates[g]["status"] = "fail" if "fail" in statuses else next(iter(statuses))
        gates[g]["per_repeat"] = [r["gates"].get(g, {}).get("status") for r in reps]
    gates["determinism"] = {"status": "pass" if not nondet else "fail", "repeats": len(reps),
                            "varying_deterministic_metrics": nondet[:20]}  # fmt: skip
    sc["valid"] = all(r["valid"] for r in reps) and not nondet
    sc["repeats"] = {"n": len(reps), "run_ids": [r["run_id"] for r in reps], "spread": spread,
                     "note": "top-level values are per-leaf medians across repetitions; spread lists every "
                             "metric that varied (min, max, coefficient of variation)"}  # fmt: skip
    return sc


def _run_once(adapter_name: str, tier: str, out_dir: Path, analysis_: dict[str, Any], *, trials: int, threads: int,
              fidelity: bool, classes: list[str] | None, mixed: bool, append: bool) -> dict[str, Any]:  # fmt: skip
    adapter = get_adapter(adapter_name)
    manifest = corpus.load_manifest(tier)
    queries, expected = workload.load(tier)
    if classes:
        queries = [q for q in queries if q["class"] in classes]
    tot = manifest["totals"]
    stamp = out_dir.name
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
        wall = time.perf_counter() - t0
        mism = sorted(t for t in want if got.get(t) != want[t])
        extra = sorted(set(got) - set(want))
        store_fid = {
            "status": "pass" if not mism and not extra else "fail", "traces": len(want),
            "exact": len(want) - len(mism), "exact_rate": round((len(want) - len(mism)) / max(1, len(want)), 6),
            "mismatched": len(mism), "missing": sum(1 for t in mism if t not in got), "extra": len(extra),
            "mismatch_classes": _diff_classes(adapter, tier, manifest, mism),
            "examples": (mism + extra)[:5], "wall_s": round(wall, 2),
            "traces_per_s": round(len(got) / wall, 1), "canonical_mb_per_s": round(tot["canonical_bytes"] / wall / 1e6, 1),
        }  # fmt: skip
    else:
        store_fid = {"status": "skipped"}
    gates["fidelity"] = {k: store_fid[k] for k in ("status", "traces", "mismatched") if k in store_fid}
    gates["source_fidelity"] = {"status": manifest.get("source_fidelity", {}).get("status", "not_recorded")}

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
    amp_z: dict[str, list[float]] = defaultdict(list)
    frac: dict[str, list[float]] = defaultdict(list)
    store_bytes = adapter.footprint(tier)["total_bytes"]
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
        rz = expected[q["qid"]].get("result_zstd_bytes", 0)
        if rz > 0 and counters.get("bytes_read"):
            amp_z[q["class"]].append(counters["bytes_read"] / rz)
        if counters.get("bytes_read") is not None:
            frac[q["class"]].append(counters["bytes_read"] / max(1, store_bytes))
        samples.append({"qid": q["qid"], "class": q["class"], "mode": "accounting", "result_bytes": rb, **counters})

    log("[queries] engine-default I/O pass (prefetching on; not deterministic, reported with spread) ...")
    io_pf: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    amp_pf: dict[str, list[float]] = defaultdict(list)
    for q in queries:
        conn = adapter.connect(tier, "accounting_prefetch", threads)
        _check(q, conn.run(q), expected, bad)
        counters = conn.io() or {}
        conn.close()
        for k, v in counters.items():
            io_pf[q["class"]][k].append(v)
        rz = expected[q["qid"]].get("result_zstd_bytes", 0)
        if rz > 0 and counters.get("bytes_read"):
            amp_pf[q["class"]].append(counters["bytes_read"] / rz)
        samples.append({"qid": q["qid"], "class": q["class"], "mode": "accounting_prefetch", **counters})

    log(f"[queries] warm pass: 1 warmup + {trials} trials on one connection ...")
    warm: dict[str, list[float]] = defaultdict(list)
    warm_by_q: dict[str, list[float]] = defaultdict(list)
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
            warm_by_q[q["qid"]].append(ms)
            cpu[q["class"]].append(cpu_ms)
            samples.append({"qid": q["qid"], "class": q["class"], "mode": "warm", "trial": trial,
                            "ms": round(ms, 3), "cpu_ms": round(cpu_ms, 3)})  # fmt: skip
    conn.close()

    log("[queries] fresh-connection pass: new engine instance per query (OS page cache NOT dropped) ...")
    cold: dict[str, list[float]] = defaultdict(list)
    for q in queries:
        conn = adapter.connect(tier, "cold", threads)
        t0 = time.perf_counter()
        conn.run(q)
        ms = (time.perf_counter() - t0) * 1e3
        conn.close()
        cold[q["class"]].append(ms)
        samples.append({"qid": q["qid"], "class": q["class"], "mode": "fresh_conn", "ms": round(ms, 3)})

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
            # percentiles across instances of each instance's median over trials (n = instances, so a
            # class with few instances gets no p95: repeated trials are not independent samples)
            "warm_ms": _dist([_median(warm_by_q[q["qid"]]) for q in by_class[c] if warm_by_q[q["qid"]]]),
            "warm_ms_trial_spread": _dist(
                [max(v) / min(v) for q in by_class[c] if (v := warm_by_q[q["qid"]]) and min(v) > 0], 2
            ),
            "fresh_conn_ms": _dist(cold[c]),
            "cpu_ms_per_query": _dist(cpu[c]),
            "io": {k: _dist(v, 1) for k, v in io[c].items()},
            "read_amplification": _dist(amp[c], 1),
            "read_amplification_vs_zstd": _dist(amp_z[c], 1),
            "store_fraction_read": _dist(frac[c], 4),
            "io_engine_default": {k: _dist(v, 1) for k, v in io_pf[c].items()},
            "read_amplification_vs_zstd_engine_default": _dist(amp_pf[c], 1),
        }

    # ---------------- load experiments
    mixed_report: dict[str, Any] = {"status": "skipped"}
    if mixed:
        log(f"[mixed] closed-loop concurrency {loadtest.LEVELS} (until SLO breach) x {loadtest.OPS_PER_LEVEL} ops ...")
        mixed_report = loadtest.mixed(
            adapter, tier, queries, expected, threads=threads, levels=loadtest.LEVELS, ops=loadtest.OPS_PER_LEVEL
        )
        il = mixed_report["io_during_load"]
        best = max(mixed_report["levels"].values(), key=lambda v: v["qps"])
        mixed_report["io_density"] = {
            "bytes_per_op_under_load": il["bytes_per_op"],
            "fs_mb_per_s_at_peak_workers": il["measured_mb_per_s"],
            "fs_reads_per_s_per_gb_stored": round(il["bytes_read"] / il["wall_s"] / max(1, fp["total_bytes"]), 3),
            "peak_qps": best["qps"],
            "cpu_utilization_at_peak": best["cpu_utilization"],
            "note": "measured: filesystem bytes during a counted pass at the peak worker count, engine caches on",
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
            "ops": mixed_report["ops_total"], "mismatched": mixed_report["parity_mismatches"],
        }  # fmt: skip
    if append:
        pa_ = append_report["parity_after_append"]
        gates["parity_after_append"] = {"status": "pass" if pa_["mismatched"] == 0 else "fail", **pa_}
        fa = append_report["fidelity_after_append"]
        gates["fidelity_after_append"] = {"status": "pass" if fa["mismatched"] == 0 else "fail", **fa}
        gates["visibility"] = {
            "status": "pass" if append_report["not_visible_within_timeout"] == 0 else "fail",
            "batches": len(append_report["batches"]),
            "not_visible_within_timeout": append_report["not_visible_within_timeout"],
        }
    gates["durability"] = {"status": "not_tested", "note": "crash/partial-publish fixtures not yet implemented"}
    gates["access"] = {"status": "not_tested", "note": "scoped access fixtures not yet implemented"}

    cost = _cost(fp["total_bytes"], tot["traces"], io, loadtest.MIX)
    qfile = paths.workload_dir(tier) / "queries.json"
    required = ("fidelity", "source_fidelity", "parity", "parity_under_concurrency", "parity_after_append",
                "fidelity_after_append", "visibility")  # fmt: skip
    scorecard = {
        "schema": SCORECARD_SCHEMA,
        "adapter": adapter_name,
        "description": adapter.description,
        "experiment": paths.EXPERIMENT,
        "tier": tier,
        "run_id": stamp,
        # valid only if every required gate passed; skipped or not-applicable gates make a run partial
        "valid": all(gates.get(g, {}).get("status") in ("pass", "not_applicable") for g in required)
        and (append and mixed and fidelity),
        "gates": gates,
        "fidelity": {
            "source": manifest.get("source_fidelity", {"status": "not_recorded"}),
            "store": store_fid,
            "after_append": append_report.get("fidelity_after_append", {"status": "skipped"}),
            "point_reconstruct": "see queries.Q7_reconstruct (lossless single-trace reconstruction: parity, I/O, latency)",
        },
        "footprint": footprint,
        "ingest": ingest_stats,
        "queries": qreport,
        "mixed": mixed_report,
        "append": append_report,
        "cost": cost,
        "corpus": analysis_.get("corpus"),
        "token_calibration": analysis_.get("token_calibration"),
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
                "fresh_conn": "new in-process DuckDB instance per query; OS page cache NOT dropped (not a cold read)",
                "accounting": "new instance per query, 1 thread, external file cache off, parquet prefetching "
                "off (demand reads; deterministic), reads via counting fsspec layer",
                "accounting_prefetch": "as accounting, but DuckDB's default parquet prefetching on "
                "(fewer, larger reads; varies run to run)",
            },
            "python": sys.version.split()[0],
            "hardware": _hardware(),
            "storage": _storage(paths.store_dir(tier, adapter_name)),
            "environment": _env_lock(),
            "git": _git(),
        },
    }
    with open(out_dir / "samples.jsonl", "w") as fh:
        for s in samples:
            fh.write(json.dumps(s) + "\n")
    return scorecard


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
        "| class | n | warm p50/p95/p99 ms | fresh-conn p50/p95 | CPU ms p50 | bytes read p50/p95 | read amp p50 "
        "| read calls p50 | files p50 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c, r in sc["queries"].items():
        io, w = r["io"], r["warm_ms"]
        br = io.get("bytes_read", {})
        lines.append(
            f"| {c} | {r['instances']} | {_g(w, 'p50')} / {_g(w, 'p95')} / {_g(w, 'p99')}"
            f" | {_g(r['fresh_conn_ms'], 'p50')} / {_g(r['fresh_conn_ms'], 'p95')} | {_g(r['cpu_ms_per_query'], 'p50')}"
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
