"""Benchmark of a store that holds the whole v3 pool (``trace-bench run-pool``).

Unlike ``runner.run`` the store is loaded once, not rebuilt for every repetition (a load takes 1.5
hours), and the append and concurrency experiments are not run; the scorecard says so. Each
repetition is a fresh process under the memory limit that checks every answer against the oracle:

  accounting   a new connection per query, engine caches and prefetching off: bytes read, read
               calls, files opened. One thread for point queries; scans use all threads.
  warm         one connection: one unmeasured pass, then ``trials`` timed ones. Text search and
               cohorts read tens of GB, so they get ``SCAN_TRIALS`` timed runs, no extra pass, and
               their I/O is counted in the first repetition only.
  prefetch     as accounting, with the engine's own read-ahead on: what a store that reads this way would
               transfer. It varies from run to run. First repetition only, without the scans.
  fresh        a new connection per query; the OS page cache is not dropped, so this is not cold.

Point queries are reported per stratum: one source is 74% of the pool.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths, runner, workload_pool
from trace_db.bench.memory import GB
from trace_db.bench.workload import digest
from trace_db.bench.workload_search import SEARCH_CLASSES

SCHEMA = "trace-bench/pool-scorecard/v1"
HEAVY = ("Q4_text_search", "Q6_cohort")  # and any query marked ``heavy`` (it reads all text)
# One trace, known in advance: single-threaded accounting, exactly repeatable.
POINT = ("Q1_trace_open", "Q2_call_input", "Q5_retry_chain", "Q7_reconstruct", "Q11_window", "Q14_chain")
SCAN_TRIALS = 1  # per repetition; a full-text query takes 1-4 minutes


def _label(q: dict[str, Any]) -> str:
    """Row of the report: the search variant, else the stratum, phrase or aggregate."""
    p = q["params"]
    if q["class"] in SEARCH_CLASSES:
        return str(p["variant"])
    if q["class"] == "Q1_trace_open" and not q["stratum"]:
        return "absent trace"
    return str(q["stratum"] or p.get("phrase") or p.get("variant") or "all")


def _heavy(q: dict[str, Any]) -> bool:
    return q["class"] in HEAVY or bool(q.get("heavy"))


def _answer_zstd(conn: Any, raw: Any) -> int:
    """Compressed size of the answer: the least a store that keeps zstd could read. 0 if it is empty."""
    import zstandard

    data = conn.answer if conn.answer is not None else json.dumps(raw, default=str).encode() if raw else b""
    return len(zstandard.ZstdCompressor(level=3).compress(data)) if data else 0


def _rep(a: dict[str, Any]) -> dict[str, Any]:
    """One repetition; returns the raw samples and the mismatches."""
    from trace_db.bench.adapters import get_adapter

    adapter = get_adapter(a["adapter"], Path(a["store"]))
    queries = json.loads(Path(a["queries"]).read_text())["queries"]
    threads, mem = a["threads"], a["memory_gb"]
    samples: list[dict[str, Any]] = []
    bad: list[dict[str, Any]] = []
    checked = 0

    def check(q: dict[str, Any], raw: Any, mode: str) -> None:
        nonlocal checked
        checked += 1
        if digest(workload_pool.normalize(q["class"], raw)) != q["expected"]["digest"]:
            bad.append({"qid": q["qid"], "mode": mode})

    if a["accounting"]:
        for q in queries:
            if _heavy(q) and a["rep"]:  # their I/O is counted once
                continue
            n = 1 if q["class"] in POINT else threads
            t0 = time.perf_counter()
            conn = adapter.connect(a["tier"], "accounting", n, mem)
            raw = conn.run(q)
            check(q, raw, "accounting")
            samples.append({"qid": q["qid"], "mode": "accounting",
                            "ms": (time.perf_counter() - t0) * 1e3, **(conn.io() or {}),
                            "answer_zstd": _answer_zstd(conn, raw)})  # fmt: skip
            conn.close()
    if a["rep"] == 0 and a["prefetch"]:
        for q in queries:
            if not _heavy(q):
                conn = adapter.connect(a["tier"], "accounting_prefetch", 1 if q["class"] in POINT else threads, mem)
                check(q, conn.run(q), "prefetch")
                samples.append({"qid": q["qid"], "mode": "prefetch", **(conn.io() or {})})
                conn.close()
    conn = adapter.connect(a["tier"], "warm", threads, mem)
    light = [q for q in queries if not _heavy(q)]
    for q in light:
        check(q, conn.run(q), "warm")
    plan = [(t, q) for t in range(a["trials"]) for q in light]
    plan += [(t, q) for t in range(SCAN_TRIALS) for q in queries if _heavy(q)]
    for t, q in plan:
        t0 = time.perf_counter()
        raw = conn.run(q)
        samples.append({"qid": q["qid"], "mode": "warm", "trial": t, "ms": (time.perf_counter() - t0) * 1e3})
        if _heavy(q):
            check(q, raw, "warm")
    conn.close()
    for q in light:
        t0 = time.perf_counter()
        conn = adapter.connect(a["tier"], "cold", threads, mem)
        raw = conn.run(q)
        samples.append({"qid": q["qid"], "mode": "fresh", "ms": (time.perf_counter() - t0) * 1e3})
        conn.close()
        check(q, raw, "fresh")
    return {"samples": samples, "bad": bad, "checked": checked}


def _fidelity(store: Path) -> dict[str, Any]:
    """Every file was rebuilt and compared when it was loaded; check that those files are still there."""
    logged = {}
    for line in (store / "files.jsonl").read_text().splitlines():
        f = json.loads(line)
        logged[f["file"]] = f
    on_disk = {p.relative_to(store).as_posix(): p.stat().st_size for p in store.glob("date=*/*.parquet")}
    changed = sorted(k for k in logged.keys() | on_disk if on_disk.get(k) != logged.get(k, {}).get("bytes"))
    return {"status": "fail" if changed else "pass", "files": len(on_disk), "changed_since_load": changed[:10],
            **{k: sum(f[k] for f in logged.values()) for k in ("traces", "spans", "canonical_bytes", "pool_bytes")},
            "note": "each file was published only after every trace in it rebuilt its canonical digest"}  # fmt: skip


def _mid(xs: list[float], digits: int) -> dict[str, Any]:
    """``runner._dist`` with the midpoint median: its nearest-rank p50 is one of the two middle values,
    which is far from the middle of a small group with unlike members."""
    return {**runner._dist(xs, digits), "p50": round(runner._median(xs), digits)}


def _spread(passes: list[dict[str, int]]) -> float:
    """Largest relative difference of any I/O count between passes."""
    return max((max(v) / min(v) - 1 if min(v) else 0.0) for k in passes[0] if (v := [x[k] for x in passes]))


def summarize(queries: list[dict[str, Any]], reps: list[dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """Per class and label: medians over instances of each instance's median, and I/O.

    Also returns the queries whose I/O counts differ between repetitions."""
    ms: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    io: dict[str, list[dict[str, int]]] = defaultdict(list)
    ahead: dict[str, dict[str, int]] = {}
    answer: dict[str, int] = {}
    for i, r in enumerate(reps):
        for s in r["samples"]:
            if s["mode"] == "accounting":
                io[s["qid"]].append({k: s[k] for k in ("bytes_read", "read_calls", "files_opened")})
                answer[s["qid"]] = s.get("answer_zstd", 0)
            elif s["mode"] == "prefetch":
                ahead[s["qid"]] = s
            else:
                ms[(s["qid"], s["mode"], i)].append(s["ms"])

    def stats(qs: list[dict[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {"instances": len(qs)}
        for mode in ("warm", "fresh"):
            per_rep = []
            for i in range(len(reps)):
                xs = [runner._median(v) for q in qs if (v := ms.get((q["qid"], mode, i)))]
                if xs:
                    per_rep.append(runner._median(xs))
            if per_rep:
                times = ([x for i in range(len(reps)) for x in ms.get((q["qid"], mode, i), [])] for q in qs)
                every = [runner._median(xs) for xs in times if xs]
                out[f"{mode}_ms"] = {**_mid(every, 1), "rep_min": round(min(per_rep), 1),
                                     "rep_max": round(max(per_rep), 1)}  # fmt: skip
        passes = [io[q["qid"]] for q in qs if io.get(q["qid"])]
        for k in ("bytes_read", "read_calls", "files_opened"):
            if passes:
                out[k] = _mid([runner._median([float(x[k]) for x in p]) for p in passes], 0)
        if repeated := [_spread(p) for p in passes if len(p) > 1]:
            out["io_spread"] = {"p50": round(runner._median(repeated), 4), "max": round(max(repeated), 4)}
        if got := [ahead[q["qid"]] for q in qs if q["qid"] in ahead]:
            out["prefetch"] = {k: _mid([float(x[k]) for x in got], 0) for k in ("bytes_read", "read_calls")}
        sized = [q["qid"] for q in qs if answer.get(q["qid"])]
        if sized:
            out["answer_zstd"] = _mid([float(answer[k]) for k in sized], 0)
            out["read_per_answer"] = _mid([io[k][0]["bytes_read"] / answer[k] for k in sized], 1)
        out["result_bytes"] = _mid([float(q["expected"]["result_bytes"]) for q in qs], 0)
        out["result_rows"] = _mid([float(q["expected"]["size"]) for q in qs], 0)
        return out

    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for q in queries:
        groups[q["class"]][_label(q)].append(q)
    report = {c: {"all": stats([q for qs in g.values() for q in qs]), "by": {k: stats(qs) for k, qs in g.items()}}
              for c, g in sorted(groups.items(), key=lambda x: int(x[0][1:].split("_")[0]))}  # fmt: skip
    return report, sorted(k for k, v in io.items() if any(x != v[0] for x in v))


def run(adapter: str = "parquet_pool", store: Path | None = None, queries: Path | None = None,
        out_root: Path | None = None, repeats: int = 3, trials: int = 5, max_gb: float = 16.0,
        min_free_gb: float = 8.0, threads: int | None = None, memory_gb: float | None = None) -> Path:  # fmt: skip
    from trace_db.bench.adapters import get_adapter, parquet_pool

    tier = workload_pool.TIER
    ad = get_adapter(adapter, store)
    store = ad.store(tier)
    qfile = queries or workload_pool.workload_dir() / "queries.json"
    threads, memory_gb = threads or parquet_pool.THREADS, memory_gb or parquet_pool.MEMORY_GB
    fidelity = ad.fidelity(tier) if hasattr(ad, "fidelity") else _fidelity(store)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = (out_root or paths.RUNS / tier / adapter) / f"{stamp}_{paths.EXPERIMENT}"
    out.mkdir(parents=True)
    git = runner._git()
    limits = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=1)
    reps: list[dict[str, Any]] = []
    peaks = []
    for i in range(repeats):
        payload = {"adapter": adapter, "store": str(store), "tier": tier, "queries": str(qfile), "threads": threads,
                   "memory_gb": memory_gb, "trials": trials, "accounting": i < 2 and getattr(ad, "counts_io", True),
                   "prefetch": not hasattr(ad, "counts_io"), "rep": i}  # fmt: skip
        job = guarded.Job(f"rep-{i + 1:02d}", payload, int(min(memory_gb + 1.5, max_gb * 0.8) * GB))
        (r,) = guarded.run(_rep, [job], limits)
        if r.status != "ok":
            raise RuntimeError(f"{r.id} {r.status} after {r.seconds:.0f} s, peak {r.peak / GB:.1f} GB: {r.value}")
        (out / f"{r.id}.json").write_text(json.dumps(r.value))
        reps.append(r.value)
        peaks.append(r.peak)
        print(f"{r.id}: {r.seconds / 60:.1f} min, peak {r.peak / GB:.1f} GB, {r.value['checked']} answers checked, "
              f"{len(r.value['bad'])} wrong", flush=True)  # fmt: skip
    qs = json.loads(Path(qfile).read_text())
    report, varying = summarize(qs["queries"], reps)
    fp = ad.footprint(tier)
    bad = [b for r in reps for b in r["bad"]]
    points = [q for q in qs["queries"] if q["class"] in POINT]
    varying_points = sorted({q["qid"] for q in points} & set(varying))
    sc = {
        "schema": SCHEMA,
        "adapter": adapter,
        "description": ad.description,
        "tier": tier,
        "run_id": out.name,
        "gates": {
            "fidelity": fidelity,
            "parity": {"status": "fail" if bad else "pass", "answers_checked": sum(r["checked"] for r in reps),
                       "instances": len(qs["queries"]), "wrong": len(bad), "examples": bad[:10]},
            "io_determinism": {"status": "fail" if varying_points else "pass" if repeats > 1 else "not_tested",
                               "varying_point_queries": varying_points[:10],
                               "varying_scans": [k for k in varying if k not in varying_points],
                               "note": "answers never vary. Queries with one pushed-down condition repeat exactly. "
                               "With two or more, DuckDB reads a varying amount even on one thread; see io_spread"},
            "append": {"status": "not_tested"},
            "concurrency": {"status": "not_tested"},
        },
        "footprint": {"store_bytes": fp["total_bytes"], "otlp_zstd_bytes": fidelity["pool_bytes"],
                      "ratio_vs_otlp_zstd": round(fp["total_bytes"] / fidelity["pool_bytes"], 4),
                      "by_column": fp.get("by_column")},
        "queries": report,
        "manifest": {"queries_sha256": hashlib.sha256(Path(qfile).read_bytes()).hexdigest(),
                     "pool": qs["pool"], "seed": qs["seed"], "repeats": repeats, "trials": trials,
                     "scan_trials": SCAN_TRIALS, "threads": threads, "engine_memory_gb": memory_gb,
                     "max_gb": max_gb, "peak_bytes": peaks, "engine": ad.settings(), "git": git,
                     "hardware": runner._hardware(), "environment": runner._env_lock()},
    }  # fmt: skip
    sc["valid"] = all(sc["gates"][g]["status"] == "pass" for g in ("fidelity", "parity"))
    (out / "scorecard.json").write_text(json.dumps(sc, indent=1))
    (out / "summary.md").write_text(render(sc))
    print(render(sc))
    return out


def rescore(out: Path, queries: Path | None = None) -> Path:
    """Recompute the statistics of a finished run from its saved samples; gates and manifest are kept."""
    sc = json.loads((out / "scorecard.json").read_text())
    raw = (queries or workload_pool.workload_dir() / "queries.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != sc["manifest"]["queries_sha256"]:
        raise ValueError("the workload changed since this run")
    reps = [json.loads(p.read_text()) for p in sorted(out.glob("rep-*.json"))]
    sc["queries"], _ = summarize(json.loads(raw)["queries"], reps)
    sc["rescored_by"] = runner._git()
    (out / "scorecard.json").write_text(json.dumps(sc, indent=1))
    (out / "summary.md").write_text(render(sc))
    return out


def _size(b: float) -> str:
    return f"{b / 1e9:,.1f} GB" if b >= 1e9 else f"{b / 1e6:,.1f} MB" if b >= 1e6 else f"{b / 1e3:,.1f} kB"


def render(sc: dict[str, Any]) -> str:
    f, g, m = sc["footprint"], sc["gates"], sc["manifest"]
    lines = [
        f"# {sc['adapter']} on the full v3 pool · {sc['run_id']}",
        "",
        f"valid: **{sc['valid']}** · " + " · ".join(f"{k} {v['status']}" for k, v in g.items()),
        f"- {g['fidelity']['traces']:,} traces, {g['fidelity']['spans']:,} spans, {g['fidelity']['files']:,} files",
        f"- store {_size(f['store_bytes'])}, OTLP+zstd {_size(f['otlp_zstd_bytes'])}, "
        f"ratio **{f['ratio_vs_otlp_zstd']}**",
        f"- {g['parity']['instances']} queries, {g['parity']['answers_checked']} answers checked, "
        f"{g['parity']['wrong']} wrong; {m['repeats']} repetitions, {m['threads']} threads, "
        f"engine memory {m['engine_memory_gb']:g} GB",
        "",
        "Times are ms: median over instances of each instance's median; range = that median per repetition.",
        "I/O spread: largest relative difference between two accounting passes of one query.",
        "",
        "| query | group | n | warm p50 (range) | warm max | fresh p50 | bytes read p50 | read calls p50 "
        "| I/O spread | files p50 | result p50 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c, r in sc["queries"].items():
        for k, s in ([("**all**", r["all"])] if len(r["by"]) > 1 and c not in HEAVY else []) + list(r["by"].items()):
            w, fr = s.get("warm_ms", {}), s.get("fresh_ms", {})
            span = f"{w.get('rep_min', '–')}–{w.get('rep_max', '–')}"
            spread = f"{100 * s['io_spread']['max']:.1f}%" if "io_spread" in s else "–"
            lines.append(
                f"| {c} | {k} | {s['instances']} | {w.get('p50', '–')} ({span})"
                f" | {w.get('max', '–')} | {fr.get('p50', '–')} | {_size(s.get('bytes_read', {}).get('p50', 0))}"
                f" | {s.get('read_calls', {}).get('p50', '–')} | {spread} | {s.get('files_opened', {}).get('p50', '–')}"
                f" | {_size(s['result_bytes']['p50'])} |"
            )
    return "\n".join(lines) + "\n"
