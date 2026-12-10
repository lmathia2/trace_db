"""Load experiments: concurrent mixed workload, and small-batch append + freshness.

mixed    closed-loop: N worker threads, each with its own cursor on one warm database,
         drain a seeded task list drawn from the frozen query instances in a fixed mix.
         Reports achieved QPS and service-latency percentiles per concurrency level,
         the highest QPS whose overall p95 meets the SLO, and parity of every result.

append   build the store without a held-out set of traces, then commit them in small
         batches through the adapter's append path. An independent reader *process*
         polls for each batch with fresh connections to measure commit-to-visible time.
         Afterwards the full frozen workload must still match the oracle (the store now
         holds every trace again), and IO is compared with the compacted store to price
         the fragmentation the append path leaves behind.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import random
import resource
import shutil
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from trace_db.bench import corpus, paths, workload
from trace_db.bench.adapters import get_adapter

MIX = {"Q1_trace_open": 0.70, "Q3_filter": 0.15, "Q4_text_search": 0.10, "Q6_cohort": 0.05}
# Worker counts double from 1 until the SLO is breached (so max-QPS-at-SLO is not censored by the
# sweep's top level), capped at MAX_WORKERS.
MAX_WORKERS = 64
LEVELS = tuple(2**i for i in range(MAX_WORKERS.bit_length()))
SLO_P95_MS = 50.0
OPS_PER_LEVEL = 1000
APPEND_HELD_OUT = 100
APPEND_BATCH = 10
POLL_S = 0.005
VISIBLE_TIMEOUT_S = 30.0


def _pct(xs: list[float], p: float) -> float:
    s = sorted(xs)
    return s[max(0, min(len(s) - 1, int(-(-p * len(s) // 1)) - 1))] if s else float("nan")


def _lat(xs: list[float]) -> dict[str, Any]:
    if not xs:
        return {"n": 0}
    out = {"n": len(xs), "p50": round(_pct(xs, 0.5), 3), "max": round(max(xs), 3)}
    if len(xs) >= 20:  # same floors as runner.MIN_N_P95 / MIN_N_P99
        out["p95"] = round(_pct(xs, 0.95), 3)
    if len(xs) >= 1000:
        out["p99"] = round(_pct(xs, 0.99), 3)
    return out


# --------------------------------------------------------------------------- mixed


def mixed(adapter: Any, tier: str, queries: list[dict[str, Any]], expected: dict[str, Any], *, threads: int,
          seed: int = 0, levels: tuple[int, ...] = LEVELS, ops: int = OPS_PER_LEVEL) -> dict[str, Any]:  # fmt: skip
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for q in queries:
        by_class[q["class"]].append(q)
    mix = {c: w for c, w in MIX.items() if by_class.get(c)}
    total_w = sum(mix.values())
    classes, weights = list(mix), [w / total_w for w in mix.values()]

    base = adapter.connect(tier, "warm", threads)
    for q in queries:  # warm every instance once
        base.run(q)
    local = threading.local()
    lock = threading.Lock()
    results: list[tuple[str, float, bool]] = []

    def work(q: dict[str, Any]) -> None:
        if not hasattr(local, "cur"):
            local.cur = base.cursor()
        t0 = time.perf_counter()
        raw = local.cur.run(q)
        ms = (time.perf_counter() - t0) * 1e3
        ok = workload.digest(workload.normalize(q["class"], raw)) == expected[q["qid"]]["digest"]
        with lock:
            results.append((q["class"], ms, ok))

    report: dict[str, Any] = {"mix": mix, "slo_p95_ms": SLO_P95_MS, "ops_per_level": ops, "levels": {}}
    mismatches = 0
    total_ops = 0

    def cpu_s() -> float:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        return ru.ru_utime + ru.ru_stime

    for n in levels:
        rng = random.Random(f"{seed}:{n}")
        tasks = [rng.choice(by_class[c]) for c in rng.choices(classes, weights, k=ops)]
        results.clear()
        c0 = cpu_s()
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as pool:
            list(pool.map(work, tasks))
        wall = time.perf_counter() - t0
        cpu_util = (cpu_s() - c0) / wall / (os.cpu_count() or 1)
        lat = [ms for _, ms, _ in results]
        mismatches += sum(1 for *_, ok in results if not ok)
        per_class = {c: _lat([ms for k, ms, _ in results if k == c]) for c in classes}
        report["levels"][str(n)] = {"workers": n, "qps": round(ops / wall, 1), "latency_ms": _lat(lat),
                                    "cpu_utilization": round(cpu_util, 3), "per_class_ms": per_class}  # fmt: skip
        total_ops += ops
        if report["levels"][str(n)]["latency_ms"].get("p95", 0) > SLO_P95_MS:
            break  # SLO breached: higher levels only add queueing
    base.close()
    report["io_during_load"] = _counted_load(adapter, tier, queries, by_class, classes, weights, threads=threads,
                                             workers=max(report["levels"].values(), key=lambda v: v["qps"])["workers"],
                                             seed=seed, ops=ops)  # fmt: skip
    ok_levels = [v for v in report["levels"].values() if v["latency_ms"].get("p95", 0) <= SLO_P95_MS]
    report["max_qps_at_slo"] = max((v["qps"] for v in ok_levels), default=0.0)
    report["slo_breached"] = len(ok_levels) < len(report["levels"])
    report["censored"] = not report["slo_breached"]  # sweep hit MAX_WORKERS without breaching the SLO
    report["ops_total"] = total_ops
    report["parity_mismatches"] = mismatches
    report["note"] = (f"closed loop; DuckDB threads={threads} per query; service latency (excludes queue wait); "
                      "cursors share one warm database")  # fmt: skip
    return report


def _counted_load(adapter: Any, tier: str, queries: list[dict[str, Any]], by_class: dict[str, list[dict[str, Any]]],
                  classes: list[str], weights: list[float], *, threads: int, workers: int, seed: int,
                  ops: int) -> dict[str, Any]:  # fmt: skip
    """Bytes actually requested from the filesystem under load (engine caches on), at the peak level.

    A separate pass through the counting filesystem, so the latency sweep stays uninstrumented."""
    conn = adapter.connect(tier, "warm_counted", threads)
    for q in queries:
        conn.run(q)
    conn.fs.reset()
    local = threading.local()
    rng = random.Random(f"{seed}:counted")
    tasks = [rng.choice(by_class[c]) for c in rng.choices(classes, weights, k=ops)]

    def work(q: dict[str, Any]) -> None:
        if not hasattr(local, "cur"):
            local.cur = conn.cursor()
        local.cur.run(q)

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(work, tasks))
    wall = time.perf_counter() - t0
    snap = conn.io() or {}
    conn.close()
    return {
        "workers": workers, "ops": ops, "wall_s": round(wall, 3),
        "bytes_read": snap.get("bytes_read", 0), "read_calls": snap.get("read_calls", 0),
        "bytes_per_op": round(snap.get("bytes_read", 0) / ops), "read_calls_per_op": round(snap.get("read_calls", 0) / ops, 2),
        "measured_mb_per_s": round(snap.get("bytes_read", 0) / wall / 1e6, 2),
        "note": "warm engine caches; reads counted at the filesystem boundary (OS page cache not involved)",
    }  # fmt: skip


# --------------------------------------------------------------------------- append + freshness


def _reader(adapter_name: str, root: str, tier: str, req: Any, resp: Any) -> None:
    adapter = get_adapter(adapter_name, Path(root))
    while True:
        msg = req.get()
        if msg is None:
            return
        trace_id = msg
        q = {"class": "Q1_trace_open", "params": {"trace_id": trace_id}}
        polls, t_visible, poll_ns, last_miss = 0, None, 0, None
        deadline = time.monotonic() + VISIBLE_TIMEOUT_S
        while time.monotonic() < deadline:  # polling starts before the writer commits
            polls += 1
            p0 = time.monotonic_ns()
            conn = adapter.connect(tier, "cold", 2)
            rows = conn.run(q)
            conn.close()
            p1 = time.monotonic_ns()
            if rows:
                t_visible, poll_ns = p1, p1 - p0
                break
            last_miss = p1
            time.sleep(POLL_S)
        resp.put((trace_id, last_miss, t_visible, poll_ns, polls))


def _io_pass(
    adapter: Any, tier: str, queries: list[dict[str, Any]], expected: dict[str, Any]
) -> tuple[dict[str, Any], int]:  # noqa: E501
    io: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    bad = 0
    for q in queries:
        conn = adapter.connect(tier, "accounting", 1)
        raw = conn.run(q)
        for k, v in (conn.io() or {}).items():
            io[q["class"]][k].append(v)
        conn.close()
        bad += workload.digest(workload.normalize(q["class"], raw)) != expected[q["qid"]]["digest"]
    summary = {c: {k: round(sum(v) / len(v), 1) for k, v in m.items()} for c, m in io.items()}
    return summary, bad


def append_freshness(adapter_name: str, tier: str, queries: list[dict[str, Any]], expected: dict[str, Any],
                     *, seed: int = 0) -> dict[str, Any]:  # fmt: skip
    manifest = corpus.load_manifest(tier)
    traces = sorted(manifest["traces"], key=lambda t: t["trace_id"])
    rng = random.Random(f"append:{seed}")
    held = rng.sample(traces, min(APPEND_HELD_OUT, len(traces) // 5))
    held_ids = {t["trace_id"] for t in held}
    root = paths.DATA / "stores" / tier / f"{adapter_name}__append"
    if root.exists():
        shutil.rmtree(root)
    adapter = get_adapter(adapter_name, root)
    adapter.ingest(tier, exclude=held_ids)
    files_before = len(adapter.files(tier))
    probe = [q for q in queries if q["class"] == "Q1_trace_open" and q["params"]["trace_id"] not in held_ids][:30]
    io_before, _ = _io_pass(adapter, tier, probe, expected)

    ctx = mp.get_context("spawn")
    req, resp = ctx.Queue(), ctx.Queue()
    reader = ctx.Process(target=_reader, args=(adapter_name, str(root), tier, req, resp), daemon=True)
    reader.start()
    cdir = paths.corpus_dir(tier)
    batches = []
    for b in range(0, len(held), APPEND_BATCH):
        chunk = held[b : b + APPEND_BATCH]
        docs = [corpus.read_trace(cdir, t) for t in chunk]
        req.put(chunk[-1]["trace_id"])  # reader starts polling now, before the commit
        time.sleep(0.05)
        t0 = time.monotonic_ns()
        info = adapter.append(tier, docs, b // APPEND_BATCH)
        t_commit = time.monotonic_ns()
        _tid, last_miss, t_visible, poll_ns, polls = resp.get(timeout=VISIBLE_TIMEOUT_S + 30)
        batches.append({
            "traces": len(chunk), "spans": sum(t["n_spans"] for t in chunk), "files": info["files"],
            "bytes": info["bytes"], "commit_ms": round((t_commit - t0) / 1e6, 3),
            # first successful poll ended this long after the commit returned; a poll that *started*
            # before the commit returned can end after it, so the value is bounded by one poll
            "visible_ms": round((t_visible - t_commit) / 1e6, 3) if t_visible else None,
            "poll_ms": round(poll_ns / 1e6, 3), "missed_after_commit": bool(last_miss and last_miss > t_commit),
            "polls": polls,
        })  # fmt: skip
    req.put(None)
    reader.join(timeout=10)

    io_after, _ = _io_pass(adapter, tier, probe, expected)
    want = {t["trace_id"]: t["sha256"] for t in manifest["traces"]}
    got = dict(adapter.reconstruct(tier))
    fid_bad = sorted(t for t in want if got.get(t) != want[t])
    full_io, bad = _io_pass(adapter, tier, queries, expected)
    commit = [b["commit_ms"] for b in batches]
    visible = [b["visible_ms"] for b in batches if b["visible_ms"] is not None]
    return {
        "held_out_traces": len(held),
        "batch_traces": APPEND_BATCH,
        "batches": batches,
        "commit_ms": _lat(commit),
        "commit_spans_per_s": round(sum(b["spans"] for b in batches) / (sum(commit) / 1e3), 1),
        "visible_after_commit_ms": _lat(visible),
        "poll_ms": _lat([b["poll_ms"] for b in batches if b["poll_ms"]]),
        "batches_missed_after_commit": sum(1 for b in batches if b["missed_after_commit"]),
        "not_visible_within_timeout": sum(1 for b in batches if b["visible_ms"] is None),
        "reader": f"separate process polling continuously from before the commit; fresh connection per poll; "
        f"{POLL_S * 1e3:.0f} ms sleep between polls; resolution = one poll (poll_ms)",
        "files_before": files_before,
        "files_after": len(adapter.files(tier)),
        "q1_io_before": io_before.get("Q1_trace_open", {}),
        "q1_io_after": io_after.get("Q1_trace_open", {}),
        "parity_after_append": {"instances": len(queries), "mismatched": bad},
        "fidelity_after_append": {
            "traces": len(want),
            "mismatched": len(fid_bad),
            "extra": len(set(got) - set(want)),
            "examples": fid_bad[:5],
        },
        "io_after_append_by_class": full_io,
    }
