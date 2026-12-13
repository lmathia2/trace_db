"""Parquet layout sweep for the full store (E3), without building it 16 times.

A lookup of one trace touches every file (footers, and statistics or bloom filters) and then reads the
trace from one of them. So its cost at full size is

    number of files  x  added cost of a file without the trace  +  the extra cost in the file that has it

The first term is measured with the query's own trace id on a random sample of files, stratified into
full-size and smaller files; the second on the file that holds its trace. It is an added cost because the
engine reads the first file's footer once more to plan. The prediction for the current layout is checked
against the same queries on the real store.

``build`` writes the whole store in one layout; every trace is rebuilt and compared before a file is kept.
``routed`` measures the same queries with a lookup table (trace -> file), so only one file is opened.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from trace_db.bench import guarded, paths, runner, workload_pool
from trace_db.bench.adapters import parquet_pool
from trace_db.bench.adapters import parquet_spans as b1
from trace_db.bench.memory import GB
from trace_db.bench.workload import digest

CLASSES = ("Q1_trace_open", "Q2_call_input", "Q5_retry_chain", "Q7_reconstruct")
GRID = [(rg, pi, bl) for rg in (128, 32, 8, 2) for pi, bl in ((0, 0), (1, 0), (0, 1), (1, 1))]
BASE = (128, 0, 0)
FOOTPRINT_GUARDRAIL = 1.25
CALLS_GUARDRAIL = 1.1
FULL_FILE = 0.9 * parquet_pool.PART_BYTES
ABSENT = "0" * 31 + "x"  # never an id, and before every id
LOGGED = ("exgentic", "hal", "openinference")  # sources that log inputs at the call
KEYS = ("bytes_read", "read_calls", "files_opened")
Layout = tuple[int, int, int]


def name(v: Layout) -> str:
    return f"rg={v[0]},pi={v[1]},bloom={v[2]}"


def rewrite(src: Path, metas: list[dict[str, Any]], dst: Path, layout: Layout) -> int:
    """Write the traces of ``src`` (``metas``, in file order) to ``dst`` in another layout; returns row groups."""
    target, (_rg, pi, bloom) = layout[0] << 20, layout
    pf = pq.ParquetFile(src)
    total = max(1, sum(m["canonical_bytes"] for m in metas))
    per_group = min(1.0, 1.2 * target / total)
    opts: dict[str, Any] = {"compression": "zstd", "compression_level": b1.ZSTD_LEVEL}
    if pi:
        opts["write_page_index"] = True
    if bloom:  # sized to the distinct ids a row group of this file holds
        opts["bloom_filter_options"] = {
            c: {"ndv": max(1, int(n * per_group)), "fpp": 0.01}
            for c, n in (("trace_id", len(metas)), ("span_id", pf.metadata.num_rows))}  # fmt: skip
    groups = 0
    with pq.ParquetWriter(dst, pf.schema_arrow, **opts) as w:
        todo = iter(metas)
        held: list[pa.Table] = []
        size = 0

        def flush() -> None:
            nonlocal held, size, groups
            if held:
                t = pa.concat_tables(held)
                w.write_table(t, row_group_size=t.num_rows)
                groups += 1
            held, size = [], 0

        for g in range(pf.num_row_groups):
            t = pf.read_row_group(g)
            at = start = 0
            while at < t.num_rows:  # row groups hold whole traces
                m = next(todo)
                at += m["n_spans"]
                size += m["canonical_bytes"]
                if size >= target:
                    held.append(t.slice(start, at - start))
                    flush()
                    start = at
            if start < at:
                held.append(t.slice(start, at - start))
            if layout[0] >= 128:  # the source's own groups
                flush()
        flush()
        if next(todo, None) is not None:
            raise RuntimeError(f"{src}: fewer rows than its trace list")
    return groups


def _metas(traces: str, day: str, part: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = pq.read_table(
        traces, columns=parquet_pool._META, filters=[("day", "=", day), ("part", "=", part)]
    ).to_pylist()
    return rows


def _rewrite_job(a: dict[str, Any]) -> dict[str, Any]:
    dst = Path(a["dst"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    metas = _metas(a["traces"], a["day"], a["part"])
    tmp = dst.with_suffix(".parquet.tmp")
    t0 = time.time()
    groups = rewrite(Path(a["src"]), metas, tmp, tuple(a["layout"]))
    write_s = time.time() - t0
    if a["check"]:
        bad, _ = parquet_pool.check_file(tmp, metas)
        if bad:
            raise RuntimeError(f"{a['name']}: {len(bad)} of {len(metas)} traces differ")
    os.replace(tmp, dst)
    return {"file": a["name"], "traces": len(metas), "spans": sum(m["n_spans"] for m in metas),
            "canonical_bytes": sum(m["canonical_bytes"] for m in metas), "pool_bytes": sum(m["length"] for m in metas),
            "bytes": dst.stat().st_size, "row_groups": groups, "write_s": round(write_s, 2)}  # fmt: skip


def _io(files: list[str], traces: str, q: dict[str, Any]) -> tuple[Any, dict[str, int]]:
    conn = parquet_pool.PoolConn(files, traces, "accounting", 1, 1.0)
    try:
        raw = conn.run(q)
        return raw, dict(conn.io() or {})
    finally:
        conn.close()


def _nothing(files: list[str], traces: str, q: dict[str, Any], trace_id: str) -> dict[str, int]:
    """I/O of query ``q`` for ``trace_id`` on files without that trace. Q2 would stop after its first statement
    there, but one that has an answer runs two statements over every file: run both. And Q5 ends in a LIMIT,
    for which the engine reads the chosen row in a second pass: over every file if there is no such row, else
    only in the file that has it. Switch that pass off."""
    conn = parquet_pool.PoolConn(files, traces, "accounting", 1, 1.0)
    try:
        conn.con.execute("SET disabled_optimizers = 'late_materialization'")
        p = {"trace_id": trace_id, "span_id": q["params"].get("span_id"), "ids": [ABSENT]}
        if q["class"] == "Q2_call_input":
            conn._sql("Q2_calls", p)
            conn._sql("Q2_logged" if q["stratum"] in LOGGED else "Q2_records", p)
        else:
            conn.run({"class": q["class"], "params": {"trace_id": trace_id}})
        return dict(conn.io() or {})
    finally:
        conn.close()


def _measure_job(a: dict[str, Any]) -> dict[str, Any]:
    """Every query at full size: see the module's first lines."""
    root, traces = Path(a["root"]), a["traces"]
    out, bad = [], []
    for q in a["queries"]:
        tid, own = q["params"]["trace_id"], str(root / q["file"])
        raw, io = _io([own], traces, q)
        if digest(workload_pool.normalize(q["class"], raw)) != q["expected"]["digest"]:
            bad.append(q["qid"])
        none = _nothing([own], traces, q, ABSENT)
        in_file = {k: io[k] - none[k] for k in KEYS}
        others = dict.fromkeys(KEYS, 0.0)
        plan: dict[str, float] = {}
        for s, files in a["strata"].items():
            fs = [str(root / f) for f in files if f != q["file"]]
            if not fs:
                continue
            first = _nothing(fs[:1], traces, q, tid)
            every = _nothing(fs, traces, q, tid) if len(fs) > 1 else first
            for k in KEYS:
                added = (every[k] - first[k]) / (len(fs) - 1) if len(fs) > 1 else float(first[k])
                others[k] += a["counts"][s] * added
                plan.setdefault(k, first[k] - added)
        out.append({"qid": q["qid"], "class": q["class"], "in_file": in_file, "alone": io,
                    **{k: round(others[k] + plan.get(k, 0.0) + in_file[k]) for k in KEYS}})  # fmt: skip
    return {"queries": out, "bad": bad}


def _full_job(a: dict[str, Any]) -> dict[str, Any]:
    """The same queries on the whole store."""
    files = [str(p) for p in sorted(Path(a["store"]).glob("date=*/*.parquet"))]
    out, bad = [], []
    for q in a["queries"]:
        raw, io = _io(files, a["traces"], q)
        if digest(workload_pool.normalize(q["class"], raw)) != q["expected"]["digest"]:
            bad.append(q["qid"])
        out.append({"qid": q["qid"], "class": q["class"], **io})
    return {"queries": out, "bad": bad}


def _lookup_job(a: dict[str, Any]) -> None:
    """trace_id -> file, sorted by trace_id: the table ``routed`` reads first."""
    import duckdb

    con = duckdb.connect(config={"memory_limit": "4GB", "threads": 4, "temp_directory": a["out"] + ".spill"})
    con.execute(f"""COPY (SELECT trace_id, day, part FROM read_parquet('{a["traces"]}') ORDER BY trace_id)
                    TO '{a["out"]}.tmp' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {a["rows"]})""")
    con.close()
    os.replace(a["out"] + ".tmp", a["out"])


def _routed_job(a: dict[str, Any]) -> dict[str, Any]:
    """Read the lookup table, then only the file it names. Times include opening the engine."""
    import duckdb

    from trace_db.bench.iocount import PROTOCOL, CountingFS

    store, out, bad = Path(a["store"]), [], []
    sql = "SELECT day, part FROM read_parquet('{}') WHERE trace_id = $t"
    warm = duckdb.connect(config={"threads": a["threads"]})
    for q in a["queries"]:
        tid = q["params"]["trace_id"]
        fs = CountingFS()
        con = duckdb.connect(config={"threads": 1})
        con.register_filesystem(fs)
        con.execute("SET enable_external_file_cache = false; SET disable_parquet_prefetching = true")
        ((day, part),) = con.execute(sql.format(f"{PROTOCOL}://{a['lookup']}"), {"t": tid}).fetchall()
        look = fs.snapshot()
        con.close()
        fs.close_all()
        path = str(store / parquet_pool._name(day, part))
        raw, io = _io([path], a["traces"], q)
        if digest(workload_pool.normalize(q["class"], raw)) != q["expected"]["digest"]:
            bad.append(q["qid"])
        ms = []
        for _ in range(a["trials"]):
            t0 = time.perf_counter()
            ((day, part),) = warm.execute(sql.format(a["lookup"]), {"t": tid}).fetchall()
            conn = parquet_pool.PoolConn([str(store / parquet_pool._name(day, part))], a["traces"], "warm",
                                         a["threads"], 2.0)  # fmt: skip
            conn.run(q)
            ms.append((time.perf_counter() - t0) * 1e3)
            conn.close()
        out.append({"qid": q["qid"], "class": q["class"], "ms": statistics.median(ms),
                    **{k: io[k] + look[k] for k in io}})  # fmt: skip
    return {"queries": out, "bad": bad}


def expand(value: dict[str, float], strata: dict[str, list[str]], counts: dict[str, int]) -> float:
    """Total over all files from per-file values of a stratified sample."""
    return sum(counts[s] * statistics.fmean(value[f] for f in fs) for s, fs in strata.items() if fs)


def medians(rows: list[dict[str, Any]], keys: tuple[str, ...] = ("bytes_read", "read_calls")) -> dict[str, Any]:
    return {c: {k: statistics.median(r[k] for r in rows if r["class"] == c) for k in keys}
            for c in CLASSES if any(r["class"] == c for r in rows)}  # fmt: skip


def geomean(p50: dict[str, Any], key: str) -> float:
    return math.exp(statistics.fmean(math.log(max(1.0, v[key])) for v in p50.values()))


def choose(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The plan's rule: fewest bytes within the footprint and read-call guardrails, all answers right."""
    base = next(r for r in rows if r["layout"] == name(BASE))
    ok = [r for r in rows if not r["wrong"] and r["footprint_ratio"] <= FOOTPRINT_GUARDRAIL
          and r["calls_geomean"] <= CALLS_GUARDRAIL * base["calls_geomean"]]  # fmt: skip
    return min(ok, key=lambda r: (r["bytes_geomean"], r["footprint_ratio"]), default=None)


def pick_queries(store: Path, queries: list[dict[str, Any]], per: int) -> list[dict[str, Any]]:
    """The first ``per`` frozen queries of each class and stratum that have an answer, with their trace's file."""
    taken: dict[tuple[str, str], int] = defaultdict(int)
    out = []
    for q in queries:
        k = (q["class"], q["stratum"])
        if q["class"] in CLASSES and q["stratum"] and taken[k] < per:
            taken[k] += 1
            out.append(q)
    ids = sorted({q["params"]["trace_id"] for q in out})
    t = pq.read_table(store / "traces.parquet", columns=["trace_id", "day", "part"], filters=[("trace_id", "in", ids)])
    where = {r["trace_id"]: parquet_pool._name(r["day"], r["part"]) for r in t.to_pylist()}
    return [{**q, "file": where[q["params"]["trace_id"]]} for q in out]


def _pick_job(a: dict[str, Any]) -> list[dict[str, Any]]:
    return pick_queries(Path(a["store"]), json.loads(Path(a["queries"]).read_text())["queries"], a["per"])


class _Runner:
    def __init__(self, workers: int, max_gb: float, min_free_gb: float):
        self.lim = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=workers)
        self.peak = 0

    def each(self, fn: Callable[[Any], Any], jobs: list[guarded.Job]) -> Iterator[Any]:
        for r in guarded.run(fn, jobs, self.lim):
            if r.status != "ok":
                raise RuntimeError(f"{r.id} {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
            self.peak = max(self.peak, r.peak)
            yield r.value

    def one(self, fn: Callable[[Any], Any], payload: Any, gb: float) -> Any:
        (v,) = self.each(fn, [guarded.Job(fn.__name__.strip("_"), payload, int(gb * GB))])
        return v


def _rewrite_jobs(store: Path, dst: Path, files: list[str], layout: Layout, check: bool) -> list[guarded.Job]:
    out = []
    for f in files:
        day, part = f.split("/")[0][5:], int(Path(f).stem.split("-")[1])
        md = pq.read_metadata(store / f)
        big = max(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
        a = {"name": f, "src": str(store / f), "dst": str(dst / f), "day": day, "part": part, "check": check,
             "traces": str(store / "traces.parquet"), "layout": layout}  # fmt: skip
        est = int(0.5 * GB) + 4 * big + (parquet_pool.BASE_BYTES if check else 0)
        out.append(guarded.Job(f, a, est))
    return out


def sweep(store: Path | None = None, queries: Path | None = None, out_root: Path | None = None, n_files: int = 60,
          per: int = 3, seed: int = 0, grid: list[Layout] | None = None, workers: int = 6, max_gb: float = 14.0,
          min_free_gb: float = 8.0, full_file: float = FULL_FILE, trials: int = 5) -> Path:  # fmt: skip
    store = store or parquet_pool.store_dir()
    qfile = queries or workload_pool.workload_dir() / "queries.json"
    traces = str(store / "traces.parquet")
    sizes = {}
    for line in (store / "files.jsonl").read_text().splitlines():
        f = json.loads(line)
        sizes[f["file"]] = f
    run = _Runner(workers, max_gb, min_free_gb)
    qs = run.one(_pick_job, {"store": str(store), "queries": str(qfile), "per": per}, 3.0)
    rng = random.Random(f"{seed}:layout")
    full = sorted(f for f, v in sizes.items() if v["canonical_bytes"] >= full_file)
    rest = sorted(set(sizes) - set(full))
    strata = {"full": sorted(rng.sample(full, min(len(full), n_files // 2))),
              "smaller": sorted(rng.sample(rest, min(len(rest), n_files - n_files // 2)))}  # fmt: skip
    counts = {"full": len(full), "smaller": len(rest)}
    sample = strata["full"] + strata["smaller"]
    files = sorted({*sample, *(q["file"] for q in qs)})
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = (out_root or paths.RUNS / workload_pool.TIER / "layout") / f"{stamp}_{paths.EXPERIMENT}"
    out.mkdir(parents=True)
    work = store.parent / f"{store.name}__layout"
    rows = []
    for v in grid or GRID:
        t0 = time.time()
        shutil.rmtree(work, ignore_errors=True)
        made = {r["file"]: r for r in run.each(_rewrite_job, _rewrite_jobs(store, work, files, v, False))}
        m = run.one(_measure_job, {"root": str(work), "traces": traces, "strata": strata, "counts": counts,
                                    "queries": qs}, 3.0)  # fmt: skip
        pred = m["queries"]
        p50 = medians(pred)
        new = expand({f: made[f]["bytes"] for f in sample}, strata, counts)
        old = expand({f: sizes[f]["bytes"] for f in sample}, strata, counts)
        rows.append({"layout": name(v), "row_group_mib": v[0], "page_index": bool(v[1]), "bloom": bool(v[2]),
                     "footprint_ratio": round(new / old, 4), "wrong": m["bad"], "p50": p50, "queries": pred,
"in_file_bytes": {c: statistics.median(h["in_file"]["bytes_read"] for h in pred if h["class"] == c)
                                       for c in p50},
                     "row_groups_all_files": round(expand({f: made[f]["row_groups"] for f in sample}, strata, counts)),
                     "bytes_geomean": round(geomean(p50, "bytes_read")),
                     "calls_geomean": round(geomean(p50, "read_calls")),
                     "seconds": round(time.time() - t0)})  # fmt: skip
        r = rows[-1]
        print(f"{r['layout']:24s} size {r['footprint_ratio']:.3f}  geomean {r['bytes_geomean'] / 1e6:8.1f} MB "
              f"{r['calls_geomean']:8,} calls  wrong {len(r['wrong'])}  {r['seconds']} s", flush=True)  # fmt: skip
        (out / "partial.json").write_text(json.dumps(rows))
    shutil.rmtree(work, ignore_errors=True)
    real = run.one(_full_job, {"store": str(store), "traces": traces, "queries": qs}, 4.0)
    lookup = store.parent / f"{store.name}.lookup.parquet"
    run.one(_lookup_job, {"traces": traces, "out": str(lookup), "rows": 10_000}, 5.0)
    routed = run.one(_routed_job, {"store": str(store), "traces": traces, "lookup": str(lookup), "queries": qs,
                                   "threads": parquet_pool.THREADS, "trials": trials}, 4.0)  # fmt: skip
    best = choose(rows)
    base = next((r for r in rows if r["layout"] == name(BASE)), None)
    by_q = {r["qid"]: r for r in real["queries"]}
    sc = {
        "schema": "trace-bench/pool-layout/v1",
        "rule": {"classes": CLASSES, "objective": "geometric mean over classes of median bytes read at full size",
                 "footprint_guardrail": FOOTPRINT_GUARDRAIL, "calls_guardrail": CALLS_GUARDRAIL},
        "files": {"all": len(sizes), "strata": counts, "sampled": {k: len(v) for k, v in strata.items()},
                  "rewritten": len(files), "queries": len(qs)},
        "layouts": rows, "chosen": best["layout"] if best else None,
        "check": {"measured": medians(real["queries"]), "wrong": real["bad"],
                  "largest_error_bytes": max(abs(q["bytes_read"] / by_q[q["qid"]]["bytes_read"] - 1)
                                             for q in base["queries"]) if base else None},
        "routed": {"p50": medians(routed["queries"], ("bytes_read", "read_calls", "files_opened", "ms")),
                   "wrong": routed["bad"], "lookup_bytes": lookup.stat().st_size, "trials": trials,
                   "queries": routed["queries"]},
        "manifest": {"seed": seed, "peak_bytes": run.peak, "git": runner._git(), "hardware": runner._hardware()},
    }  # fmt: skip
    (out / "scorecard.json").write_text(json.dumps(sc, indent=1))
    (out / "partial.json").unlink(missing_ok=True)
    return out


def build(layout: Layout, store: Path | None = None, workers: int = 6, max_gb: float = 14.0,
          min_free_gb: float = 8.0) -> Path:  # fmt: skip
    """The whole store in another layout, each trace checked. Resumable."""
    store = store or parquet_pool.store_dir()
    dst = store.parent / f"{store.name}@{name(layout)}"
    dst.mkdir(exist_ok=True)
    if not (dst / "traces.parquet").exists():
        os.link(store / "traces.parquet", dst / "traces.parquet")
    files = [p.relative_to(store).as_posix() for p in sorted(store.glob("date=*/*.parquet"))]
    todo = [f for f in files if not (dst / f).exists()]
    run = _Runner(workers, max_gb, min_free_gb)
    with open(dst / "files.jsonl", "a") as log:
        for n, r in enumerate(run.each(_rewrite_job, _rewrite_jobs(store, dst, todo, layout, True)), 1):
            log.write(json.dumps(r) + "\n")
            log.flush()
            if n % 50 == 0 or n == len(todo):
                print(f"[{n}/{len(todo)}] largest job {run.peak / GB:.1f} GB", flush=True)
    return dst
