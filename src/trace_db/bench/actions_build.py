"""Build the action table of X0005 from the span stores, under the memory guard.

``python -m trace_db.bench.actions_build`` writes, under ``data/stores/v3-full/actions-x0005/``:

- ``parts/board-NNN.parquet``: actions of the leaderboard store, one file per span file (input for the final sort)
- ``runs.parquet``: one row per leaderboard run: run_no, trace_id and its setup, as recorded on the root span
- ``actions.parquet``: the leaderboard actions keyed by run_no, sorted by (run_no, pos)
- ``marks/actions.parquet``, ``marks/runs.parquet``: the same for the traces that TRAIL, Who&When and AgentRx marked
- ``parse.json``: per format (harness), how many actions parsed, had a result, and had a recorded outcome
- ``built.json``: sizes, time and the largest job's memory

No verdict is written here: verdicts stay in ``data/labels`` and are joined at query time.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import actions, guarded, paths
from trace_db.bench.memory import GB

BOARD = paths.SHARED / "stores" / "leaderboard" / "parquet_pool"
V3 = paths.SHARED / "stores" / "v3-full" / "parquet_pool"
OUT = paths.SHARED / "stores" / "v3-full" / "actions-x0005"
LABELS = paths.SHARED / "labels"
MARKED = ("PatronusAI/TRAIL", "Kevin355/Who_and_When", "microsoft/AgentRx")
SETUP_KEYS = ("harness", "model", "effort", "benchmark", "task", "attempt")
ROW_GROUP = 64_000


def _schema() -> Any:
    import pyarrow as pa

    return pa.schema([("trace_id", pa.string()), ("pos", pa.int32()), ("step", pa.int32()), ("tool", pa.string()),
                      ("args_norm", pa.string()), ("args_fp", pa.int64()), ("args_nfp", pa.int64()),
                      ("res_fp", pa.int64()), ("res_nfp", pa.int64()), ("res_len", pa.int32()),
                      ("exit_code", pa.int32()), ("failed", pa.bool_()), ("how", pa.string()),
                      ("parsed", pa.bool_())])  # fmt: skip


def _write(rows: list[dict[str, Any]], out: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    out.parent.mkdir(parents=True, exist_ok=True)
    t = pa.Table.from_pylist(rows, schema=_schema())
    tmp = out.with_suffix(".tmp")
    pq.write_table(t, tmp, compression="zstd", row_group_size=ROW_GROUP)
    os.replace(tmp, out)


def _setup(a: dict[str, Any]) -> dict[str, Any]:
    """The setup recorded on the root span; the task is the part of ``trace_db.task_id`` after the benchmark."""
    st = {k: a.get(f"trace_db.setup.{k}") for k in SETUP_KEYS}
    tid, b = a.get("trace_db.task_id"), st.get("benchmark")
    if st.get("task") is None and isinstance(tid, str):
        st["task"] = tid[len(b) + 1 :] if isinstance(b, str) and tid.startswith(b + "/") else tid
    return st


def _stats(stats: dict[str, Counter[str]], harness: str, a: actions.Action) -> None:
    s = stats[harness]
    s["actions"] += 1
    s["args_parsed"] += a.parsed
    s["with_result"] += a.res_fp is not None
    s["outcome_known"] += a.failed is not None
    s["failed"] += a.failed is True
    s["exit_code"] += a.exit_code is not None


def board_part(job: dict[str, Any]) -> dict[str, Any]:
    """Actions and run setups of one leaderboard span file."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(job["src"])
    setup: dict[str, dict[str, Any]] = {}
    steps: dict[str, list[tuple[int | None, dict[str, Any]]]] = defaultdict(list)
    bad = 0
    for b in pf.iter_batches(batch_size=4000, columns=["trace_id", "name", "step", "record", "attributes"]):
        cols = [b.column(i).to_pylist() for i in range(5)]
        for tid, name, step, rec, attrs in zip(*cols, strict=True):
            if name == "trajectory":
                a = dict(attrs or [])
                setup[tid] = _setup(a)
            elif name == "message agent" and rec:
                try:
                    steps[tid].append((step, json.loads(rec)))
                except ValueError:
                    bad += 1
    rows: list[dict[str, Any]] = []
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    runs = []
    for tid, st in setup.items():
        h = str(st.get("harness") or "?")
        agent = sorted(steps.pop(tid, []), key=lambda x: (x[0] is None, x[0] or 0))
        n = 0
        for act in actions.atif_actions(tid, h, agent):
            _stats(stats, h, act)
            rows.append(act.row())
            n += 1
        stats[h]["runs"] += 1
        stats[h]["runs_with_actions"] += n > 0
        runs.append({"trace_id": tid, **{k: None if v is None else str(v) for k, v in st.items()}, "n_actions": n,
                     "n_steps": len(agent)})  # fmt: skip
    _write(rows, Path(job["out"]))
    return {"part": job["part"], "rows": len(rows), "runs": runs, "stats": {k: dict(v) for k, v in stats.items()},
            "bad_records": bad, "orphan_steps": sum(len(v) for v in steps.values())}  # fmt: skip


def marked_part(job: dict[str, Any]) -> dict[str, Any]:
    """Actions of the traces with step marks (TRAIL, Who&When, AgentRx), from the v3 span store."""
    import pyarrow.parquet as pq

    want: dict[str, str] = job["traces"]
    spans: dict[str, list[tuple[int, int | None, str, int, dict[str, Any]]]] = defaultdict(list)
    for f in job["files"]:
        pf = pq.ParquetFile(f)
        for b in pf.iter_batches(
            batch_size=4000, columns=["trace_id", "name", "step", "status_code", "record", "start_time"]
        ):  # noqa: E501
            cols = [b.column(i).to_pylist() for i in range(6)]
            for tid, name, step, sc, rec, t0 in zip(*cols, strict=True):
                if tid in want and rec:
                    try:
                        spans[tid].append((t0.value if hasattr(t0, "value") else int(t0.timestamp() * 1e9) if t0 else 0,
                                           step, name, sc or 0, json.loads(rec)))  # fmt: skip
                    except ValueError:
                        continue
    rows: list[dict[str, Any]] = []
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    runs = []
    for tid, src in want.items():
        sp = sorted(spans.get(tid, []), key=lambda x: (x[1] is None, x[1] or 0, x[0]))
        if src == "PatronusAI/TRAIL":
            it = actions.openinference_actions(tid, ((s, n, c, r) for _, s, n, c, r in sp))
        else:
            it = actions.magentic_actions(tid, ((s, n, r) for _, s, n, _c, r in sp))
        n = 0
        for act in it:
            _stats(stats, src, act)
            rows.append(act.row())
            n += 1
        stats[src]["runs"] += 1
        stats[src]["runs_with_actions"] += n > 0
        steps = sorted({s for _, s, *_ in sp if s is not None})
        runs.append({"trace_id": tid, "source": src, "n_actions": n, "steps": steps})
    _write(rows, Path(job["out"]))
    return {"rows": len(rows), "runs": runs, "stats": {k: dict(v) for k, v in stats.items()}}


def finish(job: dict[str, Any]) -> dict[str, Any]:
    """Number runs by setup, then write the leaderboard actions keyed by run_no and sorted by (run_no, pos)."""
    import duckdb

    out = Path(job["out"])
    con = duckdb.connect(config={"memory_limit": f"{job['mem']}GB", "threads": job["threads"],
                                 "temp_directory": str(out / "tmp")})  # fmt: skip
    con.execute(f"""COPY (SELECT row_number() OVER (ORDER BY benchmark, task, harness, model, effort, attempt, trace_id)::INTEGER
            AS run_no, * FROM read_json_auto('{out}/runs.jsonl')) TO '{out}/runs.parquet' (FORMAT parquet, COMPRESSION zstd)""")  # noqa: E501
    con.execute(f"""COPY (SELECT r.run_no, a.* EXCLUDE (trace_id) FROM read_parquet('{out}/parts/board-*.parquet') a
            JOIN read_parquet('{out}/runs.parquet') r USING (trace_id) ORDER BY r.run_no, a.pos)
            TO '{out}/actions.parquet' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {ROW_GROUP})""")
    n = con.execute(f"SELECT count(*) FROM '{out}/actions.parquet'").fetchone()
    return {"rows": n[0] if n else 0}


def run(workers: int = 3, budget_gb: float = 8.0) -> dict[str, Any]:
    import glob

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    lim = guarded.Limits(budget=int(budget_gb * GB), min_free=8 * GB, workers=workers, large=0.5)
    files = sorted(glob.glob(str(BOARD / "date=*" / "*.parquet")))
    jobs = []
    for i, f in enumerate(files):
        out = OUT / "parts" / f"board-{i:03d}.parquet"
        size = os.path.getsize(f)
        jobs.append(guarded.Job(f"{i:03d}", {"part": i, "src": f, "out": str(out)}, int(0.4 * GB + 6 * size)))
    runs: list[dict[str, Any]] = []
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    peak = 0
    extra = Counter[str]()
    for k, r in enumerate(guarded.run(board_part, jobs, lim), 1):
        if r.status != "ok":
            raise RuntimeError(f"part {r.id}: {r.status} {r.value}")
        peak = max(peak, r.peak)
        runs += r.value["runs"]
        for h, s in r.value["stats"].items():
            stats[h].update(s)
        extra.update(bad_records=r.value["bad_records"], orphan_steps=r.value["orphan_steps"])
        if k % 10 == 0 or k == len(jobs):
            print(f"{datetime.now():%H:%M} board [{k}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min, "
                  f"largest job {peak / GB:.2f} GB", flush=True)  # fmt: skip
    (OUT / "runs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in runs))
    t_parse = time.time() - t0
    (fin,) = guarded.run(finish, [guarded.Job("finish", {"out": str(OUT), "mem": 4, "threads": 4}, int(5.5 * GB))], lim)
    if fin.status != "ok":
        raise RuntimeError(f"finish: {fin.status} {fin.value}")
    peak = max(peak, fin.peak)
    marks = build_marked(lim)
    peak = max(peak, marks.pop("peak"))
    sizes = {p.name: p.stat().st_size for p in (OUT / "actions.parquet", OUT / "runs.parquet")}
    store = sum(p.stat().st_size for p in BOARD.rglob("*.parquet"))
    built = {"built": datetime.now(UTC).isoformat(timespec="seconds"), "minutes": round((time.time() - t0) / 60, 2),
             "parse_minutes": round(t_parse / 60, 2), "largest_job_gb": round(peak / GB, 2), "rows": fin.value["rows"],
             "runs": len(runs), "bytes": sizes, "store_bytes": store,
             "share_of_store": round(sum(sizes.values()) / store, 4), **dict(extra), "marks": marks}  # fmt: skip
    (OUT / "parse.json").write_text(
        json.dumps({h: dict(s) for h, s in sorted(stats.items())} | {"marks": marks["stats"]}, indent=1)
    )  # noqa: E501
    (OUT / "built.json").write_text(json.dumps(built, indent=1))
    return built


def _task_ids(_: Any) -> dict[str, str]:
    import duckdb

    con = duckdb.connect(config={"memory_limit": "2GB", "threads": 4})
    rows = con.execute(f"""SELECT trace_id, map_extract(attributes, 'trace_db.task_id')[1]
        FROM read_parquet('{BOARD}/date=*/*.parquet') WHERE name = 'trajectory'""").fetchall()
    return dict(rows)


def refinish(budget_gb: float = 8.0) -> dict[str, Any]:
    """Take the setups again from the root spans (``_setup``) and redo ``finish``; the parsed parts are kept."""
    t0 = time.time()
    lim = guarded.Limits(budget=int(budget_gb * GB), min_free=8 * GB, workers=1, large=0.5)
    (ids,) = guarded.run(_task_ids, [guarded.Job("task_ids", None, int(3 * GB))], lim)
    if ids.status != "ok":
        raise RuntimeError(f"task ids: {ids.status} {ids.value}")
    runs = [json.loads(x) for x in (OUT / "runs.jsonl").read_text().splitlines()]
    for r in runs:
        a = {"trace_db.task_id": ids.value[r["trace_id"]], "trace_db.setup.benchmark": r["benchmark"]}
        r["task"] = _setup(a)["task"]
    (OUT / "runs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in runs))
    (fin,) = guarded.run(finish, [guarded.Job("finish", {"out": str(OUT), "mem": 4, "threads": 4}, int(5.5 * GB))], lim)
    if fin.status != "ok":
        raise RuntimeError(f"finish: {fin.status} {fin.value}")
    built: dict[str, Any] = json.loads((OUT / "built.json").read_text())
    sizes = {p.name: p.stat().st_size for p in (OUT / "actions.parquet", OUT / "runs.parquet")}
    built |= {"refinished": datetime.now(UTC).isoformat(timespec="seconds"),
              "refinish_minutes": round((time.time() - t0) / 60, 2), "finish_gb": round(fin.peak / GB, 2),
              "rows": fin.value["rows"], "bytes": sizes,
              "share_of_store": round(sum(sizes.values()) / built["store_bytes"], 4),
              "tasks": len({(r["benchmark"], r["task"]) for r in runs})}  # fmt: skip
    (OUT / "built.json").write_text(json.dumps(built, indent=1))
    return built


def build_marked(lim: guarded.Limits) -> dict[str, Any]:
    import duckdb

    con = duckdb.connect(config={"memory_limit": "2GB", "threads": 2})
    rows = con.execute(f"""SELECT DISTINCT l.trace_id, l.source, format('{V3}/date={{}}/part-{{:05d}}.parquet', t.day, t.part)
        FROM read_json_auto('{LABELS}/failures.jsonl') l JOIN read_parquet('{V3}/traces.parquet') t USING (trace_id)
        WHERE l.source IN {MARKED}""").fetchall()  # noqa: E501
    con.close()
    traces = {tid: src for tid, src, _ in rows}
    files = sorted({f for *_, f in rows})
    job = {"traces": traces, "files": files, "out": str(OUT / "marks" / "actions.parquet")}
    (r,) = guarded.run(marked_part, [guarded.Job("marks", job, int(2 * GB))], lim)
    if r.status != "ok":
        raise RuntimeError(f"marks: {r.status} {r.value}")
    import pyarrow as pa
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pylist(r.value["runs"]), OUT / "marks" / "runs.parquet")
    return {"rows": r.value["rows"], "runs": len(r.value["runs"]), "stats": r.value["stats"], "peak": r.peak}


if __name__ == "__main__":
    import sys

    print(json.dumps(refinish() if "--refinish" in sys.argv else run(), indent=1))
