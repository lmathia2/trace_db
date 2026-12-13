"""Storage experiment on the full store (E1): how much is duplicated, and what generic compression reaches.

duplicates   every message of the store, exactly: bytes as stored, and after keeping one copy per run, per
             source, and overall. A unit is one message (``record``); inputs logged in full are split into
             their messages. Map: per file, group by a 64-bit hash. Reduce: per hash partition.
floors       the same runs compressed without a table, on a random sample of store files: zstd-19 per run,
             one stream per file, and the first copies of messages only. Reported as ratios with intervals.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths, runner, workload_pool
from trace_db.bench.adapters import parquet_pool
from trace_db.bench.memory import GB
from trace_db.bench.pool import POOL

PARTS = 64
BLOCK = 1 << 20  # messages are compressed in blocks of this size, like Parquet pages
WHOLE = ("gen_ai_system_instructions", "gen_ai_tool_definitions", "gen_ai_tool_call_arguments",
         "gen_ai_tool_call_result")  # fmt: skip
LISTS = ("gen_ai_input_messages", "gen_ai_output_messages")


def units_sql(path: str) -> str:
    """(trace_id, text) of every unit of content in one file."""
    one = "SELECT trace_id, record AS u FROM t WHERE record <> ''"
    whole = [f"SELECT trace_id, {c} AS u FROM t WHERE {c} <> ''" for c in WHOLE]
    lists = [f"""SELECT trace_id, unnest(CASE WHEN json_valid({c}) AND json_type({c}) = 'ARRAY'
                 THEN json_extract({c}, '$[*]')::VARCHAR[] ELSE [{c}] END) AS u FROM t WHERE {c} <> ''"""
             for c in LISTS]  # fmt: skip
    cols = ", ".join(("trace_id", "record", *WHOLE, *LISTS))
    return f"WITH t AS (SELECT {cols} FROM read_parquet('{path}')) " + " UNION ALL ".join([one, *whole, *lists])


def _con(mem: float, tmp: Path, threads: int = 4) -> Any:
    import duckdb

    con = duckdb.connect(config={"memory_limit": f"{mem}GB", "threads": threads, "temp_directory": str(tmp)})
    con.execute("SET preserve_insertion_order = false")
    return con


def _map(a: dict[str, Any]) -> None:
    import duckdb

    try:
        _map_with(a, 2)
    except duckdb.OutOfMemoryException:  # a few files hold very long message lists
        _map_with(a, 1)


def _map_with(a: dict[str, Any], threads: int) -> None:
    out = Path(a["out"])
    con = _con(a["mem"], out.with_suffix(".spill"), threads)
    tmp = out.with_suffix(".tmp")
    con.execute(f"""
        COPY (WITH u AS (SELECT trace_id, hash(u) AS h, strlen(u) AS len FROM ({units_sql(a["file"])})),
                   r AS (SELECT trace_id, h, len, count(*) AS n FROM u GROUP BY ALL)
              SELECT h % {PARTS} AS part, h, len, coalesce(t.repo, '{workload_pool.EXGENTIC}') AS repo,
                     {a["no"]} AS file, sum(n)::BIGINT AS n, count(*) AS runs
              FROM r LEFT JOIN (SELECT trace_id, repo FROM read_parquet('{a["traces"]}')
                                WHERE day = '{a["day"]}' AND part = {a["part"]}) t USING (trace_id)
              GROUP BY h, len, t.repo ORDER BY part)
        TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 100000)""")
    con.close()
    tmp.rename(out)


def _reduce(a: dict[str, Any]) -> list[tuple[Any, ...]]:
    """Bytes per source for one hash partition; also writes each repeated unit's first file."""
    out = Path(a["out"])
    con = _con(a["mem"], out.with_suffix(".spill"))
    src = f"read_parquet('{a['maps']}/*.parquet')"
    con.execute(f"""CREATE TABLE g AS SELECT h, len, repo, sum(n)::BIGINT AS n, sum(runs)::BIGINT AS runs,
                    min(file) AS first FROM {src} WHERE part = {a["part"]} GROUP BY ALL""")
    con.execute(f"""COPY (SELECT h, len, min(first) AS first, count(*) AS sources FROM g GROUP BY h, len
                    HAVING sum(n) > 1) TO '{out}' (FORMAT parquet, COMPRESSION zstd)""")
    rows: list[tuple[Any, ...]] = con.execute(f"""
        SELECT g.repo, sum(n)::BIGINT, sum(n * g.len)::BIGINT, sum(runs * g.len)::BIGINT, sum(g.len)::BIGINT,
               sum(CASE WHEN coalesce(f.sources, 1) = 1 THEN g.len ELSE g.len / f.sources END)::DOUBLE
        FROM g LEFT JOIN read_parquet('{out}') f USING (h, len) GROUP BY 1""").fetchall()
    con.close()
    return rows


def _floor(a: dict[str, Any]) -> dict[str, Any]:
    import pyarrow.parquet as pq
    import zstandard

    from trace_db.bench.analysis import _zstd_long

    metas = pq.read_table(a["traces"], columns=parquet_pool._META,
                          filters=[("day", "=", a["day"]), ("part", "=", a["part"])]).to_pylist()  # fmt: skip
    out: dict[str, Any] = {"file": a["name"], "no": a["no"], "runs": len(metas), "b1": Path(a["file"]).stat().st_size,
                           "canonical": sum(m["canonical_bytes"] for m in metas),
                           "per_run_zstd3": sum(m["length"] for m in metas), "stream_zstd9_long": 0,
                           "z19_sample_zstd3": 0, "z19_sample": 0}  # fmt: skip
    stream, c19, d = _zstd_long(9).compressobj(), _zstd_long(19), zstandard.ZstdDecompressor()
    rng = random.Random(a["name"])
    budget = a["z19_bytes"]
    picks = set()
    for i in rng.sample(range(len(metas)), len(metas)):
        if budget <= 0:
            break
        picks.add(i)
        budget -= metas[i]["canonical_bytes"]
    for lo in range(0, len(metas), 256):
        chunk = metas[lo : lo + 256]
        for i, frame in enumerate(parquet_pool._frames(Path(a["pool"]), chunk), lo):
            data = d.decompress(frame)
            out["stream_zstd9_long"] += len(stream.compress(data))
            if i in picks:
                out["z19_sample"] += len(c19.compress(data))
                out["z19_sample_zstd3"] += len(frame)
    out["stream_zstd9_long"] += len(stream.flush())
    # messages only: all of them, against first copies
    con = _con(a["mem"], Path(a["tmp"]), 2)
    cctx = zstandard.ZstdCompressor(level=3)
    for key, where in (("messages", "true"),
                       ("messages_first", f"""(hash(u), strlen(u)) NOT IN (SELECT (h, len) FROM first)
                        OR rowid IN (SELECT min(rowid) FROM units WHERE (hash(u), strlen(u)) IN
                                     (SELECT (h, len) FROM first WHERE first = {a["no"]}) GROUP BY u)""")):  # fmt: skip
        if key == "messages":
            con.execute(f"CREATE TEMP TABLE units AS {units_sql(a['file'])}")
            con.execute(f"""CREATE TEMP TABLE first AS SELECT h, len, first FROM read_parquet('{a["firsts"]}/*.parquet')
                            WHERE h IN (SELECT hash(u) FROM units)""")
        cur = con.execute(f"SELECT u FROM units WHERE {where} ORDER BY rowid")
        raw = z = 0
        buf: list[bytes] = []
        size = 0
        while rows := cur.fetchmany(2000):
            for (u,) in rows:
                b = u.encode()
                buf.append(b)
                size += len(b)
                if size >= BLOCK:
                    z += len(cctx.compress(b"\n".join(buf)))
                    raw, buf, size = raw + size, [], 0
        if buf:
            z += len(cctx.compress(b"\n".join(buf)))
            raw += size
        out[key], out[f"{key}_zstd"] = raw, z
    con.close()
    return out


def ratio(rows: list[dict[str, Any]], num: str, den: str, draws: int = 2000) -> dict[str, float]:
    """Ratio of sums over files, with a 95% bootstrap interval over files."""

    def r(xs: list[dict[str, Any]]) -> float:
        return float(sum(x[num] for x in xs) / max(1, sum(x[den] for x in xs)))

    rng = random.Random(0)
    bs = sorted(r(rng.choices(rows, k=len(rows))) for _ in range(draws))
    return {"value": round(r(rows), 4), "lo": round(bs[int(0.025 * draws)], 4), "hi": round(bs[int(0.975 * draws)], 4)}


def run(store: Path | None = None, pool: Path | None = None, out_root: Path | None = None, sample: int = 40,
        z19_mb: int = 100, seed: int = 0, workers: int = 6, max_gb: float = 12.0,
        min_free_gb: float = 8.0) -> Path:  # fmt: skip
    store, pool = store or parquet_pool.store_dir(), pool or POOL
    wdir = paths.SHARED / "pool-storage" if out_root is None else out_root / "work"
    lim = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=workers)
    files: list[dict[str, Any]] = [
             {"no": i, "name": p.relative_to(store).as_posix(), "file": str(p), "day": p.parent.name[5:],
              "part": int(p.stem.split("-")[1]), "traces": str(store / "traces.parquet")}
             for i, p in enumerate(sorted(store.glob("date=*/*.parquet")))]  # fmt: skip
    ident = {f["name"]: Path(f["file"]).stat().st_size for f in files}
    ident_p = wdir / "files.json"
    if ident_p.exists() and json.loads(ident_p.read_text()) != ident:
        raise SystemExit(f"{wdir} was computed from another store; move it away first")
    for d in ("maps", "firsts"):
        (wdir / d).mkdir(parents=True, exist_ok=True)
    ident_p.write_text(json.dumps(ident))
    peaks = [0]

    def each(fn: Callable[[Any], Any], jobs: list[guarded.Job], what: str) -> Iterator[Any]:
        for n, r in enumerate(guarded.run(fn, jobs, lim), 1):
            if r.status != "ok":
                raise RuntimeError(f"{what} {r.id} {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
            peaks.append(r.peak)
            if n % 100 == 0 or n == len(jobs):
                print(f"{what} [{n}/{len(jobs)}] largest job {max(peaks) / GB:.1f} GB", flush=True)
            yield r.value

    todo = [guarded.Job(f["name"], {**f, "out": str(wdir / "maps" / f"{f['no']:05d}.parquet"), "mem": 3.0},
                        int((0.5 + min(2.5, 12 * ident[f["name"]] / GB)) * GB))
            for f in files if not (wdir / "maps" / f"{f['no']:05d}.parquet").exists()]  # fmt: skip
    list(each(_map, todo, "map"))
    tot: dict[str, list[float]] = defaultdict(lambda: [0.0] * 5)
    jobs = [guarded.Job(f"part-{k:02d}", {"part": k, "maps": str(wdir / "maps"), "mem": 3.0,
                                          "out": str(wdir / "firsts" / f"{k:02d}.parquet")}, int(3.5 * GB))
            for k in range(PARTS)]  # fmt: skip
    for rows in each(_reduce, jobs, "reduce"):
        for repo, *v in rows:
            tot[repo] = [x + y for x, y in zip(tot[repo], v, strict=True)]
    keys = ("messages", "bytes", "one_per_run", "one_per_source", "one_overall")
    by = {k: dict(zip(keys, map(round, v), strict=True)) for k, v in sorted(tot.items(), key=lambda kv: -kv[1][1])}
    everything = {k: sum(v[k] for v in by.values()) for k in keys}
    picked = random.Random(f"{seed}:floors").sample(files, min(sample, len(files)))
    fj = [guarded.Job(f["name"], {**f, "pool": str(pool), "firsts": str(wdir / "firsts"), "z19_bytes": z19_mb << 20,
                                  "mem": 2.0, "tmp": str(wdir / f"spill-{f['no']}")}, int(3.4 * GB))
          for f in picked]  # fmt: skip
    floors = sorted(each(_floor, fj, "floor"), key=lambda x: str(x["file"]))
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = (out_root or paths.RUNS / workload_pool.TIER / "storage") / f"{stamp}_{paths.EXPERIMENT}"
    out.mkdir(parents=True)
    sc = {
        "schema": "trace-bench/pool-storage/v1",
        "duplicates": {"all": everything, "by_source": by,
                       "note": "one_overall shares a message held by several sources equally between them"},
        "floors": {"files": len(floors), "seed": seed, "z19_mb_per_file": z19_mb, "rows": floors,
                   "ratios": {"b1_vs_per_run_zstd3": ratio(floors, "b1", "per_run_zstd3"),
                              "b1_vs_stream_zstd9_long": ratio(floors, "b1", "stream_zstd9_long"),
                              "zstd19_long_vs_zstd3": ratio(floors, "z19_sample", "z19_sample_zstd3"),
                              "stream_vs_per_run_zstd3": ratio(floors, "stream_zstd9_long", "per_run_zstd3"),
                              "first_copies_vs_all_messages": ratio(floors, "messages_first", "messages"),
                              "first_copies_vs_all_messages_zstd": ratio(floors, "messages_first_zstd",
                                                                         "messages_zstd")}},
        "manifest": {"files": len(files), "store_bytes": sum(ident.values()), "peak_bytes": max(peaks),
                     "git": runner._git(), "hardware": runner._hardware()},
    }  # fmt: skip
    (out / "scorecard.json").write_text(json.dumps(sc, indent=1))
    print(json.dumps({"all": everything, "ratios": sc["floors"]["ratios"]}, indent=1))  # type: ignore[index]
    return out
