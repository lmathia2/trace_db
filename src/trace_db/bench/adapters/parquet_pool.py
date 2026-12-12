"""B1 on the whole v3 pool: the same span-per-row Parquet, loaded file by file under a memory limit.

Every pooled trace is loaded, with the content the pool has and nothing added. Differences from
``parquet_spans`` (the rest of the schema, zstd level and row-group size are the same):

- Files are cut at ``PART_BYTES`` of canonical JSON. 98% of the pool has no timestamps and lands
  on day 1970-01-01, so a day is many files, each a contiguous trace_id range.
- The importers keep each source message in one attribute, ``trace_db.record``. It gets its own
  column (with its role and step), otherwise nearly all text would sit in the generic map.
- Rows of a trace sort by (start_time, step, span_id): without timestamps, (start_time, span_id)
  alone is a random order.
- ``traces.parquet`` lists every trace with its source, file and labels.

No shuffle is needed: the pool index gives the offset of every trace, so it is sorted once and
each output file is an independent job that reads just its own traces. A file is written to a
temporary name, read back, and renamed only when every trace in it rebuilds the canonical OTLP
digest recorded in the pool. A rerun loads only the files that are missing.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard

from trace_db.bench import guarded, paths
from trace_db.bench.adapters import parquet_spans as b1
from trace_db.bench.memory import GB
from trace_db.bench.pool import POOL
from trace_db.bench.semconv import PROMOTED
from trace_db.otlp import trace_digest

TIER = "v3-full"
PROMOTED_POOL: b1.Promoted = {
    **PROMOTED,
    "trace_db.record": ("record", "stringValue"),
    "trace_db.message.role": ("message_role", "stringValue"),
    "trace_db.step": ("step", "intValue"),
}
SCHEMA_POOL = b1.make_schema(PROMOTED_POOL)
COLS_POOL = {col: (key, kind) for key, (col, kind) in PROMOTED_POOL.items()}
PART_BYTES = 1 << 30  # canonical JSON per output file
BATCH_BYTES = 16 << 20  # canonical JSON held as Python objects at a time
JOB_BYTES = 512 << 20  # small days share a job up to this size

# Repos whose large files are fine-tuning or evaluation rows the agents generated, not agent runs.
TRAINING_REPOS = ("aisa-group/ResearchArena-Trajectories", "aisa-group/PostTrainBench-Trajectories")
TRAINING_MIN_ROWS = 50  # a file of these repos with more traces than this is such a table


def store_dir() -> Path:
    return paths.SHARED / "stores" / TIER / "parquet_pool"


def _pool_id(pool: Path) -> str:
    h = hashlib.sha256()
    for p in sorted((pool / "index").glob("*.jsonl")):
        h.update(f"{p.name} {p.stat().st_size}\n".encode())
    return h.hexdigest()


def _plan(a: tuple[str, str, int, float]) -> None:
    """Sort the pool index by (day, trace_id) and assign every trace to an output file."""
    import duckdb

    pool, store, part_bytes, mem_gb = a
    scratch = Path(store) / ".plan.tmp"
    con = duckdb.connect(
        config={"memory_limit": f"{mem_gb}GB", "threads": 4, "temp_directory": str(scratch)}
    )  # fmt: skip
    cols = {"trace_id": "VARCHAR", "day": "VARCHAR", "start_ns": "BIGINT", "repo": "VARCHAR", "path": "VARCHAR",
            "unit": "VARCHAR", "format": "VARCHAR", "harness": "VARCHAR", "n_spans": "BIGINT", "calls": "BIGINT",
            "canonical_bytes": "BIGINT", "sha256": "VARCHAR", "file": "VARCHAR", "offset": "BIGINT",
            "length": "BIGINT", "rt_ok": "BOOLEAN"}  # fmt: skip
    spec = ", ".join(f"'{k}': '{v}'" for k, v in cols.items())
    repos = ", ".join(f"'{r}'" for r in TRAINING_REPOS)
    tmp = Path(store) / "traces.parquet.tmp"
    con.execute(f"""
        COPY (
          WITH i AS (SELECT * FROM read_json('{pool}/index/*.jsonl', format='newline_delimited', columns={{{spec}}},
                                             maximum_object_size=67108864)),
          f AS (SELECT repo, path, count(*) > {TRAINING_MIN_ROWS} AS big FROM i WHERE repo IN ({repos}) GROUP BY ALL)
          SELECT i.trace_id, i.day,
                 ((sum(canonical_bytes) OVER (PARTITION BY day ORDER BY trace_id ROWS UNBOUNDED PRECEDING)
                   - canonical_bytes) // {part_bytes})::INTEGER AS part,
                 i.* EXCLUDE (trace_id, day), coalesce(f.big, false) AS training_rows
          FROM i LEFT JOIN f USING (repo, path) ORDER BY i.day, i.trace_id
        ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 50000)""")
    con.close()
    os.replace(tmp, Path(store) / "traces.parquet")


def _name(day: str, part: int) -> str:
    return f"date={day}/part-{part:05d}.parquet"


def _order(r: dict[str, Any]) -> tuple[int, int, str]:
    step = r.get("step")
    return r["start_time"], -1 if step is None else step, r["span_id"]


def _frames(pool: Path, metas: list[dict[str, Any]]) -> list[bytes]:
    """Compressed documents of ``metas``, read in pool order, returned in the given order."""
    out = [b""] * len(metas)
    fh, cur = None, ""
    for i in sorted(range(len(metas)), key=lambda i: (metas[i]["file"], metas[i]["offset"])):
        m = metas[i]
        if m["file"] != cur:
            if fh:
                fh.close()
            fh, cur = open(pool / m["file"], "rb"), m["file"]  # noqa: SIM115
        assert fh is not None
        fh.seek(m["offset"])
        out[i] = fh.read(m["length"])
    if fh:
        fh.close()
    return out


def write_file(pool: Path, metas: list[dict[str, Any]], path: Path, *, schema: pa.Schema = SCHEMA_POOL,
               promoted: b1.Promoted = PROMOTED_POOL, order: Any = _order) -> int:  # fmt: skip
    """Write the traces ``metas`` (sorted by trace_id) as one Parquet file; returns its row groups."""
    frames = _frames(pool, metas)
    dctx = zstandard.ZstdDecompressor()
    rows: list[dict[str, Any]] = []
    tables: list[pa.Table] = []
    batch = group = n_groups = 0
    with pq.ParquetWriter(path, schema, compression="zstd", compression_level=b1.ZSTD_LEVEL) as w:
        for i, m in enumerate(metas):
            doc = json.loads(dctx.decompress(frames[i]))
            frames[i] = b""
            tr = b1.span_rows(doc, promoted)
            del doc
            if order is not None:
                tr.sort(key=order)
            rows += tr
            batch += m["canonical_bytes"]
            last = i == len(metas) - 1
            if batch >= BATCH_BYTES or last:
                tables.append(b1.to_table(rows, schema, promoted))
                group += batch
                rows, batch = [], 0
            if tables and (group >= b1.ROW_GROUP_TARGET_BYTES or last):
                t = pa.concat_tables(tables)
                w.write_table(t, row_group_size=t.num_rows)
                n_groups += 1
                tables, group = [], 0
    return n_groups


def check_file(
    path: Path, metas: list[dict[str, Any]], cols: dict[str, tuple[str, str]] = COLS_POOL
) -> tuple[list[str], dict[str, list[str]]]:
    """Rebuild every trace from the file. Returns the ids that differ from the pool's digest, and
    the documents that hold spans of further trace ids (8 Exgentic runs recorded two): their rows
    stay together in the file, each with its own trace_id."""
    bad: list[str] = []
    mixed: dict[str, list[str]] = {}
    pf = pq.ParquetFile(path)
    todo = iter(metas)
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg)
        for name in ("start_time", "end_time"):
            i = t.schema.get_field_index(name)
            t = t.set_column(i, name, t.column(name).cast(pa.int64()))
        pos = 0
        while pos < t.num_rows:
            chunk, n, size = [], 0, 0
            while pos + n < t.num_rows and size < BATCH_BYTES:
                m = next(todo)
                chunk.append(m)
                n += m["n_spans"]
                size += m["canonical_bytes"]
            rows = t.slice(pos, n).to_pylist()
            pos += n
            at = 0
            for m in chunk:
                mine = rows[at : at + m["n_spans"]]
                at += m["n_spans"]
                if others := {r["trace_id"] for r in mine} - {m["trace_id"]}:
                    mixed[m["trace_id"]] = sorted(others)
                if trace_digest(b1.rows_to_doc(mine, cols)) != m["sha256"]:  # covers ids and span count
                    bad.append(m["trace_id"])
    return bad + [m["trace_id"] for m in todo], mixed


_META = ["trace_id", "canonical_bytes", "n_spans", "sha256", "file", "offset", "length"]


def _load(a: tuple[str, str, list[tuple[str, int]]]) -> list[dict[str, Any]]:
    """Write, check and publish the given output files."""
    pool, store = Path(a[0]), Path(a[1])
    done = []
    for day, part in a[2]:
        t0 = time.time()
        out = store / _name(day, part)
        if out.exists():
            continue
        metas = pq.read_table(store / "traces.parquet", columns=_META,
                              filters=[("day", "=", day), ("part", "=", part)]).to_pylist()  # fmt: skip
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".parquet.tmp")
        groups = write_file(pool, metas, tmp)
        t1 = time.time()
        bad, mixed = check_file(tmp, metas)
        bad_p = out.with_suffix(".bad.json")
        if bad:
            bad_p.write_text(json.dumps(bad))
            raise RuntimeError(f"{_name(day, part)}: {len(bad)} of {len(metas)} traces differ, see {bad_p.name}")
        os.replace(tmp, out)
        bad_p.unlink(missing_ok=True)
        done.append({"file": _name(day, part), "traces": len(metas), "spans": sum(m["n_spans"] for m in metas),
                     "canonical_bytes": sum(m["canonical_bytes"] for m in metas),
                     "pool_bytes": sum(m["length"] for m in metas), "bytes": out.stat().st_size,
                     "row_groups": groups, "mixed_ids": mixed, "write_s": round(t1 - t0, 2),
                     "check_s": round(time.time() - t1, 2)})  # fmt: skip
    return done


# Measured peaks: docs/BENCHMARK.md. A job holds one row group as Arrow and one batch (at least
# one whole trace) as Python objects.
BASE_BYTES = 900 << 20
TRACE_FACTOR = 9


def _jobs(pool: Path, store: Path) -> tuple[list[guarded.Job], dict[str, int]]:
    """Jobs for the files that are missing, and the totals of the whole plan."""
    import duckdb

    con = duckdb.connect(config={"memory_limit": "1GB", "threads": 2})
    files = con.execute(
        """SELECT day, part, count(*), sum(n_spans)::BIGINT, sum(canonical_bytes)::BIGINT,
                  max(canonical_bytes), sum(length)::BIGINT
           FROM read_parquet($1) GROUP BY 1, 2 ORDER BY 1, 2""",
        [str(store / "traces.parquet")],
    ).fetchall()
    con.close()
    totals = {"files": len(files), "traces": sum(f[2] for f in files), "spans": sum(f[3] for f in files),
              "canonical_bytes": sum(f[4] for f in files), "pool_bytes": sum(f[6] for f in files)}  # fmt: skip
    jobs: list[guarded.Job] = []
    batch: list[tuple[str, int]] = []
    size = longest = 0

    def close() -> None:
        nonlocal batch, size, longest
        if batch:
            est = BASE_BYTES + TRACE_FACTOR * max(0, longest - BATCH_BYTES)
            jobs.append(guarded.Job(_name(*batch[0]), (str(pool), str(store), batch), est))
        batch, size, longest = [], 0, 0

    for day, part, _n, _spans, nbytes, big, _len in files:
        if (store / _name(day, part)).exists():
            continue
        if size + nbytes > JOB_BYTES:
            close()
        batch.append((day, part))
        size, longest = size + nbytes, max(longest, big)
    close()
    return jobs, totals


def load(pool: Path = POOL, store: Path | None = None, workers: int = 8, max_gb: float = 16.0,
         min_free_gb: float = 8.0, limit: int | None = None,
         part_bytes: int = PART_BYTES) -> dict[str, Any]:  # fmt: skip
    """Load every pooled trace, all processes together under ``max_gb``. Resumable."""
    store = store or store_dir()
    store.mkdir(parents=True, exist_ok=True)
    limits = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=workers)
    with guarded.exclusive(store / ".load.lock"):
        for p in store.glob("date=*/*.tmp"):
            p.unlink()
        ident = {"pool": _pool_id(pool), "part_bytes": part_bytes, "schema": hashlib.sha256(
            str(SCHEMA_POOL).encode()).hexdigest()[:16]}  # fmt: skip
        ident_p = store / "plan.json"
        if not (store / "traces.parquet").exists() or not ident_p.exists():
            if any(store.glob("date=*/*.parquet")):
                raise SystemExit(f"{store} has data files but no plan; move it away first")
            mem = min(6.0, max_gb / 2)
            job = guarded.Job("plan", (str(pool), str(store), part_bytes, mem), int(min(mem + 2, max_gb * 0.75) * GB))
            (r,) = guarded.run(_plan, [job], limits)
            if r.status != "ok":
                raise RuntimeError(f"plan {r.status}: {r.value}")
            ident_p.write_text(json.dumps(ident, indent=1))
        elif json.loads(ident_p.read_text()) != ident:
            raise SystemExit(f"{store} was loaded from another pool or schema; move it away first")
        jobs, totals = _jobs(pool, store)
        print(f"plan: {totals}; {len(jobs)} jobs to do; memory limit {max_gb:g} GB", flush=True)
        jobs = jobs[:limit]
        failed: list[dict[str, Any]] = []
        sums: Counter[str] = Counter()
        t0 = time.time()
        with open(store / "files.jsonl", "a") as log, open(store / "memory.jsonl", "a") as mem_log:
            for done, r in enumerate(guarded.run(_load, jobs, limits), 1):
                rec = {"id": r.id, "status": r.status, "estimate": r.estimate, "peak": r.peak,
                       "seconds": round(r.seconds, 1)}  # fmt: skip
                mem_log.write(json.dumps(rec) + "\n")
                mem_log.flush()
                if r.status != "ok":
                    failed.append({**rec, "detail": r.value})
                    print(f"job {r.status}: {r.id} peak {r.peak / GB:.1f} GB {r.value or ''}", flush=True)
                    continue
                for f in r.value:
                    log.write(json.dumps(f) + "\n")
                    sums.update({k: f[k] for k in ("traces", "spans", "canonical_bytes", "pool_bytes", "bytes")})
                log.flush()
                if done % 25 == 0 or done == len(jobs):
                    print(f"[{done}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min; {dict(sums)}", flush=True)
        (store / "failed.json").write_text(json.dumps(failed, indent=1))
        return {"plan": totals, "loaded_now": dict(sums), "failed": len(failed)}


class ParquetPool(b1.ParquetSpans):
    """The loaded store, for footprint and queries. Loading is ``load`` above."""

    name = "parquet_pool"
    description = "B1 on the full v3 pool: span-per-row Parquet (zstd-3) + DuckDB"

    def store(self, tier: str) -> Path:
        return self.root or store_dir()

    def ingest(self, tier: str, exclude: set[str] | None = None) -> dict[str, Any]:
        raise SystemExit("use `trace-bench load-pool`")

    def footprint(self, tier: str) -> dict[str, Any]:
        out = super().footprint(tier)
        out["by_column"] = self.by_column(tier)
        return out

    def by_column(self, tier: str) -> dict[str, int]:
        size: dict[str, int] = defaultdict(int)
        for f in self.files(tier):
            md = pq.read_metadata(f)
            for rg in range(md.num_row_groups):
                g = md.row_group(rg)
                for c in range(g.num_columns):
                    col = g.column(c)
                    size[col.path_in_schema.split(".", 1)[0]] += col.total_compressed_size
        return dict(sorted(size.items(), key=lambda kv: -kv[1]))
