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
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard

from trace_db.bench import guarded, paths, s3local
from trace_db.bench.adapters import parquet_spans as b1
from trace_db.bench.adapters import pool_search
from trace_db.bench.adapters.base import Mode
from trace_db.bench.iocount import PROTOCOL
from trace_db.bench.memory import GB
from trace_db.bench.pool import POOL
from trace_db.bench.semconv import PROMOTED, score_outcome
from trace_db.bench.workload_pool import input_digest
from trace_db.bench.workload_search import SEARCH_CLASSES
from trace_db.manifests import expand_call, input_ids
from trace_db.otlp import canonical_bytes, trace_digest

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


def _pool_files(pool: Path) -> dict[str, int]:
    return {p.name: p.stat().st_size for p in sorted((pool / "index").glob("*.jsonl"))}


def _files_id(files: dict[str, int]) -> str:
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(f"{name} {files[name]}\n".encode())
    return h.hexdigest()


def _pool_id(pool: Path) -> str:
    return _files_id(_pool_files(pool))


def _plan(a: tuple[str, str, int, float, list[str] | None]) -> None:
    """Sort the pool index by (day, trace_id) and assign every trace to an output file.

    With ``new`` (index files added to the pool since the store was planned) the existing files
    keep their traces and the new traces go to further files of their days."""
    import duckdb

    pool, store, part_bytes, mem_gb, new = a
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
    cur, tmp = Path(store) / "traces.parquet", Path(store) / "traces.parquet.tmp"
    files = f"'{pool}/index/*.jsonl'" if new is None else str([f"{pool}/index/{n}" for n in new])
    old = "" if new is None else f"UNION ALL SELECT * FROM read_parquet('{cur}')"
    # a rerun after a crash between the two renames must not add the same traces twice
    fresh = "" if new is None else f"WHERE file NOT IN (SELECT DISTINCT file FROM read_parquet('{cur}'))"
    con.execute("CREATE TEMP TABLE parts (day VARCHAR, first INTEGER)")
    if new is not None:
        con.execute(f"INSERT INTO parts SELECT day, max(part) + 1 FROM read_parquet('{cur}') GROUP BY 1")
    con.execute(f"""
        COPY (
          WITH i AS (SELECT * FROM read_json({files}, format='newline_delimited', columns={{{spec}}},
                                             maximum_object_size=67108864) {fresh}),
          f AS (SELECT repo, path, count(*) > {TRAINING_MIN_ROWS} AS big FROM i WHERE repo IN ({repos}) GROUP BY ALL)
          SELECT * FROM (
          SELECT i.trace_id, i.day,
                 (coalesce(parts.first, 0) +
                  (sum(canonical_bytes) OVER (PARTITION BY i.day ORDER BY trace_id ROWS UNBOUNDED PRECEDING)
                   - canonical_bytes) // {part_bytes})::INTEGER AS part,
                 i.* EXCLUDE (trace_id, day), coalesce(f.big, false) AS training_rows
          FROM i LEFT JOIN f USING (repo, path) LEFT JOIN parts ON parts.day = i.day
          {old}) ORDER BY day, trace_id
        ) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 50000)""")
    con.close()
    os.replace(tmp, cur)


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


def added_files(pool: Path, ident_p: Path, ident: dict[str, Any], files: dict[str, int]) -> list[str]:
    """Index files the pool gained since ``ident_p`` was written. Any other change is refused."""
    was = json.loads(ident_p.read_text())
    before = was.pop("index", None)
    if was == ident:
        return []
    if before is None:  # written before the file list was kept: the files older than the plan
        at = ident_p.stat().st_mtime
        before = {n: s for n, s in files.items() if (pool / "index" / n).stat().st_mtime <= at}
    same = all(files.get(n) == s for n, s in before.items()) and _files_id(before) == was["pool"]
    if not same or {**was, "pool": ""} != {**ident, "pool": ""}:
        raise SystemExit(f"{ident_p.parent} was built from another pool or with other settings; move it away first")
    return sorted(set(files) - set(before))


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
        files = _pool_files(pool)
        ident = {"pool": _files_id(files), "part_bytes": part_bytes, "schema": hashlib.sha256(
            str(SCHEMA_POOL).encode()).hexdigest()[:16]}  # fmt: skip
        ident_p = store / "plan.json"
        if not (store / "traces.parquet").exists() or not ident_p.exists():
            if any(store.glob("date=*/*.parquet")):
                raise SystemExit(f"{store} has data files but no plan; move it away first")
            new = None
        else:
            new = added_files(pool, ident_p, ident, files)
        if new is None or new:
            mem = min(6.0, max_gb / 2)
            job = guarded.Job("plan", (str(pool), str(store), part_bytes, mem, new),
                              int(min(mem + 2, max_gb * 0.75) * GB))  # fmt: skip
            (r,) = guarded.run(_plan, [job], limits)
            if r.status != "ok":
                raise RuntimeError(f"plan {r.status}: {r.value}")
            tmp_p = ident_p.with_suffix(".tmp")
            tmp_p.write_text(json.dumps({**ident, "index": files}, indent=1))
            os.replace(tmp_p, ident_p)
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


# Mirrors ``workload_pool``'s definitions. ``traces.parquet`` is the dimension table for a trace's
# source; the eight ids it lacks are the second ids of Exgentic runs.
_SOURCE = "coalesce(resource_attributes['trace_db.source.repo'], 'Exgentic/traces-v2')"
SQL_POOL = {
    "Q1_trace_open": """
        SELECT span_id, coalesce(parent_span_id, ''), name, kind, epoch_ns(start_time), epoch_ns(end_time),
               status_code, gen_ai_operation_name, gen_ai_request_model, gen_ai_usage_input_tokens,
               gen_ai_usage_output_tokens, gen_ai_tool_name, step, message_role
        FROM spans WHERE trace_id = $trace_id ORDER BY start_time, coalesce(step, -1), span_id""",
    "Q2_calls": """
        SELECT span_id, parent_span_id, epoch_ns(start_time), status_code,
               attributes['trace_db.input.manifest.base'],
               (attributes_typed['trace_db.input.manifest.keep']::JSON ->> '$.intValue')::BIGINT,
               attributes['trace_db.input.manifest.add'], attributes['trace_db.input.provenance']
        FROM spans WHERE trace_id = $trace_id AND gen_ai_operation_name = 'chat'""",
    "Q2_records": """
        SELECT span_id, record FROM spans WHERE trace_id = $trace_id AND list_contains($ids, span_id)""",
    "Q2_logged": """
        SELECT gen_ai_input_messages, record FROM spans WHERE trace_id = $trace_id AND span_id = $span_id""",
    "Q3_filter": """
        SELECT trace_id, span_id FROM spans
        WHERE ($t0 IS NULL OR start_time >= make_timestamp_ns($t0))
          AND ($t1 IS NULL OR start_time < make_timestamp_ns($t1))
          AND gen_ai_operation_name = $op
          AND ($model IS NULL OR gen_ai_request_model = $model)
          AND ($status IS NULL OR status_code = $status)
          AND ($tool IS NULL OR gen_ai_tool_name = $tool)""",
    "Q4_text_search": """
        WITH hits AS MATERIALIZED (
          SELECT trace_id, count(*) AS n FROM spans
          WHERE contains(record, $phrase) OR contains(gen_ai_tool_call_result, $phrase)
             OR contains(error_type, $phrase) OR contains(status_message, $phrase)
          GROUP BY trace_id)
        SELECT coalesce(t.repo, 'Exgentic/traces-v2'), sum(n)::BIGINT, count(*)
        FROM hits LEFT JOIN traces t USING (trace_id) GROUP BY 1""",
    "Q5_observed": """
        SELECT span_id, md5(gen_ai_input_messages) FROM spans
        WHERE trace_id = $trace_id AND gen_ai_operation_name = 'chat' AND gen_ai_input_messages <> ''""",
    "Q5_root": """
        SELECT attributes['trace_db.outcome'], events FROM spans
        WHERE trace_id = $trace_id AND parent_span_id IS NULL ORDER BY start_time, span_id LIMIT 1""",
    "Q6_by_source": f"""
        WITH s AS (SELECT trace_id, {_SOURCE} AS source, count(*) AS n,
                          count(*) FILTER (WHERE gen_ai_operation_name = 'chat') AS calls,
                          count(*) FILTER (WHERE gen_ai_operation_name = 'chat' AND status_code = 2) AS errors,
                          count(*) FILTER (WHERE gen_ai_operation_name = 'execute_tool') AS tools
                   FROM spans GROUP BY 1, 2)
        SELECT source, count(*), sum(n)::BIGINT, sum(calls)::BIGINT, sum(errors)::BIGINT, sum(tools)::BIGINT
        FROM s GROUP BY 1""",
    "Q6_by_source_model": f"""
        SELECT {_SOURCE}, gen_ai_request_model, count(*), count(*) FILTER (WHERE status_code = 2),
               sum(gen_ai_usage_input_tokens)::BIGINT, sum(gen_ai_usage_output_tokens)::BIGINT,
               max(gen_ai_usage_input_tokens)
        FROM spans WHERE gen_ai_operation_name = 'chat' GROUP BY 1, 2""",
    "Q6_by_tool": b1.SQL["Q6_by_tool"],
    "Q6_by_outcome": f"""
        SELECT {_SOURCE}, attributes['trace_db.outcome'] AS outcome, count(*) FROM spans
        WHERE parent_span_id IS NULL AND outcome IS NOT NULL GROUP BY 1, 2""",
    "Q7_reconstruct": b1.SQL["Q7_reconstruct"],
}
MEMORY_GB = 10.0  # engine memory; text search needs this much at 6 threads
THREADS = 6


class PoolConn(b1.DuckConn):
    """The pool workload on one DuckDB connection. Input manifests are followed with the core
    library (``trace_db.manifests``): SQL fetches the trace's calls, then just the records needed."""

    def __init__(self, files: list[str], traces: str, mode: Mode, threads: int, memory_gb: float = MEMORY_GB):
        super().__init__(files, mode, threads)
        self.answer: bytes | None = None  # full text of the last Q2 or Q7 answer, which return its digest
        self.con.execute(f"SET memory_limit = '{memory_gb}GB'")
        self.con.execute(f"SET threads = {threads}")  # the caller chooses, also for accounting
        self.con.execute("SET preserve_insertion_order = false")
        self.con.execute("SET enable_progress_bar = false")
        self.con.execute(f"SET temp_directory = '{Path(traces).parent / '.duckdb.tmp'}'")
        src = f"{PROTOCOL}://{traces}" if self.fs else traces
        self.con.execute(f"CREATE VIEW traces AS SELECT * FROM read_parquet('{src}')")
        if self.fs:
            self.fs.reset()

    def cursor(self) -> PoolConn:
        c = object.__new__(PoolConn)
        c.mode, c.fs, c.con, c.answer = self.mode, self.fs, self.con.cursor(), None
        return c

    def _text(self, parts: list[str]) -> Any:
        self.answer = "".join(parts).encode()
        return input_digest(parts)

    def _sql(self, name: str, params: dict[str, Any]) -> list[tuple[Any, ...]]:
        sql = SQL_POOL[name]
        rows: list[tuple[Any, ...]] = self.con.execute(
            sql, {k: v for k, v in params.items() if f"${k}" in sql}
        ).fetchall()
        return rows

    def calls(self, p: dict[str, Any]) -> list[tuple[Any, ...]]:
        """Model calls of a trace: span, parent, start, status, manifest base/keep/add, provenance."""
        return self._sql("Q2_calls", p)

    def _input(self, p: dict[str, Any]) -> Any:
        calls = {r[0]: r for r in self._sql("Q2_calls", p)}
        c = calls.get(p["span_id"])
        if c is None:
            return None
        if c[6] is not None:
            deltas = {k: (r[4], r[5], json.loads(r[6])) for k, r in calls.items() if r[6] is not None}
            ids = expand_call(deltas, p["span_id"])
            records = dict(self._sql("Q2_records", {**p, "ids": sorted(set(ids))}))
            return self._text([records[i] for i in ids])
        ((messages, record),) = self._sql("Q2_logged", p)
        if messages:
            return self._text([messages])
        return self._text([record]) if c[7] == "observed" else None

    def _retries(self, p: dict[str, Any]) -> dict[str, Any]:
        calls = self._sql("Q2_calls", p)
        key: dict[str, Any] = dict(self._sql("Q5_observed", p))
        key |= input_ids({r[0]: (r[4], r[5], json.loads(r[6])) for r in calls if r[6] is not None})
        groups: dict[Any, list[tuple[int, str, int]]] = defaultdict(list)
        for r in calls:
            if key.get(r[0]):
                groups[(r[1], key[r[0]])].append((r[2], r[0], r[3]))
        outcome = None
        for label, events in self._sql("Q5_root", p):
            if label is not None:
                outcome = {"label": label, "value": None}
            else:
                ev = [{"name": e["name"], "attributes": json.loads(e["attributes_json"])} for e in events or []]
                outcome = score_outcome(ev)
        return {"groups": [{"spans": [x[1] for x in sorted(g)], "status": [x[2] for x in sorted(g)]}
                           for g in groups.values() if len(g) > 1], "outcome": outcome}  # fmt: skip

    def run(self, q: dict[str, Any]) -> Any:
        c, p = q["class"], q["params"]
        self.answer = None
        if c in SEARCH_CLASSES:
            return pool_search.run(self, q)
        if c == "Q2_call_input":
            return self._input(p)
        if c == "Q5_retry_chain":
            return self._retries(p)
        if c == "Q3_filter" and p["source"] is not None:
            # the source is a trace property: semi-join the trace list
            sql = SQL_POOL[c] + " AND trace_id IN (SELECT trace_id FROM traces WHERE repo = $source)"
            return self.con.execute(sql, p).fetchall()
        if c == "Q6_cohort":
            return self._sql(f"Q6_{p['variant']}", p)
        if c == "Q7_reconstruct":
            rows = self.con.sql(SQL_POOL[c], params=p).to_arrow_table().to_pylist()
            data = canonical_bytes(b1.rows_to_doc(rows, COLS_POOL)) if rows else b""
            self.answer = data
            return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)} if rows else None
        return [list(r) for r in self._sql(c, p)]


class S3PoolConn(PoolConn):
    """The same files, read from the simulated S3. ``names`` are the paths of the step files below ``root``."""

    def __init__(self, root: str, names: list[str], mode: Mode, threads: int, memory_gb: float, port: int):
        import duckdb

        self.mode, self.fs, self.answer = mode, None, None
        self.con = duckdb.connect(config={"threads": threads, "memory_limit": f"{memory_gb}GB", **s3local.DUCK})
        s3local.prepare(self.con, port)
        self.con.execute("SET preserve_insertion_order = false")
        self.con.execute("SET enable_progress_bar = false")
        self.con.execute(f"SET temp_directory = '{Path(tempfile.gettempdir()) / f'trace_db.{os.getpid()}.tmp'}'")
        files = ", ".join(f"'{root}/{n}'" for n in names)
        self.con.execute(f"CREATE VIEW spans AS SELECT * FROM read_parquet([{files}])")
        self.con.execute(f"CREATE VIEW traces AS SELECT * FROM read_parquet('{root}/traces.parquet')")


class ParquetPool(b1.ParquetSpans):
    """The loaded store, for footprint and queries. Loading is ``load`` above."""

    name = "parquet_pool"
    description = "B1 on the full v3 pool: span-per-row Parquet (zstd-3) + DuckDB"

    def store(self, tier: str) -> Path:
        return self.root or store_dir()

    def ingest(self, tier: str, exclude: set[str] | None = None) -> dict[str, Any]:
        raise SystemExit("use `trace-bench load-pool`")

    def connect(self, tier: str, mode: Mode, threads: int = THREADS, memory_gb: float = MEMORY_GB) -> PoolConn:
        root = self.store(tier).resolve()
        return PoolConn([str(f.resolve()) for f in self.files(tier)], str(root / "traces.parquet"), mode, threads,
                        memory_gb)  # fmt: skip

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

    def settings(self) -> dict[str, Any]:
        out = super().settings()
        out["parquet"] |= {"sort": "trace_id, start_time, step, span_id", "file_canonical_bytes": PART_BYTES,
                           "extra_columns": sorted(set(COLS_POOL) - set(b1._PROMOTED_COLS))}  # fmt: skip
        return out
