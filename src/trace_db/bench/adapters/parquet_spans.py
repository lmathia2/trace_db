"""B1 baseline: one row per span in Parquet, queried with DuckDB.

Modeled on the common OTel trace table (ClickHouse exporter ``otel_traces``, Tempo's
Parquet blocks): flat span rows, GenAI semconv attributes promoted to typed columns,
remaining attributes in string maps, prompts and tool payloads stored inline. No
locator index, no content dedup: every LLM span carries its full message history.

Layout: ``date=YYYY-MM-DD/part-0000.parquet`` by the UTC day a trace starts (a trace
never spans files), rows sorted by (trace_id, start_time, span_id) so row-group min/max
statistics can prune trace_id lookups; zstd level 3; ~128 MiB row groups.

Lossless: string attributes go to ``attributes``; other types are kept exactly as
canonical OTLP AnyValue JSON in ``attributes_typed``. Reconstruction must reproduce
the canonical OTLP digest of every trace (the fidelity gate).
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from trace_db.bench import corpus, paths
from trace_db.bench.adapters.base import Mode
from trace_db.bench.iocount import PROTOCOL, CountingFS
from trace_db.bench.semconv import PAYLOAD_KEYS, PROMOTED
from trace_db.otlp import any_kind, canonical_bytes, dumps_any, iter_spans, trace_digest, unix_nano_to_day

ROW_GROUP_TARGET_BYTES = 128 * 1024 * 1024
ZSTD_LEVEL = 3
RES_PROMOTED = {"service.name": "service_name"}

_STR_MAP = pa.map_(pa.string(), pa.string())
Promoted = dict[str, tuple[str, str]]  # attribute key -> (column, AnyValue kind)


def make_schema(promoted: Promoted) -> pa.Schema:
    return pa.schema(
        [
            ("trace_id", pa.string()),
            ("span_id", pa.string()),
            ("parent_span_id", pa.string()),
            ("trace_state", pa.string()),
            ("flags", pa.int64()),
            ("name", pa.string()),
            ("kind", pa.int8()),
            ("start_time", pa.timestamp("ns")),
            ("end_time", pa.timestamp("ns")),
            ("status_code", pa.int8()),
            ("status_message", pa.string()),
            ("service_name", pa.string()),
            ("resource_attributes", _STR_MAP),
            ("resource_attributes_typed", _STR_MAP),
            ("scope_name", pa.string()),
            ("scope_version", pa.string()),
            *[(col, pa.int64() if kind == "intValue" else pa.string()) for col, kind in promoted.values()],
            ("attributes", _STR_MAP),
            ("attributes_typed", _STR_MAP),
            (
                "events",
                pa.list_(
                    pa.struct(
                        [
                            ("time_unix_nano", pa.int64()),
                            ("name", pa.string()),
                            ("attributes_json", pa.string()),
                        ]
                    )
                ),
            ),
            (
                "links",
                pa.list_(
                    pa.struct(
                        [
                            ("trace_id", pa.string()),
                            ("span_id", pa.string()),
                            ("trace_state", pa.string()),
                            ("attributes_json", pa.string()),
                        ]
                    )
                ),  # fmt: skip
            ),
        ]
    )


SCHEMA = make_schema(PROMOTED)
_PROMOTED_COLS = {col: (key, kind) for key, (col, kind) in PROMOTED.items()}
_CATEGORY = {
    **{PROMOTED[k][0]: "payload" for k in PAYLOAD_KEYS},
    "attributes": "attributes",
    "attributes_typed": "attributes",
    "resource_attributes": "resource",
    "resource_attributes_typed": "resource",
    "events": "events",
    "links": "events",
}


def _split_attrs(
    attrs: list[dict[str, Any]], promoted: dict[str, tuple[str, str]]
) -> tuple[dict[str, Any], list[tuple[str, str]], list[tuple[str, str]]]:  # noqa: E501
    cols: dict[str, Any] = {}
    plain: list[tuple[str, str]] = []
    typed: list[tuple[str, str]] = []
    for kv in attrs:
        key, av = kv["key"], kv.get("value", {})
        kind = any_kind(av)
        if key in promoted and promoted[key][1] == kind and promoted[key][0] not in cols:
            v = av[kind]
            cols[promoted[key][0]] = int(v) if kind == "intValue" else v
        elif kind == "stringValue":
            plain.append((key, av[kind]))
        else:
            typed.append((key, dumps_any(av)))
    return cols, plain, typed


_RES_PROMOTED = {k: (col, "stringValue") for k, col in RES_PROMOTED.items()}


def span_rows(doc: dict[str, Any], promoted: Promoted = PROMOTED) -> list[dict[str, Any]]:
    rows = []
    for rattrs, scope, s in iter_spans(doc):
        rcols, rplain, rtyped = _split_attrs(rattrs, _RES_PROMOTED)
        cols, plain, typed = _split_attrs(s.get("attributes") or [], promoted)
        status = s.get("status") or {}
        rows.append(
            {
                "trace_id": s["traceId"],
                "span_id": s["spanId"],
                "parent_span_id": s.get("parentSpanId") or None,
                "trace_state": s.get("traceState") or None,
                "flags": s.get("flags"),
                "name": s.get("name", ""),
                "kind": int(s.get("kind", 0)),
                "start_time": int(s["startTimeUnixNano"]),
                "end_time": int(s["endTimeUnixNano"]),
                "status_code": int(status.get("code", 0)),
                "status_message": status.get("message") or None,
                **rcols,
                "resource_attributes": rplain,
                "resource_attributes_typed": rtyped,
                "scope_name": scope.get("name") or None,
                "scope_version": scope.get("version") or None,
                **cols,
                "attributes": plain,
                "attributes_typed": typed,
                "events": [
                    {
                        "time_unix_nano": int(e["timeUnixNano"]),
                        "name": e.get("name", ""),
                        "attributes_json": json.dumps(
                            e.get("attributes", []), separators=(",", ":"), ensure_ascii=False
                        ),
                    }
                    for e in s.get("events") or []
                ],  # fmt: skip
                "links": [
                    {
                        "trace_id": ln["traceId"],
                        "span_id": ln["spanId"],
                        "trace_state": ln.get("traceState"),
                        "attributes_json": json.dumps(
                            ln.get("attributes", []), separators=(",", ":"), ensure_ascii=False
                        ),
                    }
                    for ln in s.get("links") or []
                ],  # fmt: skip
            }
        )
    rows.sort(key=lambda r: (r["start_time"], r["span_id"]))
    return rows


def _row_weight(r: dict[str, Any]) -> int:
    return 512 + sum(len(r[PROMOTED[k][0]] or "") for k in PAYLOAD_KEYS if PROMOTED[k][0] in r)


_SURROGATE = re.compile("[\ud800-\udfff]")


def _replaced(s: str) -> str:
    return _SURROGATE.sub("\ufffd", s)


def _has_exact(typed: list[tuple[str, str]], key: str, shown: str) -> bool:
    """Is ``shown`` the readable copy of a value that ``escape_rows`` kept exactly in the typed map?"""
    return any(k == key and _SURROGATE.search(x := json.loads(v).get("stringValue", "")) and _replaced(x) == shown
               for k, v in typed)  # fmt: skip


def escape_rows(rows: list[dict[str, Any]], promoted: Promoted = PROMOTED) -> None:
    """Make rows with unpaired surrogates storable, in place and without loss.

    Such text (cut inside a character) has no UTF-8 form, so Parquet cannot hold it as a string.
    The exact value goes to the typed map as JSON, where it is an escape (``\\ud835``); a
    promoted column also keeps a readable copy with U+FFFD, so queries still see the text.
    """

    def js(s: str) -> str:
        return s.encode("utf-8", "backslashreplace").decode()

    def exact(v: str) -> str:
        return js(dumps_any({"stringValue": v}))

    for r in rows:
        for plain, typed, cols in (("attributes", "attributes_typed", promoted),
                                   ("resource_attributes", "resource_attributes_typed", _RES_PROMOTED)):  # fmt: skip
            t = [(k, js(v)) for k, v in r[typed]]
            t += [(k, exact(v)) for k, v in r[plain] if _SURROGATE.search(v)]
            r[plain] = [(k, v) for k, v in r[plain] if not _SURROGATE.search(v)]
            for key, (col, _kind) in cols.items():
                v = r.get(col)
                if isinstance(v, str) and _SURROGATE.search(v):
                    t.append((key, exact(v)))
                    r[col] = _replaced(v)
            r[typed] = t
        for x in (*r["events"], *r["links"]):
            x["attributes_json"] = js(x["attributes_json"])


def to_table(rows: list[dict[str, Any]], schema: pa.Schema = SCHEMA, promoted: Promoted = PROMOTED) -> pa.Table:
    try:
        return pa.Table.from_pylist(rows, schema)
    except UnicodeEncodeError:
        escape_rows(rows, promoted)
        return pa.Table.from_pylist(rows, schema)


def _merge_attrs(plain: list[tuple[str, str]], typed: list[tuple[str, str]], cols: dict[str, Any],
                 promoted: dict[str, tuple[str, str]]) -> list[dict[str, Any]]:  # fmt: skip
    out = [{"key": k, "value": {"stringValue": v}} for k, v in plain]
    out += [{"key": k, "value": json.loads(v)} for k, v in typed]
    for col, (key, kind) in promoted.items():
        v = cols.get(col)
        if v is not None and not (isinstance(v, str) and "\ufffd" in v and _has_exact(typed, key, v)):
            out.append({"key": key, "value": {kind: str(v) if kind == "intValue" else v}})
    return out


_RES_PROMOTED_COLS = {col: (k, "stringValue") for k, col in RES_PROMOTED.items()}


def row_to_span(
    r: dict[str, Any], promoted: dict[str, tuple[str, str]] = _PROMOTED_COLS
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Inverse of ``span_rows`` for one row: (resource, scope, span)."""
    resource = {"attributes": _merge_attrs(r["resource_attributes"], r["resource_attributes_typed"], r,
                                           _RES_PROMOTED_COLS)}  # fmt: skip
    scope = {k: v for k, v in (("name", r["scope_name"]), ("version", r["scope_version"])) if v}
    span: dict[str, Any] = {
        "traceId": r["trace_id"],
        "spanId": r["span_id"],
        "parentSpanId": r["parent_span_id"] or "",
        "traceState": r["trace_state"] or "",
        "flags": r["flags"] or 0,
        "name": r["name"],
        "kind": r["kind"],
        "startTimeUnixNano": str(r["start_time"]),
        "endTimeUnixNano": str(r["end_time"]),
        "attributes": _merge_attrs(r["attributes"], r["attributes_typed"], r, promoted),
        "events": [
            {
                "timeUnixNano": str(e["time_unix_nano"]),
                "name": e["name"],
                "attributes": json.loads(e["attributes_json"]),
            }
            for e in r["events"] or []
        ],  # fmt: skip
        "links": [
            {
                "traceId": ln["trace_id"],
                "spanId": ln["span_id"],
                "traceState": ln["trace_state"],
                "attributes": json.loads(ln["attributes_json"]),
            }
            for ln in r["links"] or []
        ],  # fmt: skip
        "status": {"code": r["status_code"], "message": r["status_message"] or ""},
    }
    return resource, scope, span


def rows_to_doc(rows: list[dict[str, Any]], promoted: dict[str, tuple[str, str]] = _PROMOTED_COLS) -> dict[str, Any]:
    groups: dict[str, dict[str, Any]] = {}
    for r in rows:
        resource, scope, span = row_to_span(r, promoted)
        key = json.dumps([resource, scope], sort_keys=True)
        g = groups.setdefault(key, {"resource": resource, "scopeSpans": [{"scope": scope, "spans": []}]})
        g["scopeSpans"][0]["spans"].append(span)
    return {"resourceSpans": list(groups.values())}


def _read_rows(pf: pq.ParquetFile, rg: int) -> list[dict[str, Any]]:
    t = pf.read_row_group(rg)
    for name in ("start_time", "end_time"):
        i = t.schema.get_field_index(name)
        t = t.set_column(i, name, t.column(name).cast(pa.int64()))
    rows: list[dict[str, Any]] = t.to_pylist()
    return rows


def _reconstruct_file(path: str) -> list[tuple[str, str]]:
    pf = pq.ParquetFile(path)
    by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rg in range(pf.num_row_groups):
        for r in _read_rows(pf, rg):
            by_trace[r["trace_id"]].append(r)
    return [(tid, trace_digest(rows_to_doc(rows))) for tid, rows in by_trace.items()]


class ParquetSpans:
    name = "parquet_spans"
    description = "B1 baseline: span-per-row Parquet (zstd-3, sorted by trace_id, daily files) + DuckDB"
    # Row groups close when the rows' *uncompressed* payload weight (see _row_weight) reaches this.
    row_group_target_bytes = ROW_GROUP_TARGET_BYTES
    write_page_index = False
    bloom_columns: tuple[str, ...] = ()

    def _writer_opts(self, n_rows: int) -> dict[str, Any]:
        opts: dict[str, Any] = {"compression": "zstd", "compression_level": ZSTD_LEVEL, "write_statistics": True}
        if self.write_page_index:
            opts["write_page_index"] = True
        if self.bloom_columns:
            opts["bloom_filter_options"] = {c: {"ndv": max(1, n_rows), "fpp": 0.01} for c in self.bloom_columns}
        return opts

    def __init__(self, root: Path | None = None):
        self.root = root  # override the store location (e.g. for append experiments)

    def store(self, tier: str) -> Path:
        return self.root or paths.store_dir(tier, self.name)

    def files(self, tier: str) -> list[Path]:
        return sorted(self.store(tier).glob("date=*/*.parquet"))

    # ----------------------------------------------------------------- ingest
    _ndv_hint = 1 << 16  # bloom filter NDV per row group (only used when bloom_columns is set)

    def ingest(self, tier: str, exclude: set[str] | None = None) -> dict[str, Any]:
        cdir = paths.corpus_dir(tier)
        out = self.store(tier)
        if out.exists():
            import shutil

            shutil.rmtree(out)
        n_traces = n_spans = n_groups = 0
        for src in sorted((cdir / "otlp").glob("date=*.jsonl.zst")):
            day = src.name.split("=", 1)[1].split(".", 1)[0]
            ddir = out / f"date={day}"
            ddir.mkdir(parents=True)
            writer = pq.ParquetWriter(ddir / "part-0000.parquet", SCHEMA,
                                      **self._writer_opts(self._ndv_hint))  # fmt: skip
            buf: list[dict[str, Any]] = []
            weight = 0
            last_trace = ""
            for doc in corpus.iter_file_traces(src):
                rows = span_rows(doc)
                if exclude and rows and rows[0]["trace_id"] in exclude:
                    continue
                if rows and rows[0]["trace_id"] < last_trace:
                    raise RuntimeError("corpus not sorted by trace_id within day")
                last_trace = rows[0]["trace_id"] if rows else last_trace
                buf.extend(rows)
                weight += sum(_row_weight(r) for r in rows)
                n_traces += 1
                n_spans += len(rows)
                if weight >= self.row_group_target_bytes:
                    writer.write_table(to_table(buf), row_group_size=len(buf))
                    n_groups += 1
                    buf, weight = [], 0
            if buf:
                writer.write_table(to_table(buf), row_group_size=len(buf))
                n_groups += 1
            writer.close()
        return {
            "traces": n_traces,
            "spans": n_spans,
            "row_groups": n_groups,
            "files": len(self.files(tier)),
        }

    def append(self, tier: str, docs: list[dict[str, Any]], batch: int) -> dict[str, Any]:
        """Commit a small batch as new files (one per day touched): write temp, then atomic rename.

        This is the baseline's only append path: no compaction, so each batch adds files.
        """
        by_day: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for doc in docs:
            rows = span_rows(doc)
            if rows:
                day = unix_nano_to_day(min(r["start_time"] for r in rows))
                by_day[day].extend(rows)
        written = 0
        for day, rows in sorted(by_day.items()):
            rows.sort(key=lambda r: (r["trace_id"], r["start_time"], r["span_id"]))
            ddir = self.store(tier) / f"date={day}"
            ddir.mkdir(parents=True, exist_ok=True)
            final = ddir / f"part-append-{batch:05d}.parquet"
            tmp = final.with_suffix(".parquet.tmp")
            pq.write_table(to_table(rows), tmp, **self._writer_opts(len(rows)))
            with open(tmp, "rb") as fh:
                os.fsync(fh.fileno())
            os.replace(tmp, final)
            written += final.stat().st_size
        return {"files": len(by_day), "bytes": written}

    # ----------------------------------------------------------------- footprint
    def footprint(self, tier: str) -> dict[str, Any]:
        by_cat: dict[str, int] = defaultdict(int)
        total = 0
        for f in self.files(tier):
            size = f.stat().st_size
            total += size
            md = pq.ParquetFile(f).metadata
            chunks = 0
            for rg in range(md.num_row_groups):
                g = md.row_group(rg)
                for c in range(g.num_columns):
                    col = g.column(c)
                    top = col.path_in_schema.split(".", 1)[0]
                    by_cat[_CATEGORY.get(top, "structure")] += col.total_compressed_size
                    chunks += col.total_compressed_size
            by_cat["file_overhead"] += size - chunks
        return {"total_bytes": total, "by_category": dict(sorted(by_cat.items()))}

    # ----------------------------------------------------------------- fidelity
    def reconstruct(self, tier: str) -> Iterator[tuple[str, str]]:
        files = [str(f) for f in self.files(tier)]
        with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as ex:
            for res in ex.map(_reconstruct_file, files):
                yield from res

    def reconstruct_doc(self, tier: str, trace_id: str) -> dict[str, Any] | None:
        """One trace rebuilt from the store (used to explain fidelity failures)."""
        conn = self.connect(tier, "warm", 2)
        try:
            t = conn.con.sql(SQL["Q7_reconstruct"], params={"trace_id": trace_id}).to_arrow_table()
        finally:
            conn.close()
        return rows_to_doc(t.to_pylist()) if t.num_rows else None

    # ----------------------------------------------------------------- queries
    def connect(self, tier: str, mode: Mode, threads: int) -> DuckConn:
        return DuckConn([str(f.resolve()) for f in self.files(tier)], mode, threads)

    def settings(self) -> dict[str, Any]:
        return {
            "duckdb": duckdb.__version__,
            "pyarrow": pa.__version__,
            "parquet": {"compression": f"zstd-{ZSTD_LEVEL}",
                        "row_group_target_uncompressed_payload_bytes": self.row_group_target_bytes,
                        "page_index": self.write_page_index, "bloom_filters": list(self.bloom_columns),
                        "partitioning": "date=YYYY-MM-DD by trace start", "sort": "trace_id, start_time, span_id"},
        }  # fmt: skip


SQL = {
    "Q7_reconstruct": """
        SELECT * REPLACE (epoch_ns(start_time) AS start_time, epoch_ns(end_time) AS end_time)
        FROM spans WHERE trace_id = $trace_id ORDER BY start_time, span_id""",
    "Q1_trace_open": """
        SELECT span_id, coalesce(parent_span_id, ''), name, kind, epoch_ns(start_time), epoch_ns(end_time),
               status_code, gen_ai_operation_name, gen_ai_request_model, gen_ai_usage_input_tokens,
               gen_ai_usage_output_tokens, gen_ai_tool_name
        FROM spans WHERE trace_id = $trace_id ORDER BY start_time, span_id""",
    "Q2_call_input": """
        SELECT gen_ai_input_messages FROM spans
        WHERE trace_id = $trace_id AND span_id = $span_id AND gen_ai_input_messages <> ''""",
    "Q3_filter": """
        SELECT trace_id, span_id FROM spans
        WHERE start_time >= make_timestamp_ns($t0) AND start_time < make_timestamp_ns($t1)
          AND gen_ai_operation_name = $op
          AND ($model IS NULL OR gen_ai_request_model = $model)
          AND ($status IS NULL OR status_code = $status)
          AND ($tool IS NULL OR gen_ai_tool_name = $tool)""",
    "Q4_text_search": """
        SELECT trace_id, count(*) FROM spans
        WHERE contains(status_message, $phrase) OR contains(error_type, $phrase)
           OR contains(gen_ai_tool_call_result, $phrase)
        GROUP BY trace_id""",
    "Q5_groups": """
        SELECT list(span_id ORDER BY start_time, span_id), list(status_code ORDER BY start_time, span_id)
        FROM spans
        WHERE trace_id = $trace_id AND gen_ai_operation_name = 'chat' AND gen_ai_input_messages <> ''
        GROUP BY coalesce(parent_span_id, ''), md5(gen_ai_input_messages)
        HAVING count(*) >= 2""",
    "Q5_root": """
        SELECT events FROM spans WHERE trace_id = $trace_id AND parent_span_id IS NULL
        ORDER BY start_time, span_id LIMIT 1""",
    "Q6_by_benchmark_model": """
        SELECT resource_attributes['exgentic.row.benchmark'], gen_ai_request_model, count(*),
               count(*) FILTER (WHERE status_code = 2), sum(gen_ai_usage_input_tokens)::BIGINT,
               sum(gen_ai_usage_output_tokens)::BIGINT, max(gen_ai_usage_input_tokens)
        FROM spans WHERE gen_ai_operation_name = 'chat' GROUP BY 1, 2""",
    "Q6_by_benchmark_harness": """
        SELECT resource_attributes['exgentic.row.benchmark'], resource_attributes['exgentic.row.harness'],
               count(DISTINCT trace_id),
               count(DISTINCT trace_id) FILTER (WHERE resource_attributes_typed['exgentic.row.success']
                                                      = '{"boolValue":true}')
        FROM spans GROUP BY 1, 2""",
    "Q6_by_tool": """
        SELECT gen_ai_tool_name, count(*), count(*) FILTER (WHERE status_code = 2)
        FROM spans WHERE gen_ai_operation_name = 'execute_tool' GROUP BY 1""",
}


class DuckConn:
    def __init__(self, files: list[str], mode: Mode, threads: int):
        self.mode = mode
        # Accounting runs single-threaded so read-call counts are stable run to run.
        self.con = duckdb.connect(config={"threads": 1 if mode.startswith("accounting") else threads})
        self.fs: CountingFS | None = None
        if mode in ("accounting", "accounting_prefetch", "warm_counted"):
            self.fs = CountingFS()
            self.con.register_filesystem(self.fs)
            if mode.startswith("accounting"):
                self.con.execute("SET enable_external_file_cache = false")
            if mode == "accounting":
                # DuckDB's parquet prefetch coalesces ranges speculatively and nondeterministically
                # (same query, same file: 7.9-8.5 MB vs 1.05 MB demand-read); off = deterministic
                self.con.execute("SET disable_parquet_prefetching = true")
            files = [f"{PROTOCOL}://{f}" for f in files]
        file_list = ", ".join("'" + f.replace("'", "''") + "'" for f in files)
        self.con.execute(f"CREATE VIEW spans AS SELECT * FROM read_parquet([{file_list}])")
        if self.fs:
            self.fs.reset()

    def _q(self, name: str, params: dict[str, Any]) -> list[tuple[Any, ...]]:
        sql = SQL[name]
        used = {k: v for k, v in params.items() if f"${k}" in sql}
        rows: list[tuple[Any, ...]] = self.con.execute(sql, used).fetchall()
        return rows

    def run(self, q: dict[str, Any]) -> Any:
        import hashlib

        c, p = q["class"], q["params"]
        if c == "Q1_trace_open":
            return [list(r) for r in self._q(c, p)]
        if c == "Q2_call_input":
            rows = self._q(c, p)
            if not rows:
                return None
            data = rows[0][0].encode()
            return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        if c in ("Q3_filter", "Q4_text_search"):
            return self._q(c, p)
        if c == "Q5_retry_chain":
            groups = [{"spans": s, "status": st} for s, st in self._q("Q5_groups", p)]
            root = self._q("Q5_root", p)
            outcome = None
            if root:
                from trace_db.bench.semconv import score_outcome

                events = [{"name": e["name"], "attributes": json.loads(e["attributes_json"])} for e in root[0][0]]
                outcome = score_outcome(events)
            return {"groups": groups, "outcome": outcome}
        if c == "Q6_cohort":
            return self._q(f"Q6_{p['variant']}", p)
        if c == "Q7_reconstruct":
            t = self.con.sql(SQL["Q7_reconstruct"], params={"trace_id": p["trace_id"]}).to_arrow_table()
            if t.num_rows == 0:
                return None
            data = canonical_bytes(rows_to_doc(t.to_pylist()))
            return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        raise ValueError(c)

    def io(self) -> dict[str, int] | None:
        return self.fs.snapshot() if self.fs else None

    def cursor(self) -> DuckConn:
        """A per-thread cursor on the same database (shares its caches) for concurrent runs."""
        c = object.__new__(DuckConn)
        c.mode, c.fs, c.con = self.mode, self.fs, self.con.cursor()
        return c

    def close(self) -> None:
        self.con.close()
        if self.fs is not None:
            self.fs.close_all()


def layout_variant(spec: str, root: Path | None = None) -> ParquetSpans:
    """B1 with layout knobs from ``rg=<MiB>,pi=<0|1>,bloom=<ndv|0>``; the name keeps the spec.

    rg     row-group target in MiB of uncompressed payload weight (B1: 128)
    pi     write the Parquet page index
    bloom  bloom filters on trace_id and span_id with this NDV per row group (0 = none)
    """
    kv = dict(part.split("=", 1) for part in spec.split(",") if part)
    unknown = set(kv) - {"rg", "pi", "bloom"}
    if unknown:
        raise SystemExit(f"unknown layout knobs {sorted(unknown)}; use rg, pi, bloom")
    a = ParquetSpans(root)
    a.name = f"parquet_spans@{spec}"
    a.row_group_target_bytes = int(float(kv.get("rg", 128)) * 1024 * 1024)
    a.write_page_index = kv.get("pi", "0") == "1"
    ndv = int(kv.get("bloom", "0"))
    a.bloom_columns = ("trace_id", "span_id") if ndv else ()
    a._ndv_hint = max(1, ndv)
    a.description = f"B1 layout variant {spec}"
    return a
