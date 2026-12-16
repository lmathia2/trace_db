"""The strong baseline: Parquet files with a run lookup, deduplicated texts and a word index, read with DuckDB.

``indexed_build`` writes the store. ``catalog.json`` lists its batches; a batch is a directory that never
changes after it was published. How queries use it:

- **one run**: ``runs.parquet`` names the shard and the run number; that shard's ``steps`` are sorted by run, and
  the texts of the run are fetched by number.
- **cohorts and filters**: ``steps`` holds no large texts, so these are the same SQL as on the span table.
- **text**: words of the phrase -> ``terms`` -> ``postings`` -> candidate texts, whose text is then searched. The
  index only ever leaves out texts that cannot match, so answers equal those of a full scan.
"""

from __future__ import annotations

import bisect
import json
import os
import re
import tempfile
import threading
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from trace_db.bench import errtext, footers, s3local, tool_edges
from trace_db.bench.adapters import parquet_pool, parquet_spans, pool_search
from trace_db.bench.adapters.base import Mode
from trace_db.bench.indexed_build import (
    LONG,
    MAX_TERM,
    PAYLOAD,
    SEARCHED,
    TEXT_COLS,
    WORD,
    fold,
    gram_hashes,
    store_dir,
)
from trace_db.bench.semconv import score_outcome

EXGENTIC = "Exgentic/traces-v2"
POSTING_SHARE = 0.2  # a word held by more than this share of a shard's texts is not worth reading postings for
S3_REQUESTS = 64
KINDS = ("runs", "steps", "texts", "long", "terms", "postings")  # what may be kept on this machine
GAP_BYTES = 256 << 10  # unwanted bytes worth reading to save a request
FOOTER_BYTES = 256 << 10


class Texts:
    """Reads texts of a shard by number: only the row groups that hold them.

    On S3 the wanted ranges are fetched side by side, and neighbours with one request."""

    def __init__(self, place: s3local.Place, keep: int = 250, requests: int = S3_REQUESTS) -> None:
        self.place, self.keep = place, keep  # parsed footers take about 1.5 MB each
        self.files: OrderedDict[str, Any] = OrderedDict()
        self.firsts: dict[str, Any] = {}
        self.lock = threading.Lock()
        self.requests = ThreadPoolExecutor(requests) if place.s3 else None
        self.sidecar: dict[str, tuple[int, bytes]] = {}  # file -> (size, footer bytes), from ``footers``

    def use_sidecar(self, batches: list[dict[str, Any]], keep: int = 32) -> bool:
        """Read the footers sidecar of the store (once); footers and sizes of the files it lists then need no request.
        With a sidecar a footer is parsed again when needed, so fewer parsed footers are kept."""
        if not self.sidecar:
            self.sidecar = footers.load(self.place, batches) or {}
            if self.sidecar:
                self.keep = keep
        return bool(self.sidecar)

    def size(self, path: str) -> int | None:
        """Bytes of a file that the sidecar lists."""
        got = self.sidecar.get(path)
        return None if got is None else got[0]

    def plan_meta(self, path: str) -> Any:
        """The parsed footer, which the caller holds only as long as it needs it (not kept here)."""
        got = self.sidecar.get(path)
        if got is not None:
            return pq.read_metadata(pa.BufferReader(got[1]))
        return self.meta(path)

    def meta(self, path: str) -> Any:
        with self.lock:
            if path in self.files:
                self.files.move_to_end(path)
                return self.files[path]
        if path in self.sidecar:
            md = pq.read_metadata(pa.BufferReader(self.sidecar[path][1]))
        elif path.startswith("s3:"):
            tail = self.place.fetch(path, f"-{FOOTER_BYTES}")
            size = int.from_bytes(tail[-8:-4], "little") + 8
            if size > len(tail):
                tail = self.place.fetch(path, f"-{size}")
            md = pq.read_metadata(pa.BufferReader(tail))
        else:
            with open(path, "rb") as fh:
                md = pq.read_metadata(fh)
        with self.lock:
            self.files[path] = md
            while len(self.files) > self.keep:
                self.files.popitem(last=False)
        return md

    def first(self, path: str) -> Any:
        """First text number of every row group, and the number of texts."""
        if path not in self.firsts:
            md = self.meta(path)
            rows = [md.row_group(i).num_rows for i in range(md.num_row_groups)]
            self.firsts[path] = np.cumsum([0, *rows])
        return self.firsts[path]

    def with_terms(self, path: str, terms: list[str]) -> list[int]:
        """The row groups of a postings file that hold any of the terms."""
        if path not in self.firsts:
            md = self.meta(path)
            stats = [md.row_group(i).column(0).statistics for i in range(md.num_row_groups)]
            self.firsts[path] = ([x.min for x in stats], [x.max for x in stats])
        lo, hi = self.firsts[path]
        out: set[int] = set()
        for t in terms:
            out.update(range(bisect.bisect_left(hi, t), bisect.bisect_right(lo, t)))
        return sorted(out)

    def groups(self, path: str, ids: pa.Array) -> list[int]:
        return [int(x) for x in np.unique(np.searchsorted(self.first(path), ids.to_numpy(), side="right") - 1)]

    def read(self, path: str, groups: list[int]) -> pa.Table:
        md = self.meta(path)
        if self.requests is None or not path.startswith("s3:"):
            with open(path, "rb") as fh:
                return pq.ParquetFile(fh, metadata=md).read_row_groups(groups, use_threads=False)
        spans: list[list[int]] = []
        for g in groups:
            cols = [md.row_group(g).column(i) for i in range(md.num_columns)]
            lo = min(c.dictionary_page_offset or c.data_page_offset for c in cols)
            hi = lo + sum(c.total_compressed_size for c in cols)
            if spans and lo - spans[-1][1] < GAP_BYTES and hi - spans[-1][0] < 64 * GAP_BYTES:
                spans[-1][1] = hi
            else:
                spans.append([lo, hi])
        got = self.requests.map(lambda s: (s[0], self.place.fetch(path, f"{s[0]}-{s[1] - 1}")), spans)
        src = pa.PythonFile(s3local.Ranges(list(got)), "r")
        # no read-ahead: it would merge ranges that were fetched one by one
        return pq.ParquetFile(src, metadata=md, pre_buffer=False).read_row_groups(groups, use_threads=False)


def needles(phrase: str) -> list[tuple[str, bool, bool]]:
    """The words of a phrase as they must occur in a text that contains it: (word, may be the end of a longer
    word, may be the start of a longer word)."""
    f = fold(phrase)
    return [(m.group(), m.start() == 0, m.end() == len(f)) for m in re.finditer(WORD, f)]


def literals(pattern: str) -> list[str]:
    """Strings that every match of a regular expression contains. Understands plain sequences, else finds none."""
    from re import _constants as c  # type: ignore[attr-defined]
    from re import _parser as p  # type: ignore[attr-defined]

    out, run = [], ""
    for op, arg in p.parse(pattern):
        if op is c.LITERAL:
            run += chr(arg)
            continue
        out.append(run)
        run = ""
        if op is c.BRANCH or (op is c.AT and arg not in (c.AT_BEGINNING, c.AT_END)):
            return []
    return [x for x in [*out, run] if x]


class IndexedConn(parquet_pool.PoolConn):
    # settings of the text path, set by the suite from the spec: threads for look-ups and range requests in flight
    POOL: ClassVar[int] = 16
    REQUESTS: ClassVar[int] = S3_REQUESTS
    ERRTEXT: ClassVar[bool] = False  # Q4 reads error text from the side table, if the store has it
    # run reads decode only the steps columns the query's SQL names (``steps_projection``)
    PROJECT: ClassVar[bool] = False
    # at connect, load every steps footer and file size into DuckDB's own metadata caches (``steps_prewarm``), so a
    # first run read skips the HEAD and the footer reads
    PREWARM: ClassVar[bool] = False

    def __init__(self, root: Path | str, mode: Mode, threads: int, memory_gb: float, port: int | None = None,
                 cache: Path | None = None) -> None:  # fmt: skip
        import duckdb

        place = s3local.Place(root, port)
        root = place.root

        self.mode, self.threads, self.answer, self.fs = mode, threads, None, None
        self.counted = place.s3 and place.port == s3local.PROXY
        if self.counted and mode == "accounting":
            s3local.counts(reset=True)
        self.con = duckdb.connect(
            config={
                "threads": S3_REQUESTS if place.s3 and not cache else threads,
                "memory_limit": f"{memory_gb}GB",
                **s3local.DUCK,
            }
        )
        place.prepare(self.con)
        self.con.execute("SET preserve_insertion_order = false")
        self.con.execute("SET enable_progress_bar = false")
        self.con.execute(f"SET temp_directory = '{Path(tempfile.gettempdir()) / f'trace_db.{os.getpid()}.tmp'}'")
        cat = json.loads(place.get("catalog.json")[0] or b"{}")
        # files of a published batch never change, so a copy on this machine (``indexed_update.sync``) is as good
        self.home = {k: str(cache) if cache else root for k in KINDS}
        if cache:
            for k in KINDS:
                missing = [b["dir"] for b in cat["batches"] if not (cache / b["dir"] / f".has-{k}").exists()]
                if missing:
                    self.home[k] = root
        self.batches: list[dict[str, Any]] = cat["batches"]
        self.shards: list[str] = [f"{b['dir']}/shards/{s:05d}" for b in cat["batches"] for s in b["shards"]]
        self.base = [0]  # number of the first shard of every batch
        for b in cat["batches"]:
            self.base.append(self.base[-1] + len(b["shards"]))
        dirs = [f"{self.home['runs']}/{b['dir']}" for b in cat["batches"]]
        self.place, self.texts = place, Texts(place, requests=self.REQUESTS)
        # on S3 the threads mostly wait for requests
        self.pool = ThreadPoolExecutor(self.POOL if place.s3 else threads)
        # shard numbers count through all batches
        for view, name in (("runs", "runs"), ("traces", "by_source")):
            parts = " UNION ALL ".join(
                f"SELECT * REPLACE (shard + {n} AS shard), source AS repo FROM read_parquet('{d}/{name}.parquet')"
                for d, n in zip(dirs, self.base, strict=False)
            )
            more = [f"{d}/continued.parquet" for d, b in zip(dirs, cat["batches"], strict=True) if b.get("continued")]
            if view == "traces" and more:  # runs that arrived in pieces: add the pieces up
                self.con.execute(f"CREATE TABLE pieces AS SELECT DISTINCT trace_id FROM read_parquet({more})")
                parts = f"""
                    WITH u AS ({parts})
                    SELECT * FROM u ANTI JOIN pieces USING (trace_id) UNION ALL BY NAME
                    SELECT trace_id, any_value(source) AS source, any_value(repo) AS repo, sum(n_rows)::BIGINT AS n_rows,
                           min(first_time) AS first_time, max(last_time) AS last_time, sum(calls)::BIGINT AS calls,
                           sum(call_errors)::BIGINT AS call_errors, sum(tools)::BIGINT AS tools,
                           sum(tool_errors)::BIGINT AS tool_errors, sum(input_tokens)::BIGINT AS input_tokens,
                           sum(roots)::BIGINT AS roots, any_value(root_ns) AS root_ns, any_value(task_id) AS task_id,
                           any_value(outcome) AS outcome, max(n_spans) AS n_spans
                    FROM u SEMI JOIN pieces USING (trace_id) GROUP BY 1"""
            self.con.execute(f"CREATE VIEW {view} AS {parts}")
        self._open_words(dirs)
        self.con.execute("CREATE TABLE shard_of (filename VARCHAR, shard INTEGER)")
        self.con.execute("INSERT INTO shard_of SELECT unnest($1), unnest(range($2))",
                         [[f"{self.home['steps']}/{s}/steps.parquet" for s in self.shards], len(self.shards)])  # fmt: skip
        self.con.execute(f"CREATE VIEW spans AS SELECT * FROM {self.files('steps')}")
        # the tool-span tables (``tool_edges``), if every batch has them
        self.has_tools = tool_edges.open_views(self.con, place, cat["batches"])
        # the error-text side table (``errtext``), if every batch has it
        self.has_errtext = errtext.open_view(self.con, place, cat["batches"])
        if self.PREWARM:
            self._prewarm_steps()

    def _prewarm_steps(self) -> None:
        """Footers and sizes of all steps files into ``parquet_metadata_cache`` / the HTTP metadata cache (a count is
        answered from footers alone; the byte cache stays off meanwhile, so only parsed footers stay in memory)."""
        self.con.execute("SET enable_external_file_cache = false")
        self.con.execute(f"SELECT count(*) FROM {self.files('steps')}")
        self.con.execute("SET enable_external_file_cache = true")

    def _open_words(self, dirs: list[str]) -> None:
        """Make the word lists of all shards known to DuckDB."""
        parts = " UNION ALL ".join(f"SELECT term, shard + {n} AS shard, texts FROM read_parquet('{d}/rterms.parquet')"
                                   for d, n in zip(dirs, self.base, strict=False))  # fmt: skip
        self.con.execute(f"CREATE VIEW rterms AS {parts}")

    def io(self) -> dict[str, int] | None:
        """Requests and bytes since this connection was opened. Counted at the proxy, so for one reader at a time."""
        if not self.counted:
            return None
        n = s3local.counts()
        return {"bytes_read": n["bytes_out"], "read_calls": n["requests"], "files_opened": n["heads"]}

    def cursor(self) -> IndexedConn:
        c = object.__new__(IndexedConn)
        c.__dict__.update(self.__dict__)
        c.con, c.answer = self.con.cursor(), None
        return c

    def close(self) -> None:
        self.pool.shutdown()
        self.con.close()

    def files(self, name: str, shards: list[int] | None = None, options: str = "") -> str:
        some = self.shards if shards is None else [self.shards[i] for i in shards]
        return f"read_parquet({[f'{self.home[name]}/{s}/{name}.parquet' for s in some]}{options})"

    def path(self, name: str, shard: int) -> str:
        return f"{self.home[name]}/{self.shards[shard]}/{name}.parquet"

    # ------------------------------------------------------------------- one run

    def one_run(self, sql: str, p: dict[str, Any]) -> list[tuple[Any, ...]]:
        """Run a query of the span table on the rows of ``$trace_id`` alone."""
        return self.run_rel(sql, p).fetchall()  # type: ignore[no-any-return]

    _names: list[str] | None = None
    _want: list[str] | None = None  # the steps columns the current run read decodes (None: all)

    def step_columns(self, *sqls: str) -> list[str] | None:
        """The steps columns the SQLs name, with the keys every run read needs and the id of each text column used;
        None if one of them selects every column."""
        if any("SELECT *" in sql for sql in sqls):
            return None
        if self._names is None:
            self._names = [c for c in self.con.sql("SELECT * FROM spans LIMIT 0").columns if c != "shard"]
        cols = {c for c in self._names if any(re.search(rf"\b{c}\b", sql) for sql in sqls)}
        cols |= {"trace_id", "span_id", "run", "start_time", "step", "record_id"}
        cols |= {f"{c}_id" for c in TEXT_COLS if any(re.search(rf"\b{c}\b", sql) for sql in sqls)}
        return [c for c in self._names if c in cols]

    def _columns(self, sql: str) -> list[str] | None:
        return self.step_columns(sql) if self.PROJECT else None

    def run_rel(self, sql: str, p: dict[str, Any]) -> Any:
        self._want = self._columns(sql)
        where = self._where(p["trace_id"])
        used = [c for c in TEXT_COLS if re.search(rf"\b{c}\b", sql)]
        if "SELECT *" in sql and "FROM spans WHERE trace_id = $trace_id ORDER" in sql:
            used = list(TEXT_COLS)
        rows, texts = [], []
        for shard, run in where:
            t = self._run_steps(shard, run)
            rows.append(t)
            if used:
                ids = pa.chunked_array([c for x in used for c in t.column(f"{x}_id").chunks]).drop_null().unique()
                if "list_contains($ids, span_id)" in sql:  # only these records are wanted
                    keep = pc.is_in(t.column("span_id"), pa.array(p["ids"], t.schema.field("span_id").type))
                    ids = t.filter(keep).column("record_id").drop_null().unique()
                if len(ids):
                    got = self._read_texts(shard, ids.cast(pa.int32()))
                    texts.append(got.append_column("shard", pa.array([shard] * got.num_rows, pa.int32())))
        if not rows:
            rows = [self.con.sql("SELECT *, 0::INTEGER AS shard FROM spans LIMIT 0").to_arrow_table()]
        self.con.register("run_rows", pa.concat_tables(rows))
        none = pa.table({"text": pa.array([], pa.int32()), "t": pa.array([], pa.large_string()),
                         "shard": pa.array([], pa.int32())})  # fmt: skip
        self.con.register("run_texts", pa.concat_tables(texts) if texts else none)
        cols = ", ".join(f"x{i}.t AS {c}" if c in used else f"NULL::VARCHAR AS {c}" for i, c in enumerate(TEXT_COLS))
        joins = " ".join(f"LEFT JOIN run_texts x{i} ON x{i}.shard = r.shard AND x{i}.text = r.{c}_id"
                         for i, c in enumerate(TEXT_COLS) if c in used)  # fmt: skip
        body = f"(SELECT r.* EXCLUDE (shard), {cols} FROM run_rows r {joins})"
        sql = re.sub(r"\bFROM spans\b", f"FROM {body} AS spans", sql)
        return self.con.sql(sql, params={k: v for k, v in p.items() if f"${k}" in sql})

    def _where(self, trace_id: str) -> list[tuple[int, int]]:
        """(shard, run number) of every piece of the run."""
        return self.con.execute("SELECT shard, run FROM runs WHERE trace_id = $1", [trace_id]).fetchall()

    def _run_steps(self, shard: int, run: int) -> pa.Table:
        sel = "*" if self._want is None else ", ".join(f'"{c}"' for c in self._want)
        sql = f"SELECT {sel}, {shard}::INTEGER AS shard FROM {self.files('steps', [shard])} WHERE run = {run}"
        return self.con.sql(sql).to_arrow_table()

    def _read_texts(self, shard: int, ids: pa.Array) -> pa.Table:
        """(text, t) of these texts of a shard."""
        path = self.path("texts", shard)
        got = self.texts.read(path, self.texts.groups(path, ids))
        return got.filter(pc.is_in(got.column("text"), ids))

    def _sql(self, name: str, params: dict[str, Any]) -> list[tuple[Any, ...]]:
        sql = parquet_pool.SQL_POOL[name]
        if "$trace_id" in sql:
            return self.one_run(sql, params)
        return super()._sql(name, params)

    # ------------------------------------------------------------------- text

    def _terms(self, word: tuple[str, bool, bool], shards: list[int]) -> list[tuple[int, str, int]]:
        """(shard, term, texts) of every indexed word that ``word`` may be part of."""
        w, before, after = word
        if len(w) > MAX_TERM or not shards:  # only fingerprints can tell
            return []
        some = len(shards) < len(self.shards)
        if after and (not before or len(shards) < len(self.shards) // 2):  # the word lists of these shards
            where = "contains(term, $1)" if before else "term >= $1 AND term < $1 || chr(127)"  # words are ASCII
            sql = f"""SELECT o.shard, term, texts FROM {self.files("terms", shards, ", filename = true")} f
                      JOIN shard_of o ON o.filename = '{self.home["steps"]}' || replace(substr(f.filename, {len(self.home["terms"]) + 1}),
                                                                                       '/terms.', '/steps.')
                      WHERE {where} AND term <> '{LONG}'"""
            return self.con.execute(sql, [w]).fetchall()
        # the list of all shards, which is sorted by the words spelled backwards
        where = "contains(term, $1)" if after else "term >= $1 AND term < $1 || chr(127)" if before else "term = $1"
        if some:
            where += f" AND shard IN ({', '.join(map(str, shards))})"
        got = self.con.execute(f"SELECT shard, term, texts FROM rterms WHERE {where}", [w[::-1]]).fetchall()
        return [(s, t[::-1], n) for s, t, n in got]

    def _long_table(self, shard: int) -> pa.Table:
        """The long-word fingerprint table of a shard, in one piece."""
        with self.place.open(self.path("long", shard)) as fh:
            t = pq.read_table(fh, use_threads=False)
        return t.combine_chunks() if t.num_rows else t

    def _long(self, shard: int, word: tuple[str, bool, bool]) -> pa.Array:
        """Texts of the shard with a word of more than ``MAX_TERM`` letters that ``word`` may be part of."""
        return self._long_from(self._long_table(shard), word)

    @staticmethod
    def _long_from(t: pa.Table, word: tuple[str, bool, bool]) -> pa.Array:
        """``_long`` on a table that was read."""
        w, before, after = word
        if not t.num_rows:
            return pa.array([], pa.int32())
        col = t.column("bits").chunk(0)
        _, offsets, data = col.buffers()
        at = np.frombuffer(offsets, np.int64)[col.offset : col.offset + len(col) + 1]
        bits = np.frombuffer(data, np.uint8)
        size = ((at[1:] - at[:-1]) * 8).astype(np.uint64)
        keep = np.arange(len(size))
        for h in np.unique(gram_hashes((("" if before else "^") + w + ("" if after else "$")).encode())):
            bit = ((h * size[keep]) >> np.uint64(32)).astype(np.int64)
            keep = keep[(bits[at[keep] + (bit >> 3)] >> (bit & 7).astype(np.uint8)) & 1 == 1]
        return t.column("text").chunk(0).take(pa.array(keep))

    def candidates(self, phrase: str, shards: list[int]) -> dict[int, pa.Array | None]:
        """Shard -> numbers of the texts that may contain ``phrase``; None means all of them.

        First the number of texts of every word is looked up, then the lists of the rarest words are read."""
        size = dict(zip(shards, self.pool.map(self._searched, shards), strict=True))
        ws = sorted(set(needles(phrase)), key=lambda w: (w[1], w[2], -len(w[0])))
        use: dict[int, list[tuple[int, list[str], Any]]] = {s: [] for s in shards}
        left = list(shards)
        for w in ws:
            may_be_long = w[1] or w[2] or len(w[0]) > MAX_TERM
            found: dict[int, list[tuple[str, int]]] = defaultdict(list)
            for s, t, n in self._terms(w, left):
                found[s].append((t, n))
            for s in left:
                n = sum(n for _t, n in found[s])
                if n <= POSTING_SHARE * size[s] or not n:
                    use[s].append((n, [t for t, _n in found[s]], w if may_be_long else None))
            # a word that occurs nowhere settles the shard
            left = [s for s in left if not any(n == 0 and long is None for n, _t, long in use[s])]
        best: dict[int, pa.Array | None] = dict.fromkeys(shards)
        for s in set(shards) - set(left):
            best[s] = pa.array([], pa.int32())
        todo = [s for s in left if use[s]]
        best.update(zip(todo, self.pool.map(lambda s: self._postings(s, use[s]), todo), strict=True))
        return best

    def _searched(self, shard: int) -> int:
        return max(1, int(self.texts.first(self.path("texts", shard))[-1]))

    def _postings(self, shard: int, words: list[tuple[int, list[str], Any]]) -> pa.Array:
        """Texts that hold every word: (texts, the terms it may be part of, the word if it may be in a long one)."""
        path = self.path("postings", shard)
        out: pa.Array | None = None
        for n, terms, word in sorted(words, key=lambda x: x[0]):
            # checking the few texts left is cheaper than this list
            if out is not None and (n > 50 * len(out) or not len(out)):
                break
            parts = []
            if terms:
                t = self.texts.read(path, self.texts.with_terms(path, terms))
                term = t.column("term")
                keep = pc.equal(term, terms[0]) if len(terms) == 1 else pc.is_in(term, pa.array(terms, term.type))
                parts += t.column("text").filter(keep).cast(pa.int32()).chunks
            if word is not None:
                parts.append(self._long(shard, word))
            ids = pa.chunked_array(parts, pa.int32()).combine_chunks()
            if len(terms) > 1 or (terms and word is not None):
                ids = ids.unique()
            out = ids if out is None else out.filter(pc.is_in(out, ids))
        assert out is not None
        return out

    def hits(self, name: str, phrase: str | None, *, regex: str | None = None, ignore_case: bool = False,
             shards: list[int] | None = None) -> None:  # fmt: skip
        """Register a table ``name`` (shard, text) of the texts that contain the phrase or match the pattern."""
        shards = list(range(len(self.shards))) if shards is None else shards
        keys = [phrase] if phrase is not None else literals(regex or "")
        key = max(keys, key=len, default="")
        cand = self.candidates(key or "", shards)

        def check(job: tuple[int, list[int], pa.Array | None]) -> pa.Table:
            s, groups, ids = job
            t = self.texts.read(self.path("texts", s), groups)
            if ids is not None:
                t = t.filter(pc.is_in(t.column("text"), ids))
            m = (pc.match_substring(t.column("t"), phrase) if phrase is not None
                 else pc.match_substring_regex(t.column("t"), regex, ignore_case=ignore_case))  # fmt: skip
            got = t.column("text").filter(m)
            return pa.table({"shard": pa.array([s] * len(got), pa.int32()), "text": got})

        jobs = []
        self.looked_at = 0
        for s in shards:
            ids = cand[s]
            if ids is not None and not len(ids):
                continue
            path = self.path("texts", s)
            groups = list(range(len(self.texts.first(path)) - 1)) if ids is None else self.texts.groups(path, ids)
            self.looked_at += len(groups)
            jobs += [(s, groups[i : i + 32], ids) for i in range(0, len(groups), 32)]
        empty = pa.table({"shard": pa.array([], pa.int32()), "text": pa.array([], pa.int32())})
        found = pa.concat_tables([empty, *self.pool.map(check, jobs)])
        self.con.register("found", found)
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT DISTINCT shard, text FROM found")
        self.con.unregister("found")
        pa.default_memory_pool().release_unused()

    def _numbered(self) -> str:
        """All steps with their shard."""
        return f"(SELECT *, file_index AS shard FROM {self.files('steps')})"

    def _steps(self, shards: list[int] | None = None, name: str = "") -> str:
        """Steps with their shard; only the shards that ``name`` has hits in."""
        if name:
            shards = [int(r[0]) for r in self.con.execute(f"SELECT DISTINCT shard FROM {name}").fetchall()]
        if not shards and shards is not None:
            return "(SELECT *, 0 AS shard FROM spans LIMIT 0)"
        return f"(SELECT f.*, o.shard FROM {self.files('steps', shards, ', filename = true')} f JOIN shard_of o USING (filename))"

    def _in_source(self, source: str) -> list[int]:
        return [int(r[0]) for r in self.con.execute(
            "SELECT DISTINCT shard FROM runs WHERE source = $1 ORDER BY 1", [source]).fetchall()]  # fmt: skip

    def _spans_with(self, name: str) -> str:
        """(trace_id, span_id, step, source) of the spans whose record is among the hits."""
        return (f"(SELECT s.trace_id, s.span_id, s.step, s.source FROM {self._steps(name=name)} s "
                f"JOIN {name} h ON h.shard = s.shard AND h.text = s.record_id)")  # fmt: skip

    def _search(self, p: dict[str, Any]) -> list[tuple[Any, ...]]:
        self.hits("h", p["phrase"])
        key = "(shard::BIGINT << 32) | "
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE hk AS SELECT {key} text AS k FROM h")
        if self.ERRTEXT and self.has_errtext and p["phrase"]:
            return self._search_errtext(p, key)
        return self.con.execute(
            f"""
            WITH t AS (SELECT trace_id, source, count(*) AS n FROM {self._numbered()}
                       WHERE {key} record_id IN (SELECT k FROM hk)
                          OR {key} gen_ai_tool_call_result_id IN (SELECT k FROM hk)
                          OR contains(error_type, $phrase) OR contains(status_message, $phrase) GROUP BY 1, 2)
            SELECT source, sum(n)::BIGINT, count(DISTINCT trace_id) FROM t GROUP BY 1""",
            p,
        ).fetchall()

    def _search_errtext(self, p: dict[str, Any], key: str) -> list[tuple[Any, ...]]:
        """``_search`` with the error text taken from the side table: the steps are read only for the shards with
        hits, and the rows whose error text matches are counted from ``errtext`` unless they are hits already."""
        return self.con.execute(
            f"""
            WITH a AS (SELECT trace_id, source, count(*) AS n FROM {self._steps(name="h")}
                       WHERE {key} record_id IN (SELECT k FROM hk)
                          OR {key} gen_ai_tool_call_result_id IN (SELECT k FROM hk) GROUP BY 1, 2),
                 b AS (SELECT trace_id, source, count(*) AS n FROM errtext
                       WHERE (contains(error_type, $phrase) OR contains(status_message, $phrase))
                         AND NOT coalesce({key} record_id IN (SELECT k FROM hk), false)
                         AND NOT coalesce({key} gen_ai_tool_call_result_id IN (SELECT k FROM hk), false)
                       GROUP BY 1, 2),
                 t AS (SELECT trace_id, source, sum(n) AS n FROM (SELECT * FROM a UNION ALL SELECT * FROM b)
                       GROUP BY 1, 2)
            SELECT source, sum(n)::BIGINT, count(DISTINCT trace_id) FROM t GROUP BY 1""",
            p,
        ).fetchall()

    def _text_query(self, variant: str, p: dict[str, Any]) -> list[Any]:
        q = self.con.execute
        if variant == "needle":
            self.hits("h", p["text"])
            return q(f"SELECT trace_id, span_id FROM {self._spans_with('h')}").fetchall()
        if variant == "regex":
            self.hits("h", None, regex=p["pattern"], ignore_case=p["ignore_case"])
            return q(f"""WITH t AS (SELECT trace_id, any_value(source) AS source, count(*) AS n
                                    FROM {self._spans_with("h")} GROUP BY 1)
                         SELECT source, sum(n)::BIGINT, count(*) FROM t GROUP BY 1""").fetchall()
        shards = self._in_source(p["source"])
        src = {"source": p["source"]}
        if variant == "text_then":
            self.hits("ha", p["a"], shards=shards)
            self.hits("hb", p["b"], shards=self._shards_of("ha"))
            return q(
                f"""
                WITH a AS (SELECT trace_id, min(step) AS first FROM {self._spans_with("ha")}
                           WHERE step IS NOT NULL AND source = $source GROUP BY 1)
                SELECT b.trace_id, first, min(b.step) FROM {self._spans_with("hb")} b JOIN a USING (trace_id)
                WHERE b.step > first GROUP BY b.trace_id, first""",
                src,
            ).fetchall()
        if variant == "text_without":
            self.hits("ha", p["a"], shards=shards)
            self.hits("hb", p["b"], shards=self._shards_of("ha"))
            self.hits("hc", p["without"], shards=self._shards_of("hb"))
            return q(
                f"""SELECT DISTINCT trace_id FROM {self._spans_with("ha")} WHERE source = $source
                           AND trace_id IN (SELECT trace_id FROM {self._spans_with("hb")})
                           AND trace_id NOT IN (SELECT trace_id FROM {self._spans_with("hc")})""",
                src,
            ).fetchall()
        assert variant == "failed_run"
        self.hits("h", p["phrase"], shards=shards)
        return q(
            f"""
            SELECT t.trace_id, t.call_errors, h.n FROM traces t
            JOIN (SELECT trace_id, count(*) AS n FROM {self._spans_with("h")} GROUP BY 1) h USING (trace_id)
            WHERE t.source = $source AND t.outcome = 'failure' AND t.call_errors > 0""",
            src,
        ).fetchall()

    def _shards_of(self, name: str) -> list[int]:
        return [int(r[0]) for r in self.con.execute(f"SELECT DISTINCT shard FROM {name} ORDER BY 1").fetchall()]

    # ------------------------------------------------------------------- dispatch

    def run(self, q: dict[str, Any]) -> Any:
        c, p = q["class"], q["params"]
        self.answer = None
        variant = p.get("variant")
        if self.has_tools and variant in tool_edges.VARIANTS:
            return tool_edges.run(self, q)
        if variant in ("needle", "regex", "text_then", "text_without", "failed_run"):
            return [list(r) for r in self._text_query(variant, p)]
        if c == "Q4_text_search":
            return [list(r) for r in self._search(p)]
        if variant == "task":
            return [list(r) for r in self.con.execute("""
                SELECT trace_id, outcome, calls, call_errors, input_tokens, root_ns FROM traces
                WHERE task_id = $1 AND root_ns IS NOT NULL""", [p["task_id"]]).fetchall()]  # fmt: skip
        if c == "Q6_cohort" and variant == "by_source":
            return self.con.execute("""SELECT source, count(*), sum(n_rows)::BIGINT, sum(calls)::BIGINT,
                sum(call_errors)::BIGINT, sum(tools)::BIGINT FROM traces GROUP BY 1""").fetchall()
        if c == "Q6_cohort" and variant == "by_outcome":
            return self.con.execute("""SELECT source, outcome, sum(roots)::BIGINT FROM traces
                WHERE outcome IS NOT NULL GROUP BY 1, 2""").fetchall()
        if c == "Q6_cohort" and variant == "by_source_model":
            sql = parquet_pool.SQL_POOL["Q6_by_source_model"].replace(parquet_pool._SOURCE, "source")
            return self.con.execute(sql).fetchall()
        if c == "Q3_filter" and p["source"] is not None:
            sql = parquet_pool.SQL_POOL[c] + " AND source = $source"
            return self.con.execute(sql, p).fetchall()
        if c == "Q7_reconstruct":
            return self._rebuild(p)
        if variant in ("around", "last_success", "links", "tool_result"):
            return self._search_run(variant, p)
        if variant in ("trace_calls", "top_traces"):
            sql = pool_search.SQL[variant]
            return [list(r) for r in self.con.execute(sql, {k: v for k, v in p.items() if k != "variant"}).fetchall()]
        if variant == "error_above":
            return self._error_above()
        return super().run(q)

    def _error_above(self) -> list[list[Any]]:
        """The span table's query on the runs that have both kinds of error, a portion of them at a time."""
        runs = self.con.execute("""
            WITH e AS (SELECT trace_id FROM spans WHERE status_code = 2 GROUP BY 1
                       HAVING bool_or(gen_ai_operation_name IS NOT DISTINCT FROM 'chat')
                          AND bool_or(gen_ai_operation_name IS DISTINCT FROM 'chat'))
            SELECT trace_id, list(shard), sum(n_rows)::BIGINT FROM runs SEMI JOIN e USING (trace_id)
            GROUP BY 1 ORDER BY min(shard), 1""").fetchall()
        out: list[list[Any]] = []
        while runs:
            part: list[Any] = []
            rows = 0
            while runs and (not part or rows + runs[0][2] <= 8_000_000):
                part.append(runs.pop(0))
                rows += part[-1][2]
            self.con.register("part_runs", pa.table({"trace_id": [r[0] for r in part]}))
            shards = sorted({s for r in part for s in r[1]})
            src = f"(SELECT * FROM {self.files('steps', shards)} SEMI JOIN part_runs USING (trace_id)) AS spans"
            sql = re.sub(r"\bFROM spans\b", lambda _m, src=src: f"FROM {src}", pool_search.SQL["error_above"])  # type: ignore[misc]
            out += [list(r) for r in self.con.execute(sql).fetchall()]
        return out

    def _search_run(self, variant: str, p: dict[str, Any]) -> list[list[Any]]:
        if variant != "tool_result":
            return [list(r) for r in self.one_run(pool_search.SQL[variant], p)]
        from trace_db.manifests import calls_containing

        ((call, result),) = self.one_run(pool_search.SQL["links"], p)
        tid = {"trace_id": p["trace_id"]}
        md5 = dict(self.one_run(pool_search.SQL["hashes"], {**tid, "ids": [x for x in (call, result) if x]}))
        users: list[tuple[int, str]] = []
        if result:
            calls = self.calls(tid)
            seen = calls_containing({r[0]: (r[4], r[5], json.loads(r[6])) for r in calls if r[6] is not None}, result)
            users = sorted((r[2], r[0]) for r in calls if r[0] in seen)
        return [[md5.get(call), md5.get(result), len(users), users[0][1] if users else None]]

    def _rebuild(self, p: dict[str, Any]) -> Any:
        import hashlib

        from trace_db.otlp import canonical_bytes

        sql = parquet_pool.SQL_POOL["Q7_reconstruct"]
        missing = [c for c in TEXT_COLS if not re.search(rf"\b{c}\b", sql)]
        if missing:  # the span table's query selects every column
            sql = f"{sql} /* {' '.join(missing)} */"
        rows = self.run_rel(sql, p).to_arrow_table().to_pylist()
        data = canonical_bytes(parquet_spans.rows_to_doc(rows, parquet_pool.COLS_POOL)) if rows else b""
        self.answer = data
        return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)} if rows else None


class ParquetIndexed(parquet_pool.ParquetPool):
    name = "parquet_indexed"
    description = "Parquet + DuckDB with run lookup, deduplicated texts and a word index"

    def store(self, tier: str) -> Path:
        return self.root or store_dir()

    def _place(self, tier: str) -> tuple[s3local.Place, dict[str, Any]]:
        place = s3local.Place(self.store(tier))
        return place, json.loads(place.get("catalog.json")[0] or b'{"batches": []}')

    @property
    def counts_io(self) -> bool:
        place = s3local.Place(self.store(parquet_pool.TIER))
        return place.s3 and place.port == s3local.PROXY

    def _built(self, tier: str) -> list[dict[str, Any]]:
        place, cat = self._place(tier)
        return [json.loads(place.get(f"{b['dir']}/built.json")[0] or b"{}") for b in cat["batches"]]

    def footprint(self, tier: str) -> dict[str, Any]:
        parts: dict[str, int] = defaultdict(int)
        for b in self._built(tier):
            parts["runs"] += b["runs_bytes"]
            for k, n in b["bytes"].items():
                parts[k] += n
        return {"total_bytes": sum(parts.values()), "by_column": dict(parts)}

    def fidelity(self, tier: str) -> dict[str, Any]:
        """Every shard was read back and compared with the span table before it was kept; check they all exist."""
        place, cat = self._place(tier)
        built = self._built(tier)
        names = [f"{b['dir']}/shards/{s:05d}/postings.parquet" for b in cat["batches"] for s in b["shards"]]
        with ThreadPoolExecutor(16) as ex:
            lost = [n for n, ok in zip(names, ex.map(place.exists, names), strict=True) if not ok]
        pool = [json.loads(x) for x in (parquet_pool.store_dir() / "files.jsonl").read_text().splitlines()]
        return {"status": "fail" if lost or not names else "pass", "files": 4 * len(names), "lost": lost[:10],
                "traces": sum(b["runs"] for b in built), "spans": sum(b["rows"] for b in built),
                "pool_bytes": sum(f["pool_bytes"] for f in {f["file"]: f for f in pool}.values()),
                "note": "the rows of each shard have the digest of the rows they were made from"}  # fmt: skip

    def settings(self) -> dict[str, Any]:
        import duckdb

        place, cat = self._place(parquet_pool.TIER)
        out: dict[str, Any] = {"duckdb": duckdb.__version__, "pyarrow": pa.__version__, "place": place.root.split("/")[0],
                               "batches": len(cat["batches"]), "shards": sum(len(b["shards"]) for b in cat["batches"]),
                               "posting_share": POSTING_SHARE}  # fmt: skip
        if place.s3:
            out |= {"requests_at_once": S3_REQUESTS, "gap_bytes": GAP_BYTES}
            if place.port == s3local.PROXY:
                out["delay_ms"] = s3local.counts()["delay_ms"]
        return out

    def connect(self, tier: str, mode: Mode, threads: int = parquet_pool.THREADS,
                memory_gb: float = parquet_pool.MEMORY_GB) -> IndexedConn:  # fmt: skip
        root = self.store(tier)
        return IndexedConn(root if str(root).startswith("s3:") else root.resolve(), mode, threads, memory_gb)


__all__ = ["PAYLOAD", "SEARCHED", "IndexedConn", "ParquetIndexed", "score_outcome"]
