"""The indexed store with its JSON taken apart (``trace_db.bench.unnested_build``): text is stored and searched as a
person reads it, and one word index serves all shards.

Steps, runs and every query on them are those of ``parquet_indexed``. A search finds strings, then the records that
hold them (``records``), then the steps that name those records. A phrase is looked for inside one string, or in the
JSON around the strings; it no longer matches the backslashes of the encoding.
"""

from __future__ import annotations

import bisect
import json
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from trace_db.bench import peaks, runloc, skip_zones, textidx, textio
from trace_db.bench.adapters import parquet_pool, pool_search
from trace_db.bench.adapters.base import Mode
from trace_db.bench.adapters.parquet_indexed import POSTING_SHARE, IndexedConn, ParquetIndexed, literals, needles
from trace_db.bench.indexed_build import LONG, MAX_TERM, TEXT_COLS
from trace_db.unnest import join, pieces, plain

EDGE_GROUPS = 400  # row groups worth reading for a word of which only the beginning or the end is known
Word = tuple[str, bool, bool]
OWN_LISTS_BELOW = 0.5  # share of all shards under which the shards' own word lists are cheaper than the vocabulary
ONE_END_STRINGS = 20  # candidate strings worth reading one more index row group for (``textidx``, one-sided words)
ONE_END_GROUPS = 3200  # and never more index row groups than this for such a word once every shard has a list
FINGERPRINT_ABOVE = 2000  # strings with very long words left after all other words: fewer are simply looked at


def member(a: Any, b: Any) -> Any:
    """``isin`` for a ``b`` that is sorted already."""
    if not len(b):
        return np.zeros(len(a), bool)
    i = np.searchsorted(b, a)
    i[i == len(b)] = 0
    return b[i] == a


def isin(a: Any, b: Any) -> Any:
    """``np.isin`` by sorting, which is much faster here than its hash table."""
    if not len(b):
        return np.zeros(len(a), bool)
    b = np.sort(b)
    i = np.searchsorted(b, a)
    i[i == len(b)] = 0
    return b[i] == a


class UnnestedConn(IndexedConn):
    # kind (vocab, index, long, strings, records) -> a copy of the store on this machine to read that kind from;
    # the rest stays where the store is (S3). For experiments on what is worth keeping near the reader.
    LOCAL: ClassVar[dict[str, str]] = {}
    # candidates are cut down to the strings already known while the postings are read (per decoded job), instead of
    # after all postings of all shards were loaded; ids stay int32 until a job's result is kept
    BLOCKED: ClassVar[bool] = False
    # the text I/O pipeline (``textio``): fetch on the request threads, decode on CPU threads, under a byte budget;
    # footers and long-table sizes from the sidecar; long tables read once per ``hits`` call, whole
    PIPELINE: ClassVar[bool] = False
    CPU: ClassVar[int] = 12
    BUDGET: ClassVar[int] = textio.BUDGET_BYTES
    SPAN: ClassVar[int] = textio.SPAN_MAX
    # run reads decode only the steps columns the query's SQL names (``steps_projection``); the Q2 look-up starts its
    # text fetch with its steps (``eager_input``)
    PROJECT: ClassVar[bool] = False
    EAGER_INPUT: ClassVar[bool] = False
    # at connect, load every steps footer and file size into DuckDB's own metadata caches (``steps_prewarm``), so a
    # first run read skips the HEAD and the footer reads
    PREWARM: ClassVar[bool] = False
    # X0044 (``textidx``): long-word fingerprints of all shards read from one file per batch and tested for every
    # edge word at once; a source's shards from the in-memory zones; smaller requests when a scan reads few files
    TEXTIDX: ClassVar[bool] = False
    FEW_FILES: ClassVar[int] = 64  # a strings scan over fewer files than this ...
    FEW_SPAN: ClassVar[int] = 2 << 20  # ... uses requests of at most this many bytes, so more of them are in flight

    def __init__(self, root: Path | str, mode: Mode, threads: int, memory_gb: float, port: int | None = None,
                 cache: Path | None = None) -> None:  # fmt: skip
        super().__init__(root, mode, threads, memory_gb, port, cache)
        self._open_extras()
        self._open_skip()
        if self.PREWARM:
            self._prewarm_steps()
        self._open_textidx()
        self._lw: dict[int, dict[Word, Any]] = {}
        self._edge: list[Word] = []
        self._cpu = ThreadPoolExecutor(self.CPU) if self.PIPELINE else None
        self._io = (self.texts.requests or ThreadPoolExecutor(8)) if self.PIPELINE else None

    def _open_textidx(self) -> None:
        """The X0044 index files, if every batch has them (``textidx.MANIFEST`` under ``textidx.PREFIX``)."""
        self.longcat: list[str] | None = None
        if not self.TEXTIDX:
            return
        paths = []
        for b in self.batches:
            raw, _ = self.place.get(f"{textidx.PREFIX}/{b['dir']}/{textidx.MANIFEST}")
            if raw is None:
                return
            paths.append(f"{self.place.root}/{textidx.PREFIX}/{b['dir']}/{json.loads(raw)['file']}")
        self.longcat = paths

    def _in_source(self, source: str) -> list[int]:
        """With ``textidx``: the shards of a source from the zones (in memory; the same shards as ``runs``, which a
        cold reader would read for this from S3)."""
        if self.TEXTIDX and self.has_skip:
            return [int(r[0]) for r in self.con.execute(
                "SELECT DISTINCT shard FROM zones WHERE source = $1 ORDER BY 1", [source]).fetchall()]  # fmt: skip
        return super()._in_source(source)

    def _longcat(self, shards: list[int], words: list[Word]) -> dict[Word, Any]:
        """For each word: the strings (shard << 32 | number) of these shards whose long-word fingerprint may hold it,
        from the batches' ``longcat`` files: the row groups of these shards, fetched side by side, every word tested
        on each row group as it arrives (``textidx.passing``)."""
        assert self.longcat is not None and self._cpu is not None and self._io is not None
        want = np.zeros(len(self.shards), bool)
        want[shards] = True
        hashes = [textidx.grams(w) for w in words]
        items = [b for b in range(len(self.longcat)) if want[self.base[b] : self.base[b + 1]].any()]

        def plan(b: int) -> textio.Plan:
            md = self.texts.meta(self.longcat[b])  # type: ignore[index]
            local = np.flatnonzero(want[self.base[b] : self.base[b + 1]])
            groups = []
            for g in range(md.num_row_groups):
                st = md.row_group(g).column(0).statistics
                i = np.searchsorted(local, st.min)
                if i < len(local) and local[i] <= st.max:
                    groups.append(g)
            return textio.Plan(md, groups)

        def decode(b: int, t: pa.Table) -> list[Any]:
            t = t.combine_chunks()
            shard = t.column("shard").to_numpy().astype(np.int64) + self.base[b]
            key = shard << 32 | t.column("text").to_numpy().astype(np.int64)
            ok = want[shard]
            col = t.column("bits").chunk(0)
            return [key[k][ok[k]] for k in (textidx.passing(col, h) for h in hashes)]

        got = textio.scan(items, lambda b: self.longcat[b], plan, decode, textio.fetcher(self.place),  # type: ignore[index]
                          self._io, self._cpu, budget=self.BUDGET, cap=self.SPAN)  # fmt: skip
        out = {}
        for i, w in enumerate(words):
            parts = [g[i] for g in got]
            out[w] = np.sort(np.concatenate(parts)) if parts else np.empty(0, np.int64)
        return out

    def _prewarm_steps(self) -> None:
        """Footers and sizes of all steps files into ``parquet_metadata_cache`` / the HTTP metadata cache (a count is
        answered from footers alone; the byte cache stays off meanwhile, so only parsed footers stay in memory)."""
        self.con.execute("SET enable_external_file_cache = false")
        self.con.execute(f"SELECT count(*) FROM {self.files('steps')}")
        self.con.execute("SET enable_external_file_cache = true")

    def _open_skip(self) -> None:
        """The tables of ``skip_zones`` (``zones`` in memory, ``callids`` as a view), if every batch has them."""
        self.has_skip = False
        dirs = []
        for batch in self.batches:
            raw, _ = self.place.get(f"{batch['dir']}/{skip_zones.MANIFEST}")
            if raw is None:
                return
            dirs.append(f"{self.home['runs']}/{batch['dir']}")
        self.con.execute("CREATE TABLE zones AS " + " UNION ALL ".join(
            f"SELECT shard + {n} AS shard, * EXCLUDE (shard) FROM read_parquet('{d}/zones.parquet')"
            for d, n in zip(dirs, self.base, strict=False)))  # fmt: skip
        self.con.execute("CREATE VIEW callids AS " + " UNION ALL ".join(
            f"SELECT id, shard + {n} AS shard FROM read_parquet('{d}/callids.parquet')"
            for d, n in zip(dirs, self.base, strict=False)))  # fmt: skip
        self.has_skip = True

    # ------------------------------------------------------------------- pruned scans

    def zone_shards(self, where: str, p: dict[str, Any]) -> list[int]:
        """The shards with a zone row that satisfies ``where`` (SQL over ``zones``), in order."""
        sql = f"SELECT DISTINCT shard FROM zones WHERE {where} ORDER BY 1"
        return [int(r[0]) for r in self.con.execute(sql, {k: v for k, v in p.items() if f"${k}" in sql}).fetchall()]

    def _over(self, sql: str, shards: list[int]) -> str:
        """``sql`` over the steps of these shards alone."""
        src = self.files("steps", shards) if shards else "(SELECT * FROM spans LIMIT 0)"
        return re.sub(r"\bFROM spans\b", lambda _m: f"FROM {src}", sql)

    def _query(self, sql: str, p: dict[str, Any]) -> list[tuple[Any, ...]]:
        """Run ``sql`` with the parameters of ``p`` that it uses."""
        return self.con.execute(sql, {k: v for k, v in p.items() if f"${k}" in sql}).fetchall()

    def _skip_run(self, q: dict[str, Any]) -> Any:
        """Q3, Q6 by tool, Q8 by call id, Q9 and Q17 from the summary tables; NotImplemented for any other query."""
        c, p = q["class"], q["params"]
        v = p.get("variant")
        when = "($t0 IS NULL OR tmax >= make_timestamp_ns($t0)) AND ($t1 IS NULL OR tmin < make_timestamp_ns($t1))"
        tools = self.has_tools
        if c == "Q8_exact" and v == "tool_call_id":
            ids = self._query("SELECT DISTINCT shard FROM callids WHERE id = $id", p)
            return [list(r) for r in self._query(self._over(pool_search.SQL[v], sorted(r[0] for r in ids)), p)]
        if c == "Q6_cohort" and v == "by_tool" and tools:
            return self._query(
                "SELECT gen_ai_tool_name, count(*), count(*) FILTER (WHERE status_code = 2) FROM tool_spans GROUP BY 1",
                p,
            )
        if c == "Q3_filter":
            by_source = " AND source = $source" if p["source"] is not None else ""
            if p["op"] == "execute_tool" and p["model"] is None and tools:
                return self._query(
                    """SELECT trace_id, span_id FROM tool_spans
                    WHERE ($t0 IS NULL OR start_time >= make_timestamp_ns($t0))
                      AND ($t1 IS NULL OR start_time < make_timestamp_ns($t1))
                      AND ($status IS NULL OR status_code = $status)
                      AND ($tool IS NULL OR gen_ai_tool_name = $tool)"""
                    + by_source,
                    p,
                )
            shards = self.zone_shards(
                f"""op = $op AND ($model IS NULL OR model = $model) AND ($status IS NULL OR status = $status)
                AND ($tool IS NULL OR tool = $tool) AND ($source IS NULL OR source = $source) AND {when}""",
                p,
            )
            return self._query(self._over(parquet_pool.SQL_POOL[c] + by_source, shards), p)
        if c == "Q9_range" and v in ("tokens", "top_calls"):
            lim = "imax >= $lo AND imin <= $hi" if v == "tokens" else "imax IS NOT NULL"
            shards = self.zone_shards(f"op = 'chat' AND {when} AND {lim}", p)
            return [list(r) for r in self._query(self._over(pool_search.SQL[v], shards), p)]
        if c == "Q9_range" and v == "duration" and tools:
            return [
                list(r)
                for r in self._query(
                    """SELECT trace_id, span_id FROM tool_spans WHERE gen_ai_tool_name = $tool
                     AND epoch_ns(end_time) - epoch_ns(start_time) >= $min_ns""",
                    p,
                )
            ]
        if c == "Q17_trend":
            sql = pool_search.SQL["trend"]
            if p["op"] == "execute_tool" and tools:
                sql = sql.replace("FROM spans WHERE gen_ai_operation_name = $op AND", "FROM tool_spans WHERE")
                assert "tool_spans" in sql
            else:
                sql = self._over(sql, self.zone_shards(f"op = $op AND {when}", p))
            return [list(r) for r in self._query(sql, p)]
        return NotImplemented

    def run(self, q: dict[str, Any]) -> Any:
        if self.has_skip and not self.no_skip:
            got = self._skip_run(q)
            if got is not NotImplemented:
                self.answer = None
                return got
        return super().run(q)

    no_skip = False  # for comparisons: the same connection without the summary tables

    def _open_extras(self) -> None:
        """The additive files of ``unnested_extras``, if a batch lists them in ``extras.json``: shard term lists, and
        run hints (``rungroups.parquet``) that let the records and strings of a run be fetched together."""
        self.has_terms = [False] * len(self.batches)
        self.hint_files: list[str | None] = [None] * len(self.batches)
        for b, batch in enumerate(self.batches):
            raw, _ = self.place.get(f"{batch['dir']}/extras.json")
            files = json.loads(raw)["files"] if raw else {}
            self.has_terms[b] = "terms" in files
            if "rungroups.parquet" in files:
                self.hint_files[b] = f"{self.dirs[b]}/rungroups.parquet"
        self._open_runloc()
        self.has_hints = all(self.hint_files) or self.has_runloc
        self.hint_stats: dict[str, tuple[list[int], list[int]]] = {}
        self.hint_pool = ThreadPoolExecutor(8) if self.has_hints else None
        self.read_pool = ThreadPoolExecutor(8) if self.has_hints else None

    use_runloc = True  # for comparisons: the same connection with the look-up and hints of two files

    def _open_runloc(self) -> None:
        """The run look-up with hints (``runloc``), if every batch has it: one row names a run's shard, run number and
        the row groups of its records and strings, so none of them waits for another."""
        self.has_runloc = False
        self.locs: dict[tuple[int, int], tuple[list[int], list[int]] | None] = {}
        dirs = []
        for batch in self.batches:
            raw, _ = self.place.get(f"{batch['dir']}/{runloc.MANIFEST}")
            if raw is None:
                return
            dirs.append(f"{self.home['runs']}/{batch['dir']}")
        self.con.execute("CREATE VIEW runloc AS " + " UNION ALL ".join(
            f"SELECT trace_id, shard + {n} AS shard, run, rec, strs FROM read_parquet('{d}/runloc.parquet')"
            for d, n in zip(dirs, self.base, strict=False)))  # fmt: skip
        self.has_runloc = True
        self._dirs = dirs

    _runloc_ready = False

    def _locate_sql(self, trace_id: str) -> list[tuple[int, int, list[int] | None, list[int]]]:
        """The rows of a trace, (shard, run, record groups or None for "no hint", string groups): SQL on ``h.runloc``,
        a DuckDB table sorted by trace id (zone maps find the row group)."""
        if not self._runloc_ready:
            self.con.execute("ATTACH ':memory:' AS h (COMPRESS)")
            sql = " UNION ALL ".join(
                f"SELECT unhex(trace_id) AS k, shard + {n} AS shard, run, rec, strs "
                f"FROM read_parquet('{d}/runloc.parquet')"
                for d, n in zip(self._dirs, self.base, strict=False))  # fmt: skip
            self.con.execute(f"CREATE TABLE h.runloc AS SELECT * FROM ({sql}) ORDER BY k, shard, run")
            self._runloc_ready = True
        try:
            k = bytes.fromhex(trace_id)
        except ValueError:
            return []
        if len(k) != 16:
            return []
        rows = self.con.cursor().execute(
            "SELECT shard, run, rec, strs FROM h.runloc WHERE k = ? ORDER BY shard, run", [k]).fetchall()  # fmt: skip
        return [(s, r, rec, strs or []) for s, r, rec, strs in rows]

    def close(self) -> None:
        for p in (self.hint_pool, self.read_pool, self._cpu):
            if p is not None:
                p.shutdown()
        super().close()

    def _here(self, kind: str, d: str) -> str:
        """``d``, a batch directory of the store, in the local copy if ``kind`` is kept there."""
        return self.LOCAL[kind] + d[len(self.place.root) :] if kind in self.LOCAL else d

    def _open_words(self, dirs: list[str]) -> None:
        self.dirs = [self._here("index", d) for d in dirs]
        vdirs = [self._here("vocab", d) for d in dirs]
        self.words_at: dict[int, bool] = {}
        self.lo: list[list[str]] = []
        self.hi: list[list[str]] = []
        self.at: list[list[tuple[int, int, int]]] = []  # file, row group, postings
        sizes = np.ones(len(self.shards), np.int64)
        for d, base in zip(self.dirs, self.base, strict=False):
            rows = self.con.execute(
                f"SELECT lo, hi, part, grp, postings FROM read_parquet('{d}/index.parquet') ORDER BY part, grp"
            ).fetchall()
            self.lo.append([r[0] for r in rows])
            self.hi.append([r[1] for r in rows])
            self.at.append([(r[2], r[3], r[4]) for r in rows])
            for s, n in self.con.execute(f"SELECT shard, searched FROM read_parquet('{d}/sizes.parquet')").fetchall():
                sizes[base + s] = max(1, n)
        self.sizes = sizes
        self.con.execute("CREATE VIEW vocab AS " + " UNION ALL ".join(
            f"SELECT term, {b} AS batch FROM read_parquet('{d}/vocab.parquet')" for b, d in enumerate(vdirs)))  # fmt: skip  # noqa: E501

    # ------------------------------------------------------------------- the word index

    def _find(self, word: Word, shards: Any = None) -> list[tuple[int, list[int], Any]]:
        """Per batch: the row groups that may hold terms ``word`` is part of, and how to tell those terms.

        ``shards`` (a mask) are the shards asked for; a word that may sit anywhere inside a term is then looked for
        in their own word lists when that is less to read than the whole vocabulary."""
        w, before, after = word
        out = []
        if len(w) > MAX_TERM:
            return []
        if before and after and shards is not None and 0 < shards.sum() <= len(self.shards) * OWN_LISTS_BELOW:
            asked = np.flatnonzero(shards).tolist()
            if all(self._has_words(s) for s in asked):
                return self._find_in_shards(w, asked)
        if before:
            where = "contains(term, $1)" if after else "term >= $1 AND term < $1 || chr(127)"
            got = self.con.execute(f"SELECT batch, reverse(term) FROM vocab WHERE {where}", [w[::-1]]).fetchall()
            for b in range(len(self.dirs)):
                terms = sorted(t for x, t in got if x == b and t != LONG)
                groups = sorted({g for t in terms for g in self._span(b, t, t)})
                out.append((b, groups, pa.array(terms, pa.string())))
            return out
        for b in range(len(self.dirs)):
            out.append((b, list(self._span(b, w, w + "\x7f" if after else w)), (w, after)))
        return out

    def _words_file(self, shard: int) -> str | None:
        """The shard's own list of words: the word lists on this machine, else the term lists in the store."""
        path = self.path("words", shard)
        if not path.startswith("s3:") and Path(path).exists():
            return path
        if self.has_terms[bisect.bisect_right(self.base, shard) - 1]:
            return self.path("terms", shard)
        return None

    def _has_words(self, shard: int) -> bool:
        if shard not in self.words_at:
            self.words_at[shard] = self._words_file(shard) is not None
        return self.words_at[shard]

    def _find_in_shards(self, w: str, shards: list[int]) -> list[tuple[int, list[int], Any]]:
        """``_find`` for a word that may sit anywhere inside a term, from the term column of these shards' word
        lists (``words.parquet``, the input of the merged index): the terms, then their row groups in the index."""
        files = [str(self._words_file(s)) for s in shards]
        got = self.con.execute(
            f"SELECT DISTINCT filename, term FROM read_parquet({files}, filename = true) "
            f"WHERE contains(term, $1) AND term <> '{LONG}'",
            [w],
        ).fetchall()
        batch_of = {f: bisect.bisect_right(self.base, s) - 1 for f, s in zip(files, shards, strict=True)}
        per: dict[int, set[str]] = {}
        for f, t in got:
            per.setdefault(batch_of[f], set()).add(t)
        out = []
        for b in range(len(self.dirs)):
            terms = sorted(per.get(b, ()))
            groups = sorted({g for t in terms for g in self._span(b, t, t)})
            out.append((b, groups, pa.array(terms, pa.string())))
        return out

    def _span(self, b: int, lo: str, hi: str) -> range:
        return range(bisect.bisect_left(self.hi[b], lo), bisect.bisect_right(self.lo[b], hi))

    def _load(self, found: list[tuple[int, list[int], Any]], alive: Any, share: bool,
              known: Any = None, ref: Any = None) -> tuple[Any, Any]:  # fmt: skip
        """(strings as shard << 32 | number, postings per shard) for the shards marked in ``alive``.

        With ``share``, a shard in which the word is too common to be worth it keeps its count but no strings.
        With ``known`` (shards that have a candidate list) and ``ref`` (that list, sorted), the strings of a known
        shard that are not on its list are dropped as each row group is decoded: they could not stay anyway."""
        jobs = []
        for b, groups, how in found:
            files: dict[int, list[int]] = {}
            for g in groups:
                part, grp, _ = self.at[b][g]
                files.setdefault(part, []).append(grp)
            jobs += [(b, p, gs[i : i + 16], how) for p, gs in files.items() for i in range(0, len(gs), 16)]

        def read(job: tuple[int, int, list[int], Any]) -> tuple[Any, Any, Any, Any]:
            b, part, gs, how = job
            t = self.texts.read(f"{self.dirs[b]}/index/{part:03d}.parquet", gs)
            term = t.column("term")
            if isinstance(how, tuple):
                keep = pc.starts_with(term, how[0]) if how[1] else pc.equal(term, how[0])
            else:
                keep = pc.is_in(term, how.cast(term.type))
            t = t.filter(keep)
            shard = t.column("shard").to_numpy().astype(np.int64) + self.base[b]
            n = t.column("n").to_numpy()
            ok = alive[shard]
            if share:
                ok &= n <= POSTING_SHARE * self.sizes[shard]
            kept = t.filter(pa.array(ok)).column("ids")
            ids = (
                np.concatenate([pc.list_flatten(c).to_numpy() for c in kept.chunks])
                if kept.num_chunks
                else np.empty(0, np.int32)
            )
            rep = np.repeat(shard[ok].astype(np.int32), n[ok])
            if known is not None and len(ids):
                cut = known[rep]
                if cut.any():
                    key = rep.astype(np.int64) << 32 | ids
                    stay = ~cut | member(key, ref)
                    rep, ids = rep[stay], ids[stay]
            return shard, n, rep.astype(np.int64) << 32 | ids, None

        count = np.zeros(len(self.shards), np.int64)
        keys = []
        for shard, n, k, _ in self.pool.map(read, jobs):
            np.add.at(count, shard, n)
            keys.append(k)
        return (np.concatenate(keys) if keys else np.empty(0, np.int64)), count

    def _cost(self, found: list[tuple[int, list[int], Any]]) -> int:
        return sum(len(g) for _b, g, _h in found)

    def candidates(self, phrase: str, shards: list[int]) -> dict[int, pa.Array | None]:
        """Shard -> numbers of the strings that may contain ``phrase``; None means all of them."""
        alive = np.zeros(len(self.shards), bool)
        alive[shards] = True
        known = np.zeros(len(self.shards), bool)  # shards with a candidate list
        cur = np.empty(0, np.int64)
        ws = sorted(set(needles(phrase)), key=lambda w: (w[1] or w[2], w[1] and w[2], -len(w[0])))
        inner = [w for w in ws if not (w[1] or w[2]) and len(w[0]) <= MAX_TERM]
        found = sorted(((self._find(w, alive), w) for w in inner), key=lambda x: self._cost(x[0]))
        edge = [w for w in ws if w[1] or w[2] or len(w[0]) > MAX_TERM]
        self._lw, self._edge = {}, edge
        longs: Any = None  # the postings of long words, read once for all edge words (the shards only get fewer)

        def use(keys: Any, count: Any) -> None:
            """Keep the strings that hold this word as well."""
            nonlocal cur, known
            listed = alive & (count <= POSTING_SHARE * self.sizes)
            keys = keys[listed[keys >> 32]]
            old = cur[known[cur >> 32]]
            cut = listed[old >> 32]
            stay = np.concatenate([old[~cut], old[cut][isin(old[cut], keys)]])
            new = np.sort(keys[~known[keys >> 32]])
            new = new[np.concatenate([[True], new[1:] != new[:-1]])] if len(new) else new
            cur = np.concatenate([stay, new])
            known |= listed

        def edge_step(w: Word, f: Any, some: bool) -> None:
            """Keep the strings that may hold an edge word: its terms' postings, and the strings with long words
            whose fingerprint may hold it."""
            nonlocal longs
            keys, count = self._load(f, alive, True, *self._ref(known, cur))
            if self.PIPELINE and longs is not None:
                more = longs[alive[longs >> 32]]
            else:
                more, _ = self._load(self._find((LONG, False, False)), alive, False, *self._ref(known, cur))
                longs = more if self.PIPELINE else None
            if not some:
                more = more[isin(more, cur)]
            if len(more) > FINGERPRINT_ABOVE:
                more = self._fingerprints(more[~isin(more, keys)], w)
            use(np.concatenate([keys, more]), count)

        # with ``textidx`` a word known only at one end joins the inner words in order of cost: its fingerprints are
        # cheap now, and a rare one can stop the reading of very common lists (the cut-down is the same set)
        one_end = [w for w in edge if (w[1] != w[2]) and len(w[0]) <= MAX_TERM] if self.TEXTIDX else []
        steps = sorted([*found, *((self._find(w, alive), w) for w in one_end)], key=lambda x: self._cost(x[0]))
        edge = [w for w in edge if w not in one_end]
        for f, w in steps:
            left = alive & ~known
            if not alive.any() or (not left.any() and not len(cur)):
                break
            if w in one_end:
                some = bool(left.any())
                cost = self._cost(f)
                if not some and (len(cur) < 2000 or cost * ONE_END_STRINGS > len(cur) or cost > ONE_END_GROUPS):
                    continue  # the strings left are cheaper to look at than this word's row groups
                edge_step(w, f, some)
                continue
            if not left.any() and self._cost(f) * 200_000 > 50 * max(1, len(cur)) and self._cost(f) > 8:
                break  # looking at the few strings left is cheaper than this list
            keys, count = self._load(f, alive, True, *self._ref(known, cur))
            alive &= count > 0
            use(keys, count)
        peaks.mark("postings")
        for w in edge:
            if not alive.any() or (alive <= known).all() and len(cur) < 2000:
                break
            f = self._find(w, alive)
            some = bool((alive & ~known).any())
            if not some and self._cost(f) > EDGE_GROUPS:
                continue
            edge_step(w, f, some)
        peaks.mark("long")
        out: dict[int, pa.Array | None] = {}
        cur.sort()
        for s in shards:
            if not alive[s]:
                out[s] = pa.array([], pa.int32())
            elif known[s]:
                a, b = np.searchsorted(cur, [s << 32, (s + 1) << 32])
                out[s] = pa.array((cur[a:b] & 0xFFFFFFFF).astype(np.int32))
            else:
                out[s] = None
        return out

    def _ref(self, known: Any, cur: Any) -> tuple[Any, Any]:
        """(known, sorted list of their candidates) for ``_load``, or no cut-down if blocked reading is off."""
        if not self.BLOCKED or not known.any():
            return None, None
        return known.copy(), np.sort(cur[known[cur >> 32]])

    def _fingerprints(self, keys: Any, word: Word) -> Any:
        """Of these strings with very long words, those in which ``word`` may be part of one."""
        if not len(keys):
            return keys
        if self.longcat is not None and self.PIPELINE:  # one pass over the shards' fingerprints for every edge word
            keys = np.sort(keys)
            have = self._lw.setdefault(-1, {})  # this call's results: word -> (shards covered, strings passing)
            shards = set(np.unique(keys >> 32).tolist())
            new = sorted(shards - have[word][0]) if word in have else sorted(shards)
            if new:
                words = sorted({word, *self._edge})
                got = self._longcat(new, words)
                for w in words:
                    old = have.get(w, (set(), np.empty(0, np.int64)))
                    have[w] = (old[0] | set(new), np.union1d(old[1], got[w]))
            return keys[member(keys, have[word][1])]
        keys = np.sort(keys)
        shards = np.unique(keys >> 32).tolist()

        def one(s: int) -> Any:
            if self.PIPELINE:  # one read of the table serves every edge word of this call
                got = self._lw.get(s)
                if got is None or word not in got:
                    t = self._long_table(s)
                    got = self._lw[s] = {w: self._long_from(t, w) for w in {word, *self._edge}}
                found = got[word]
            else:
                found = self._long(s, word)
            ids = found.to_numpy().astype(np.int64) | (s << 32)
            return ids[isin(ids, keys)]

        by = self._io if self.PIPELINE and self._io is not None else self.pool
        return np.concatenate(list(by.map(one, shards)))

    def _long_table(self, shard: int) -> pa.Table:
        """With the sidecar (it lists the file's size) the table is fetched whole, in one request."""
        path = self.path("long", shard)
        size = self.texts.size(path) if self.PIPELINE and path.startswith("s3:") else None
        if size is None:
            return super()._long_table(shard)
        t = pq.read_table(pa.BufferReader(self.place.fetch(path, f"0-{size - 1}")), use_threads=False)
        return t.combine_chunks() if t.num_rows else t

    # ------------------------------------------------------------------- strings and records

    def path(self, name: str, shard: int) -> str:
        p = f"{self.home.get(name, self.home['texts'])}/{self.shards[shard]}/{name}.parquet"
        return self.LOCAL[name] + p[len(self.place.root) :] if name in self.LOCAL else p

    def _read_texts(self, shard: int, ids: pa.Array) -> pa.Table:
        got = self._hinted(shard, ids)
        if got is not None:
            return got
        path = self.path("records", shard)
        t = self.texts.read(path, self.texts.groups(path, ids))
        t = t.filter(pc.is_in(t.column("text"), ids))
        parts = t.column("parts").to_pylist()
        want = pa.array(sorted({x for p in parts for x in p if x >= 0}), pa.int32())
        path = self.path("strings", shard)
        got = self.texts.read(path, self.texts.groups(path, want))
        return self._assemble(t, got.filter(pc.is_in(got.column("text"), want)))

    @staticmethod
    def _assemble(records: pa.Table, strings: pa.Table) -> pa.Table:
        """(text, t): every record put together from its strings. A record that is one string is taken from the
        string column as it is; only the others (a shape and its strings) are joined one by one."""
        parts = records.column("parts").combine_chunks()
        off, flat = parts.offsets.to_numpy(), parts.values.to_numpy()
        ids = strings.column("text").to_numpy()
        if len(ids) > 1 and (np.diff(ids) < 0).any():
            order = np.argsort(ids, kind="stable")
            strings, ids = strings.take(pa.array(order)), ids[order]
        t = strings.column("t").combine_chunks()

        def where(wanted: np.ndarray) -> np.ndarray:
            at = np.searchsorted(ids, wanted)
            if len(wanted) and (len(ids) == 0 or not (ids[np.minimum(at, len(ids) - 1)] == wanted).all()):
                raise KeyError("a string of a record is missing")
            return at

        head = flat[off[:-1]]
        plain = head < 0
        out = t.take(pa.array(where(np.where(plain, flat[np.minimum(off[:-1] + 1, len(flat) - 1)], head))))
        if not plain.all():
            texts = out.to_pylist()
            for i in np.nonzero(~plain)[0]:
                texts[i] = join(texts[i], t.take(pa.array(where(flat[off[i] + 1 : off[i + 1]]))).to_pylist())
            out = pa.array(texts, pa.large_string())
        return pa.table({"text": records.column("text"), "t": out.cast(pa.large_string())})

    # ------------------------------------------------------------------- run hints

    _pre: dict[int, list[Future[Any]]] | None = None

    def run_rel(self, sql: str, p: dict[str, Any]) -> Any:
        """As in ``parquet_indexed``; when the run's texts are wanted (or will be, in the window query), their row
        groups are fetched while the steps are."""
        wants = any(re.search(rf"\b{c}\b", sql) for c in TEXT_COLS) or "SELECT *" in sql or self.eager_texts
        if self.PROJECT:
            self._want = self.union if self.shared else self.step_columns(sql)
        self._pre = {} if self.has_hints and wants else None
        try:
            return super().run_rel(sql, p)
        finally:
            self._pre = None

    def _future(self, shard: int, run: int) -> Future[Any]:
        assert self.hint_pool is not None
        if self.memo is None:
            return self.hint_pool.submit(self._prefetch, shard, run)
        if ("pre", shard, run) not in self.memo:
            self.memo["pre", shard, run] = self.hint_pool.submit(self._prefetch, shard, run)
        return self.memo["pre", shard, run]  # type: ignore[no-any-return]

    def _prefetch(self, shard: int, run: int) -> tuple[pa.Table, pa.Table] | None:
        """(records, strings) of the row groups the run's steps name, both read at once; None if there is no hint."""
        assert self.read_pool is not None
        if self.has_runloc and self.use_runloc:
            loc = self.locs.get((shard, run))
            if loc is None:
                return None
            more = self.read_pool.submit(self.texts.read, self.path("strings", shard), loc[1])
            return self.texts.read(self.path("records", shard), loc[0]), more.result()
        b = bisect.bisect_right(self.base, shard) - 1
        path = self.hint_files[b]
        if path is None:
            return None
        k = ((shard - self.base[b]) << 32) | run
        if path not in self.hint_stats:
            md = self.texts.meta(path)
            st = [md.row_group(i).column(0).statistics for i in range(md.num_row_groups)]
            self.hint_stats[path] = ([x.min for x in st], [x.max for x in st])
        lo, hi = self.hint_stats[path]
        g = bisect.bisect_left(hi, k)
        if g >= len(hi) or lo[g] > k:
            return None
        t = self.texts.read(path, [g])
        i = int(np.searchsorted(t.column("key").to_numpy(), k))
        if i >= t.num_rows or t.column("key")[i].as_py() != k:
            return None
        rec, strs = t.column("rec")[i].as_py(), t.column("strs")[i].as_py()
        more = self.read_pool.submit(self.texts.read, self.path("strings", shard), strs)
        return self.texts.read(self.path("records", shard), rec), more.result()

    def _hinted(self, shard: int, ids: pa.Array) -> pa.Table | None:
        """``_read_texts`` from what was fetched with the steps; None if that does not cover these texts."""
        futures = (self._pre or {}).get(shard)
        if not futures:
            return None
        got = [f.result() for f in futures]
        if any(x is None for x in got):
            return None
        rec = pa.concat_tables([x[0] for x in got if x])
        text = rec.column("text").to_numpy()
        _, first = np.unique(text, return_index=True)  # runs of one shard may share groups
        rec = rec.take(pa.array(first)).filter(pc.is_in(rec.take(pa.array(first)).column("text"), ids))
        if rec.num_rows != len(set(ids.to_pylist())):
            return None
        strings = pa.concat_tables([x[1] for x in got if x])
        _, first = np.unique(strings.column("text").to_numpy(), return_index=True)
        strings = strings.take(pa.array(first))
        need = {x for p in rec.column("parts").to_pylist() for x in p if x >= 0}
        if not need <= set(strings.column("text").to_pylist()):
            return None
        return self._assemble(rec, strings)

    def _search_run_window(self, variant: str, p: dict[str, Any]) -> list[list[Any]]:
        """As in ``parquet_indexed``, except that the records around a step are put together only for the steps of
        the window: which steps those are needs only whether a step has a record."""
        if variant != "around":
            return super()._search_run(variant, p)
        sql = pool_search.SQL["around"]
        bare = sql.replace("message_role, record,", "message_role,").replace(
            "record IS NOT NULL", "record_id IS NOT NULL"
        )
        bare = bare.replace("md5(record)", "NULL")
        assert bare != sql and not re.search(r"\brecord\b", bare), "the window query changed"
        self.memo, self.eager_texts = {}, True  # both queries read the run's steps once
        if self.PROJECT:
            self.union, self.shared = self.step_columns(bare, pool_search.SQL["hashes"]), True
        try:
            window = self.one_run(bare, p)
            ids = {"trace_id": p["trace_id"], "ids": [r[0] for r in window]}
            md5 = dict(self.one_run(pool_search.SQL["hashes"], ids)) if window else {}
        finally:
            self.memo, self.eager_texts, self.union, self.shared = None, False, None, False
        return [[sid, role, md5.get(sid)] for sid, role, _ in window]

    # -------------------------------------------------------------- projected run reads

    _names: list[str] | None = None
    _want: list[str] | None = None  # the steps columns the current run read decodes (None: all)
    union: list[str] | None = None  # the columns of the SQLs that share one read of the run (None: all)
    shared = False  # ``union`` is set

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

    def _read_steps(self, shard: int, run: int) -> pa.Table:
        if not self.PROJECT or self._want is None:
            return super()._run_steps(shard, run)
        sel = ", ".join(f'"{c}"' for c in self._want)
        sql = f"SELECT {sel}, {shard}::INTEGER AS shard FROM {self.files('steps', [shard])} WHERE run = {run}"
        return self.con.sql(sql).to_arrow_table()

    memo: dict[Any, Any] | None = None
    eager_texts = False  # the run's texts are fetched with its steps even for a query that does not name them

    def _shared_steps(self, f: Any, p: dict[str, Any], sqls: tuple[str, ...] = (), eager: bool = False) -> Any:
        """``f(p)`` with the look-up and the steps of the run read once for all of its queries (``sqls``: theirs,
        whose columns are read together)."""
        if self.memo is not None:
            return f(p)
        self.memo = {}
        if self.PROJECT:
            self.union, self.shared = self.step_columns(*sqls), True
        self.eager_texts = eager and self.EAGER_INPUT
        try:
            return f(p)
        finally:
            self.memo, self.union, self.shared, self.eager_texts = None, None, False, False

    def _input(self, p: dict[str, Any]) -> Any:
        sql = parquet_pool.SQL_POOL
        return self._shared_steps(super()._input, p, (sql["Q2_calls"], sql["Q2_records"], sql["Q2_logged"]), True)

    def _search_run(self, variant: str, p: dict[str, Any]) -> list[list[Any]]:
        if variant == "tool_result" and self.PROJECT:
            sql, pool = pool_search.SQL, parquet_pool.SQL_POOL
            return self._shared_steps(  # type: ignore[no-any-return]
                lambda q: IndexedConn._search_run(self, variant, q), p,
                (sql["links"], sql["hashes"], pool["Q2_calls"]))  # fmt: skip
        return self._search_run_window(variant, p)

    def _retries(self, p: dict[str, Any]) -> dict[str, Any]:
        sql = parquet_pool.SQL_POOL
        out: dict[str, Any] = self._shared_steps(
            super()._retries, p, (sql["Q2_calls"], sql["Q5_observed"], sql["Q5_root"]))  # fmt: skip
        return out

    def _locate(self, trace_id: str) -> list[tuple[int, int]]:
        """(shard, run number) of every piece of the run, and what to fetch for it (kept in ``locs``)."""
        if not (self.has_runloc and self.use_runloc):
            return super()._where(trace_id)
        rows = self._locate_sql(trace_id)
        if len(self.locs) > 100_000:
            self.locs.clear()
        for shard, run, rec, strs in rows:
            self.locs[shard, run] = None if rec is None else (rec, strs)
        return [(shard, run) for shard, run, _, _ in rows]

    def _where(self, trace_id: str) -> list[tuple[int, int]]:
        if self.memo is None:
            return self._locate(trace_id)
        if ("where", trace_id) not in self.memo:
            self.memo["where", trace_id] = self._locate(trace_id)
        return self.memo["where", trace_id]  # type: ignore[no-any-return]

    def _run_steps(self, shard: int, run: int) -> pa.Table:
        if self._pre is not None:
            fut = self._future(shard, run)
            if fut not in self._pre.setdefault(shard, []):
                self._pre[shard].append(fut)
        if self.memo is None:
            return self._read_steps(shard, run)
        if ("steps", shard, run) not in self.memo:
            self.memo["steps", shard, run] = self._read_steps(shard, run)
        return self.memo["steps", shard, run]

    def _scan(self, todo: list[int], cand: dict[int, pa.Array | None], phrase: str | None, regex: str | None,
              ignore_case: bool) -> dict[int, list[pa.Array]]:  # fmt: skip
        """The strings of these shards that contain the phrase (or match the pattern), by the I/O pipeline."""
        assert self._cpu is not None and self._io is not None
        self.texts.use_sidecar(self.batches)
        lock = threading.Lock()

        def plan(s: int) -> textio.Plan:
            md = self.texts.plan_meta(self.path("strings", s))
            first = np.cumsum([0, *(md.row_group(i).num_rows for i in range(md.num_row_groups))])
            ids = cand[s]
            if ids is None:
                groups = list(range(bisect.bisect_left(first.tolist(), int(self.sizes[s]))))[: len(first) - 1]
            else:
                groups = [int(x) for x in np.unique(np.searchsorted(first, ids.to_numpy(), side="right") - 1)]
            with lock:
                self.looked_at += len(groups)
            return textio.Plan(md, groups)

        def decode(s: int, t: pa.Table) -> tuple[int, pa.Array]:
            ids = cand[s]
            if ids is not None:
                t = t.filter(pc.is_in(t.column("text"), ids))
            m = (pc.match_substring(t.column("t"), phrase) if phrase is not None
                 else pc.match_substring_regex(t.column("t"), regex, ignore_case=ignore_case))  # fmt: skip
            return s, t.column("text").filter(m).combine_chunks()

        cap = self.FEW_SPAN if self.TEXTIDX and len(todo) < self.FEW_FILES else self.SPAN
        got = textio.scan(todo, lambda s: self.path("strings", s), plan, decode, textio.fetcher(self.place),
                          self._io, self._cpu, budget=self.BUDGET, cap=cap)  # fmt: skip
        found: dict[int, list[pa.Array]] = {}
        for s, ids in got:
            if len(ids):
                found.setdefault(s, []).append(ids)
        return found

    def hits(self, name: str, phrase: str | None, *, regex: str | None = None, ignore_case: bool = False,
             shards: list[int] | None = None) -> None:  # fmt: skip
        """Register a table ``name`` (shard, text) of the records whose JSON text contains the phrase, or that have
        a string that matches the pattern."""
        shards = list(range(len(self.shards))) if shards is None else shards
        if phrase is not None and not plain(phrase):
            self._record_hits(name, phrase, shards)
        else:
            self._string_hits(name, phrase, regex, ignore_case, shards)

    def _record_hits(self, name: str, phrase: str, shards: list[int]) -> None:
        """``hits`` for a phrase that may straddle the pieces of a record (quotes, escapes, separators): the
        records with a piece that holds the longest part every match has, put together and looked at whole."""
        self._string_hits(name, max(pieces(phrase), key=len, default=""), None, False, shards)
        some = self.con.execute(f"SELECT shard, list(text ORDER BY text) FROM {name} GROUP BY 1 ORDER BY 1").fetchall()

        def check(job: tuple[int, list[int]]) -> pa.Table:
            s, ids = job
            t = self._read_texts(s, pa.array(ids, pa.int32()))
            text = t.column("text").filter(pc.match_substring(t.column("t"), phrase)).combine_chunks()
            return pa.table({"shard": pa.array(np.full(len(text), s, np.int32)), "text": text.cast(pa.int32())})

        empty = pa.table({"shard": pa.array([], pa.int32()), "text": pa.array([], pa.int32())})
        self.con.register("found", pa.concat_tables([empty, *self.pool.map(check, some)]))
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT DISTINCT shard, text FROM found")
        self.con.unregister("found")
        pa.default_memory_pool().release_unused()
        peaks.mark("records")

    def _string_hits(self, name: str, phrase: str | None, regex: str | None, ignore_case: bool,
                     shards: list[int]) -> None:  # fmt: skip
        """Register a table ``name`` (shard, text) of the records with a piece (a string taken out, the shape, or
        a record kept whole) that contains the phrase or matches the pattern."""
        keys = [phrase] if phrase is not None else literals(regex or "")
        cand = self.candidates(max(keys, key=len, default=""), shards)
        peaks.mark("candidates")

        def check(job: tuple[int, list[int], pa.Array | None]) -> tuple[int, pa.Array]:
            s, groups, ids = job
            t = self.texts.read(self.path("strings", s), groups)
            if ids is not None:
                t = t.filter(pc.is_in(t.column("text"), ids))
            m = (pc.match_substring(t.column("t"), phrase) if phrase is not None
                 else pc.match_substring_regex(t.column("t"), regex, ignore_case=ignore_case))  # fmt: skip
            return s, t.column("text").filter(m).combine_chunks()

        self.looked_at = 0
        todo = [s for s in shards if cand[s] is None or len(cand[s])]  # type: ignore[arg-type]
        found: dict[int, list[pa.Array]] = {}
        if self.PIPELINE:
            found = self._scan(todo, cand, phrase, regex, ignore_case)
        else:
            jobs = []
            list(self.pool.map(lambda s: self.texts.first(self.path("strings", s)), todo))
            for s in todo:
                ids, path = cand[s], self.path("strings", s)
                if ids is None:
                    groups = list(range(bisect.bisect_left(self.texts.first(path).tolist(), int(self.sizes[s]))))
                    groups = groups[: len(self.texts.first(path)) - 1]
                else:
                    groups = self.texts.groups(path, ids)
                self.looked_at += len(groups)
                jobs += [(s, groups[i : i + 8], ids) for i in range(0, len(groups), 8)]
            peaks.mark("footers")
            for s, ids in self.pool.map(check, jobs):
                if len(ids):
                    found.setdefault(s, []).append(ids)
        peaks.mark("check")

        def holders(s: int) -> pa.Table:
            path = self.path("records", s)
            t = self.texts.read(path, list(range(len(self.texts.first(path)) - 1))).combine_chunks()
            parts = t.column("parts").chunk(0)
            m = pa.array(isin(parts.flatten().to_numpy(), np.concatenate([x.to_numpy() for x in found[s]])))
            rows = pc.unique(pc.list_parent_indices(parts).filter(m))
            ids = t.column("text").take(rows)
            return pa.table({"shard": pa.array([s] * len(ids), pa.int32()), "text": ids})

        empty = pa.table({"shard": pa.array([], pa.int32()), "text": pa.array([], pa.int32())})
        held = pa.concat_tables([empty, *self.pool.map(holders, sorted(found))])
        peaks.mark("holders")
        self.con.register("found", held)
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT DISTINCT shard, text FROM found")
        self.con.unregister("found")
        pa.default_memory_pool().release_unused()
        peaks.mark("duckdb")


class ParquetUnnested(ParquetIndexed):
    name = "parquet_unnested"
    description = "The indexed store with JSON taken out of JSON and one word index for all shards"

    def store(self, tier: str) -> Path:
        from trace_db.bench.unnested_build import store_dir

        return self.root or store_dir()

    def connect(self, tier: str, mode: Mode, threads: int = 12, memory_gb: float = 6) -> UnnestedConn:
        root = self.store(tier)
        return UnnestedConn(root if str(root).startswith("s3:") else root.resolve(), mode, threads, memory_gb)


__all__ = ["ParquetUnnested", "UnnestedConn", "pq"]
