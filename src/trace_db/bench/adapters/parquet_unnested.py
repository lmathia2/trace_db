"""The indexed store with its JSON taken apart (``trace_db.bench.unnested_build``): text is stored and searched as a
person reads it, and one word index serves all shards.

Steps, runs and every query on them are those of ``parquet_indexed``. A search finds strings, then the records that
hold them (``records``), then the steps that name those records. A phrase is looked for inside one string, or in the
JSON around the strings; it no longer matches the backslashes of the encoding.
"""

from __future__ import annotations

import bisect
import re
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from trace_db.bench import termgrams
from trace_db.bench.adapters import pool_search
from trace_db.bench.adapters.base import Mode
from trace_db.bench.adapters.parquet_indexed import POSTING_SHARE, IndexedConn, ParquetIndexed, literals, needles
from trace_db.bench.indexed_build import LONG, MAX_TERM
from trace_db.unnest import join

EDGE_GROUPS = 400  # row groups worth reading for a word of which only the beginning or the end is known
Word = tuple[str, bool, bool]
OWN_LISTS_BELOW = 0.5  # share of all shards under which the shards' own word lists are cheaper than the vocabulary
FINGERPRINT_ABOVE = 2000  # strings with very long words left after all other words: fewer are simply looked at


def isin(a: Any, b: Any) -> Any:
    """``np.isin`` by sorting, which is much faster here than its hash table."""
    if not len(b):
        return np.zeros(len(a), bool)
    b = np.sort(b)
    i = np.searchsorted(b, a)
    i[i == len(b)] = 0
    return b[i] == a


class UnnestedConn(IndexedConn):
    # kind (vocab, grams, index, long, strings, records) -> a copy of the store on this machine to read that kind from;
    # the rest stays where the store is (S3). For experiments on what is worth keeping near the reader.
    LOCAL: ClassVar[dict[str, str]] = {}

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
        self.gram_dirs = [f"{self._here('grams', d)}/{termgrams.DIR}" for d in dirs]
        self.tg: dict[int, termgrams.TermGrams | None] = {}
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
        if before and (not after or len(w) >= termgrams.N) and all(self._grams(b) for b in range(len(self.dirs))):
            for b in range(len(self.dirs)):
                tg = self._grams(b)
                assert tg is not None
                terms = tg.find(w, after) or []
                groups = sorted({g for t in terms for g in self._span(b, t, t)})
                out.append((b, groups, pa.array(terms, pa.string())))
            return out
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

    def _read(self, path: str, start: int, end: int) -> bytes:
        """Bytes ``start``..``end`` of a file of the store (``end`` -1: to its end)."""
        if path.startswith("s3:"):
            return self.place.fetch(path, f"{start}-" if end < 0 else f"{start}-{end - 1}")
        return termgrams.local_read(path, start, end)

    def _grams(self, b: int) -> termgrams.TermGrams | None:
        """The partial-word lookup of batch ``b``, if the store has one."""
        if b not in self.tg:
            try:
                self.tg[b] = termgrams.TermGrams(
                    self.gram_dirs[b], self._read,
                    lambda p: pq.read_table(pa.BufferReader(self._read(p, 0, -1))), self.pool)  # fmt: skip
            except (OSError, FileNotFoundError):
                self.tg[b] = None
        return self.tg[b]

    def _has_words(self, shard: int) -> bool:
        if shard not in self.words_at:
            path = self.path("words", shard)
            self.words_at[shard] = not path.startswith("s3:") and Path(path).exists()
        return self.words_at[shard]

    def _find_in_shards(self, w: str, shards: list[int]) -> list[tuple[int, list[int], Any]]:
        """``_find`` for a word that may sit anywhere inside a term, from the term column of these shards' word
        lists (``words.parquet``, the input of the merged index): the terms, then their row groups in the index."""
        files = [self.path("words", s) for s in shards]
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

    def _load(self, found: list[tuple[int, list[int], Any]], alive: Any, share: bool) -> tuple[Any, Any]:
        """(strings as shard << 32 | number, postings per shard) for the shards marked in ``alive``.

        With ``share``, a shard in which the word is too common to be worth it keeps its count but no strings."""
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
            return shard, n, np.repeat(shard[ok], n[ok]) << 32 | ids, None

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

        for f, _w in found:
            left = alive & ~known
            if not left.any() and self._cost(f) * 200_000 > 50 * max(1, len(cur)) and self._cost(f) > 8:
                break  # looking at the few strings left is cheaper than this list
            if not alive.any() or (not left.any() and not len(cur)):
                break
            keys, count = self._load(f, alive, True)
            alive &= count > 0
            use(keys, count)
        for w in edge:
            if not alive.any() or (alive <= known).all() and len(cur) < 2000:
                break
            f = self._find(w, alive)
            some = bool((alive & ~known).any())
            if not some and self._cost(f) > EDGE_GROUPS:
                continue
            keys, count = self._load(f, alive, True)
            more, _ = self._load(self._find((LONG, False, False)), alive, False)
            if not some:
                more = more[isin(more, cur)]
            if len(more) > FINGERPRINT_ABOVE:
                more = self._fingerprints(more[~isin(more, keys)], w)
            use(np.concatenate([keys, more]), count)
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

    def _fingerprints(self, keys: Any, word: Word) -> Any:
        """Of these strings with very long words, those in which ``word`` may be part of one."""
        if not len(keys):
            return keys
        keys = np.sort(keys)
        shards = np.unique(keys >> 32).tolist()

        def one(s: int) -> Any:
            ids = self._long(s, word).to_numpy().astype(np.int64) | (s << 32)
            return ids[isin(ids, keys)]

        return np.concatenate(list(self.pool.map(one, shards)))

    # ------------------------------------------------------------------- strings and records

    def path(self, name: str, shard: int) -> str:
        p = f"{self.home.get(name, self.home['texts'])}/{self.shards[shard]}/{name}.parquet"
        return self.LOCAL[name] + p[len(self.place.root) :] if name in self.LOCAL else p

    def _read_texts(self, shard: int, ids: pa.Array) -> pa.Table:
        path = self.path("records", shard)
        t = self.texts.read(path, self.texts.groups(path, ids))
        t = t.filter(pc.is_in(t.column("text"), ids))
        parts = t.column("parts").to_pylist()
        want = pa.array(sorted({x for p in parts for x in p if x >= 0}), pa.int32())
        path = self.path("strings", shard)
        got = self.texts.read(path, self.texts.groups(path, want))
        got = got.filter(pc.is_in(got.column("text"), want))
        at = dict(zip(got.column("text").to_pylist(), got.column("t").to_pylist(), strict=True))
        texts = [at[p[1]] if p[0] < 0 else join(at[p[0]], [at[x] for x in p[1:]]) for p in parts]
        return pa.table({"text": t.column("text"), "t": pa.array(texts, pa.large_string())})

    def _search_run(self, variant: str, p: dict[str, Any]) -> list[list[Any]]:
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
        self.memo = {}  # both queries read the run's steps once
        try:
            window = self.one_run(bare, p)
            ids = {"trace_id": p["trace_id"], "ids": [r[0] for r in window]}
            md5 = dict(self.one_run(pool_search.SQL["hashes"], ids)) if window else {}
        finally:
            self.memo = None
        return [[sid, role, md5.get(sid)] for sid, role, _ in window]

    memo: dict[Any, Any] | None = None

    def _where(self, trace_id: str) -> list[tuple[int, int]]:
        if self.memo is None:
            return super()._where(trace_id)
        if ("where", trace_id) not in self.memo:
            self.memo["where", trace_id] = super()._where(trace_id)
        return self.memo["where", trace_id]  # type: ignore[no-any-return]

    def _run_steps(self, shard: int, run: int) -> pa.Table:
        if self.memo is None:
            return super()._run_steps(shard, run)
        if ("steps", shard, run) not in self.memo:
            self.memo["steps", shard, run] = super()._run_steps(shard, run)
        return self.memo["steps", shard, run]

    def hits(self, name: str, phrase: str | None, *, regex: str | None = None, ignore_case: bool = False,
             shards: list[int] | None = None) -> None:  # fmt: skip
        """Register a table ``name`` (shard, text) of the records with a string that contains the phrase or
        matches the pattern."""
        shards = list(range(len(self.shards))) if shards is None else shards
        keys = [phrase] if phrase is not None else literals(regex or "")
        cand = self.candidates(max(keys, key=len, default=""), shards)

        def check(job: tuple[int, list[int], pa.Array | None]) -> tuple[int, pa.Array]:
            s, groups, ids = job
            t = self.texts.read(self.path("strings", s), groups)
            if ids is not None:
                t = t.filter(pc.is_in(t.column("text"), ids))
            m = (pc.match_substring(t.column("t"), phrase) if phrase is not None
                 else pc.match_substring_regex(t.column("t"), regex, ignore_case=ignore_case))  # fmt: skip
            return s, t.column("text").filter(m).combine_chunks()

        jobs = []
        self.looked_at = 0
        todo = [s for s in shards if cand[s] is None or len(cand[s])]  # type: ignore[arg-type]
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
        found: dict[int, list[pa.Array]] = {}
        for s, ids in self.pool.map(check, jobs):
            if len(ids):
                found.setdefault(s, []).append(ids)

        def holders(s: int) -> pa.Table:
            path = self.path("records", s)
            t = self.texts.read(path, list(range(len(self.texts.first(path)) - 1))).combine_chunks()
            parts = t.column("parts").chunk(0)
            m = pa.array(isin(parts.flatten().to_numpy(), np.concatenate([x.to_numpy() for x in found[s]])))
            rows = pc.unique(pc.list_parent_indices(parts).filter(m))
            ids = t.column("text").take(rows)
            return pa.table({"shard": pa.array([s] * len(ids), pa.int32()), "text": ids})

        empty = pa.table({"shard": pa.array([], pa.int32()), "text": pa.array([], pa.int32())})
        self.con.register("found", pa.concat_tables([empty, *self.pool.map(holders, sorted(found))]))
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT DISTINCT shard, text FROM found")
        self.con.unregister("found")
        pa.default_memory_pool().release_unused()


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
