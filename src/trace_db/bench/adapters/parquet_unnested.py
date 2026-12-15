"""The indexed store with its JSON taken apart (``trace_db.bench.unnested_build``): text is stored and searched as a
person reads it, and one word index serves all shards.

Steps, runs and every query on them are those of ``parquet_indexed``. A search finds strings, then the records that
hold them (``records``), then the steps that name those records. A phrase is looked for inside one string, or in the
JSON around the strings; it no longer matches the backslashes of the encoding.

If the store has word pairs (``trace_db.bench.pairs_build``), a phrase of several words is looked for only in the
blocks of strings that hold every two adjacent words of it as a pair (with the characters between them, if the pairs
have them). Pairs of common words only: a rarer word of a pair stands for itself, by its own strings.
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

from trace_db.bench.adapters.base import Mode
from trace_db.bench.adapters.parquet_indexed import POSTING_SHARE, IndexedConn, ParquetIndexed, literals, needles
from trace_db.bench.indexed_build import LONG, MAX_TERM, WORD, fold
from trace_db.bench.pairs_build import SEP, pair, separator
from trace_db.unnest import join

EDGE_GROUPS = 400  # row groups worth reading for a word of which only the beginning or the end is known
Word = tuple[str, bool, bool]
Found = list[tuple[int, list[int], Any]]  # per batch: row groups of the index, and how to tell the wanted terms
FINGERPRINT_ABOVE = 2000  # strings with very long words left after all other words: fewer are simply looked at
SHARD_BLOCKS = 256  # blocks of strings in a shard, about, when not known
PAIR_KEYS = 50_000  # pairs of words worth looking up for one pair of a phrase whose ends are open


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
    PAIRS: ClassVar[bool] = True  # use the word pairs if the store has them

    def _here(self, kind: str, d: str) -> str:
        """``d``, a batch directory of the store, in the local copy if ``kind`` is kept there."""
        return self.LOCAL[kind] + d[len(self.place.root) :] if kind in self.LOCAL else d

    def _open_words(self, dirs: list[str]) -> None:
        # kind (index, pairs) -> per batch: its directory, and of every row group the first and last term and where
        # it is (file, row group, postings)
        self.ix: dict[str, tuple[list[str], list[list[str]], list[list[str]], list[list[tuple[int, int, int]]]]] = {}
        for kind in ("index", "pairs") if self.PAIRS else ("index",):
            ds = [self._here(kind, d) for d in dirs]
            try:
                rows = [self.con.execute(f"SELECT lo, hi, part, grp, postings FROM read_parquet('{d}/{kind}.parquet') "
                                         "ORDER BY part, grp").fetchall() for d in ds]  # fmt: skip
            except Exception:  # noqa: BLE001  (a store without pairs)
                if kind == "index":
                    raise
                continue
            self.ix[kind] = (ds, [[r[0] for r in x] for x in rows], [[r[1] for r in x] for x in rows],
                             [[(r[2], r[3], r[4]) for r in x] for x in rows])  # fmt: skip
        self.dirs, self.lo, self.hi, self.at = self.ix["index"]
        # how the pairs were made; per batch the common words (sorted, and as a set), if only their pairs are listed
        self.pair_opt: dict[str, Any] = {}
        self.common: list[tuple[list[str], set[str], pa.Array] | None] = []
        if "pairs" in self.ix:
            d = self.ix["pairs"][0][0]
            names = [
                r[0] for r in self.con.execute(f"DESCRIBE SELECT * FROM read_parquet('{d}/pairs.parquet')").fetchall()
            ]
            if "sep" in names:
                row = self.con.execute(
                    f"SELECT sep, blocks, min_n FROM read_parquet('{d}/pairs.parquet') LIMIT 1"
                ).fetchall()[0]
                self.pair_opt = {"sep": bool(row[0]), "blocks": bool(row[1]), "min_n": int(row[2])}
            for d in self.ix["pairs"][0]:
                if not self.pair_opt.get("min_n"):
                    self.common.append(None)
                    continue
                words = [
                    r[0]
                    for r in self.con.execute(
                        f"SELECT term FROM read_parquet('{d}/common.parquet') ORDER BY 1"
                    ).fetchall()
                ]
                self.common.append((words, set(words), pa.array(words, pa.string())))
        vdirs = [self._here("vocab", d) for d in dirs]
        sizes = np.ones(len(self.shards), np.int64)
        for d, base in zip(self.dirs, self.base, strict=False):
            for s, n in self.con.execute(f"SELECT shard, searched FROM read_parquet('{d}/sizes.parquet')").fetchall():
                sizes[base + s] = max(1, n)
        self.sizes = sizes
        self.con.execute("CREATE VIEW vocab AS " + " UNION ALL ".join(
            f"SELECT term, {b} AS batch FROM read_parquet('{d}/vocab.parquet')" for b, d in enumerate(vdirs)))  # fmt: skip  # noqa: E501

    # ------------------------------------------------------------------- the word index

    def _find(self, word: Word) -> Found:
        """Per batch: the row groups that may hold terms ``word`` is part of, and how to tell those terms."""
        w, before, after = word
        out = []
        if len(w) > MAX_TERM:
            return []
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

    def _span(self, b: int, lo: str, hi: str, kind: str = "index") -> range:
        _, los, his, _ = self.ix[kind]
        return range(bisect.bisect_left(his[b], lo), bisect.bisect_right(los[b], hi))

    def _pair(self, first: Word, sep: str, second: Word, find: Any) -> tuple[Found, Found] | None:
        """For one pair of adjacent words of a phrase: per batch the row groups of the pair index that may hold it, and
        those of the word index for the rare words that may stand in it (pairs of common words only). None: not
        worth it (a rare word, which is cheaper by itself, or too many words for an open end)."""
        a, a_open, _ = first
        b, _, b_open = second
        if len(b) > MAX_TERM:
            b, b_open = LONG, False
        cut = sep if self.pair_opt.get("sep") else None
        pairs: Found = []
        rare: Found = []
        for k in range(len(self.dirs)):
            common = self.common[k] if self.common else None
            if len(a) > MAX_TERM:
                firsts = [LONG]
            elif a_open:
                firsts = [*find(first)[k][2].to_pylist(), LONG]
                if len(firsts) > PAIR_KEYS:
                    return None
            elif common and a not in common[1]:
                return None
            else:
                firsts = [a]
            few = [x for x in firsts if x not in common[1]] if common else []
            firsts = [x for x in firsts if x in common[1]] if common else firsts
            if few:
                g = sorted({i for x in few for i in self._span(k, x, x)})
                rare.append((k, g, pa.array(few, pa.string())))
            if not b_open and common and b not in common[1]:
                return None
            if b_open and common:  # every common word that starts so; the rare ones by the word index
                words, _, arr = common
                seconds = [*words[bisect.bisect_left(words, b) : bisect.bisect_left(words, b + "\x7f")], LONG]
                rare.append((k, list(self._span(k, b, b + "\x7f")), ("rare", b, arr)))
            else:
                seconds = [b]
            if len(firsts) * len(seconds) > PAIR_KEYS:
                return None
            groups: set[int] = set()
            if b_open and not common:  # any pair whose second word starts so
                for x in firsts:
                    groups.update(self._span(k, pair(x, cut, b), pair(x, cut, b + "\x7f"), "pairs"))
                    groups.update(self._span(k, pair(x, cut, LONG), pair(x, cut, LONG), "pairs"))
                how: Any = {"firsts": pa.array(sorted(set(firsts)), pa.string()), "sep": cut, "second": b, "open": True}
            else:
                keys = sorted({pair(x, cut, y) for x in firsts for y in seconds})
                for key in keys:
                    groups.update(self._span(k, key, key, "pairs"))
                how = pa.array(keys, pa.string())
            pairs.append((k, sorted(groups), how))
        return pairs, rare

    def _load(self, found: Found, alive: Any, share: bool, kind: str = "index") -> tuple[Any, Any]:
        """(strings as shard << 32 | number, postings per shard) for the shards marked in ``alive``.

        With ``share``, a shard in which the word is too common to be worth it keeps its count but no strings."""
        dirs, _, _, at = self.ix[kind]
        jobs = []
        for b, groups, how in found:
            files: dict[int, list[int]] = {}
            for g in groups:
                part, grp, _ = at[b][g]
                files.setdefault(part, []).append(grp)
            jobs += [(b, p, gs[i : i + 16], how) for p, gs in files.items() for i in range(0, len(gs), 16)]

        def read(job: tuple[int, int, list[int], Any]) -> tuple[Any, Any, Any, Any]:
            b, part, gs, how = job
            t = self.texts.read(f"{dirs[b]}/{kind}/{part:03d}.parquet", gs)
            term = t.column("term")
            if isinstance(how, dict):  # pairs whose second word starts so
                parts = pc.split_pattern(term, " " if how["sep"] is None else SEP)
                second = pc.list_element(parts, 1 if how["sep"] is None else 2)
                keep = pc.and_(pc.is_in(pc.list_element(parts, 0), how["firsts"].cast(term.type)),
                               pc.or_(pc.starts_with(second, how["second"]), pc.equal(second, LONG)))  # fmt: skip
                if how["sep"] is not None:
                    keep = pc.and_(keep, pc.equal(pc.list_element(parts, 1), how["sep"]))
            elif isinstance(how, tuple) and how[0] == "rare":  # rare words that start so
                keep = pc.and_(pc.starts_with(term, how[1]), pc.invert(pc.is_in(term, how[2].cast(term.type))))
            elif isinstance(how, tuple):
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

    def _cost(self, found: Found) -> int:
        return sum(len(g) for _b, g, _h in found)

    def candidates(self, phrase: str, shards: list[int]) -> dict[int, pa.Array | None]:
        """Shard -> numbers of the strings that may contain ``phrase``; None means all of them."""
        alive = np.zeros(len(self.shards), bool)
        alive[shards] = True
        known = np.zeros(len(self.shards), bool)  # shards with a candidate list
        cur = np.empty(0, np.int64)
        order = needles(phrase)
        ws = sorted(set(order), key=lambda w: (w[1] or w[2], w[1] and w[2], -len(w[0])))
        inner = [w for w in ws if not (w[1] or w[2]) and len(w[0]) <= MAX_TERM]
        memo: dict[Word, Found] = {}  # what the vocabulary said, for the words of which only one end is known

        def find(w: Word) -> Found:
            if w not in memo:
                memo[w] = self._find(w)
            return memo[w]

        found = sorted(((find(w), w) for w in inner), key=lambda x: self._cost(x[0]))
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
            f = find(w)
            some = bool((alive & ~known).any())
            if not some and self._cost(f) > EDGE_GROUPS:
                continue
            keys, count = self._load(f, alive, True)
            more, _ = self._load(find((LONG, False, False)), alive, False)
            if not some:
                more = more[isin(more, cur)]
            if len(more) > FINGERPRINT_ABOVE:
                more = self._fingerprints(more[~isin(more, keys)], w)
            use(np.concatenate([keys, more]), count)
        self.allowed: dict[int, Any] = {}
        if "pairs" in self.ix and len(order) >= 2 and alive.any():
            per = np.bincount((cur[known[cur >> 32]] >> 32).astype(np.int64), minlength=len(self.shards))
            self._narrow(phrase, order, alive, find, np.where(known, np.minimum(per, SHARD_BLOCKS), SHARD_BLOCKS))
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

    def _narrow(self, phrase: str, order: list[Word], alive: Any, find: Any, blocks: Any) -> None:
        """``self.allowed``: per shard the blocks of ``strings`` that hold every pair of adjacent words of the phrase;
        a shard without such a block is no longer ``alive``. ``blocks``: per shard the blocks left to read, at most.

        Cheapest pairs first; a pair whose row groups outnumber the blocks still to be read is not worth reading."""
        f = fold(phrase)
        at = [m.span() for m in re.finditer(WORD, f)]
        seps = [separator(f[at[i][1] : at[i + 1][0]]) for i in range(len(at) - 1)]
        todo = []
        for key in dict.fromkeys(zip(order, seps, order[1:], strict=False)):
            got = self._pair(*key, find)
            if got is not None and self._cost(got[0]) + self._cost(got[1]) <= EDGE_GROUPS:
                todo.append(got)
        todo.sort(key=lambda g: self._cost(g[0]) + self._cost(g[1]))
        self.pairs_used = 0
        for got in todo:
            left = sum(len(self.allowed[s]) if s in self.allowed else int(blocks[s])
                       for s in np.flatnonzero(alive).tolist())  # fmt: skip
            if not left or self._cost(got[0]) + self._cost(got[1]) > left:
                break
            self.pairs_used += 1
            keys, _ = self._load(got[0], alive, False, "pairs")
            more = self._load(got[1], alive, False)[0] if got[1] else np.empty(0, np.int64)
            have: dict[int, Any] = {}
            for arr, blocks in ((keys, self.pair_opt.get("blocks", False)), (more, False)):
                if not len(arr):
                    continue
                arr = np.sort(arr)
                shard, first = np.unique(arr >> 32, return_index=True)
                if not blocks:  # numbers of strings: their blocks
                    list(self.pool.map(lambda s: self.texts.first(self.path("strings", s)), shard.tolist()))
                for s, ids in zip(shard.tolist(), np.split(arr & 0xFFFFFFFF, first[1:]), strict=True):
                    if not blocks:
                        ids = np.searchsorted(self.texts.first(self.path("strings", s)), ids, side="right") - 1
                    have[s] = np.union1d(have[s], ids) if s in have else np.unique(ids)
            for s in np.flatnonzero(alive).tolist():
                b = have.get(s, np.empty(0, np.int64))
                b = np.intersect1d(self.allowed[s], b) if s in self.allowed else b
                self.allowed[s] = b
                if not len(b):
                    alive[s] = False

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

    def hits(self, name: str, phrase: str | None, *, regex: str | None = None, ignore_case: bool = False,
             shards: list[int] | None = None) -> None:  # fmt: skip
        """Register a table ``name`` (shard, text) of the records with a string that contains the phrase or
        matches the pattern."""
        shards = list(range(len(self.shards))) if shards is None else shards
        keys = [phrase] if phrase is not None else literals(regex or "")
        cand = self.candidates(max(keys, key=len, default=""), shards)
        allowed = self.allowed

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
            if s in allowed:
                ok = set(allowed[s].tolist())
                groups = [g for g in groups if g in ok]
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
