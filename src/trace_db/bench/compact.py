"""Reader side of the compact store (X0042; layout in ``compact_build``): term ids, gap-coded id lists, strings that
are put together from chunks. Engine code (numpy, pyarrow). Off unless the connection has ``COMPACT`` set.
"""

from __future__ import annotations

import bisect
import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

MARKER = "compact.json"
NONE = 1 << 62  # "no such term" in a rank: past every term id
CHUNKS_PER_GROUP = 512  # chunks of ``chunks.parquet`` per row group: chunk i is in row group i // 512


def decode_block(raw: bytes, count: int) -> list[str]:
    """The terms of a front-coded block (see ``compact_build.encode_block``)."""
    out: list[str] = []
    prev = b""
    p = 0
    for _ in range(count):
        s, k = raw[p], raw[p + 1]
        t = prev[:s] + raw[p + 2 : p + 2 + k]
        out.append(t.decode("ascii"))
        prev = t
        p += 2 + k
    return out


class FwdVocab:
    """The forward vocabulary: term -> id and the id range of a prefix, by one block read (about 13 KB) per look-up.

    ``fetch(path, first, end)`` returns the bytes first..end-1 of a file (S3 or disk)."""

    def __init__(
        self, directory: pa.Table, base: str, fetch: Callable[[str, int, int], bytes], keep: int = 4096
    ) -> None:
        d = directory.to_pydict()
        self.first: list[str] = d["first"]
        self.part: list[int] = d["part"]
        self.off: list[int] = d["off"]
        self.clen: list[int] = d["clen"]
        self.rawlen: list[int] = d["rawlen"]
        self.start: list[int] = d["start"]
        self.count: list[int] = d["count"]
        self.base, self.fetch, self.keep = base, fetch, keep
        self.cache: OrderedDict[int, list[str]] = OrderedDict()
        self.lock = threading.Lock()
        self.codec = pa.Codec("zstd")

    def block(self, i: int) -> list[str]:
        with self.lock:
            if i in self.cache:
                self.cache.move_to_end(i)
                return self.cache[i]
        raw = self.fetch(f"{self.base}/vocab_fwd/{self.part[i]:03d}.fc", self.off[i], self.off[i] + self.clen[i])
        terms = decode_block(self.codec.decompress(raw, decompressed_size=self.rawlen[i], asbytes=True), self.count[i])
        with self.lock:
            self.cache[i] = terms
            while len(self.cache) > self.keep:
                self.cache.popitem(last=False)
        return terms

    def rank(self, w: str) -> int:
        """The id of the first term that is at least ``w`` (``NONE`` if there is none)."""
        i = bisect.bisect_right(self.first, w) - 1
        if i < 0:
            return self.start[0]
        terms = self.block(i)
        j = bisect.bisect_left(terms, w)
        if j < len(terms):
            return self.start[i] + j
        return self.start[i + 1] if i + 1 < len(self.first) else NONE

    def exact(self, w: str) -> tuple[int, int]:
        """The id range of the term ``w`` itself: one id, or none."""
        a = self.rank(w)
        i = bisect.bisect_right(self.first, w) - 1
        if i >= 0:
            terms = self.block(i)
            j = bisect.bisect_left(terms, w)
            if j < len(terms) and terms[j] == w:
                return a, a + 1
        return a, a

    def prefix(self, w: str) -> tuple[int, int]:
        """The id range of the terms that start with ``w``."""
        return self.rank(w), self.rank(w[:-1] + chr(ord(w[-1]) + 1))


# ----------------------------------------------------------------------------------------------- id lists


def gaps_of(offsets: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Per list: the first id as it is, then the gaps between ids minus one (all >= 0)."""
    v = ids.astype(np.int64)
    out = np.empty(len(v), np.int64)
    if len(v):
        out[0] = v[0]
        out[1:] = v[1:] - v[:-1] - 1
        starts = offsets[:-1][np.diff(offsets) > 0]
        out[starts] = v[starts]
    return out.astype(np.int32)


def ids_of(offsets: np.ndarray, gaps: np.ndarray) -> np.ndarray:
    """``gaps_of`` undone: the sorted ids of every list (int32). Works in int32 and in place: sums wrap around, and
    every id is below 2^31, so differences of wrapped sums are exact."""
    if not len(gaps):
        return np.empty(0, np.int32)
    d = gaps.astype(np.int32)  # a copy
    d += 1
    starts = offsets[:-1][np.diff(offsets) > 0]
    d[starts] -= 1
    np.cumsum(d, out=d)
    base = np.zeros(len(starts), np.int32)
    base[1:] = d[starts[1:] - 1]
    lens = np.diff(np.append(starts, len(gaps)))
    d -= np.repeat(base, lens)
    return d


# ----------------------------------------------------------------------------------------------- strings


class Chunks:
    """Chunks of some row groups of a chunk file in one buffer: chunk ``x`` is row ``start[x // 512] + x % 512``."""

    def __init__(self, table: pa.Table, start: dict[int, int]) -> None:
        col = table.column("b").combine_chunks()
        if col.type != pa.binary():
            col = col.cast(pa.binary())
        bufs = col.buffers()
        n = len(col)
        self.offs = np.frombuffer(bufs[1], dtype=np.int32)[col.offset : col.offset + n + 1].astype(np.int64)
        self.data = memoryview(bufs[2]) if bufs[2] is not None else memoryview(b"")
        self.start = start
        self.nbytes = len(self.data)

    def __getitem__(self, x: int) -> memoryview:
        r = self.start[x // CHUNKS_PER_GROUP] + x % CHUNKS_PER_GROUP
        return self.data[self.offs[r] : self.offs[r + 1]]


class Pool:
    """The shared chunks of shards. A call that needs many row groups of a file reads that file's chunks from its
    start up to the last one needed, once, into one buffer that the next calls (other threads too) use; a call that
    needs a few reads just those. A few buffers are kept (``limit`` bytes)."""

    MANY = 16  # row groups (about 1 MB each) from which the whole prefix of the file is read

    def __init__(self, read: Callable[[str, list[int]], pa.Table], limit: int = 1 << 29) -> None:
        self.read, self.limit = read, limit
        self.kept: OrderedDict[str, Chunks] = OrderedDict()
        self.size = 0
        self.lock = threading.Lock()
        self.loading: dict[str, threading.Lock] = {}

    def get(self, path: str, ids: np.ndarray) -> Chunks:
        """A buffer that holds every chunk of ``ids``."""
        want = sorted({int(g) for g in np.unique(ids // CHUNKS_PER_GROUP)})
        with self.lock:
            have = self.kept.get(path)
            if have is not None and all(g in have.start for g in want):
                self.kept.move_to_end(path)
                return have
            gate = self.loading.setdefault(path, threading.Lock())
        if len(want) < self.MANY:
            return Chunks(self.read(path, want), {g: i * CHUNKS_PER_GROUP for i, g in enumerate(want)})
        with gate:
            with self.lock:
                have = self.kept.get(path)
                if have is not None and all(g in have.start for g in want):
                    return have
            groups = list(range(want[-1] + 1))
            got = Chunks(self.read(path, groups), {g: g * CHUNKS_PER_GROUP for g in groups})
            with self.lock:
                if path in self.kept:
                    self.size -= self.kept.pop(path).nbytes
                self.kept[path] = got
                self.size += got.nbytes
                while self.size > self.limit and len(self.kept) > 1:
                    _, old = self.kept.popitem(last=False)
                    self.size -= old.nbytes
            return got


_GATE = threading.Semaphore(3)  # tables put together at once: each holds its chunks and its strings


def expand_rows(t: pa.Table, chunks_path: str, pool: Pool) -> tuple[pa.Array, pa.Array, np.ndarray]:
    with _GATE:
        return _expand_rows(t, chunks_path, pool)


def _expand_rows(t: pa.Table, chunks_path: str, pool: Pool) -> tuple[pa.Array, pa.Array, np.ndarray]:
    """(text numbers, strings, positions in ``t``) of the rows of a compact strings table that were cut in chunks,
    put together again. The strings are written once, into one buffer."""
    c = t.column("c").combine_chunks()
    rows = np.flatnonzero(c.is_valid().to_numpy(zero_copy_only=False))
    if not len(rows):
        return pa.array([], pa.int32()), pa.array([], pa.large_string()), rows
    off = c.offsets.to_numpy() - c.offsets[0].as_py()
    flat = c.flatten().to_numpy()  # the values of the valid rows, in order
    lit = t.column("lit").combine_chunks()
    lbuf = memoryview(lit.buffers()[2] or b"")
    loff = np.frombuffer(lit.buffers()[1], dtype=np.int64)[lit.offset : lit.offset + len(lit) + 1]
    got = pool.get(chunks_path, flat[flat >= 0]) if (flat >= 0).any() else None
    out = bytearray()
    ends = np.empty(len(rows) + 1, np.int64)
    ends[0] = 0
    for n, r in enumerate(rows.tolist()):
        at = int(loff[r])
        for x in flat[off[r] : off[r + 1]].tolist():
            if x < 0:
                out += lbuf[at : at - x]
                at -= x
            else:
                assert got is not None
                out += got[x]
        ends[n + 1] = len(out)
    text = t.column("text").combine_chunks().take(pa.array(rows))
    strings = pa.Array.from_buffers(pa.large_string(), len(rows), [None, pa.py_buffer(ends), pa.py_buffer(out)])
    return text, strings, rows


def expand(t: pa.Table, chunks_path: str, pool: Pool) -> pa.Table:
    """(text, t) of a table of the compact strings file: the strings that were cut in chunks are put together again.
    A table without the chunk columns is returned as it is."""
    if "c" not in t.column_names:
        return t
    _, more, rows = expand_rows(t, chunks_path, pool)
    if not len(rows):
        return t.select(["text", "t"])
    base = t.column("t").combine_chunks().cast(pa.large_string())
    n = len(base)
    idx = np.arange(n, dtype=np.int64)
    idx[rows] = n + np.arange(len(rows))
    return pa.table({"text": t.column("text"), "t": pa.concat_arrays([base, more]).take(pa.array(idx))})


def matching(t: pa.Table, chunks_path: str, pool: Pool | None, match: Callable[[Any], Any]) -> pa.Array:
    """The text numbers of the rows whose string ``match`` (strings -> booleans) accepts. In a compact table the
    strings cut in chunks are matched after they are put together, the others as they are: the whole table is
    never put together."""
    if pool is None or "c" not in t.column_names:
        return t.column("text").filter(match(t.column("t"))).combine_chunks()
    ok = match(t.column("t")).fill_null(False)
    hit = t.column("text").filter(ok).combine_chunks()
    text, more, _ = expand_rows(t, chunks_path, pool)
    if not len(text):
        return hit
    return pa.concat_arrays([hit, text.filter(match(more))])


__all__ = ["Chunks", "FwdVocab", "Pool", "expand", "expand_rows", "matching", "gaps_of", "ids_of", "pq"]
