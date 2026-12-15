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
    """``gaps_of`` undone: the sorted ids of every list (int64)."""
    if not len(gaps):
        return np.empty(0, np.int64)
    d = gaps.astype(np.int64) + 1
    starts = offsets[:-1][np.diff(offsets) > 0]
    d[starts] -= 1
    c = np.cumsum(d)
    base = np.zeros(len(starts), np.int64)
    base[1:] = c[starts[1:] - 1]
    lens = np.diff(np.append(starts, len(gaps)))
    return c - np.repeat(base, lens)


# ----------------------------------------------------------------------------------------------- strings


class Pool:
    """The shared chunks of shards, read by row group, a few shards' worth kept."""

    def __init__(self, read: Callable[[str, list[int]], pa.Table], limit: int = 1 << 30) -> None:
        self.read, self.limit = read, limit
        self.groups: OrderedDict[tuple[str, int], list[bytes]] = OrderedDict()
        self.size = 0
        self.lock = threading.Lock()

    def get(self, path: str, ids: np.ndarray) -> dict[int, bytes]:
        want = sorted({int(g) for g in np.unique(ids // CHUNKS_PER_GROUP)})
        have: dict[int, list[bytes]] = {}
        with self.lock:
            for g in want:
                if (path, g) in self.groups:
                    self.groups.move_to_end((path, g))
                    have[g] = self.groups[path, g]
        need = [g for g in want if g not in have]
        if need:
            t = self.read(path, need)
            col = t.column("b").to_pylist()
            at = 0
            for g in need:  # row groups come back in the order asked; all but the last hold a full set of chunks
                rows = CHUNKS_PER_GROUP if g != need[-1] or t.num_rows - at >= CHUNKS_PER_GROUP else t.num_rows - at
                have[g] = col[at : at + rows]
                at += rows
            with self.lock:
                for g in need:
                    self.groups[path, g] = have[g]
                    self.size += sum(map(len, have[g]))
                while self.size > self.limit and len(self.groups) > 1:
                    _, old = self.groups.popitem(last=False)
                    self.size -= sum(map(len, old))
        return {g * CHUNKS_PER_GROUP + i: b for g, rows in have.items() for i, b in enumerate(rows)}


def expand(t: pa.Table, chunks_path: str, pool: Pool) -> pa.Table:
    """(text, t) of a table of the compact strings file: the strings that were cut in chunks are put together again.
    A table without the chunk columns is returned as it is."""
    if "c" not in t.column_names:
        return t
    c = t.column("c").combine_chunks()
    mask = c.is_valid().to_numpy(zero_copy_only=False)
    if not mask.any():
        return t.select(["text", "t"])
    rows = np.flatnonzero(mask)
    sub = c.filter(pa.array(mask))
    off = sub.offsets.to_numpy()
    flat = sub.flatten().to_numpy()
    lit = t.column("lit").combine_chunks().filter(pa.array(mask)).to_pylist()
    got = pool.get(chunks_path, flat[flat >= 0]) if (flat >= 0).any() else {}
    texts = []
    for i in range(len(rows)):
        parts: list[Any] = []
        at, mv = 0, memoryview(lit[i])
        for x in flat[off[i] : off[i + 1]].tolist():
            if x < 0:
                parts.append(mv[at : at - x])
                at -= x
            else:
                parts.append(got[x])
        texts.append(b"".join(parts).decode("utf-8"))
    base = t.column("t").combine_chunks().cast(pa.large_string())
    n = len(base)
    idx = np.arange(n, dtype=np.int64)
    idx[rows] = n + np.arange(len(rows))
    both = pa.concat_arrays([base, pa.array(texts, pa.large_string())])
    return pa.table({"text": t.column("text"), "t": both.take(pa.array(idx))})


__all__ = ["FwdVocab", "Pool", "expand", "gaps_of", "ids_of", "pq"]
