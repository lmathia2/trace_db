"""Words known only by their end or their middle, found without scanning the vocabulary (experiment X0025).

The unnested store's ``vocab.parquet`` holds every term once, spelled backwards and sorted. A word known only by its
end is a range of it; a word that may sit inside a term was found by matching all 612M terms. This adds, per batch,
``termgrams/``:

- ``blocks/NNNN.bin``  the vocabulary in its own order, cut into blocks of ``BLOCK`` terms, each block one zstd frame
                       (the terms, spelled backwards, one per line)
- ``blocks.parquet``   per block: file, offset, size and its first term (a sparse sample of the sorted order)
- ``grams.bin``        per three letters in a row: the blocks with a term that holds them (block numbers as
                       differences, zstd)
- ``grams.parquet``    per three letters: offset, size, count and width of that list
- ``meta.json``        the parameters and sizes

Lookup: an ending is a binary search in the first terms, then those blocks; a word of at least ``N`` letters inside
a term is the intersection of the block lists of its letter triples (rarest first), then only those blocks are read and
matched. Answers are the same terms as the scan's; a word of fewer letters is left to the scan.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import Executor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded
from trace_db.bench.indexed_build import LONG
from trace_db.bench.memory import GB

N = 3  # letters per gram
BLOCK = 256  # terms per block
ALPHABET = "0123456789_abcdefghijklmnopqrstuvwxyz"  # anything else (the "~" of LONG) is one more letter
BASE = len(ALPHABET) + 1
DIR = "termgrams"
LONG_STORED = LONG[::-1]  # as it stands in the vocabulary
GROUPS_PER_PART = 40  # vocabulary row groups per build job
WIDTHS = {1: "u1", 2: "<u2", 4: "<u4"}


def _cmap() -> Any:
    import numpy as np

    m = np.full(256, BASE - 1, np.int64)
    for i, c in enumerate(ALPHABET):
        m[ord(c)] = i
    return m


def word_grams(w: str, n: int = N) -> list[int]:
    """Codes of the distinct runs of ``n`` letters of ``w``."""
    c = [ALPHABET.index(x) if x in ALPHABET else BASE - 1 for x in w]
    out = set()
    for i in range(len(c) - n + 1):
        g = 0
        for k in range(n):
            g = g * BASE + c[i + k]
        out.add(g)
    return sorted(out)


def _grams(terms: list[str], first_block: int, block: int, n: int) -> Any:
    """Sorted distinct ``gram << 32 | block`` of these terms, which fill blocks from ``first_block`` on."""
    import numpy as np

    if not terms:
        return np.empty(0, np.int64)
    data = np.frombuffer("".join(terms).encode(), np.uint8)
    lens = np.fromiter((len(t) for t in terms), np.int64, len(terms))
    offs = np.concatenate([[0], np.cumsum(lens)])
    codes = _cmap()[data]
    tid = np.repeat(np.arange(len(terms)), lens)
    pos = np.arange(len(codes)) - offs[:-1][tid]
    idx = np.flatnonzero(pos <= lens[tid] - n)
    g = np.zeros(len(idx), np.int64)
    for k in range(n):
        g = g * BASE + codes[idx + k]
    return np.unique(g << 32 | (first_block + tid[idx] // block))


def encode(ids: Any) -> tuple[bytes, int]:
    """Sorted block numbers -> (zstd of their differences, byte width of a difference)."""
    import numpy as np
    import zstandard as zstd

    d = np.diff(ids, prepend=0)
    width = 1 if d.max(initial=0) < 256 else 2 if d.max() < 65536 else 4
    return zstd.ZstdCompressor(level=3).compress(d.astype(WIDTHS[width]).tobytes()), width


def decode(buf: bytes, width: int) -> Any:
    import numpy as np
    import zstandard as zstd

    raw = zstd.ZstdDecompressor().decompress(buf, max_output_size=1 << 31)
    return np.frombuffer(raw, WIDTHS[width]).astype(np.int64).cumsum()


# ----------------------------------------------------------------------------------------------------------- build


def _part(a: dict[str, Any]) -> dict[str, Any]:
    """Blocks and gram lists of vocabulary row groups ``a["groups"]`` (a guarded job)."""
    import numpy as np
    import pyarrow.parquet as pq
    import zstandard as zstd

    f = pq.ParquetFile(a["vocab"])
    block, n = a["block"], a["n"]
    out = Path(a["out"])
    cz = zstd.ZstdCompressor(level=3)
    b = a["first_block"]
    offsets, sizes, firsts, keys = [], [], [], []
    at, last = 0, ""
    with open(out / "blocks" / f"{a['part']:04d}.bin", "wb") as fb:
        for g in a["groups"]:
            terms = [t for t in f.read_row_group(g, columns=["term"]).column(0).to_pylist() if t != LONG_STORED]
            nb = (f.metadata.row_group(g).num_rows + block - 1) // block  # from the row count: known before reading
            keys.append(_grams(terms, b, block, n))
            for i in range(nb):
                chunk = terms[i * block : (i + 1) * block]
                frame = cz.compress("\n".join(chunk).encode())
                fb.write(frame)
                offsets.append(at)
                sizes.append(len(frame))
                last = chunk[0] if chunk else last  # an empty block (LONG left out) keeps the order
                firsts.append(last)
                at += len(frame)
            b += nb
    assert b == a["first_block"] + a["blocks"], (b, a)
    k = np.unique(np.concatenate(keys)) if keys else np.empty(0, np.int64)
    del keys
    gram = k >> 32
    ids = k & 0xFFFFFFFF
    cut = np.flatnonzero(np.diff(gram)) + 1
    starts = np.concatenate([[0], cut]) if len(k) else np.empty(0, np.int64)
    ends = np.concatenate([cut, [len(k)]]) if len(k) else np.empty(0, np.int64)
    gdir: dict[str, list[int]] = {"gram": [], "offset": [], "size": [], "width": []}
    at = 0
    with open(out / "parts" / f"{a['part']:04d}.grams", "wb") as fg:
        for s, e in zip(starts.tolist(), ends.tolist(), strict=True):
            buf, w = encode(ids[s:e])
            fg.write(buf)
            gdir["gram"].append(int(gram[s]))
            gdir["offset"].append(at)
            gdir["size"].append(len(buf))
            gdir["width"].append(w)
            at += len(buf)
    arrays: dict[str, Any] = {k_: np.array(v) for k_, v in gdir.items()}
    arrays |= {"boffset": np.array(offsets, np.int64), "bsize": np.array(sizes, np.int64)}
    np.savez(out / "parts" / f"{a['part']:04d}.npz", **arrays)
    (out / "parts" / f"{a['part']:04d}.firsts.json").write_text(json.dumps(firsts))
    return {"part": a["part"], "pairs": len(k), "blocks": a["blocks"], "block_bytes": at}


def _assemble(a: dict[str, Any]) -> dict[str, Any]:
    """One list per gram from the parts' lists (each part holds a later range of blocks), then the directories."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(a["out"])
    parts = list(range(a["parts"]))
    dirs = [dict(np.load(out / "parts" / f"{p:04d}.npz")) for p in parts]  # an NpzFile reads on every access
    at_gram = [dict(zip(d["gram"].tolist(), range(len(d["gram"])), strict=True)) for d in dirs]
    sizes = [d["size"].tolist() for d in dirs]
    offsets = [d["offset"].tolist() for d in dirs]
    widths = [d["width"].tolist() for d in dirs]
    handles = [open(out / "parts" / f"{p:04d}.grams", "rb") for p in parts]  # noqa: SIM115
    grams = sorted(set().union(*[set(x) for x in at_gram]))
    rows: dict[str, list[int]] = {"gram": [], "offset": [], "size": [], "count": [], "width": []}
    at = 0
    pairs = 0
    try:
        with open(out / "grams.bin", "wb") as fo:
            for g in grams:
                lists = []
                for p in range(len(dirs)):
                    i = at_gram[p].get(g)
                    if i is not None:
                        buf = os.pread(handles[p].fileno(), sizes[p][i], offsets[p][i])
                        lists.append(decode(buf, widths[p][i]))
                ids = np.concatenate(lists)
                buf, w = encode(ids)
                fo.write(buf)
                for k, v in (("gram", g), ("offset", at), ("size", len(buf)), ("count", len(ids)), ("width", w)):
                    rows[k].append(v)
                at += len(buf)
                pairs += len(ids)
    finally:
        for h in handles:
            h.close()
    pq.write_table(pa.table(rows), out / "grams.parquet", compression="zstd")
    part, off, size, first = [], [], [], []
    for p, d in enumerate(dirs):
        part += [p] * len(d["boffset"])
        off += d["boffset"].tolist()
        size += d["bsize"].tolist()
        first += json.loads((out / "parts" / f"{p:04d}.firsts.json").read_text())
    pq.write_table(pa.table({"part": pa.array(part, pa.int32()), "offset": off, "size": size, "first": first}),
                   out / "blocks.parquet", compression="zstd")  # fmt: skip
    return {"grams": len(grams), "pairs": pairs, "grams_bytes": at, "blocks": len(off)}


def build(vocab: Path, out: Path, *, block: int = BLOCK, n: int = N, groups_per_part: int = GROUPS_PER_PART,
          budget_gb: float = 8.0, workers: int = 3, log: Callable[[str], None] = print) -> dict[str, Any]:  # fmt: skip
    """Write ``out`` (a batch's ``termgrams``) from the batch's ``vocab.parquet``. Every job runs under ``guarded``."""
    import pyarrow.parquet as pq

    t0 = time.time()
    out.mkdir(parents=True, exist_ok=False)
    (out / "blocks").mkdir()
    (out / "parts").mkdir()
    md = pq.ParquetFile(vocab).metadata
    counts = [(md.row_group(g).num_rows + block - 1) // block for g in range(md.num_row_groups)]
    jobs, first = [], 0
    for p, g0 in enumerate(range(0, md.num_row_groups, groups_per_part)):
        gs = list(range(g0, min(md.num_row_groups, g0 + groups_per_part)))
        nb = sum(counts[g] for g in gs)
        a = {"part": p, "groups": gs, "first_block": first, "blocks": nb, "vocab": str(vocab), "out": str(out),
             "block": block, "n": n}  # fmt: skip
        rows = sum(md.row_group(g).num_rows for g in gs)
        jobs.append(guarded.Job(f"{p:04d}", a, int(0.6 * GB + rows * 700)))
        first += nb
    lim = guarded.Limits(budget=int(budget_gb * GB), min_free=8 * GB, workers=workers)
    peak, pairs = 0, 0
    for k, r in enumerate(guarded.run(_part, jobs, lim), 1):
        if r.status != "ok":
            raise RuntimeError(f"termgrams part {r.id} {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
        peak, pairs = max(peak, r.peak), pairs + r.value["pairs"]
        if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
            log(f"{datetime.now():%H:%M} termgrams part [{k}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min, "
                f"largest job {peak / GB:.1f} GB")  # fmt: skip
    t1 = time.time()
    (r,) = guarded.run(_assemble, [guarded.Job("assemble", {"out": str(out), "parts": len(jobs)}, 2 * GB)],
                       guarded.Limits(budget=int(budget_gb * GB), min_free=8 * GB, workers=1))  # fmt: skip
    if r.status != "ok":
        raise RuntimeError(f"termgrams assemble {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
    peak = max(peak, r.peak)
    for f in (out / "parts").iterdir():
        f.unlink()
    (out / "parts").rmdir()
    sizes = {"grams": (out / "grams.bin").stat().st_size + (out / "grams.parquet").stat().st_size,
             "blocks": sum(p.stat().st_size for p in (out / "blocks").iterdir()) + (out / "blocks.parquet").stat().st_size}  # fmt: skip  # noqa: E501
    meta = {"built": datetime.now(UTC).isoformat(timespec="seconds"), "n": n, "block": block, "base": BASE,
            "alphabet": ALPHABET, "parts": len(jobs), "blocks": first, "terms": md.num_rows, "pairs": pairs,
            "bytes": sizes, "total_bytes": sum(sizes.values()), "minutes": round((time.time() - t0) / 60, 1),
            "assemble_minutes": round((time.time() - t1) / 60, 1), "largest_job_bytes": peak}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def link_store(src: Path, dst: Path) -> int:
    """``dst`` as a copy of ``src`` made of hard links (no file of ``src`` changes). Returns the files linked."""
    n = 0
    for d, _dirs, files in os.walk(src):
        rel = Path(d).relative_to(src)
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for f in files:
            if f == ".DS_Store" or (dst / rel / f).exists():
                continue
            os.link(Path(d) / f, dst / rel / f)
            n += 1
    return n


# ----------------------------------------------------------------------------------------------------------- lookup


class TermGrams:
    """The lookup of one batch. ``read(path, start, end)`` returns bytes of a file (local or S3);
    ``table(path)`` reads a small Parquet file."""

    def __init__(self, root: str, read: Callable[[str, int, int], bytes], table: Callable[[str], Any],
                 pool: Executor) -> None:  # fmt: skip
        import numpy as np

        self.root, self.read, self.pool = root, read, pool
        self.meta = json.loads(read(f"{root}/meta.json", 0, -1))
        self.n, self.block = int(self.meta["n"]), int(self.meta["block"])
        g = table(f"{root}/grams.parquet")
        size = int(self.meta["base"]) ** self.n
        self.count = np.zeros(size, np.int64)
        self.offset = np.zeros(size, np.int64)
        self.size = np.zeros(size, np.int64)
        self.width = np.zeros(size, np.int64)
        at = g.column("gram").to_numpy()
        for k in ("count", "offset", "size", "width"):
            getattr(self, k)[at] = g.column(k).to_numpy()
        b = table(f"{root}/blocks.parquet")
        self.bpart = b.column("part").to_numpy().astype(np.int64)
        self.boff = b.column("offset").to_numpy()
        self.bsize = b.column("size").to_numpy()
        self.first = b.column("first").combine_chunks()
        self.read_bytes = 0

    def find(self, w: str, inside: bool) -> list[str] | None:
        """Terms (spelled forwards, sorted) that end with ``w`` or, with ``inside``, hold it anywhere; None if the
        word is too short for the gram lists (the caller scans)."""
        rw = w[::-1]
        if inside:
            if len(rw) < self.n:
                return None
            blocks = self._candidates(rw)
            keep = [t for terms in self._blocks(blocks) for t in terms if rw in t]
        else:
            lo = max(0, self._bisect(rw) - 1)
            while lo > 0 and self.first[lo] == self.first[lo - 1]:  # an empty block repeats the first term before it
                lo -= 1
            hi = self._bisect(rw + "\x7f")
            keep = [t for terms in self._blocks(list(range(lo, hi))) for t in terms if t.startswith(rw)]
        return sorted(t[::-1] for t in keep)

    def _bisect(self, x: str) -> int:
        """Number of blocks whose first term is before ``x``."""
        lo, hi = 0, len(self.first)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.first[mid].as_py() < x:
                lo = mid + 1
            else:
                hi = mid
        return lo

    def _candidates(self, rw: str) -> list[int]:
        import numpy as np

        gs = sorted(word_grams(rw, self.n), key=lambda g: int(self.count[g]))
        if not gs or self.count[gs[0]] == 0:
            return []
        take: list[int] = []
        budget = max(4 * int(self.size[gs[0]]), 256 << 10)
        for g in gs[:8]:
            if take and int(self.size[g]) > budget:
                break
            take.append(g)
            budget -= int(self.size[g])
        path = f"{self.root}/grams.bin"

        def one(g: int) -> Any:
            return decode(self.read(path, int(self.offset[g]), int(self.offset[g] + self.size[g])), int(self.width[g]))

        lists = list(self.pool.map(one, take))
        self.read_bytes += sum(int(self.size[g]) for g in take)
        c = lists[0]
        for x in lists[1:]:
            c = np.intersect1d(c, x, assume_unique=True)
        return c.tolist()  # type: ignore[no-any-return]

    def _blocks(self, blocks: list[int]) -> Iterator[list[str]]:
        """The terms of these blocks; neighbours in one file are read with one request."""
        import zstandard as zstd

        runs: list[list[int]] = []
        for b in blocks:
            if runs and runs[-1][-1] == b - 1 and self.bpart[b] == self.bpart[b - 1] and len(runs[-1]) < 256:
                runs[-1].append(b)
            else:
                runs.append([b])

        def one(run: list[int]) -> list[list[str]]:
            p, a = int(self.bpart[run[0]]), int(self.boff[run[0]])
            e = int(self.boff[run[-1]] + self.bsize[run[-1]])
            data = self.read(f"{self.root}/blocks/{p:04d}.bin", a, e)
            d = zstd.ZstdDecompressor()
            out = []
            for b in run:
                o = int(self.boff[b]) - a
                raw = d.decompress(data[o : o + int(self.bsize[b])], max_output_size=1 << 26).decode()
                out.append(raw.split("\n") if raw else [])
            return out

        self.read_bytes += sum(int(self.bsize[b]) for b in blocks)
        for got in self.pool.map(one, runs):
            yield from got


def local_read(path: str, start: int, end: int) -> bytes:
    """Bytes ``start``..``end`` of a local file (``end`` -1: to the end)."""
    with open(path, "rb") as f:
        if end < 0:
            f.seek(start)
            return f.read()
        return os.pread(f.fileno(), end - start, start)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Add the partial-word lookup to a copy of an unnested store")
    ap.add_argument("--src", type=Path, required=True, help="the unnested store (not changed)")
    ap.add_argument("--out", type=Path, required=True, help="the new store: hard links plus termgrams/")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--budget-gb", type=float, default=8.0)
    args = ap.parse_args()
    print(f"linked {link_store(args.src, args.out)} files", flush=True)
    for b in sorted((args.out / "batches").iterdir()):
        if not (b / DIR / "meta.json").exists():
            print(json.dumps(build(b / "vocab.parquet", b / DIR, budget_gb=args.budget_gb, workers=args.workers,
                                   log=lambda s: print(s, flush=True))), flush=True)  # fmt: skip
