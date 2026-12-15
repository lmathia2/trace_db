"""X0042 "compact store": the unnested store with a term-id index and chunk-deduplicated strings (new files only).

The base store (``data/stores/v3-full/parquet_unnested``) is never touched. The compact store is a new root; files
that do not change (steps, records, long, run tables, ...) are hard links to the base files, the rest is rewritten:

- ``index/NNN.parquet``: the merged word index with a term id (``tid``, int64, ``part << 24 | rank inside the part``,
  so ids sort like the terms) instead of the term string; same row groups, same (term, shard) -> string ids. The ids
  of a list are stored as gaps (first id, then gap - 1), byte-stream-split, zstd (``compact.gaps_of``).
- ``index.parquet``: the row-group map, ``lo`` and ``hi`` are term ids.
- ``vocab_fwd/NNN.fc`` + ``vocab_dir.parquet``: ONE forward vocabulary, front-coded in blocks of 1,024 terms, each
  block zstd-compressed; the directory (first term, byte range, first id) is read when a connection opens.
- ``vocab.parquet``: the reversed terms (sorted, for suffix and infix search) with their ids; no counts.
- no ``terms.parquet`` (shard term lists): a word inside a term is looked up in the vocabulary for every shard.
- ``shards/S/strings.parquet`` + ``chunks.parquet``: see ``compact_strings``.
- ``compact.json``: marks the layout for the reader.

Steps (resumable): ``index`` (parts, then the reversed vocabulary, then the row-group map), ``strings``, ``finish``.
Heavy work runs through ``guarded`` (nice 10) with few workers.
"""

from __future__ import annotations

import bisect
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from trace_db.bench import compact, guarded, paths
from trace_db.bench.memory import GB

BATCH = "batches/00000"
SRC = paths.SHARED / "stores" / "v3-full" / "parquet_unnested"
DST = paths.SHARED / "stores" / "v3-full" / "compact"
LOCAL_BITS = 24  # term ids: part << 24 | rank of the term inside its part
BLOCK_TERMS = 1024
ZSTD = 9
CHUNK_MIN, CHUNK_MAX = 1024, 16384  # content-defined chunks, about 4 KB: no cut before CHUNK_MIN, one at CHUNK_MAX
KEEP_BELOW = 0.98  # a shard is rewritten only if that makes it at least 2% smaller
POOL_MIN = 512  # a chunk shorter than this is never shared (its reference would cost as much as it saves)
GEAR = np.random.RandomState(7).randint(0, 2**32, 256, dtype=np.uint64).astype(np.uint32)


def codec() -> Any:
    return pa.Codec("zstd", compression_level=ZSTD)


# ---------------------------------------------------------------------------------------- vocabulary blocks


def encode_block(terms: list[bytes]) -> bytes:
    """Front coding: per term (bytes shared with the previous term, bytes that follow, those bytes). Terms are at
    most 64 bytes, so both counts fit one byte."""
    out = bytearray()
    prev = b""
    for t in terms:
        n = min(len(prev), len(t))
        i = 0
        while i < n and prev[i] == t[i]:
            i += 1
        out.append(i)
        out.append(len(t) - i)
        out += t[i:]
        prev = t
    return bytes(out)


def decode_block(raw: bytes, count: int) -> list[str]:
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


# ---------------------------------------------------------------------------------------- index parts


class Blocks:
    """Writes the front-coded blocks of one part."""

    def __init__(self, path: Path, part: int) -> None:
        self.fh = open(path, "wb")  # noqa: SIM115 - closed by the caller
        self.part, self.off, self.start = part, 0, 0
        self.terms: list[bytes] = []
        self.rows: list[tuple[Any, ...]] = []
        self.c = codec()

    def add(self, terms: list[str], first_id: int) -> None:
        for k, t in enumerate(terms):
            if not self.terms:
                self.start = first_id + k
            self.terms.append(t.encode("ascii"))
            if len(self.terms) == BLOCK_TERMS:
                self.flush()

    def flush(self) -> None:
        if not self.terms:
            return
        raw = encode_block(self.terms)
        comp = self.c.compress(raw, asbytes=True)
        self.fh.write(comp)
        self.rows.append((self.part, self.off, len(comp), len(raw), self.start, len(self.terms),
                          self.terms[0].decode("ascii")))  # fmt: skip
        self.off += len(comp)
        self.terms = []


def _part(a: dict[str, Any]) -> dict[str, Any]:
    """One index part: the term column becomes ``tid``; the distinct terms go to the vocabulary files."""
    pa.set_cpu_count(2)
    part = a["part"]
    src = SRC / BATCH / "index" / f"{part:03d}.parquet"
    out = DST / BATCH / "index" / f"{part:03d}.parquet"
    pf = pq.ParquetFile(src)
    schema = pa.schema([("tid", pa.int64()), ("shard", pa.int32()), ("n", pa.int32()),
                        ("ids", pa.list_(pa.int32()))])  # fmt: skip
    tmp = out.with_suffix(".tmp")
    vdir = DST / BATCH / "vocab_fwd"
    blocks = Blocks(vdir / f"{part:03d}.fc", part)
    cur = -1  # id (local) of the term of the last row
    prev: str | None = None
    groups = []
    scratch_terms: list[pa.Array] = []
    scratch_ids: list[np.ndarray] = []
    with pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=ZSTD, use_dictionary=["shard", "n"],
                          column_encoding={"tid": "DELTA_BINARY_PACKED", "ids.list.element": "BYTE_STREAM_SPLIT"},
                          data_page_version="2.0") as w:  # fmt: skip
        for g in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(g)
            term = t.column("term").combine_chunks()
            m = len(term)
            flags = np.ones(m, bool)
            if m > 1:
                flags[1:] = pc.not_equal(term.slice(1), term.slice(0, m - 1)).to_numpy(zero_copy_only=False)
            if prev is not None and term[0].as_py() == prev:
                flags[0] = False
            local = cur + np.cumsum(flags)
            if local[-1] >= 1 << LOCAL_BITS:
                raise RuntimeError(f"part {part}: more than 2^{LOCAL_BITS} terms")
            tid = (part << LOCAL_BITS) | local
            new = term.filter(pa.array(flags))
            if len(new):
                blocks.add(new.to_pylist(), (part << LOCAL_BITS) | (int(local[flags][0])))
                scratch_terms.append(new)
                scratch_ids.append(tid[flags])
            cur, prev = int(local[-1]), term[m - 1].as_py()
            ids = t.column("ids").combine_chunks()
            off = ids.offsets.to_numpy() - ids.offsets[0].as_py()
            gaps = pa.ListArray.from_arrays(
                pa.array(off, pa.int32()), pa.array(compact.gaps_of(off, ids.flatten().to_numpy()))
            )
            w.write_table(pa.table({"tid": pa.array(tid, pa.int64()), "shard": t.column("shard"),
                                    "n": t.column("n"), "ids": gaps}, schema=schema), row_group_size=m)  # fmt: skip
            groups.append([int(tid[0]), int(tid[-1])])
    os.replace(tmp, out)
    blocks.flush()
    blocks.fh.close()
    pq.write_table(pa.table({"part": [r[0] for r in blocks.rows], "off": [r[1] for r in blocks.rows],
                             "clen": [r[2] for r in blocks.rows], "rawlen": [r[3] for r in blocks.rows],
                             "start": [r[4] for r in blocks.rows], "count": [r[5] for r in blocks.rows],
                             "first": [r[6] for r in blocks.rows]}),
                   vdir / f"{part:03d}.dir.parquet", compression="zstd")  # fmt: skip
    sc = DST / "scratch" / "fwd"
    pq.write_table(pa.table({"term": pa.chunked_array(scratch_terms).combine_chunks(),
                             "tid": pa.array(np.concatenate(scratch_ids), pa.int64())}),
                   sc / f"{part:03d}.parquet", compression="zstd")  # fmt: skip
    return {"part": part, "groups": groups, "terms": int(cur + 1), "bytes": out.stat().st_size}


def index_parts(workers: int = 3) -> None:
    for d in ("index", "vocab_fwd"):
        (DST / BATCH / d).mkdir(parents=True, exist_ok=True)
    (DST / "scratch" / "fwd").mkdir(parents=True, exist_ok=True)
    done = DST / BATCH / "index" / "parts.json"
    mine = DST / BATCH / "index" / "done"
    mine.mkdir(exist_ok=True)
    nparts = len(list((SRC / BATCH / "index").glob("[0-9][0-9][0-9].parquet")))
    jobs = [guarded.Job(f"{p:03d}", {"part": p}, int(2.5 * GB)) for p in range(nparts)
            if not (mine / f"{p:03d}.json").exists()]  # fmt: skip
    t0 = time.time()
    lim = guarded.Limits(budget=int(workers * 2.7 * GB), min_free=8 * GB, workers=workers)
    n = 0
    for r in guarded.run(_part, jobs, lim):
        if r.status != "ok":
            print(f"part {r.id}: {r.status} {r.value}", flush=True)
            continue
        (mine / f"{r.id}.json").write_text(json.dumps(r.value))
        n += 1
        if n % 10 == 0:
            print(f"parts {n}/{len(jobs)} {(time.time() - t0) / 60:.1f} min", flush=True)
    results = [json.loads((mine / f"{p:03d}.json").read_text()) for p in range(nparts)]
    done.write_text(json.dumps(results))


def reverse_vocab(mem_gb: float = 6.0, threads: int = 4) -> None:
    """``vocab.parquet``: reversed terms, sorted, with their ids."""
    import duckdb

    out = DST / BATCH / "vocab.parquet"
    if out.exists():
        return
    con = duckdb.connect(config={"memory_limit": f"{mem_gb}GB", "threads": threads})
    spill = DST / "scratch" / "spill"
    spill.mkdir(parents=True, exist_ok=True)
    con.execute(f"SET temp_directory = '{spill}'")
    con.execute("SET preserve_insertion_order = false")
    src = f"read_parquet('{DST}/scratch/fwd/*.parquet')"
    opts = f"FORMAT parquet, COMPRESSION zstd, COMPRESSION_LEVEL {ZSTD}, ROW_GROUP_SIZE 60000"
    con.execute(
        f"COPY (SELECT reverse(term) AS term, tid::UINTEGER AS tid FROM {src} ORDER BY 1) TO '{out}.tmp' ({opts})"
    )
    con.close()
    shutil.rmtree(spill, ignore_errors=True)
    os.replace(f"{out}.tmp", out)


def finish_index() -> dict[str, Any]:
    """The row-group map and the vocabulary directory, from the parts."""
    b = DST / BATCH
    parts = json.loads((b / "index" / "parts.json").read_text())
    old = pq.read_table(SRC / BATCH / "index.parquet").to_pydict()
    lo, hi = {}, {}
    for p in parts:
        for g, (x, y) in enumerate(p["groups"]):
            lo[p["part"], g], hi[p["part"], g] = x, y
    keys = list(zip(old["part"], old["grp"], strict=True))
    pq.write_table(pa.table({"part": old["part"], "grp": old["grp"],
                             "lo": pa.array([lo[k] for k in keys], pa.int64()),
                             "hi": pa.array([hi[k] for k in keys], pa.int64()),
                             "rows": old["rows"], "postings": old["postings"]}),
                   b / "index.parquet", compression="zstd")  # fmt: skip
    dirs = [pq.read_table(f) for f in sorted((b / "vocab_fwd").glob("*.dir.parquet"))]
    d = pa.concat_tables(dirs)
    order = pc.sort_indices(d, sort_keys=[("start", "ascending")])
    d = d.take(order)
    pq.write_table(d, b / "vocab_dir.parquet", compression="zstd", compression_level=ZSTD, row_group_size=1 << 20)
    for f in (b / "vocab_fwd").glob("*.dir.parquet"):
        f.unlink()
    return {"terms": sum(p["terms"] for p in parts), "blocks": d.num_rows}


# ---------------------------------------------------------------------------------------- strings


def _cand(data: np.ndarray) -> np.ndarray:
    """Positions after which a content-defined cut is allowed: the top 12 bits of the 16-byte gear hash are zero
    (windows built by doubling; the same positions as summing 16 shifted gear values)."""
    out = []
    step = 1 << 24
    for a in range(0, len(data), step):
        lo = max(0, a - 15)
        h = GEAR[data[lo : a + step]]
        for s in (1, 2, 4, 8):
            nxt = h.copy()
            nxt[s:] = h[:-s] << np.uint32(s)
            nxt += h
            nxt[:s] = h[:s]
            h = nxt
        out.append(np.flatnonzero((h[a - lo :] >> np.uint32(20)) == 0) + a)
    return np.concatenate(out) if out else np.empty(0, np.int64)


def _chunks(off: np.ndarray, data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(start, end, string index) of the chunks of every string longer than ``CHUNK_MIN`` (byte positions in
    ``data``); shorter strings are not cut."""
    long = np.flatnonzero(np.diff(off) > CHUNK_MIN)
    if not len(long):
        none = np.empty(0, np.int64)
        return none, none, none
    cand = _cand(data)
    cs: list[int] = []
    ce: list[int] = []
    ci: list[int] = []
    cl = cand.tolist()
    for i in long.tolist():
        pos, e = int(off[i]), int(off[i + 1])
        while True:
            if e - pos <= CHUNK_MIN:
                end = e
            else:
                k = bisect.bisect_left(cl, pos + CHUNK_MIN - 1)
                hi = min(pos + CHUNK_MAX, e)
                end = cl[k] + 1 if k < len(cl) and cl[k] + 1 <= hi else hi
            cs.append(pos)
            ce.append(end)
            ci.append(i)
            pos = end
            if pos >= e:
                break
    return np.array(cs, np.int64), np.array(ce, np.int64), np.array(ci, np.int64)


def _groups_of(pf: Any, g: int) -> tuple[Any, np.ndarray, np.ndarray, Any]:
    t = pf.read_row_group(g, columns=["text", "t"])
    col = t.column("t").combine_chunks()
    if col.type != pa.large_string():
        col = col.cast(pa.large_string())
    n = len(col)
    off = np.frombuffer(col.buffers()[1], dtype=np.int64)[col.offset : col.offset + n + 1]
    buf = col.buffers()[2]
    data = np.frombuffer(buf, dtype=np.uint8) if buf is not None else np.empty(0, np.uint8)
    return t, off, data, col


def _shard(a: dict[str, Any]) -> dict[str, Any]:
    """The strings of one shard with their repeated chunks (4 KB content-defined, 512 bytes or more, that occur at
    least twice in the shard) moved to ``chunks.parquet``; row groups and text numbers stay as they were."""
    import hashlib

    pa.set_cpu_count(2)
    s = a["shard"]
    src = SRC / BATCH / "shards" / f"{s:05d}"
    out = DST / BATCH / "shards" / f"{s:05d}"
    out.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(src / "strings.parquet")
    G = pf.metadata.num_row_groups
    # phase A: chunks and their digests
    plan: list[Any] = []
    digs: list[np.ndarray] = []
    for g in range(G):
        _, off, data, _col = _groups_of(pf, g)
        base = int(off[0]) if len(off) else 0
        cs, ce, ci = _chunks(off - base, data[base : int(off[-1])] if len(off) else data)
        mv = memoryview(data)[base:]
        d = np.empty((len(cs), 16), np.uint8)
        for j in range(len(cs)):
            if ce[j] - cs[j] >= POOL_MIN:
                d[j] = np.frombuffer(hashlib.blake2b(mv[cs[j] : ce[j]], digest_size=16).digest(), np.uint8)
            else:
                d[j] = 0
                d[j, 0] = 1  # never equal to a real digest of another chunk: made unique below
        plan.append((cs, ce, ci))
        digs.append(d)
    alld = np.concatenate(digs) if digs else np.empty((0, 16), np.uint8)
    sizes = np.concatenate([p[1] - p[0] for p in plan]) if plan else np.empty(0, np.int64)
    key = np.ascontiguousarray(alld).view("V16").ravel()
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    shared = (cnt[inv] >= 2) & (sizes >= POOL_MIN)
    # phase B: rewrite
    schema = pa.schema([("text", pa.int32()), ("t", pa.large_string()), ("c", pa.list_(pa.int32())),
                        ("lit", pa.large_binary())])  # fmt: skip
    tmp = out / "strings.parquet.tmp"
    pool: list[bytes] = []
    pid: dict[int, int] = {}
    at = 0
    n_ref = n_dedup = 0
    with pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=ZSTD, use_dictionary=False,
                          column_encoding={"text": "DELTA_BINARY_PACKED"}, data_page_version="2.0") as w:  # fmt: skip
        for g in range(G):
            t, off, data, col = _groups_of(pf, g)
            n = len(col)
            cs, ce, ci = plan[g]
            sh = shared[at : at + len(cs)]
            gid = inv[at : at + len(cs)]
            at += len(cs)
            base = int(off[0]) if n else 0
            mv = memoryview(data)
            mask = np.zeros(n, bool)
            c_list: list[list[int] | None] = [None] * n
            lit_list: list[bytes | None] = [None] * n
            if sh.any():
                strs = np.unique(ci[sh])
                lo = np.searchsorted(ci, strs, "left")
                hi = np.searchsorted(ci, strs, "right")
                for i, a0, b0 in zip(strs.tolist(), lo.tolist(), hi.tolist(), strict=True):
                    refs: list[int] = []
                    lits: list[Any] = []
                    for j in range(a0, b0):
                        x, y = int(cs[j]), int(ce[j])
                        if sh[j]:
                            k = int(gid[j])
                            if k not in pid:
                                pid[k] = len(pool)
                                pool.append(bytes(mv[base + x : base + y]))
                            refs.append(pid[k])
                            n_ref += 1
                        else:
                            refs.append(-(y - x))
                            lits.append(mv[base + x : base + y])
                    mask[i] = True
                    c_list[i] = refs
                    lit_list[i] = b"".join(lits)
                    n_dedup += 1
            tcol = pc.if_else(pa.array(mask), pa.scalar(None, pa.large_string()), col) if mask.any() else col
            w.write_table(pa.table({"text": t.column("text"), "t": tcol, "c": pa.array(c_list, pa.list_(pa.int32())),
                                    "lit": pa.array(lit_list, pa.large_binary())}, schema=schema),
                          row_group_size=max(1, n))  # fmt: skip
    os.replace(tmp, out / "strings.parquet")
    cks = out / "chunks.parquet"
    if pool:
        k = compact.CHUNKS_PER_GROUP
        with pq.ParquetWriter(out / "chunks.tmp", pa.schema([("b", pa.binary())]), compression="zstd",
                              compression_level=ZSTD, use_dictionary=False) as w:  # fmt: skip
            for i in range(0, len(pool), k):
                w.write_table(pa.table({"b": pa.array(pool[i : i + k], pa.binary())}), row_group_size=k)
        os.replace(out / "chunks.tmp", cks)
    bad = _verify(src / "strings.parquet", out / "strings.parquet", cks)
    if bad:
        raise RuntimeError(f"shard {s}: {bad} strings differ after reassembly")
    size_in = (src / "strings.parquet").stat().st_size
    size_out = (out / "strings.parquet").stat().st_size + (cks.stat().st_size if pool else 0)
    kept = size_out < KEEP_BELOW * size_in
    if not kept:  # a shard that gains nothing keeps its own file (the reader takes both layouts)
        (out / "strings.parquet").unlink()
        cks.unlink(missing_ok=True)
        os.link(src / "strings.parquet", out / "strings.parquet")
        size_out = size_in
    return {"shard": s, "strings_in": size_in, "strings_out": size_out, "deduped_layout": kept, "pool": len(pool),
            "deduped": n_dedup, "refs": n_ref}  # fmt: skip


def _verify(old: Path, new: Path, chunks: Path) -> int:
    """Strings of the new file put together again, against the old file: number that differ."""
    a, b = pq.ParquetFile(old), pq.ParquetFile(new)
    pool = compact.Pool(lambda path, groups: pq.ParquetFile(path).read_row_groups(groups))
    bad = 0
    for g in range(a.metadata.num_row_groups):
        x = a.read_row_group(g, columns=["text", "t"])
        y = compact.expand(b.read_row_group(g), str(chunks), pool)
        same = pc.equal(x.column("t").cast(pa.large_string()), y.column("t")).to_numpy(zero_copy_only=False)
        bad += int((~same).sum()) + int(x.column("text").to_numpy().tolist() != y.column("text").to_numpy().tolist())
    return bad


def strings(workers: int = 3) -> None:
    meta = [json.loads(line) for line in (SRC / BATCH / "shards.jsonl").read_text().splitlines()]
    done = DST / BATCH / "strings_done"
    done.mkdir(parents=True, exist_ok=True)
    jobs = []
    for m in sorted(meta, key=lambda m: -m["raw"]):
        s = m["shard"]
        if (done / f"{s:05d}.json").exists():
            continue
        jobs.append(guarded.Job(f"{s:05d}", {"shard": s}, int((1.0 + 2.2 * m["raw"] / GB) * GB)))
    t0 = time.time()
    lim = guarded.Limits(budget=int(workers * 4 * GB), min_free=8 * GB, workers=workers)
    n = 0
    for r in guarded.run(_shard, jobs, lim):
        if r.status != "ok":
            print(f"shard {r.id}: {r.status} {r.value}", flush=True)
            continue
        (done / f"{r.id}.json").write_text(json.dumps(r.value))
        n += 1
        if n % 25 == 0:
            print(f"strings {n}/{len(jobs)} {(time.time() - t0) / 60:.1f} min", flush=True)


def finish() -> dict[str, Any]:
    """Hard links for every file that does not change, the manifests, the footer sidecar, the marker, the sizes."""
    from trace_db.bench import footers

    b_src, b = SRC / BATCH, DST / BATCH
    shutil.copyfile(SRC / "catalog.json", DST / "catalog.json")
    skip = {
        "index",
        "vocab.parquet",
        "index.parquet",
        "footers.json",
        "footers.parquet",
        "extras.json",
        "shards",
        "aside",
        ".DS_Store",
        "vocab_fwd",
        "vocab_dir.parquet",
        "strings_done",
        "compact.json",
    }
    for f in b_src.iterdir():
        if f.name in skip:
            continue
        if f.is_file() and not (b / f.name).exists():
            os.link(f, b / f.name)
    ex = json.loads((b_src / "extras.json").read_text())
    ex["files"].pop("terms", None)
    (b / "extras.json").write_text(json.dumps(ex, indent=1))
    n = 0
    for sd in sorted((b_src / "shards").iterdir()):
        out = b / "shards" / sd.name
        out.mkdir(parents=True, exist_ok=True)
        for k in ("steps", "records", "long"):
            if not (out / f"{k}.parquet").exists():
                os.link(sd / f"{k}.parquet", out / f"{k}.parquet")
                n += 1
        if not (out / "strings.parquet").exists():
            raise RuntimeError(f"shard {sd.name} has no strings file: run the strings step first")
    marker = {"layout": 1, "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "term_ids": f"part << {LOCAL_BITS} | rank", "block_terms": BLOCK_TERMS,
              "chunk": [CHUNK_MIN, CHUNK_MAX, POOL_MIN]}  # fmt: skip
    (b / "compact.json").write_text(json.dumps(marker))
    foot = footers.build(DST, DST)
    return {"linked": n, "footers": foot["minutes"]}


def sizes(root: Path) -> dict[str, float]:
    """GB by kind, as ``runs/pilots/store/results.json`` counts the store (word lists are build input: not counted)."""
    out: dict[str, float] = {}
    for f in root.rglob("*"):
        if not f.is_file() or "scratch" in f.parts or f.name == "words.parquet" or "strings_done" in f.parts \
                or "done" in f.parts or f.suffix == ".json":  # fmt: skip
            continue
        rel = f.relative_to(root)
        if "shards" in rel.parts:
            kind = "shards/" + f.stem
        elif "index" in rel.parts:
            kind = "index/*"
        elif "vocab_fwd" in rel.parts:
            kind = "vocab_fwd"
        else:
            kind = rel.name
        out[kind] = out.get(kind, 0.0) + f.stat().st_size / 1e9
    return {k: round(v, 3) for k, v in sorted(out.items(), key=lambda x: -x[1])}


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "index":
        index_parts(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif step == "vocab":
        reverse_vocab()
    elif step == "map":
        print(finish_index())
    elif step == "finish":
        print(finish())
    elif step == "sizes":
        for r in sys.argv[2:]:
            z = sizes(Path(r))
            print(r, round(sum(z.values()), 2), json.dumps(z))
    elif step == "strings":
        strings(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
