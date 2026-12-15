"""Pilot P-STORE: offline headroom of two store ideas on the unnested Parquet store (read only, sizes and counts only).

1. Chunk-level dedup of ``strings.parquet`` content (gear-hash content-defined chunks, avg ~1 KB and ~4 KB), within
   a shard and across the sampled shards of one source, with unique chunks zstd-9 compressed in 1 MB blocks.
2. A different index: term ids (shared front-coded vocabulary) instead of term strings in the merged index and in
   ``terms.parquet``, and other encodings of the string-id lists. Granularity stays (term, shard) -> string ids.

Steps: ``sample``, ``dedup``, ``index``, ``vocab``, ``report`` (each resumable; results under ``runs/pilots/store``).
Heavy work runs through ``guarded`` (8 GB in all), single-threaded numpy, to be run under ``nice``.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from trace_db.bench import guarded, paths
from trace_db.bench.memory import GB

BATCH = "batches/00000"
STORE = paths.SHARED / "stores" / "v3-full" / "parquet_unnested" / BATCH
OUT = paths.RUNS / "pilots" / "store"
SEED = 20261215
N_SHARDS = 24
BLOCK = 1 << 20  # Parquet-like page: compress unique chunks in 1 MB blocks
STORE_GB = 137.82
# (name, source prefix, shards in the sample); the last stratum is every other source
STRATA = [("swe-zero", "AlienKevin/", 11), ("hal", "agent-evals/", 2), ("pybot", "HuggingFaceSwarms/", 2),
          ("nvidia-zero", "nvidia/SWE-Zero", 2), ("exgentic", "Exgentic/", 2),
          ("rebench-oh", "nebius/SWE-rebench-openhands", 1), ("terminal", "yangjunxiao2021/", 1),
          ("other", "", 3)]  # fmt: skip
VARIANTS = {"1k": {"min": 256, "max": 4096, "bits": 10}, "4k": {"min": 1024, "max": 16384, "bits": 12}}
WINDOW = 16
GEAR = np.random.RandomState(7).randint(0, 2**32, 256, dtype=np.uint64).astype(np.uint32)


def _shard_dir(s: int) -> Path:
    return STORE / "shards" / f"{s:05d}"


def _codec(level: int) -> Any:
    return pa.Codec("zstd", compression_level=level)


# --------------------------------------------------------------------------------------------- sample


def _strata_of(shards: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in shards:
        for name, prefix, _ in STRATA:
            if s["source"].startswith(prefix):
                by[name].append(s)
                break
    return by


def sample() -> dict[str, Any]:
    """Dominant source per shard (by canonical bytes), file sizes of every shard, a seeded stratified sample."""
    import duckdb

    rows = (
        duckdb.connect()
        .sql(f"""SELECT shard, arg_max(source, b) AS source FROM
                 (SELECT shard, source, sum(canonical_bytes) AS b FROM '{STORE}/by_source.parquet' GROUP BY 1, 2)
                 GROUP BY 1 ORDER BY 1""")
        .fetchall()
    )
    meta = {json.loads(line)["shard"]: json.loads(line) for line in (STORE / "shards.jsonl").read_text().splitlines()}
    shards = []
    for s, src in rows:
        w = pq.ParquetFile(_shard_dir(s) / "words.parquet").metadata
        cols: dict[str, int] = defaultdict(int)
        for g in range(w.num_row_groups):
            for i in range(w.num_columns):
                c = w.row_group(g).column(i)
                cols[c.path_in_schema.split(".")[0]] += c.total_compressed_size
        shards.append({
            "shard": s, "source": src, "strings_bytes": (_shard_dir(s) / "strings.parquet").stat().st_size,
            "words_rows": w.num_rows, "words_cols": dict(cols),
            "terms_bytes": (_shard_dir(s) / "terms.parquet").stat().st_size,
            "searched": meta[s]["searched"], "strings": meta[s]["strings"], "raw": meta[s]["raw"],
        })  # fmt: skip
    by = _strata_of(shards)
    rng = random.Random(SEED)
    picked = []
    for name, _, k in STRATA:
        picked += [s["shard"] for s in rng.sample(sorted(by[name], key=lambda x: x["shard"]), k)]
    out = {"seed": SEED, "strata": {n: [s["shard"] for s in by[n]] for n, _, _ in STRATA},
           "picked": sorted(picked), "shards": shards}  # fmt: skip
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample.json").write_text(json.dumps(out))
    return out


def _load() -> dict[str, Any]:
    return json.loads((OUT / "sample.json").read_text())  # type: ignore[no-any-return]


# --------------------------------------------------------------------------------------------- dedup


class Blocks:
    """zstd-9 size of a byte stream cut in 1 MB blocks (as Parquet pages would hold it)."""

    def __init__(self) -> None:
        self.parts: list[Any] = []
        self.n = 0
        self.out = 0
        self.codec = _codec(9)

    def add(self, b: Any) -> None:
        self.parts.append(b)
        self.n += len(b)
        if self.n >= BLOCK:
            self.flush()

    def flush(self) -> None:
        if self.n:
            self.out += self.codec.compress(b"".join(self.parts), asbytes=False).size
            self.parts, self.n = [], 0


def _gear_candidates(data: Any) -> tuple[Any, Any]:
    """Positions after which a cut is allowed: top 10 bits (1k) and top 12 bits (4k) of the 16-byte gear hash are 0."""
    c10: list[Any] = []
    c12: list[Any] = []
    step = 1 << 24
    for a in range(0, len(data), step):
        lo = max(0, a - WINDOW + 1)
        g = GEAR[data[lo : a + step]]
        h = g.copy()
        for k in range(1, WINDOW):
            h[k:] += g[:-k] << np.uint32(k)
        off = a - lo
        c10.append(np.flatnonzero((h[off:] >> np.uint32(22)) == 0) + a)
        c12.append(np.flatnonzero((h[off:] >> np.uint32(20)) == 0) + a)
    return np.concatenate(c10), np.concatenate(c12)


def _cut(offs: list[int], cand: Any, v: dict[str, int]) -> tuple[list[int], list[int], list[int]]:
    """Chunks (start, end, string index) of every string; strings up to ``min`` bytes stay whole."""
    mn, mx = v["min"], v["max"]
    cs: list[int] = []
    ce: list[int] = []
    ci: list[int] = []
    for i in range(len(offs) - 1):
        pos, e = offs[i], offs[i + 1]
        while True:
            if e - pos <= mn:
                cs.append(pos)
                ce.append(e)
                ci.append(i)
                break
            k = int(np.searchsorted(cand, pos + mn - 1))
            hi = min(pos + mx, e)
            end = int(cand[k]) + 1 if k < len(cand) and int(cand[k]) + 1 <= hi else hi
            cs.append(pos)
            ce.append(end)
            ci.append(i)
            pos = end
            if pos >= e:
                break
    return cs, ce, ci


def _dedup_group(a: dict[str, Any]) -> list[dict[str, Any]]:
    """The sampled shards of one source, in order: baseline, and per variant (a) within-shard, (b) across shards."""
    pa.set_cpu_count(2)
    pa.set_io_thread_count(2)
    b_seen: dict[str, set[int]] = {k: set() for k in VARIANTS}
    b_blocks = {k: Blocks() for k in VARIANTS}
    rows: list[dict[str, Any]] = []
    prev_b = dict.fromkeys(VARIANTS, 0)
    for s in a["shards"]:
        f = pq.ParquetFile(_shard_dir(s) / "strings.parquet")
        base = Blocks()
        r: dict[str, Any] = {"shard": s, "file_bytes": (_shard_dir(s) / "strings.parquet").stat().st_size,
                             "raw": 0, "strings": 0}  # fmt: skip
        st: dict[str, dict[str, Any]] = {}
        for k in VARIANTS:
            st[k] = {"seen": set(), "blocks": Blocks(), "chunks": 0, "multi_refs": 0, "multi_strings": 0,
                     "a_unique": 0, "a_raw": 0, "a_dup_refs": 0,
                     "b_unique": 0, "b_raw": 0, "b_dup_refs": 0}  # fmt: skip
        for g in range(f.metadata.num_row_groups):
            col = f.read_row_group(g, columns=["t"]).column(0).combine_chunks()
            n = len(col)
            if n == 0:
                continue
            bufs = col.buffers()
            offs_np = np.frombuffer(bufs[1], dtype=np.int64)[col.offset : col.offset + n + 1]
            if bufs[2] is None:
                continue
            data = np.frombuffer(bufs[2], dtype=np.uint8)
            lo, hi = int(offs_np[0]), int(offs_np[-1])
            data = data[:hi]
            offs = offs_np.tolist()
            mv = memoryview(data)
            base.add(mv[lo:hi])
            r["raw"] += hi - lo
            r["strings"] += n
            c10, c12 = _gear_candidates(data[lo:hi]) if hi - lo > VARIANTS["1k"]["min"] else (np.empty(0, int),) * 2
            for k, v in VARIANTS.items():
                cand = (c10 if k == "1k" else c12) + lo
                cs, ce, ci = _cut(offs, cand, v)
                x = st[k]
                multi = np.bincount(np.asarray(ci), minlength=n) > 1
                x["multi_strings"] += int(multi.sum())
                x["chunks"] += len(cs)
                seen_a, seen_b, blk_a, blk_b = x["seen"], b_seen[k], x["blocks"], b_blocks[k]
                for j in range(len(cs)):
                    p = mv[cs[j] : ce[j]]
                    h = int.from_bytes(hashlib.blake2b(p, digest_size=8).digest(), "little")
                    ismulti = bool(multi[ci[j]])
                    x["multi_refs"] += ismulti
                    if h in seen_a:
                        x["a_dup_refs"] += not ismulti
                    else:
                        seen_a.add(h)
                        x["a_unique"] += 1
                        x["a_raw"] += len(p)
                        blk_a.add(p)
                    if h in seen_b:
                        x["b_dup_refs"] += not ismulti
                    else:
                        seen_b.add(h)
                        x["b_unique"] += 1
                        x["b_raw"] += len(p)
                        blk_b.add(p)
        base.flush()
        r["base_zstd"] = base.out
        for k in VARIANTS:
            x = st[k]
            x["blocks"].flush()
            r[k] = {"chunks": x["chunks"], "multi_strings": x["multi_strings"], "multi_refs": x["multi_refs"],
                    "a_unique": x["a_unique"], "a_raw": x["a_raw"], "a_zstd": x["blocks"].out,
                    "a_dup_refs": x["a_dup_refs"], "b_unique": x["b_unique"], "b_raw": x["b_raw"],
                    "b_dup_refs": x["b_dup_refs"], "b_zstd_cum": b_blocks[k].out}  # fmt: skip
            r[k]["b_zstd"] = r[k]["b_zstd_cum"] - prev_b[k]  # flushed blocks only; the tail goes to the last shard
            prev_b[k] = r[k]["b_zstd_cum"]
        rows.append(r)
    for k in VARIANTS:
        b_blocks[k].flush()
        rows[-1][k]["b_zstd"] += b_blocks[k].out - prev_b[k]
    return rows


def _dedup_job(a: dict[str, Any]) -> list[dict[str, Any]]:
    p = Path(a["out"])
    rows = _dedup_group(a)
    p.write_text(json.dumps(rows))
    return rows


def dedup() -> None:
    sm = _load()
    src = {s["shard"]: s["source"] for s in sm["shards"]}
    groups: dict[str, list[int]] = defaultdict(list)
    for s in sm["picked"]:
        groups[src[s]].append(s)
    (OUT / "dedup").mkdir(exist_ok=True)
    size = {s["shard"]: s["strings_bytes"] for s in sm["shards"]}
    jobs = []
    for i, (_source, ss) in enumerate(sorted(groups.items())):
        out = OUT / "dedup" / f"g{i:02d}.json"
        if not out.exists():
            est = int((1.2 + 2.2 * sum(size[s] for s in ss) / 1e9 / 2) * GB)
            jobs.append(guarded.Job(f"g{i:02d}:{len(ss)}", {"shards": sorted(ss), "out": str(out)}, min(est, 3 * GB)))
    lim = guarded.Limits(budget=8 * GB, min_free=8 * GB, workers=2)
    for res in guarded.run(_dedup_job, jobs, lim):
        print("dedup", res.id, res.status, f"peak {res.peak / GB:.2f} GB", f"{res.seconds:.0f}s", flush=True)
        if res.status != "ok":
            print(res.value, flush=True)


# --------------------------------------------------------------------------------------------- index


def _bitlen(x: Any) -> Any:
    """Number of bits of each non-negative int (0 for 0)."""
    return np.where(x > 0, np.floor(np.log2(np.maximum(x, 1))).astype(np.int64) + 1, 0)


def _list_costs(n: Any, ids: Any, universe: int) -> dict[str, Any]:
    """Bits per list under: Parquet-like DELTA_BINARY_PACKED (one chain), block bit-packing of gaps, Elias-Fano."""
    n = n.astype(np.int64)
    ids = ids.astype(np.int64)
    m = len(n)
    starts = np.concatenate([[0], np.cumsum(n)[:-1]])
    lid = np.repeat(np.arange(m), n)
    first = np.zeros(len(ids), bool)
    first[starts[n > 0]] = True
    prev = np.concatenate([[0], ids[:-1]])
    gaps = np.where(first, ids, ids - prev - 1)  # >= 0
    # block bit-packing: blocks of 32 gaps inside each list, 6-bit width header per block
    pos = np.arange(len(ids)) - starts[lid]
    blk = pos // 32
    key = lid * (int(n.max()) // 32 + 2) + blk
    cut = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]]))
    width = np.maximum.reduceat(_bitlen(gaps), cut)
    cnt = np.diff(np.concatenate([cut, [len(ids)]]))
    blk_bits = width * cnt + 6
    e1 = np.bincount(lid[cut], weights=blk_bits, minlength=m)
    # Elias-Fano: l = floor(log2(U/n)) low bits per id, unary upper part of n + U/2^l bits
    low = np.maximum(0, np.floor(np.log2(np.maximum(universe, 1) / np.maximum(n, 1))).astype(np.int64))
    ef = n * low + n + (universe >> low) + 1
    ef = np.where(n > 0, ef, 0)
    bitmap = np.full(m, universe, dtype=np.int64)
    best = np.minimum(np.minimum(e1, ef), bitmap) + 2
    # Parquet DELTA_BINARY_PACKED over the whole column chunk: 128-value blocks, 4 mini-blocks of 32
    d = np.diff(ids, prepend=0)
    pad = (-len(d)) % 128
    dp = np.concatenate([d, np.full(pad, d[-1] if len(d) else 0)]).reshape(-1, 128)
    rel = dp - dp.min(axis=1, keepdims=True)
    mw = _bitlen(rel.reshape(-1, 4, 32).max(axis=2))
    dbp = float((mw * 32).sum() + dp.shape[0] * (4 * 8 + 16))
    return {"e1": float(e1.sum()), "ef": float(ef.sum()), "hybrid": float(best.sum()), "dbp": dbp,
            "n1": int((n == 1).sum()), "rows": m, "postings": int(n.sum())}  # fmt: skip


def _index_job(a: dict[str, Any]) -> dict[str, Any]:
    pa.set_cpu_count(2)
    f = pq.ParquetFile(_shard_dir(a["shard"]) / "words.parquet")
    tot: dict[str, float] = defaultdict(float)
    for g in range(f.metadata.num_row_groups):
        tb = f.read_row_group(g, columns=["n", "ids"])
        ids = tb.column("ids").combine_chunks()
        n = np.asarray(tb.column("n").to_numpy(), dtype=np.int64)
        flat = ids.values.to_numpy()
        for k, v in _list_costs(n, flat, a["universe"]).items():
            tot[k] += v
    return {"shard": a["shard"], **tot}


def index() -> None:
    sm = _load()
    by = {s["shard"]: s for s in sm["shards"]}
    (OUT / "index").mkdir(exist_ok=True)
    jobs = []
    for s in sm["picked"]:
        if not (OUT / "index" / f"{s:05d}.json").exists():
            est = int(min(3.0, 0.6 + by[s]["words_rows"] / 8e6) * GB)
            jobs.append(guarded.Job(f"{s:05d}", {"shard": s, "universe": max(by[s]["searched"], 1)}, est))
    lim = guarded.Limits(budget=8 * GB, min_free=8 * GB, workers=2)
    for res in guarded.run(_index_job, jobs, lim):
        print("index", res.id, res.status, f"peak {res.peak / GB:.2f} GB", f"{res.seconds:.0f}s", flush=True)
        if res.status == "ok":
            (OUT / "index" / f"{res.id}.json").write_text(json.dumps(res.value))
        else:
            print(res.value, flush=True)


# --------------------------------------------------------------------------------------------- vocab


def _front_code(terms: list[bytes], bucket: int = 16) -> bytes:
    out = bytearray()
    prev = b""
    for i, t in enumerate(terms):
        if i % bucket == 0:
            out += _varint(len(t)) + t
        else:
            k = 0
            m = min(len(t), len(prev))
            while k < m and t[k] == prev[k]:
                k += 1
            out += _varint(k) + _varint(len(t) - k) + t[k:]
        prev = t
    return bytes(out)


def _varint(x: int) -> bytes:
    o = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            o.append(b | 0x80)
        else:
            o.append(b)
            return bytes(o)


def _vocab_job(a: dict[str, Any]) -> dict[str, Any]:
    """Front-code dense slices (row groups) of the current vocabulary and of the merged index's term column."""
    c3, c9 = _codec(3), _codec(9)
    res: dict[str, float] = defaultdict(float)
    if a["kind"] == "vocab":
        f = pq.ParquetFile(STORE / "vocab.parquet")
        tb = f.read_row_group(a["rg"])
        terms = [t.encode() for t in tb.column("term").to_pylist()]
        ncol = tb.column("n").to_numpy()
        md = f.metadata.row_group(a["rg"])
        res["parquet_term"] = md.column(0).total_compressed_size
        res["parquet_n"] = md.column(1).total_compressed_size
        res["n_varint_zstd"] = c9.compress(b"".join(_varint(int(x)) for x in ncol), asbytes=False).size
    else:
        f = pq.ParquetFile(STORE / "index" / f"{a['file']:03d}.parquet")
        col = f.read_row_group(a["rg"], columns=["term"]).column(0).to_pylist()
        terms = []
        for t in col:
            b = t.encode()
            if not terms or terms[-1] != b:
                terms.append(b)
        res["parquet_term_rows"] = f.metadata.row_group(a["rg"]).column(0).total_compressed_size
        res["rows"] = len(col)
    fc = _front_code(terms)
    res["terms"] = len(terms)
    res["raw_chars"] = sum(len(t) for t in terms)
    res["front_coded"] = len(fc)
    # random-access friendly: zstd per ~1024 terms; and per 16384 terms
    for name, per in (("zstd_1k", 1024), ("zstd_16k", 16384)):
        tot = 0
        for i in range(0, len(terms), per):
            tot += c3.compress(_front_code(terms[i : i + per]), asbytes=False).size
        res[name] = tot
    return dict(res)


def vocab() -> None:
    rng = random.Random(SEED + 1)
    jobs = []
    nrg = pq.ParquetFile(STORE / "vocab.parquet").metadata.num_row_groups
    for rg in sorted(rng.sample(range(nrg), 24)):
        jobs.append(guarded.Job(f"v{rg}", {"kind": "vocab", "rg": rg}, 1 * GB))
    files = sorted(p for p in (STORE / "index").glob("*.parquet"))
    for i in range(24):
        fl = rng.randrange(len(files))
        m = pq.ParquetFile(files[fl]).metadata
        jobs.append(
            guarded.Job(f"i{fl}-{i}", {"kind": "index", "file": fl, "rg": rng.randrange(m.num_row_groups)}, 1 * GB)
        )
    lim = guarded.Limits(budget=4 * GB, min_free=8 * GB, workers=2)
    out: dict[str, Any] = {}
    for res in guarded.run(_vocab_job, jobs, lim):
        if res.status == "ok":
            out[res.id] = {"kind": res.id[0], **res.value}
        else:
            print("vocab", res.id, res.status, res.value, flush=True)
    (OUT / "vocab.json").write_text(json.dumps(out))


# --------------------------------------------------------------------------------------------- report


def _ef_term_lists(sm: dict[str, Any], vocab_n: int) -> float:
    """Exact Elias-Fano bytes of every shard's sorted list of global term ids (replaces terms.parquet)."""
    tot = 0.0
    for s in sm["shards"]:
        n = s["words_rows"]
        low = max(0, int(math.floor(math.log2(vocab_n / n))))
        tot += (n * low + n + (vocab_n >> low) + 1) / 8
    return tot


def _strat_ratio(vals: dict[str, list[tuple[float, float]]], weight: dict[str, float]) -> float:
    """sum over strata of (sum new / sum old over the sampled shards) * stratum total old."""
    return sum(sum(a for a, _ in v) / max(sum(b for _, b in v), 1) * weight[k] for k, v in vals.items())


def _boot(vals: dict[str, list[tuple[float, float]]], weight: dict[str, float], draws: int = 2000) -> list[float]:
    rng = random.Random(SEED + 2)
    xs = []
    for _ in range(draws):
        smp = {k: [v[rng.randrange(len(v))] for _ in v] for k, v in vals.items()}
        xs.append(_strat_ratio(smp, weight))
    xs.sort()
    return [xs[int(0.025 * draws)], xs[int(0.975 * draws)]]


def _draws(vals: dict[str, list[tuple[float, float]]], weight: dict[str, float], draws: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [
        _strat_ratio({k: [v[rng.randrange(len(v))] for _ in v] for k, v in vals.items()}, weight) for _ in range(draws)
    ]


def _ci(xs: list[float]) -> list[float]:
    ys = sorted(xs)
    return [ys[int(0.025 * len(ys))], ys[int(0.975 * len(ys))]]


def _summ(xs: list[float], point: float) -> dict[str, Any]:
    """Saving in GB and the store ratio, with the 95% interval of the draws."""
    lo, hi = _ci(xs)
    return {
        "saving_gb": round(point, 2),
        "saving_gb_ci": [round(lo, 2), round(hi, 2)],
        "store_ratio": round((STORE_GB - point) / STORE_GB, 4),
        "store_ratio_ci": [round((STORE_GB - hi) / STORE_GB, 4), round((STORE_GB - lo) / STORE_GB, 4)],
    }


def _composition(sm: dict[str, Any]) -> dict[str, Any]:
    comp: dict[str, int] = defaultdict(int)
    for p in STORE.rglob("*"):
        if p.is_file() and "/shards/" not in str(p):
            comp["index/*" if p.parent.name == "index" else p.name] += p.stat().st_size
    for kind in ("steps", "records", "strings", "long", "terms", "words"):
        comp[f"shards/{kind}"] = sum(p.stat().st_size for p in (STORE / "shards").glob(f"*/{kind}.parquet"))
    cols: dict[str, int] = defaultdict(int)
    rows = 0
    for p in sorted((STORE / "index").glob("*.parquet")):
        m = pq.ParquetFile(p).metadata
        rows += m.num_rows
        for g in range(m.num_row_groups):
            for i in range(m.num_columns):
                c = m.row_group(g).column(i)
                cols[c.path_in_schema.split(".")[0]] += c.total_compressed_size
    return {"comp": comp, "index_cols": cols, "index_rows": rows}


def report() -> dict[str, Any]:
    sm = _load()
    by = {s["shard"]: s for s in sm["shards"]}
    name_of = {s: n for n, ss in sm["strata"].items() for s in ss}
    w_strings: dict[str, float] = defaultdict(float)
    w_ids: dict[str, float] = defaultdict(float)
    for s in sm["shards"]:
        w_strings[name_of[s["shard"]]] += s["strings_bytes"]
        w_ids[name_of[s["shard"]]] += s["words_cols"]["ids"]
    tot_strings, tot_ids_w = sum(w_strings.values()), sum(w_ids.values())
    c = _composition(sm)
    comp, idx_cols, n_rows = c["comp"], c["index_cols"], c["index_rows"]
    vocab_n = pq.ParquetFile(STORE / "vocab.parquet").metadata.num_rows
    gb = 1e9
    draws = 2000
    res: dict[str, Any] = {
        "store_gb": STORE_GB,
        "composition_gb": {k: round(v / gb, 3) for k, v in sorted(comp.items(), key=lambda t: -t[1]) if v > 5e6},
        "index_columns_gb": {k: round(v / gb, 3) for k, v in idx_cols.items()},
        "index_rows": n_rows,
        "vocab_terms": vocab_n,
        "sample": sm["picked"],
        "sample_by_stratum": {n: [s for s in sm["picked"] if name_of[s] == n] for n in sm["strata"]},
        "stratum_shards": {n: len(v) for n, v in sm["strata"].items()},
    }
    # ---- idea 1: chunk dedup (saving in GB of the 58.59 GB of strings.parquet)
    drows = [r for p in sorted((OUT / "dedup").glob("g*.json")) for r in json.loads(p.read_text())]
    dedup_draws: dict[str, list[float]] = {}
    ideas: dict[str, Any] = {}
    for k in VARIANTS:
        for scope in ("a", "b"):
            for ref in (8, 12):
                vals: dict[str, list[tuple[float, float]]] = defaultdict(list)
                for r in drows:
                    x = r[k]
                    new = x[f"{scope}_zstd"] + ref * (x["multi_refs"] + x[f"{scope}_dup_refs"])
                    vals[name_of[r["shard"]]].append((new, r["base_zstd"]))
                key = f"dedup_{k}_{scope}_ref{ref}"
                dedup_draws[key] = [(tot_strings - d) / gb for d in _draws(vals, w_strings, draws, SEED + 3)]
                ideas[key] = _summ(dedup_draws[key], (tot_strings - _strat_ratio(vals, w_strings)) / gb)
    sums = {k: {f: sum(r[k][f] for r in drows) for f in drows[0][k]} for k in VARIANTS}
    sums |= {x: sum(r[x] for r in drows) for x in ("base_zstd", "file_bytes", "raw")}
    swe = [r for r in drows if by[r["shard"]]["source"].startswith("AlienKevin/")]
    curve = {}
    for k in VARIANTS:
        curve[k] = [
            sum(r[k]["b_raw"] for r in swe[: i + 1]) / sum(r[k]["a_raw"] for r in swe[: i + 1]) for i in range(len(swe))
        ]
    per_shard = [
        {"shard": r["shard"], "raw": r["raw"], "file": r["file_bytes"], "base_zstd": r["base_zstd"]}
        | {k: r[k] for k in VARIANTS}
        for r in drows
    ]
    res["dedup"] = {
        "ideas": ideas,
        "sums": sums,
        "swe_zero_cross_shard_raw_ratio_by_k_shards": curve,
        "per_shard": per_shard,
    }
    # ---- idea 2: index
    irows = [json.loads(p.read_text()) for p in sorted((OUT / "index").glob("*.json"))]
    ids_bytes = sum(by[r["shard"]]["words_cols"]["ids"] for r in irows)
    gain = ids_bytes / (sum(r["dbp"] for r in irows) / 8)  # zstd and page layout on top of plain bit-packing
    enc: dict[str, Any] = {}
    enc_draws: dict[str, list[float]] = {}
    for e in ("e1", "ef", "hybrid"):
        g = gain if e != "ef" else 1.0
        vals = defaultdict(list)
        for r in irows:
            vals[name_of[r["shard"]]].append((r[e] / 8 * g, by[r["shard"]]["words_cols"]["ids"]))
        enc[e] = round(_strat_ratio(vals, w_ids) / tot_ids_w, 4)
        enc_draws[e] = [d / tot_ids_w for d in _draws(vals, w_ids, draws, SEED + 4)]
    res["index_sample"] = {"shards": len(irows), "ids_parquet_bytes": ids_bytes, "zstd_gain_over_bitpacking": gain,
                           "ids_ratio_vs_parquet": enc, "ids_ratio_ci": {e: _ci(v) for e, v in enc_draws.items()},
                           "share_of_lists_with_one_id": sum(r["n1"] for r in irows) / sum(r["rows"] for r in irows),
                           "per_shard": irows}  # fmt: skip
    v = json.loads((OUT / "vocab.json").read_text())
    vs = [x for x in v.values() if x["kind"] == "v"]
    isl = [x for x in v.values() if x["kind"] == "i"]
    fwd = sum(x["zstd_1k"] for x in isl) / sum(x["terms"] for x in isl)
    res["vocab"] = {
        "fwd_front_coded_zstd_1k_terms_b_per_term": fwd,
        "fwd_front_coded_zstd_16k_terms_b_per_term": sum(x["zstd_16k"] for x in isl) / sum(x["terms"] for x in isl),
        "rev_front_coded_zstd_1k_terms_b_per_term": sum(x["zstd_1k"] for x in vs) / sum(x["terms"] for x in vs),
        "current_vocab_term_col_b_per_term": sum(x["parquet_term"] for x in vs) / sum(x["terms"] for x in vs),
        "current_vocab_n_col_b_per_term": sum(x["parquet_n"] for x in vs) / sum(x["terms"] for x in vs),
        "index_term_col_b_per_row": sum(x["parquet_term_rows"] for x in isl) / sum(x["rows"] for x in isl),
        "slices": {"vocab": len(vs), "index": len(isl)},
    }
    rng = random.Random(SEED + 5)
    fwd_draws = []
    for _ in range(draws):
        pick = [rng.choice(isl) for _ in isl]
        fwd_draws.append(sum(x["zstd_1k"] for x in pick) / sum(x["terms"] for x in pick))
    terms_ef = _ef_term_lists(sm, vocab_n)
    flag, directory = n_rows / 8, vocab_n / 1024 * 8
    removed = idx_cols["term"] + comp["shards/terms"]
    perm = vocab_n * 30 / 8
    res["index_redesign_components_gb"] = {
        "index_term_col_removed": idx_cols["term"] / gb, "terms_parquet_removed": comp["shards/terms"] / gb,
        "fwd_vocab_added": vocab_n * fwd / gb, "terms_as_elias_fano_ids_added": terms_ef / gb,
        "new_term_flag_added": flag / gb, "directory_added": directory / gb, "perm_if_rev_vocab_keeps_ids": perm / gb,
    }  # fmt: skip

    def idea2(e: str, i: int, with_perm: bool = False) -> float:
        ids_new = idx_cols["ids"] * enc_draws[e][i]
        return float(removed + idx_cols["ids"] - ids_new - vocab_n * fwd_draws[i] - terms_ef - flag - directory
                - (perm if with_perm else 0)) / gb  # fmt: skip

    def point(e: str, with_perm: bool = False) -> float:
        ids_new = idx_cols["ids"] * enc[e]
        return float(removed + idx_cols["ids"] - ids_new - vocab_n * fwd - terms_ef - flag - directory
                - (perm if with_perm else 0)) / gb  # fmt: skip

    out: dict[str, Any] = {}
    for e in ("e1", "hybrid", "ef"):
        out[f"index_{e}"] = _summ([idea2(e, i) for i in range(draws)], point(e))
        out[f"index_{e}_with_perm"] = _summ([idea2(e, i, True) for i in range(draws)], point(e, True))
    # terms/vocab part alone (ids unchanged)
    nv = removed - vocab_n * fwd - terms_ef - flag - directory
    out["index_vocab_terms_only"] = _summ([(removed - vocab_n * fwd_draws[i] - terms_ef - flag - directory) / gb
                                           for i in range(draws)], nv / gb)  # fmt: skip
    for dk in ("dedup_4k_b_ref8", "dedup_4k_a_ref12", "dedup_1k_b_ref8"):
        for e in ("e1", "hybrid"):
            xs = [dedup_draws[dk][i] + idea2(e, i) for i in range(draws)]
            out[f"combined_{dk}+index_{e}"] = _summ(xs, ideas[dk]["saving_gb"] + out[f"index_{e}"]["saving_gb"])
    res["verdict_inputs"] = {"bar_saving_gb": round(STORE_GB * 0.10, 2), "bar_ratio": 0.90, "ideas": out}
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    OUT.mkdir(parents=True, exist_ok=True)
    if step in ("sample", "all"):
        sample()
    if step in ("vocab", "all"):
        vocab()
    if step in ("index", "all"):
        index()
    if step in ("dedup", "all"):
        dedup()
    if step in ("report",):
        report()


if __name__ == "__main__":
    main()
