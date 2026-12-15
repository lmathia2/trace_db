"""X0025 kill-early pilot: 2000-word chunks + trigram map over every 10th 60k-word group of vocab.parquet.
Never prints words or trace text.

  a            : chunks (zstd 19 frames) + per-chunk trigram keys, guarded workers
  b            : trigram -> chunk-id lists, sizes of the two representations, CSR on disk
  c            : pass shares, plan times, term sets against DuckDB
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/Users/mathiasl/src/trace_db/data/stores/v3-full/parquet_unnested/batches/00000")
OUT = Path("/Users/mathiasl/src/trace_db/runs/pilots/x0025")
CH = 2000
G = 50653
PER_JOB = 25  # sampled groups per job -> 768 chunks of 2000
STEP = 10
LEVEL = 19
GB = 1 << 30


def lut() -> np.ndarray:
    t = np.full(256, 255, np.uint8)
    for i, c in enumerate("abcdefghijklmnopqrstuvwxyz0123456789_"):
        t[ord(c)] = i
    return t


def sampled() -> list[list[int]]:
    import pyarrow.parquet as pq
    n = pq.ParquetFile(ROOT / "vocab.parquet").metadata.num_row_groups
    g = list(range(0, n, STEP))
    return [g[i : i + PER_JOB] for i in range(0, len(g), PER_JOB)]


def job_a(p: dict) -> dict:
    import pyarrow as pa
    import pyarrow.parquet as pq
    import zstandard
    L = lut()
    f = pq.ParquetFile(ROOT / "vocab.parquet")
    t = pa.concat_arrays([f.read_row_group(g, columns=["term"]).column("term").combine_chunks() for g in p["groups"]])
    off = np.frombuffer(t.buffers()[1], np.int32)[t.offset : t.offset + len(t) + 1].astype(np.int64)
    data = np.frombuffer(t.buffers()[2], np.uint8)
    c = L[data[off[0] : off[-1]]].astype(np.int64)
    o = off - off[0]
    n = len(c)
    word = np.repeat(np.arange(len(t), dtype=np.int64), np.diff(o))
    ok = (word[: n - 2] == word[2:]) & (c[: n - 2] < 37) & (c[1 : n - 1] < 37) & (c[2:] < 37)
    g = (c[: n - 2] * 37 + c[1 : n - 1]) * 37 + c[2:]
    key = np.unique((word[: n - 2][ok] // CH) * G + g[ok])
    key += p["base"] * G
    np.save(OUT / "keys" / f"{p['i']:03d}.npy", key)
    # frames
    cctx = zstandard.ZstdCompressor(level=LEVEL)
    frames, firsts, sizes = [], [], []
    nw = len(t)
    for s in range(0, nw, CH):
        words = t.slice(s, min(CH, nw - s)).to_pylist()
        raw = "\n".join(words).encode()
        fr = cctx.compress(raw)
        frames.append(fr)
        sizes.append(len(fr))
        firsts.append(words[0])
    with open(OUT / "frames" / f"{p['i']:03d}.bin", "wb") as fh:
        for fr in frames:
            fh.write(fr)
    (OUT / "frames" / f"{p['i']:03d}.json").write_text(json.dumps({"sizes": sizes, "firsts": firsts}))
    md = f.metadata
    term_bytes = sum(md.row_group(g).column(0).total_compressed_size for g in p["groups"])
    return {"words": nw, "chunks": len(sizes), "frame_bytes": sum(sizes), "term_bytes": term_bytes,
            "raw_bytes": int(o[-1] + nw), "keys": len(key), "first_bytes": sum(len(x) + 8 for x in firsts)}


def phase_a() -> None:
    from trace_db.bench import guarded
    (OUT / "keys").mkdir(exist_ok=True)
    (OUT / "frames").mkdir(exist_ok=True)
    jobs = []
    base = 0
    for i, gs in enumerate(sampled()):
        nch = (len(gs) * 61440 + CH - 1) // CH  # last group may be short; recounted below
        jobs.append(guarded.Job(f"a{i}", {"i": i, "groups": gs, "base": i * 800}, int(2.5 * GB)))
    out = {}
    for r in guarded.run(job_a, jobs, guarded.Limits(budget=8 * GB, workers=4)):
        assert r.status == "ok", (r.id, r.status, r.value)
        out[r.id] = r.value
        print(r.id, r.status, int(r.seconds), flush=True)
    tot = {k: sum(v[k] for v in out.values()) for k in next(iter(out.values()))}
    (OUT / "a.json").write_text(json.dumps(tot))
    print(tot)


def varint(d: np.ndarray) -> bytes:
    """LEB128 of unsigned ints, vectorized."""
    d = d.astype(np.uint64)
    nb = np.ones(len(d), np.int64)
    for k in range(1, 5):
        nb += d >= (1 << (7 * k))
    ends = np.cumsum(nb)
    out = np.zeros(int(ends[-1]), np.uint8)
    starts = ends - nb
    for k in range(5):
        m = nb > k
        v = ((d[m] >> np.uint64(7 * k)) & np.uint64(127)).astype(np.uint8)
        cont = nb[m] > k + 1
        out[starts[m] + k] = v | (cont.astype(np.uint8) << 7)
    return out.tobytes()


def phase_b() -> None:
    import zstandard
    files = sorted((OUT / "keys").glob("*.npy"))
    nchunks = 0
    for i, gs in enumerate(sampled()):
        nchunks = max(nchunks, i * 800 + len(json.loads((OUT / "frames" / f"{i:03d}.json").read_text())["sizes"]))
    # chunk ids are i*800 + local; compact them
    remap = {}
    c = 0
    for i in range(len(files)):
        n = len(json.loads((OUT / "frames" / f"{i:03d}.json").read_text())["sizes"])
        remap[i] = (c, n)
        c += n
    total = c
    cz = zstandard.ZstdCompressor(level=LEVEL)
    lists_b = bitmaps_b = best_b = ent = 0
    indptr = np.zeros(G + 1, np.int64)
    ids_parts = []
    nr = 8
    per = (G + nr - 1) // nr
    for r in range(nr):
        lo, hi = r * per, min(G, (r + 1) * per)
        ks = []
        for i, fpath in enumerate(files):
            k = np.load(fpath)
            k = k - 800 * i * G  # back to local chunk
            ci = k // G
            ci += remap[i][0]
            gm = k % G
            m = (gm >= lo) & (gm < hi)
            ks.append(ci[m] * G + gm[m])
        k = np.concatenate(ks)
        gm = k % G
        o = np.argsort(gm, kind="stable")
        gm = gm[o]
        ids = (k[o] // G).astype(np.uint32)
        del k, o, ks
        bounds = np.searchsorted(gm, np.arange(lo, hi + 1))
        for j in range(hi - lo):
            a, b = bounds[j], bounds[j + 1]
            indptr[lo + j + 1] = b - a
            x = ids[a:b]
            if not len(x):
                continue
            d = np.diff(x.astype(np.int64), prepend=0)
            lb = len(cz.compress(varint(d)))
            bm = np.zeros(total, bool)
            bm[x] = True
            bb = len(cz.compress(np.packbits(bm).tobytes()))
            lists_b += lb
            bitmaps_b += bb
            best_b += min(lb, bb) + 4
        ent += len(ids)
        ids_parts.append(ids)
        print("range", r, "entries", len(ids), flush=True)
    indptr = np.cumsum(indptr)
    np.save(OUT / "map_ids.npy", np.concatenate(ids_parts))
    np.save(OUT / "map_indptr.npy", indptr)
    st = {"chunks": total, "entries": ent, "lists_zstd_bytes": lists_b, "bitmaps_zstd_bytes": bitmaps_b,
          "best_bytes": best_b, "raw_bitmap_bytes": G * total // 8}
    (OUT / "b.json").write_text(json.dumps(st))
    print(st)


def phase_c() -> None:
    import duckdb
    import polars as pl
    import pyarrow as pa
    import pyarrow.parquet as pq
    import zstandard
    from trace_db.bench.adapters.parquet_indexed import literals, needles
    L = lut()
    ids = np.load(OUT / "map_ids.npy", mmap_mode="r")
    ptr = np.load(OUT / "map_indptr.npy")
    total = int(json.loads((OUT / "b.json").read_text())["chunks"])
    # frames: global offsets, firsts
    offs, firsts, sizes = [], [], []
    pos = 0
    for i in range(len(sampled())):
        m = json.loads((OUT / "frames" / f"{i:03d}.json").read_text())
        for s, fw in zip(m["sizes"], m["firsts"]):
            offs.append((i, pos)); sizes.append(s); firsts.append(fw); pos += s
        pos = 0
    blobs = [(OUT / "frames" / f"{i:03d}.bin").read_bytes() for i in range(len(sampled()))]
    # per-chunk byte offset inside its job file
    starts = []
    cur = {}
    for (i, _), s in zip(offs, sizes):
        starts.append(cur.get(i, 0)); cur[i] = cur.get(i, 0) + s
    dz = zstandard.ZstdDecompressor()

    def frame(c: int) -> bytes:
        i = offs[c][0]
        return dz.decompress(blobs[i][starts[c] : starts[c] + sizes[c]])

    # query words
    q = json.load(open("/Users/mathiasl/src/trace_db/data/workload/v3-full/queries.json"))["queries"]
    words = {}
    for a in q:
        if a["qid"].split("-")[0] in ("Q4", "Q8", "Q10", "Q13", "Q16"):
            p = a["params"]
            ks = []
            if "pattern" in p:
                ks = [max(literals(p["pattern"]), key=len, default="")]
            for k in ("phrase", "a", "b", "without"):
                if k in p and isinstance(p[k], str):
                    ks.append(p[k])
            for k in ks:
                for w, b, e in needles(k):
                    if b and len(w) <= 64:
                        words[(a["qid"], w, e)] = 1
    # sampled terms as one arrow table for DuckDB
    f = pq.ParquetFile(ROOT / "vocab.parquet")
    tbl = pa.concat_tables([f.read_row_groups(gs, columns=["term"]) for gs in sampled()])
    con = duckdb.connect()
    con.execute("set threads=4")
    con.register("v", tbl)
    series = pl.from_arrow(tbl.column("term").combine_chunks())
    res = []
    for (qid, w, e), _ in words.items():
        rw = w[::-1]
        t0 = time.perf_counter()
        if e:  # infix (also may be the start of a longer word)
            if len(rw) < 3:
                passing = np.arange(total)
                how = "short"
            else:
                gs = np.unique([(int(L[ord(rw[i])]) * 37 + int(L[ord(rw[i + 1])])) * 37 + int(L[ord(rw[i + 2])])
                                for i in range(len(rw) - 2)])
                gs = sorted(gs, key=lambda g: ptr[g + 1] - ptr[g])
                cur = np.asarray(ids[ptr[gs[0]] : ptr[gs[0] + 1]])
                for g in gs[1:]:
                    if not len(cur):
                        break
                    cur = np.intersect1d(cur, np.asarray(ids[ptr[g] : ptr[g + 1]]), assume_unique=True)
                passing = cur
                how = "infix"
        else:  # suffix: stored terms start with rw
            import bisect
            lo = max(0, bisect.bisect_right(firsts, rw) - 1)
            hi = bisect.bisect_left(firsts, rw + "\x7f")
            passing = np.arange(lo, max(hi, lo + 1))
            how = "suffix"
        t_plan = time.perf_counter() - t0
        t0 = time.perf_counter()
        raw = b"\n".join(frame(int(c)) for c in passing)
        t_fetch = time.perf_counter() - t0
        t0 = time.perf_counter()
        s = pl.Series(raw.decode().split("\n")) if len(raw) else pl.Series([], dtype=pl.String)
        got = s.filter(s.str.contains(rw, literal=True)) if e else s.filter(s.str.starts_with(rw))
        t_match = time.perf_counter() - t0
        got_l = sorted(got.to_list())
        if e:
            want = con.execute("select term from v where contains(term, ?) order by 1", [rw]).fetchall()
        else:
            want = con.execute("select term from v where term >= ? and term < ? || chr(127) order by 1", [rw, rw]).fetchall()
        want_l = [r[0] for r in want]
        same = got_l == want_l
        res.append({"qid": qid, "len": len(w), "how": how, "passing": int(len(passing)), "share": len(passing) / total,
                    "terms": len(want_l), "same": same, "plan_s": round(t_plan, 4), "fetch_dec_s": round(t_fetch, 4),
                    "match_s": round(t_match, 4)})
        print(res[-1], flush=True)
    (OUT / "c.json").write_text(json.dumps(res))


def run_one(name: str) -> None:
    from trace_db.bench import guarded
    for r in guarded.run(job_one, [guarded.Job(name, name, int(7 * GB))], guarded.Limits(budget=10 * GB, workers=1)):
        print(r.status, int(r.seconds), r.peak // GB, r.value if r.status != "ok" else "")


def job_one(name: str) -> None:
    {"b": phase_b, "c": phase_c}[name]()


if __name__ == "__main__":
    {"a": phase_a, "b": lambda: run_one("b"), "c": lambda: run_one("c")}[sys.argv[1]]()
