"""Go/no-go measurement for X0008: how many strings blocks the slow phrase queries read with pairs of common words
only, per commonness threshold ``min_n``, on the shards whose pairs are built; and the size of the pair index per
threshold. Aggregate counts only; query text stays in memory and in a work folder, never printed.

The reader is modelled, not run: per shard, the strings that hold the phrase's words (words.parquet; a word held by
over POSTING_SHARE of the shard is skipped; open ends use every vocabulary term they may be part of), their blocks
(row groups of strings.parquet), narrowed by the blocks of every adjacent pair whose words are both common at the
threshold (rarer variants of an open end by their own strings). Costs rules of the real reader (row groups to read)
are not modelled, so these are lower bounds on what the reader reads.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from trace_db.bench import guarded
from trace_db.bench.adapters.parquet_indexed import POSTING_SHARE, literals, needles
from trace_db.bench.indexed_build import LONG, MAX_TERM, fold
from trace_db.bench.memory import GB
from trace_db.bench.pairs_build import SEP, pair, separator

MS = [1000, 3000, 10000, 30000, 100000, 300000, 1000000]
PAIR_KEYS = 50_000
QIDS = ["Q4-000", "Q4-001", "Q4-002", "Q4-003", "Q4-004", "Q16-000", "Q16-001", "Q8-002"]
STORE = Path("/Users/mathiasl/src/trace_db/data/stores/v3-full/parquet_unnested_pairs/batches/00000")
VOCAB = STORE / "vocab.parquet"
WORKLOAD = Path("/Users/mathiasl/src/trace_db/data/workload/v3-full/queries.json")


def _phrase(q: dict[str, Any]) -> str:
    p = q["params"]
    if "phrase" in p:
        return str(p["phrase"])
    if "text" in p:
        return str(p["text"])
    return max(literals(p["pattern"]), key=len, default="")


def _con(mem: float, threads: int) -> Any:
    import duckdb

    c = duckdb.connect(config={"memory_limit": f"{mem}GB", "threads": threads})
    c.execute("SET preserve_insertion_order = false")
    return c


def prep(a: dict[str, Any]) -> dict[str, Any]:
    """Needles of the queries and, per needle, the vocabulary terms (with n) it may be part of."""
    qs = {q["qid"]: q for q in json.loads(WORKLOAD.read_text())["queries"] if q["qid"] in QIDS}
    plan: dict[str, Any] = {}
    need: set[tuple[str, bool, bool]] = set()
    for qid in QIDS:
        ph = _phrase(qs[qid])
        f = fold(ph)
        import re

        from trace_db.bench.indexed_build import WORD

        at = [m.span() for m in re.finditer(WORD, f)]
        order = needles(ph)
        seps = [separator(f[at[i][1] : at[i + 1][0]]) for i in range(len(at) - 1)]
        plan[qid] = {"order": order, "seps": seps}
        need.update(order)
    con = _con(a["mem"], a["threads"])
    con.execute(f"CREATE VIEW v AS SELECT reverse(term) AS t, n FROM read_parquet('{VOCAB}')")
    variants: dict[Any, list[tuple[str, int]]] = {}

    def cond(w: tuple[str, bool, bool]) -> str:
        s = w[0].replace("'", "''")
        if len(w[0]) > MAX_TERM:
            return "false"
        if w[1] and w[2]:
            return f"contains(t, '{s}')"
        if w[1]:
            return f"t LIKE '%{s}'"  # ends with
        if w[2]:
            return f"t LIKE '{s}%'"  # starts with
        return f"t = '{s}'"

    ws = sorted(need)
    cnt = con.execute("SELECT " + ", ".join(f"count(*) FILTER (WHERE {cond(w)})" for w in ws) + " FROM v").fetchall()[0]
    keep = [w for w, c in zip(ws, cnt, strict=True) if c <= PAIR_KEYS]
    for w in ws:
        variants[w] = []
    if keep:
        rows = con.execute(f"SELECT t, n FROM v WHERE {' OR '.join(cond(w) for w in keep)}").fetchall()
        for t, n in rows:
            for w in keep:
                x = w[0]
                ok = (x in t) if (w[1] and w[2]) else t.endswith(x) if w[1] else t.startswith(x) if w[2] else t == x
                if ok:
                    variants[w].append((t, int(n)))
    tooMany = {w for w, c in zip(ws, cnt, strict=True) if c > PAIR_KEYS}
    com = con.execute(f"SELECT reverse(term) FROM read_parquet('{STORE / 'common.parquet'}')").fetchall()
    n_of = {t: int(n) for v in variants.values() for t, n in v}
    out = {"plan": plan, "variants": variants, "too_many": tooMany, "counts": dict(zip(ws, cnt, strict=True)),
           "n_of": n_of}  # fmt: skip
    del com
    Path(a["out"]).write_bytes(pickle.dumps(out))
    return {"needles": len(ws), "too_many": len(tooMany), "variants": sum(len(v) for v in variants.values())}


def _blocks(ids: Any, starts: Any) -> Any:
    return np.unique(np.searchsorted(starts, ids, side="right") - 1)


def shard(a: dict[str, Any]) -> dict[str, Any]:
    import pyarrow.parquet as pq

    P = pickle.loads(Path(a["prep"]).read_bytes())
    d = Path(a["dir"])
    sp = pq.ParquetFile(d / "strings.parquet").metadata
    sizes = np.array([sp.row_group(i).num_rows for i in range(sp.num_row_groups)])
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    nb = len(sizes)
    bbytes = np.array([sp.row_group(i).total_byte_size for i in range(nb)], np.int64)
    size = int(sizes.sum())
    con = _con(a["mem"], a["threads"])
    res: dict[str, Any] = {"blocks_total": nb, "bytes_total": int(bbytes.sum())}
    for qid, pl in P["plan"].items():
        order = pl["order"]
        seps = pl["seps"]
        # variants of each needle in this shard: term -> (n_shard, ids)
        terms = sorted({t for w in order for t, _ in P["variants"][w]} | {LONG})
        con.register("vs", __import__("pyarrow").table({"v": terms}))
        got = {r[0]: (r[1], np.asarray(r[2], np.int64)) for r in con.execute(
            f"SELECT term, n, ids FROM read_parquet('{d}/words.parquet') WHERE term IN (SELECT v FROM vs)").fetchall()}  # fmt: skip
        pg: dict[str, Any] = {}
        pks = {}
        # ---- word step
        cand: Any = None
        dead = False
        edge = []
        for w in order:
            if w[1] or w[2] or len(w[0]) > MAX_TERM:
                edge.append(w)
                continue
            if w[0] not in got:
                dead = True
                break
            n, ids = got[w[0]]
            if n <= POSTING_SHARE * size:
                cand = ids if cand is None else np.intersect1d(cand, ids, assume_unique=True)
        if not dead:
            for w in sorted(set(edge), key=lambda w: -len(w[0])):
                vs_ = [t for t, _ in P["variants"][w]] if len(w[0]) <= MAX_TERM else []
                if w in P["too_many"]:
                    continue
                present = [got[t][1] for t in vs_ if t in got]
                if not present:
                    dead = True
                    break
                u = np.unique(np.concatenate([*present, got[LONG][1]] if LONG in got else present))
                if len(u) > POSTING_SHARE * size:
                    continue
                if cand is None or len(vs_) <= 400:
                    cand = u if cand is None else np.intersect1d(cand, u, assume_unique=True)
        if dead or (cand is not None and not len(cand)):
            res[qid] = {"words": [0, 0], **{str(m): [0, 0] for m in MS}}
            continue
        bw = np.arange(nb) if cand is None else _blocks(cand, starts)
        out: dict[str, Any] = {"words": [len(bw), int(bbytes[bw].sum())]}
        # ---- pair step per threshold
        pairs = list(dict.fromkeys(zip(order, seps, order[1:], strict=False))) if len(order) >= 2 else []
        keys_by_pair = []
        for x, sep, y in pairs:
            fx = [t for t, _ in P["variants"][x]] if len(x[0]) <= MAX_TERM else [LONG]
            fy = [t for t, _ in P["variants"][y]] if len(y[0]) <= MAX_TERM else [LONG]
            if len(x[0]) > MAX_TERM:
                x = (LONG, False, False)
            if len(y[0]) > MAX_TERM:
                y = (LONG, False, False)
            if x in P["too_many"] or y in P["too_many"]:
                keys_by_pair.append(None)
                continue
            n_of = P["n_of"]
            cfx = [t for t in fx if t == LONG or n_of.get(t, 0) >= MS[0]]
            cfy = [t for t in fy if t == LONG or n_of.get(t, 0) >= MS[0]]
            if len(cfx) * len(cfy) > PAIR_KEYS:
                keys_by_pair.append(None)
                continue
            keys_by_pair.append((x, y, fx, fy, sep, cfx, cfy))
        allk = sorted({pair(a_, kp[4], b_) for kp in keys_by_pair if kp for a_ in kp[5] for b_ in kp[6]})  # fmt: skip
        pb: dict[str, Any] = {}
        if allk:
            con.register("ks", __import__("pyarrow").table({"k": allk[:400000]}))
            for t, ids in con.execute(
                f"SELECT term, ids FROM read_parquet('{d}/pairs.parquet') WHERE term IN (SELECT k FROM ks)"
            ).fetchall():
                pb[t] = np.asarray(ids, np.int64)
        n_of = P["n_of"]
        for m in MS:
            allowed = bw
            used = 0
            for kp in keys_by_pair:
                if kp is None:
                    continue
                x, y, fx, fy, sep, _cfx, _cfy = kp
                ok = bool(fx and fy)
                for w, vs_ in ((x, fx), (y, fy)):
                    if not (w[1] or w[2]) and n_of.get(vs_[0], 0) < m and vs_[0] != LONG:
                        ok = False  # a closed rare word: the word index does it
                if not ok:
                    continue
                cx = [t for t in fx if t == LONG or n_of.get(t, 0) >= m]
                cy = [t for t in fy if t == LONG or n_of.get(t, 0) >= m]
                scx, scy = set(cx), set(cy)
                rare_ids = [_blocks(got[t][1], starts) for t in fx if t not in scx and t in got]  # strings -> blocks
                rare_ids += [_blocks(got[t][1], starts) for t in fy if t not in scy and t in got]
                parts = [pb[k] for a_ in cx for b_ in cy if (k := pair(a_, sep, b_)) in pb]
                parts += rare_ids
                allowed = np.intersect1d(allowed, np.unique(np.concatenate(parts)) if parts else np.empty(0, np.int64))
                used += 1
            out[str(m)] = [len(allowed), int(bbytes[allowed].sum()) if len(allowed) else 0, used]
        res[qid] = out
    return res


def sizes(a: dict[str, Any]) -> dict[str, Any]:
    """Size of one shard's pair file when only pairs of words with n >= M are kept (same Parquet settings)."""
    import pyarrow.parquet as pq

    d = Path(a["dir"])
    con = _con(a["mem"], a["threads"])
    con.execute(f"CREATE TABLE cn AS SELECT reverse(term) AS w, n FROM read_parquet('{VOCAB}') WHERE n >= 1000")
    con.execute(f"INSERT INTO cn VALUES ('{LONG}', 1000000000000)")
    nb = pq.ParquetFile(d / "strings.parquet").metadata.num_row_groups
    out = {"blocks": nb, "full_bytes": (d / "pairs.parquet").stat().st_size}
    for m in MS:
        tmp = Path(a["tmp"]) / f"{d.name}-{m}.parquet"
        con.execute(f"CREATE OR REPLACE TABLE ok AS SELECT w FROM cn WHERE n >= {m}")
        con.execute(f"""COPY (SELECT * FROM read_parquet('{d}/pairs.parquet')
                              WHERE split_part(term, chr({ord(SEP)}), 1) IN (SELECT w FROM ok)
                                AND split_part(term, chr({ord(SEP)}), 3) IN (SELECT w FROM ok))
                        TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, PARQUET_VERSION v2, ROW_GROUP_SIZE 20000)""")
        r = con.execute(f"""SELECT count(*), coalesce(sum(n), 0), coalesce(sum(least(2 * n, ceil({nb} / 8.0))), 0)
                            FROM read_parquet('{tmp}')""").fetchall()[0]
        out[str(m)] = {"bytes": tmp.stat().st_size, "terms": int(r[0]), "postings": int(r[1]), "bitmap_raw": int(r[2])}
        tmp.unlink()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--size-shards", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lim = guarded.Limits(budget=8 * GB, min_free=8 * GB, workers=a.workers)
    done = [json.loads(x)["shard"] for x in (STORE / "pairs-shards.jsonl").read_text().splitlines()]
    if a.limit:
        done = done[: a.limit]
    pf = a.out / "prep.pkl"
    if not pf.exists():
        (r,) = guarded.run(prep, [guarded.Job("prep", {"mem": 4.0, "threads": 4, "out": str(pf)}, int(6 * GB))], lim)
        assert r.status == "ok", (r.status, str(r.value)[:300])
        print("prep", r.value, round(r.peak / GB, 1), flush=True)
    sj = [guarded.Job(f"{s:05d}", {"dir": str(STORE / "shards" / f"{s:05d}"), "prep": str(pf), "mem": 2.0,
                                  "threads": 2}, int(3.5 * GB)) for s in done]  # fmt: skip
    results: dict[str, Any] = {}
    peak = 0
    for k, r in enumerate(guarded.run(shard, sj, lim), 1):
        assert r.status == "ok", (r.id, r.status, str(r.value)[:300])
        results[r.id] = r.value
        peak = max(peak, r.peak)
        if k % 20 == 0:
            print(f"shards {k}/{len(sj)} peak {peak / GB:.1f} GB", flush=True)
    (a.out / "shards.json").write_text(json.dumps(results))
    pick = done[:: max(1, len(done) // a.size_shards)][: a.size_shards]
    (a.out / "tmp").mkdir(exist_ok=True)
    zj = [guarded.Job(f"{s:05d}", {"dir": str(STORE / "shards" / f"{s:05d}"), "tmp": str(a.out / "tmp"), "mem": 5.0,
                                  "threads": 2}, int(7 * GB)) for s in pick]  # fmt: skip
    sz = {}
    if (a.out / "sizes.json").exists():
        zj = []  # the sizes do not depend on the reader model
        sz = json.loads((a.out / "sizes.json").read_text())
    for r in guarded.run(sizes, zj, guarded.Limits(budget=8 * GB, min_free=8 * GB, workers=1)):
        assert r.status == "ok", (r.id, r.status, str(r.value)[:300])
        sz[r.id] = r.value
    if sz:
        (a.out / "sizes.json").write_text(json.dumps(sz))
    print("done", len(results), len(sz), flush=True)
