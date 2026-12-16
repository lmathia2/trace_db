"""X0048 screen 2: pair postings capped per shard. A key held by more than T strings of a shard keeps either no list
(variant drop) or a list of 512-string blocks (variant hybrid). Sizes and candidate cuts on the sample; counts only."""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from screen import ROOT, SHARE, GB, pair_keys, phrases

OUT = "/Users/mathiasl/src/trace_db/runs/pilots/x0048/screen2_out"
KS, TS, BLOCK = (3, 4), (16, 64, 256), 9


def job(a):
    os.nice(10)
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq
    s, searched = a["shard"], a["searched"]
    path = f"{ROOT}/shards/{s:05d}/strings.parquet"
    md = pq.ParquetFile(path).metadata
    ends = np.cumsum([md.row_group(i).num_rows for i in range(md.num_row_groups)])
    con = duckdb.connect(config={"memory_limit": "3GB", "threads": 4})
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"""CREATE TABLE p AS SELECT DISTINCT text, x AS k FROM (
        SELECT text, unnest(list_transform(range(1, len(l)), lambda i:
            (CASE WHEN length(l[i]) >= 5 THEN right(l[i], 5) ELSE '^' || l[i] END) || ' ' ||
            (CASE WHEN length(l[i + 1]) >= 5 THEN left(l[i + 1], 5) ELSE l[i + 1] || '$' END))) AS x
        FROM (SELECT text, regexp_extract_all(replace(lower(t), 'ſ', 's'), '[a-z0-9_]+') AS l
              FROM read_parquet('{path}') WHERE text < {searched}) WHERE len(l) > 1)""")
    phr = a["phrases"]
    truth = {i: np.array([r[0] for r in con.execute(
        f"SELECT text FROM read_parquet('{path}') WHERE text < {searched} AND contains(t, $1)", [ph]).fetchall()], np.int64)
        for i, (_q, _f, ph) in enumerate(phr)}
    res = {"shard": s, "searched": searched, "rgs": md.num_row_groups, "words_bytes": os.path.getsize(f"{ROOT}/shards/{s:05d}/words.parquet"), "v": {}}
    schema = pa.schema([("key", pa.string()), ("n", pa.int32()), ("ids", pa.list_(pa.int32())), ("blocks", pa.list_(pa.int32()))])
    for k in KS:
        con.execute(f"""CREATE OR REPLACE TABLE g AS SELECT key, count(*)::INTEGER AS n, list(text ORDER BY text) AS ids,
            list(DISTINCT (text >> {BLOCK})::INTEGER ORDER BY (text >> {BLOCK})::INTEGER) AS blocks FROM (
            SELECT DISTINCT text, right(split_part(k, ' ', 1), {k}) || ' ' || left(split_part(k, ' ', 2), {k}) AS key FROM p)
            GROUP BY 1 ORDER BY 1""")
        for T in TS:
            for var in ("drop", "hybrid"):
                t = con.execute(f"""SELECT key, n, CASE WHEN n > {T} THEN NULL ELSE ids END AS ids,
                    CASE WHEN n > {T} AND n <= $1 AND '{var}' = 'hybrid' THEN blocks ELSE NULL END AS blocks FROM g""",
                    [SHARE * searched]).to_arrow_table().cast(schema)
                f = f"{OUT}/tmp_{s}.parquet"
                pq.write_table(t, f, compression="zstd", use_dictionary=["key"],
                               column_encoding={"n": "DELTA_BINARY_PACKED", "ids.list.element": "DELTA_BINARY_PACKED",
                                                "blocks.list.element": "DELTA_BINARY_PACKED"})
                size = os.path.getsize(f); os.unlink(f)
                at = {kk: i for i, kk in enumerate(t.column("key").to_pylist())}
                idc, blc = t.column("ids"), t.column("blocks")
                qs = []
                for i, (_q, _f, ph) in enumerate(phr):
                    pk = pair_keys(ph, k)
                    if not pk:
                        qs.append(None); continue
                    S = B = None; zero = False; post = 0
                    for kk in pk:
                        j = at.get(kk)
                        if j is None:
                            zero = True; break
                        v = idc[j].as_py()
                        if v is not None:
                            v = np.array(v, np.int64); post += len(v)
                            S = v if S is None else np.intersect1d(S, v)
                            continue
                        b = blc[j].as_py()
                        if b is not None:
                            b = np.array(b, np.int64); post += len(b)
                            B = b if B is None else np.intersect1d(B, b)
                    if zero:
                        cand = np.empty(0, np.int64)
                    elif S is not None:
                        cand = S if B is None else S[np.isin(S >> BLOCK, B)]
                    elif B is not None:
                        cand = (B[:, None] * 512 + np.arange(512)[None, :]).ravel()
                        cand = cand[cand < searched]
                    else:
                        cand = None
                    tr = truth[i]
                    qs.append([None if cand is None else int(len(cand)),
                               None if cand is None else int(len(np.unique(np.searchsorted(ends, cand, side="right")))),
                               int(len(tr)), int(len(np.unique(np.searchsorted(ends, tr, side="right")))),
                               bool(cand is None or np.isin(tr, cand).all()), post])
                res["v"][f"{k}/{T}/{var}"] = {"bytes": size, "q": qs}
    con.close()
    return res


if __name__ == "__main__":
    from trace_db.bench import guarded
    import pyarrow.parquet as pq
    os.makedirs(OUT, exist_ok=True)
    nsamp = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    sizes = pq.read_table(f"{ROOT}/sizes.parquet").to_pydict()
    searched = dict(zip(sizes["shard"], sizes["searched"]))
    pick = [int(i * len(searched) / nsamp) for i in range(nsamp)]
    phr = phrases()
    json.dump([[q, f] for q, f, _ in phr], open(f"{OUT}/phrases_ids.json", "w"))
    done = {int(x.split("_")[1].split(".")[0]) for x in os.listdir(OUT) if x.startswith("shard_")}
    jobs = [guarded.Job(f"s{s}", {"shard": s, "searched": int(searched[s]), "phrases": phr}, int(4 * GB)) for s in pick if s not in done]
    for r in guarded.run(job, jobs, guarded.Limits(budget=int(13 * GB), min_free=8 * GB, workers=3)):
        if r.status != "ok":
            print(r.id, r.status, str(r.value)[-400:], flush=True); continue
        json.dump(r.value, open(f"{OUT}/shard_{r.value['shard']}.json", "w"))
        print(r.id, "ok", round(r.peak / GB, 2), flush=True)
