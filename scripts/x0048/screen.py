"""X0048 screen (sample shards): size of word-pair (adjacent word) postings at string granularity, keyed by the
boundary of the two words (the last K letters of the first, the first K of the second, a mark for a shorter word),
and how far they cut the candidates of the text queries. Counts and sizes only; never prints text or queries."""
import json, os, sys, time
import numpy as np

ROOT = "/Users/mathiasl/src/trace_db/data/stores/v3-full/parquet_unnested/batches/00000"
OUT = "/Users/mathiasl/src/trace_db/runs/pilots/x0048/screen_out"
KS = (3, 4, 5)
SHARE = 0.2
GB = 1 << 30


def tail(w, k):
    return w[-k:] if len(w) >= k else "^" + w


def head(w, k):
    return w[:k] if len(w) >= k else w + "$"


def pair_keys(phrase, k):
    """Keys every string holding the phrase must have (exact superset rule), or [] if none is usable."""
    from trace_db.bench.adapters.parquet_indexed import needles
    ws = needles(phrase)
    out = []
    for (u, ub, _ua), (v, _vb, va) in zip(ws, ws[1:]):
        if ub and len(u) < k:  # first word may end a longer word: its last k letters must be known
            continue
        if va and len(v) < k:
            continue
        out.append(tail(u, k) + " " + head(v, k))
    return sorted(set(out))


def phrases():
    from trace_db.bench import suite
    from trace_db.bench.adapters.parquet_indexed import literals
    out = []
    for q in suite.queries():
        p = q["params"]
        for f in ("phrase", "text", "a", "b", "without"):
            if q["class"] in ("Q4_text_search", "Q8_exact", "Q10_sequence", "Q13_conjunction") and isinstance(p.get(f), str) \
                    and (f != "text" or p.get("variant") == "needle") and (q["class"] != "Q10_sequence" or p.get("variant") == "text_then"):
                out.append((q["qid"], f, p[f]))
        if q["class"] == "Q16_pattern":
            lits = literals(p["pattern"])
            if lits:
                out.append((q["qid"], "regex", max(lits, key=len)))
    return out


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
    t0 = time.time()
    con.execute(f"""CREATE TABLE p AS SELECT DISTINCT text, x AS k FROM (
        SELECT text, unnest(list_transform(range(1, len(l)), lambda i:
            (CASE WHEN length(l[i]) >= 5 THEN right(l[i], 5) ELSE '^' || l[i] END) || ' ' ||
            (CASE WHEN length(l[i + 1]) >= 5 THEN left(l[i + 1], 5) ELSE l[i + 1] || '$' END))) AS x
        FROM (SELECT text, regexp_extract_all(replace(lower(t), 'ſ', 's'), '[a-z0-9_]+') AS l
              FROM read_parquet('{path}') WHERE text < {searched}) WHERE len(l) > 1)""")
    res = {"shard": s, "searched": searched, "rgs": md.num_row_groups, "strings_bytes": os.path.getsize(path),
           "words_bytes": os.path.getsize(f"{ROOT}/shards/{s:05d}/words.parquet"), "build_s": None, "k": {}}
    phr = a["phrases"]
    truth = {}
    for i, (_q, _f, ph) in enumerate(phr):
        truth[i] = np.array([r[0] for r in con.execute(
            f"SELECT text FROM read_parquet('{path}') WHERE text < {searched} AND contains(t, $1)", [ph]).fetchall()], np.int64)
    for k in KS:
        con.execute(f"""CREATE OR REPLACE TABLE g AS SELECT key, count(*)::INTEGER AS n, list(text ORDER BY text) AS ids FROM (
            SELECT DISTINCT text, right(split_part(k, ' ', 1), {k}) || ' ' || left(split_part(k, ' ', 2), {k}) AS key FROM p)
            GROUP BY 1 ORDER BY 1""")
        t = con.execute("SELECT key, n, CASE WHEN n > $1 THEN NULL ELSE ids END AS ids FROM g", [SHARE * searched]).to_arrow_table()
        if hasattr(t, "read_all"):
            t = t.read_all()
        schema = pa.schema([("key", pa.string()), ("n", pa.int32()), ("ids", pa.list_(pa.int32()))])
        t = t.cast(schema)
        f = f"{OUT}/tmp_{s}_{k}.parquet"
        pq.write_table(t, f, compression="zstd", use_dictionary=["key"],
                       column_encoding={"n": "DELTA_BINARY_PACKED", "ids.list.element": "DELTA_BINARY_PACKED"})
        size = os.path.getsize(f)
        os.unlink(f)
        n = t.column("n").to_numpy()
        listed = ~np.asarray(t.column("ids").is_null())
        # posting mass by key count in this shard (for a global cap estimate)
        hist = {}
        for c in (100, 1000, 10000, 100000):
            hist[c] = int(n[(n > c) & listed].sum())
        kd = {}
        keys = t.column("key").to_pylist()
        at = {kk: i for i, kk in enumerate(keys)}
        idsc = t.column("ids")
        q = []
        for i, (_qid, _f, ph) in enumerate(phr):
            pk = pair_keys(ph, k)
            if not pk:
                q.append({"usable": 0}); continue
            cand = None; absent = False; read_post = 0
            for kk in pk:
                j = at.get(kk)
                if j is None:
                    absent = True; break
                v = idsc[j].as_py()
                if v is None:
                    continue  # too common in this shard: no list
                read_post += len(v)
                v = np.array(v, np.int64)
                cand = v if cand is None else np.intersect1d(cand, v)
            if absent:
                cand = np.empty(0, np.int64)
            tr = truth[i]
            ok = cand is None or bool(np.isin(tr, cand).all())
            q.append({"usable": len(pk), "all": cand is None, "cand": None if cand is None else int(len(cand)),
                      "cand_rgs": None if cand is None else int(len(np.unique(np.searchsorted(ends, cand, side="right")))),
                      "truth": int(len(tr)), "truth_rgs": int(len(np.unique(np.searchsorted(ends, tr, side="right")))),
                      "superset": ok, "postings": read_post})
        res["k"][k] = {"bytes": size, "keys": int(len(n)), "postings": int(n.sum()), "listed_postings": int(n[listed].sum()),
                       "mass_over": hist, "queries": q}
    res["build_s"] = round(time.time() - t0, 1)
    con.close()
    return res


if __name__ == "__main__":
    from trace_db.bench import guarded
    import pyarrow.parquet as pq
    os.makedirs(OUT, exist_ok=True)
    nsamp = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    sizes = pq.read_table(f"{ROOT}/sizes.parquet").to_pydict()
    searched = dict(zip(sizes["shard"], sizes["searched"]))
    total = len(searched)
    pick = [int(i * total / nsamp) for i in range(nsamp)]
    phr = phrases()
    json.dump([[q, f] for q, f, _ in phr], open(f"{OUT}/phrases_ids.json", "w"))
    done = {int(x.split("_")[1].split(".")[0]) for x in os.listdir(OUT) if x.startswith("shard_")}
    jobs = [guarded.Job(f"s{s}", {"shard": s, "searched": int(searched[s]), "phrases": phr}, int(4 * GB))
            for s in pick if s not in done]
    for r in guarded.run(job, jobs, guarded.Limits(budget=int(13 * GB), min_free=8 * GB, workers=3)):
        if r.status != "ok":
            print(r.id, r.status, str(r.value)[-400:], flush=True); continue
        json.dump(r.value, open(f"{OUT}/shard_{r.value['shard']}.json", "w"))
        print(r.id, "ok", round(r.peak / GB, 2), r.value["build_s"], flush=True)
