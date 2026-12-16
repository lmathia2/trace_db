import json, glob, collections
ids = json.load(open("screen_out/phrases_ids.json"))
rows = [json.load(open(f)) for f in sorted(glob.glob("screen_out/shard_*.json"))]
SB, WB = 55.0, 32.0  # GB strings, words (du) full store
sb = sum(r["strings_bytes"] for r in rows) / 1e9; wb = sum(r["words_bytes"] for r in rows) / 1e9
print("shards", len(rows), "sample strings GB %.2f words GB %.2f" % (sb, wb))
out = {"shards": len(rows), "k": {}}
for k in ("3", "4", "5"):
    b = sum(r["k"][k]["bytes"] for r in rows) / 1e9
    post = sum(r["k"][k]["postings"] for r in rows); lp = sum(r["k"][k]["listed_postings"] for r in rows)
    over = {c: sum(r["k"][k]["mass_over"][c] for r in rows) / lp for c in ("100", "1000", "10000", "100000")}
    est_s, est_w = b * 1242 / len(rows), b / wb * 29.0  # vs merged word index 29 GB from words 32 GB
    print(f"K={k}: sample {b:.2f} GB -> x1242/n {est_s:.1f} GB, by words ratio {b/wb:.2f} -> {b/wb*32:.1f} GB; listed share {lp/post:.3f}; mass in keys >c/shard {over}")
    agg = collections.defaultdict(lambda: collections.Counter())
    for r in rows:
        for (qid, f), q in zip(ids, r["k"][k]["queries"]):
            a = agg[(qid, f)]
            a["usable"] = max(a["usable"], q.get("usable", 0))
            if q.get("usable"):
                a["shards"] += 1
                a["all"] += bool(q["all"])
                a["cand"] += q["cand"] or 0; a["cand_rgs"] += q["cand_rgs"] or 0
                a["truth"] += q["truth"]; a["truth_rgs"] += q["truth_rgs"]
                a["bad"] += (not q["superset"]); a["postings"] += q["postings"]
                a["rgs"] += r["rgs"]
    out["k"][k] = {"est_gb": round(est_s, 1), "queries": {f"{q}.{f}": dict(v) for (q, f), v in agg.items()}}
    for (q, f), v in sorted(agg.items()):
        if v["usable"]:
            print(f"   {q}.{f:8s} keys {v['usable']:2d} all-shards {v['all']:2d} cand {v['cand']:8d} truth {v['truth']:7d} cand_rgs {v['cand_rgs']:6d} truth_rgs {v['truth_rgs']:6d} of {v['rgs']:6d} bad {v['bad']} postings {v['postings']}")
json.dump(out, open("screen_summary.json", "w"), indent=1)
