import json, glob, collections
ids = json.load(open("screen2_out/phrases_ids.json"))
rows = [json.load(open(f)) for f in sorted(glob.glob("screen2_out/shard_*.json"))]
wb = sum(r["words_bytes"] for r in rows) / 1e9
FOCUS = {"Q8-002.text", "Q4-004.phrase", "Q4-000.phrase", "Q13-003.b", "Q8-003.text", "Q8-001.text", "Q8-000.text"}
out = {"shards": len(rows), "v": {}}
print("shards", len(rows))
for v in rows[0]["v"]:
    b = sum(r["v"][v]["bytes"] for r in rows) / 1e9
    est = b * 1242 / len(rows)
    agg = collections.defaultdict(collections.Counter)
    for r in rows:
        for (q, f), x in zip(ids, r["v"][v]["q"]):
            if x is None:
                continue
            a = agg[f"{q}.{f}"]; a["shards"] += 1
            if x[0] is None: a["all"] += 1
            else: a["cand"] += x[0]; a["cand_rgs"] += x[1]
            a["truth"] += x[2]; a["truth_rgs"] += x[3]; a["bad"] += (not x[4]); a["post"] += x[5]; a["rgs"] += r["rgs"]
    out["v"][v] = {"est_gb": round(est, 1), "q": {k: dict(c) for k, c in agg.items()}}
    print(f"{v:14s} est {est:5.1f} GB (x1242/n)  " + "  ".join(
        f"{k.split('.')[0]}: c{c['cand']}/t{c['truth']} rg{c['cand_rgs']}/{c['truth_rgs']} all{c['all']} bad{c['bad']}" for k, c in sorted(agg.items()) if k in FOCUS))
json.dump(out, open("screen2_summary.json", "w"), indent=1)
