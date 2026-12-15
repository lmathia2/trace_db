"""Aggregate ``pairs_gate`` output into the X0008 numbers (counts and sizes only)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

MS = ["1000", "3000", "10000", "30000", "100000", "300000", "1000000"]
SHARDS_TOTAL = 1242

if __name__ == "__main__":
    d = Path(sys.argv[1])
    sh = json.loads((d / "shards.json").read_text())
    sz = json.loads((d / "sizes.json").read_text())
    qids = sorted({q for v in sh.values() for q in v if q[0] == "Q"})
    out: dict = {"shards_measured": len(sh), "blocks_total": sum(v["blocks_total"] for v in sh.values()),
                 "strings_gb_total": sum(v["bytes_total"] for v in sh.values()) / 1e9, "queries": {}}  # fmt: skip
    for q in qids:
        w = [sum(v[q]["words"][i] for v in sh.values()) for i in (0, 1)]
        row = {"words_only": {"blocks": w[0], "gb": round(w[1] / 1e9, 3)}}
        for m in MS:
            b = sum(v[q][m][0] for v in sh.values())
            g = sum(v[q][m][1] for v in sh.values())
            row[m] = {"blocks": b, "gb": round(g / 1e9, 3), "vs_words": round(b / w[0], 4) if w[0] else None}
        out["queries"][q] = row
    n = len(sz)
    base = sum(v[MS[0]]["bytes"] for v in sz.values())
    size = {}
    for m in MS:
        by = sum(v[m]["bytes"] for v in sz.values())
        bm = sum(v[m]["bitmap_raw"] for v in sz.values())
        size[m] = {"bytes_per_shard_mb": round(by / n / 1e6, 2), "projected_gb": round(by / n * SHARDS_TOTAL / 1e9, 2),
                   "terms_per_shard_m": round(sum(v[m]["terms"] for v in sz.values()) / n / 1e6, 2),
                   "bitmap_raw_projected_gb": round(bm / n * SHARDS_TOTAL / 1e9, 2),
                   "share_of_min_n_1000": round(by / base, 3)}  # fmt: skip
    out["size"] = {"shards_sampled": n, "by_min_n": size}
    (d / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["size"]["by_min_n"]))
    for q, r in out["queries"].items():
        print(q, r["words_only"], {m: (r[m]["blocks"], r[m]["gb"]) for m in MS})
