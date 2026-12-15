"""Go/no-go size gate of X0007: estimate termgrams size from a sample of vocabulary parts (guarded, no full build).

1. Build ``--sample`` parts evenly spaced over the vocabulary (blocks + per-part gram lists) in a new folder.
2. Merge the first built parts of the local partial build (hard-linked copies, nothing modified) to measure the
   ratio merged grams.bin / sum of the part lists.
Prints sizes only."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from trace_db.bench import guarded, termgrams
from trace_db.bench.memory import GB


def _merge_ratio(a: dict[str, Any]) -> dict[str, Any]:
    src, out = Path(a["src"]), Path(a["out"])
    (out / "parts").mkdir(parents=True)
    parts = sorted(src.glob("parts/*.npz"))
    k = len(parts)
    for i, p in enumerate(parts):  # the built parts are not contiguous; the ratio does not depend on their order
        for ext in (".npz", ".grams", ".firsts.json"):
            os.link(p.with_name(p.stem + ext), out / "parts" / f"{i:04d}{ext}")
    raw = sum(f.stat().st_size for f in (out / "parts").glob("*.grams"))
    r = termgrams._assemble({"out": str(out), "parts": k})
    return {"parts": k, "part_lists_bytes": raw, "merged_grams_bytes": r["grams_bytes"], "grams": r["grams"],
            "directory_bytes": (out / "grams.parquet").stat().st_size + (out / "blocks.parquet").stat().st_size}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=Path, required=True)
    ap.add_argument("--built", type=Path, required=True, help="existing partial termgrams dir (read only)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sample", type=int, default=13)
    a = ap.parse_args()
    md = pq.ParquetFile(a.vocab).metadata
    block, gpp = termgrams.BLOCK, termgrams.GROUPS_PER_PART
    counts = [(md.row_group(g).num_rows + block - 1) // block for g in range(md.num_row_groups)]
    parts, first = [], 0
    for p, g0 in enumerate(range(0, md.num_row_groups, gpp)):
        gs = list(range(g0, min(md.num_row_groups, g0 + gpp)))
        parts.append({"part": p, "groups": gs, "first_block": first, "blocks": sum(counts[g] for g in gs),
                      "rows": sum(md.row_group(g).num_rows for g in gs)})  # fmt: skip
        first += parts[-1]["blocks"]
    step = len(parts) / a.sample
    pick = [parts[int(i * step + step / 2)] for i in range(a.sample)]
    a.out.mkdir(parents=True, exist_ok=True)
    resume = (a.out / "sample" / "parts").exists()  # the sample was built by an earlier run; only merge again
    (a.out / "sample" / "blocks").mkdir(parents=True, exist_ok=True)
    (a.out / "sample" / "parts").mkdir(exist_ok=True)
    jobs = [guarded.Job(f"s{p['part']:04d}", {**p, "vocab": str(a.vocab), "out": str(a.out / "sample"),
                                               "block": block, "n": termgrams.N}, int(0.6 * GB + p["rows"] * 700))
            for p in pick]  # fmt: skip
    res = []
    for r in guarded.run(termgrams._part, [] if resume else jobs, guarded.Limits(budget=8 * GB, min_free=8 * GB, workers=2)):
        assert r.status == "ok", (r.id, r.status, str(r.value)[:200])
        res.append({**r.value, "peak_gb": round(r.peak / GB, 2), "seconds": round(r.seconds, 1)})
    rows = sum(p["rows"] for p in pick)
    sample = {"parts_total": len(parts), "parts_sampled": len(pick), "rows_sampled": rows, "rows_total": md.num_rows,
              "grams_bytes_unmerged": sum(
                  f.stat().st_size for f in (a.out / "sample" / "parts").glob("*.grams")),
              "block_files_bytes": sum(f.stat().st_size for f in (a.out / "sample" / "blocks").iterdir()),
              "per_part": res}  # fmt: skip
    import shutil

    shutil.rmtree(a.out / "merge", ignore_errors=True)
    (r,) = guarded.run(_merge_ratio, [guarded.Job("merge", {"src": str(a.built), "out": str(a.out / "merge")}, 4 * GB)],
                       guarded.Limits(budget=8 * GB, min_free=8 * GB, workers=1))  # fmt: skip
    assert r.status == "ok", (r.status, str(r.value)[:300])
    (a.out / "gate.json").write_text(json.dumps({"sample": sample, "merge": r.value, "peak_gb": round(r.peak / GB, 2)}))
    print(json.dumps({"sample": {k: v for k, v in sample.items() if k != "per_part"}, "merge": r.value,
                      "merge_peak_gb": round(r.peak / GB, 2)}))  # fmt: skip
