"""Layout sensitivity of the B1 baseline: is B1 a strawman?

Sweeps Parquet layout knobs that an operator could set without changing schema, sort order,
codec, partitioning or SQL (row-group size, page index, bloom filters on trace_id/span_id).
Each variant is ingested from the locked corpus and measured on the deterministic metrics only
(footprint, bytes read, read calls, files opened per query class, accounting mode), with oracle
parity on every instance. Deterministic metrics need no repetitions: the harness's determinism
gate covers them.

B1' (the tuned baseline) is chosen by a rule fixed here, before looking at results:
among variants that pass parity and keep the footprint within FOOTPRINT_GUARDRAIL of B1, minimise
the geometric mean over POINT_CLASSES of p50 bytes read; ties go to the smaller footprint.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import paths, workload
from trace_db.bench.adapters import get_adapter

GRID_RG_MIB = (128, 32, 8, 2)
GRID_PI_BLOOM = ((0, 0), (1, 0), (0, 256), (1, 256))
POINT_CLASSES = ("Q1_trace_open", "Q2_call_input", "Q5_retry_chain", "Q7_reconstruct")
FOOTPRINT_GUARDRAIL = 1.25


def variants() -> list[str]:
    return [f"rg={rg},pi={pi},bloom={bl}" for rg in GRID_RG_MIB for pi, bl in GRID_PI_BLOOM]


def _p50(xs: list[float]) -> float:
    s = sorted(xs)
    return s[(len(s) - 1) // 2] if s else float("nan")


def measure(adapter_name: str, tier: str) -> dict[str, Any]:
    a = get_adapter(adapter_name)
    ingest = a.ingest(tier)
    queries, expected = workload.load(tier)
    io: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    bad = 0
    for q in queries:
        conn = a.connect(tier, "accounting", 1)
        raw = conn.run(q)
        for k, v in (conn.io() or {}).items():
            io[q["class"]][k].append(v)
        conn.close()
        bad += workload.digest(workload.normalize(q["class"], raw)) != expected[q["qid"]]["digest"]
    return {
        "adapter": adapter_name,
        "layout": a.settings()["parquet"],
        "row_groups": ingest.get("row_groups"),
        "files": ingest.get("files"),
        "footprint_bytes": a.footprint(tier)["total_bytes"],
        "parity_mismatches": bad,
        "p50": {c: {k: _p50(v) for k, v in m.items()} for c, m in io.items()},
    }


def choose(rows: list[dict[str, Any]], base: dict[str, Any]) -> dict[str, Any] | None:
    def score(r: dict[str, Any]) -> float:
        xs = [max(1.0, r["p50"][c]["bytes_read"]) for c in POINT_CLASSES if c in r["p50"]]
        return math.exp(sum(math.log(x) for x in xs) / len(xs))

    ok = [r for r in rows if r["parity_mismatches"] == 0
          and r["footprint_bytes"] <= FOOTPRINT_GUARDRAIL * base["footprint_bytes"]]  # fmt: skip
    for r in rows:
        r["point_bytes_geomean"] = round(score(r))
    return min(ok, key=lambda r: (score(r), r["footprint_bytes"]), default=None)


def run(tier: str, specs: list[str] | None = None) -> Path:
    specs = specs or variants()
    rows = []
    for spec in specs:
        name = f"parquet_spans@{spec}"
        print(f"[sensitivity] {name} ...")
        rows.append(measure(name, tier))
    base = next(r for r in rows if r["layout"]["row_group_target_uncompressed_payload_bytes"] == 128 * 1024 * 1024
                and not r["layout"]["page_index"] and not r["layout"]["bloom_filters"])  # fmt: skip
    best = choose(rows, base)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = paths.RUNS / tier / "sensitivity" / f"{stamp}_{paths.EXPERIMENT}"
    out.mkdir(parents=True)
    result = {
        "schema": "trace-bench/sensitivity/v1",
        "tier": tier,
        "rule": {
            "point_classes": POINT_CLASSES,
            "footprint_guardrail": FOOTPRINT_GUARDRAIL,
            "objective": "min geometric mean of p50 bytes_read over point classes",
        },  # fmt: skip
        "baseline": base["adapter"],
        "chosen": best["adapter"] if best else None,
        "variants": rows,
    }
    (out / "sensitivity.json").write_text(json.dumps(result, indent=1))
    latest = paths.RUNS / tier / "sensitivity" / f"latest_{paths.EXPERIMENT}"
    latest.unlink(missing_ok=True)
    latest.symlink_to(out.name)
    for r in rows:
        q1 = r["p50"].get("Q1_trace_open", {}).get("bytes_read", 0)
        print(
            f"{r['adapter']:45s} {r['footprint_bytes'] / 1e6:7.1f} MB  geomean {r['point_bytes_geomean']:>10,}  "
            f"Q1 {q1:>10,.0f}  parity_bad {r['parity_mismatches']}"
        )
    print(f"chosen B1' = {result['chosen']}\nwrote {out}")
    return out
