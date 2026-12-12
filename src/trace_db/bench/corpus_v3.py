"""Corpus v3 tiers: deterministic samples of the deduplicated v3 pool, in the standard tier layout.

Eligible: pooled traces that round-trip exactly (``rt_ok``), have at least one model call, and
are the canonical member of their duplicate cluster (``dedup/clusters.parquet``).

Strata by input provenance, the property the store's design hinges on:

- ``observed``: every model call's full input was logged (HAL, Exgentic);
- ``session``: session logs that keep each message once (inputs reconstructed);
- ``trajectory``: step/message lists (inputs reconstructed);
- ``sizes_only``: token and timing accounting without text (TraceLab).

Allocation is max-min fair (water-filling) at two levels: the tier total is split equally
across strata, and each stratum's share equally across its source repos; a stratum or repo
with fewer eligible traces than its share gives the rest to the others. Within a repo, traces
are taken in ``sha256(seed:trace_id)`` order. ``v3-full`` is not copied: it is the pool itself
with the canonical labels (``pool_full_manifest`` lists it).

The tier layout and manifest schema are the same as ``corpus.build`` (day files of one zstd
frame per trace; frames are copied byte for byte from the pool), with per-trace provenance:
repo, path, unit, format, stratum, harness, and ``benchmark`` = source repo.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from trace_db.bench import paths
from trace_db.bench.pool import POOL

STRATUM = {"hal": "observed", "exgentic": "observed", "openinference": "observed", "session": "session",
           "trajectory": "trajectory", "tracelab": "sizes_only"}  # fmt: skip
TIERS_V3: dict[str, int] = {"v3-dev": 200, "v3-s10k": 10_000, "v3-s100k": 100_000}
FIELDS = ("trace_id", "repo", "path", "unit", "format", "harness", "n_spans", "calls", "calls_usage", "start_ns",
          "day", "canonical_bytes", "sha256", "file", "offset", "length")  # fmt: skip


def water_fill(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Max-min fair split of ``total`` over groups with capacities ``sizes`` (deterministic)."""
    alloc = dict.fromkeys(sizes, 0)
    left = min(total, sum(sizes.values()))
    open_ = sorted(k for k, n in sizes.items() if n > 0)
    while left > 0 and open_:
        share, extra = divmod(left, len(open_))
        nxt = []
        for i, k in enumerate(open_):
            want = share + (1 if i < extra else 0)
            take = min(want, sizes[k] - alloc[k])
            alloc[k] += take
            left -= take
            if alloc[k] < sizes[k]:
                nxt.append(k)
        if len(nxt) == len(open_) and share == 0 and extra == 0:
            break
        open_ = nxt
    return alloc


def eligible(pool: Path = POOL) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    clusters = pool / "dedup" / "clusters.parquet"
    if not clusters.exists():
        raise SystemExit("no dedup/clusters.parquet; run `trace-bench dedup` first")
    t = pq.read_table(clusters, columns=["trace_id", "canonical"]).to_pydict()
    canon = {tid for tid, c in zip(t["trace_id"], t["canonical"], strict=True) if c}
    out = []
    for p in sorted((pool / "index").glob("*.jsonl")):
        for x in p.read_text().splitlines():
            if not x:
                continue
            r = json.loads(x)
            if r["rt_ok"] and r["calls"] > 0 and r["trace_id"] in canon:
                e = {k: r[k] for k in FIELDS}
                e["stratum"] = STRATUM.get(r["format"], "other")
                out.append(e)
    return out


def select(rows: list[dict[str, Any]], total: int, seed: int = 0) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    def key(r: dict[str, Any]) -> str:
        return hashlib.sha256(f"{seed}:{r['trace_id']}".encode()).hexdigest()

    by: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["stratum"]][r["repo"]].append(r)
    s_alloc = water_fill({s: sum(len(v) for v in repos.values()) for s, repos in by.items()}, total)
    chosen: list[dict[str, Any]] = []
    repo_alloc: dict[str, dict[str, int]] = {}
    for s in sorted(by):
        ra = water_fill({rp: len(v) for rp, v in by[s].items()}, s_alloc[s])
        repo_alloc[s] = {k: v for k, v in sorted(ra.items()) if v}
        for rp in sorted(by[s]):
            chosen.extend(sorted(by[s][rp], key=key)[: ra[rp]])
    info = {
        "rule": "water-fill strata equally, then repos equally within a stratum; sha256(seed:trace_id) order",
        "eligible_by_stratum": {s: sum(len(v) for v in by[s].values()) for s in sorted(by)},
        "eligible_repos_by_stratum": {s: len(by[s]) for s in sorted(by)},
        "selected_by_stratum": dict(sorted(Counter(r["stratum"] for r in chosen).items())),
        "selected_by_repo": repo_alloc,
    }
    return chosen, info


def build(tier: str, seed: int = 0, pool: Path = POOL, out_dir: Path | None = None) -> Path:
    """Sample ``tier`` from the deduplicated pool into ``data/corpus/<tier>/``."""
    if tier not in TIERS_V3:
        raise SystemExit(f"unknown v3 tier {tier!r}; one of {sorted(TIERS_V3)}")
    chosen, info = select(eligible(pool), TIERS_V3[tier], seed)
    out_dir = out_dir or paths.corpus_dir(tier)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "otlp").mkdir(parents=True)
    traces = sorted(chosen, key=lambda r: (r["day"], r["trace_id"]))
    fh = None
    cur_day = None
    offset = 0
    src_fh: dict[str, Any] = {}
    try:
        for t in traces:
            if t["day"] != cur_day:
                if fh:
                    fh.close()
                cur_day, offset = t["day"], 0
                fh = open(out_dir / "otlp" / f"date={cur_day}.jsonl.zst", "wb")  # noqa: SIM115
            if t["file"] not in src_fh:
                src_fh[t["file"]] = open(pool / t["file"], "rb")  # noqa: SIM115
            s = src_fh[t["file"]]
            s.seek(t["offset"])
            frame = s.read(t["length"])
            assert fh is not None and len(frame) == t["length"]
            fh.write(frame)
            t.update(
                pool_file=t["file"],
                pool_offset=t["offset"],
                file=f"otlp/date={cur_day}.jsonl.zst",
                offset=offset,
                benchmark=t["repo"],
            )
            offset += len(frame)
    finally:
        if fh:
            fh.close()
        for s in src_fh.values():
            s.close()
    pins = _pins(pool, {t["repo"] for t in traces})
    manifest = {
        "schema": "trace-bench/corpus/v1",
        "tier": tier,
        "seed": seed,
        "source": {
            "pool": str(pool),
            "repos": pins,
            "dedup": json.loads((pool / "dedup" / "summary.json").read_text())["params"],
        },
        "selection": info,
        "format": {
            "encoding": "otlp-json canonical",
            "compression": "zstd level 3, one frame per trace (copied from the pool)",
        },
        "totals": {
            "traces": len(traces),
            "spans": sum(t["n_spans"] for t in traces),
            "canonical_bytes": sum(t["canonical_bytes"] for t in traces),
            "otlp_zstd_bytes": sum(t["length"] for t in traces),
            "files": len({t["file"] for t in traces}),
        },
        "traces": traces,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return out_dir


def _pins(pool: Path, repos: set[str]) -> dict[str, str]:
    """repo -> pinned revision (HF commit from .fetched.json, or the URL source's sha256)."""
    from trace_db.bench.pool import RAW_HF
    from trace_db.bench.sources.catalog import URL_SOURCES

    pins = {u.name: f"sha256:{u.sha256}" for u in URL_SOURCES}
    for m in RAW_HF.glob("*/.fetched.json"):
        d = json.loads(m.read_text())
        pins[d["repo"]] = d["revision"]
    return {r: pins.get(r, "?") for r in sorted(repos)}
