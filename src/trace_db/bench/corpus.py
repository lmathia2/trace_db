"""Build a benchmark corpus tier: sampled traces as canonical OTLP/JSON (baseline B0).

Layout under ``data/corpus/<tier>/``::

    manifest.json                      source pin, selection, per-trace index
    otlp/date=YYYY-MM-DD.jsonl.zst     one zstd frame per trace, one JSON doc per line

Traces are ordered by (UTC day of first span, trace_id). Each trace is an independent
zstd frame, so ``offset``/``length`` in the manifest give random access to one trace.
This file set *is* the B0 floor: what an OTel collector file exporter would retain.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import zstandard

from trace_db.bench import paths
from trace_db.bench.sources.exgentic import SOURCE_NORMALIZATIONS, row_to_otlp, source_diff
from trace_db.otlp import canonical_bytes, canonicalize, iter_spans, unix_nano_to_day

SOURCE_REPO = "Exgentic/traces-v2"
SOURCE_REVISION = "57f41f452d50ccd31e0827dca702dde50bce2b92"
ZSTD_LEVEL = 3

TIERS: dict[str, dict[str, Any]] = {
    "dev": {"per_benchmark": 10},  # 60 runs, equal per benchmark
    "s1k": {"total": 1000},  # proportional to benchmark size
    "s10k": {"total": 10573},  # whole corpus
}


@dataclass(frozen=True)
class Candidate:
    key: str
    session_id: str
    benchmark: str
    harness: str
    shard: str
    row_group: int
    row_in_group: int


def _candidates(raw_dir: Path, seed: int) -> list[Candidate]:
    out = []
    for shard in sorted(raw_dir.glob("*.parquet")):
        pf = pq.ParquetFile(shard)
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["session_id", "benchmark", "harness"])
            for i, (sid, b, h) in enumerate(
                zip(
                    *(t.column(c).to_pylist() for c in ("session_id", "benchmark", "harness")),
                    strict=True,
                )
            ):
                key = hashlib.sha256(f"{seed}:{sid}".encode()).hexdigest()
                out.append(Candidate(key, sid, b, h, shard.name, rg, i))
    return out


def _allocate(counts: Counter[str], spec: dict[str, Any]) -> dict[str, int]:
    if "per_benchmark" in spec:
        return {b: min(n, spec["per_benchmark"]) for b, n in counts.items()}
    total, n_all = spec["total"], sum(counts.values())
    exact = {b: total * n / n_all for b, n in counts.items()}
    alloc = {b: int(x) for b, x in exact.items()}
    for b in sorted(exact, key=lambda b: (alloc[b] - exact[b], b))[: total - sum(alloc.values())]:
        alloc[b] += 1
    return alloc


def select(raw_dir: Path, tier: str, seed: int) -> list[Candidate]:
    cands = _candidates(raw_dir, seed)
    by_b: dict[str, list[Candidate]] = defaultdict(list)
    for c in cands:
        by_b[c.benchmark].append(c)
    alloc = _allocate(Counter({b: len(v) for b, v in by_b.items()}), TIERS[tier])
    chosen = []
    for b, cs in sorted(by_b.items()):
        chosen.extend(sorted(cs, key=lambda c: c.key)[: alloc[b]])
    return chosen


def stage_doc(doc: dict[str, Any], staging: Path, cctx: zstandard.ZstdCompressor) -> dict[str, Any]:
    """Write one canonical trace document as a zstd frame into ``staging``; return its index entry."""
    data = canonical_bytes(doc, already_canonical=True)
    trace_ids = {s["traceId"] for _, _, s in iter_spans(doc)}
    if len(trace_ids) != 1:
        return {"skipped": f"trace_ids={len(trace_ids)}"}
    (trace_id,) = trace_ids
    starts = [int(s["startTimeUnixNano"]) for _, _, s in iter_spans(doc)]
    (staging / f"{trace_id}.zst").write_bytes(cctx.compress(data + b"\n"))
    return {
        "trace_id": trace_id,
        "start_ns": min(starts),
        "day": unix_nano_to_day(min(starts)),
        "n_spans": len(starts),
        "canonical_bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _convert_group(args: tuple[str, int, list[tuple[int, str]], str]) -> list[dict[str, Any]]:
    shard_path, rg, rows, staging = args
    table = pq.ParquetFile(shard_path).read_row_group(rg)
    cctx = zstandard.ZstdCompressor(level=ZSTD_LEVEL)
    out = []
    for i, _sid in rows:
        row = table.slice(i, 1).to_pylist()[0]
        if not row["spans"]:
            out.append({"session_id": row["session_id"], "skipped": "no_spans"})
            continue
        doc = row_to_otlp(row)
        sdiff = source_diff(row, doc)  # the OTLP document must reproduce the source row
        meta = stage_doc(doc, Path(staging), cctx)
        meta["source_diff"] = sdiff
        if "skipped" in meta:
            meta["session_id"] = row["session_id"]
        else:
            meta.update(session_id=row["session_id"], benchmark=row["benchmark"], harness=row["harness"])
        out.append(meta)
    return out


def _source_fidelity(metas: list[dict[str, Any]], skipped: list[dict[str, Any]]) -> dict[str, Any]:
    """Source row -> OTLP round trip over every selected row (see sources.exgentic.source_diff)."""
    checked = [m for m in metas if "source_diff" in m]
    classes: Counter[str] = Counter()
    for m in checked:
        classes.update(m["source_diff"])
    bad = [m for m in checked if m["source_diff"]]
    for m in metas:
        m.pop("source_diff", None)
    if not checked:
        return {"status": "not_applicable", "note": "corpus not built from source rows"}
    return {
        "status": "pass" if not bad else "fail",
        "rows_selected": len(metas),
        "rows_checked": len(checked),
        "rows_exact": len(checked) - len(bad),
        "exact_rate": round((len(checked) - len(bad)) / len(checked), 6),
        "rows_not_representable": len(skipped),
        "not_representable_reasons": dict(Counter(m["skipped"] for m in skipped)),
        "mismatch_classes": dict(classes.most_common()),
        "examples": [m.get("session_id") for m in bad[:5]],
        "normalizations": list(SOURCE_NORMALIZATIONS),
    }


def build(tier: str, seed: int = 0, workers: int | None = None) -> Path:
    raw_dir = paths.RAW_EXGENTIC
    if not any(raw_dir.glob("*.parquet")):
        raise SystemExit(f"no source shards in {raw_dir}; run `trace-bench fetch` first")
    from trace_db.bench import lock

    lock.check_shards()
    out_dir = paths.corpus_dir(tier)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    staging = out_dir / "_staging"
    staging.mkdir(parents=True)

    chosen = select(raw_dir, tier, seed)
    groups: dict[tuple[str, int], list[tuple[int, str]]] = defaultdict(list)
    for c in chosen:
        groups[(c.shard, c.row_group)].append((c.row_in_group, c.session_id))
    tasks = [(str(raw_dir / s), rg, rows, str(staging)) for (s, rg), rows in sorted(groups.items())]
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    metas: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_convert_group, tasks):
            metas.extend(res)

    return assemble(
        out_dir,
        metas,
        tier=tier,
        seed=seed,
        source={
            "repo": SOURCE_REPO,
            "revision": SOURCE_REVISION,
            "license": "cdla-permissive-2.0",
            "shards": sorted({c.shard for c in chosen}),
        },
        selection={
            "rule": "sha256(seed:session_id) order within benchmark; " + json.dumps(TIERS[tier]),
            "selected_by_benchmark": dict(sorted(Counter(c.benchmark for c in chosen).items())),
        },
    )


def assemble(out_dir: Path, metas: list[dict[str, Any]], *, tier: str, seed: int, source: dict[str, Any],
             selection: dict[str, Any]) -> Path:  # fmt: skip
    """Concatenate staged frames into day files ordered by (day, trace_id) and write the manifest."""
    staging = out_dir / "_staging"
    skipped = [m for m in metas if "skipped" in m]
    source_fidelity = _source_fidelity(metas, skipped)
    traces = sorted((m for m in metas if "skipped" not in m), key=lambda m: (m["day"], m["trace_id"]))
    if len({t["trace_id"] for t in traces}) != len(traces):
        raise RuntimeError("duplicate trace_id across sessions")

    otlp_dir = out_dir / "otlp"
    otlp_dir.mkdir()
    fh = None
    cur_day = None
    offset = 0
    for t in traces:
        if t["day"] != cur_day:
            if fh:
                fh.close()
            cur_day, offset = t["day"], 0
            fh = open(otlp_dir / f"date={cur_day}.jsonl.zst", "wb")  # noqa: SIM115
        frame = (staging / f"{t['trace_id']}.zst").read_bytes()
        assert fh is not None
        fh.write(frame)
        t.update(file=f"otlp/date={cur_day}.jsonl.zst", offset=offset, length=len(frame))
        offset += len(frame)
    if fh:
        fh.close()
    shutil.rmtree(staging)

    manifest = {
        "schema": "trace-bench/corpus/v1",
        "tier": tier,
        "seed": seed,
        "source": source,
        "selection": {
            **selection,
            "eligible_by_benchmark": dict(sorted(Counter(t.get("benchmark") for t in traces).items())),
            "skipped": skipped,
        },
        "format": {
            "encoding": "otlp-json canonical",
            "compression": f"zstd level {ZSTD_LEVEL}, one frame per trace",
        },
        "totals": {
            "traces": len(traces),
            "spans": sum(t["n_spans"] for t in traces),
            "canonical_bytes": sum(t["canonical_bytes"] for t in traces),
            "otlp_zstd_bytes": sum(t["length"] for t in traces),
            "files": len({t["file"] for t in traces}),
        },
        "source_fidelity": source_fidelity,
        "traces": traces,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return out_dir


def write_docs(tier: str, docs: list[dict[str, Any]], *, source: dict[str, Any], seed: int = 0) -> Path:
    """Write a corpus tier from in-memory OTLP documents (synthetic fixtures, tests)."""
    out_dir = paths.corpus_dir(tier)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    staging = out_dir / "_staging"
    staging.mkdir(parents=True)
    cctx = zstandard.ZstdCompressor(level=ZSTD_LEVEL)
    metas = [stage_doc(canonicalize(d), staging, cctx) for d in docs]
    return assemble(out_dir, metas, tier=tier, seed=seed, source=source, selection={"rule": "all documents"})


# --------------------------------------------------------------------------- reading


def load_manifest(tier: str) -> dict[str, Any]:
    p = paths.corpus_dir(tier) / "manifest.json"
    if not p.exists():
        raise SystemExit(f"corpus tier {tier!r} not built; run `trace-bench corpus --tier {tier}`")
    m: dict[str, Any] = json.loads(p.read_text())
    return m


def read_trace(corpus: Path, t: dict[str, Any]) -> dict[str, Any]:
    with open(corpus / t["file"], "rb") as f:
        f.seek(t["offset"])
        frame = f.read(t["length"])
    doc: dict[str, Any] = json.loads(zstandard.ZstdDecompressor().decompress(frame))
    return doc


def iter_file_traces(path: Path) -> Any:
    """Stream canonical documents from one B0 file in stored order."""
    with (
        open(path, "rb") as f,
        zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True) as r,
    ):
        buf = b""
        while chunk := r.read(1 << 24):
            buf += chunk
            *lines, buf = buf.split(b"\n")
            for line in lines:
                if line:
                    yield json.loads(line)
        if buf.strip():
            yield json.loads(buf)
