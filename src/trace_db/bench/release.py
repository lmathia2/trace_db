"""The dataset release: the v3 corpus as published on Hugging Face, and how to restore the full corpus from it.

The corpus (``data/corpus/v3-pool``) is 1,923 shards of canonical OTLP JSON lines (zstd, one frame per line), each
shard made from one source. Sources whose license allows redistribution are *released*: their shards, index,
coverage and blobs are uploaded as they are, byte for byte. The others (no license stated, a license that needs
review, or gated) are *restricted*: you download them from their pinned revisions and convert them yourself, and
``pool.build(ids=...)`` gives their shards the names the full corpus gave them. Every shard is then checked against
the SHA-256 of the corpus the paper used (``scripts/reproduce/expected/pool_shards.sha256.jsonl``).

User commands (run from a clone of the repository, ``PYTHONPATH=src``)::

    python -m trace_db.bench.release download    # released shards -> data/corpus/v3-pool (resumable)
    python -m trace_db.bench.release fetch       # restricted sources at their pinned revisions -> data/raw
    python -m trace_db.bench.release convert     # restricted sources -> their shards in data/corpus/v3-pool
    python -m trace_db.bench.release verify      # all 1,923 shards against the expected SHA-256
    python -m trace_db.bench.release restore     # the four in order

Maintainer commands: ``split`` (which shards are released), ``stage`` (the upload folder, after the released shards
were exported from the store with ``rebuild_corpus export``), ``stats`` (size, distribution and diversity, for the
dataset card and ``docs/DATASET.md``), ``upload``.

Trace content is data: nothing here prints it. Outputs hold counts, sizes, hashes, source names and licenses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from trace_db.bench import paths

REPO_ID = "lambert-mathias/agent-traces-v3"
POOL = paths.SHARED / "corpus" / "v3-pool"
STAGE = paths.SHARED / "release" / "hf"
EXPECTED = paths.ROOT / "scripts" / "reproduce" / "expected" / "pool_shards.sha256.jsonl"
SOURCES_JSON = paths.ROOT / "docs" / "data_sources.json"
STATS_JSON = paths.ROOT / "docs" / "dataset_stats.json"
# licenses under which a source may be redistributed (with attribution, and under its own terms)
SHAREABLE = {"apache-2.0", "mit", "cc-by-4.0", "cc-by-sa-4.0", "cc0-1.0", "bsd-3-clause", "bsd-2-clause", "odc-by",
             "cdla-permissive-2.0", "cc-by-nc-4.0", "cc-by-nc-sa-4.0", "agpl-3.0", "gpl-3.0", "lgpl-3.0", "openrail",
             "afl-3.0", "unlicense", "pddl"}  # fmt: skip


def sources() -> dict[str, dict[str, Any]]:
    raw = json.loads(SOURCES_JSON.read_text())
    return {s["source"]: s for s in (raw if isinstance(raw, list) else raw["sources"])}


def license_class(lic: str | None) -> str:
    """``permissive``, ``non-commercial``, ``copyleft`` (released) or ``no license``, ``other``, ``gated``
    (restricted). A gated source is restricted whatever its license."""
    lic = (lic or "").strip().lower()
    if not lic or lic in ("none", "unknown"):
        return "no license"
    if "gated" in lic:
        return "gated"
    if lic not in SHAREABLE:
        return "other"
    if "-nc" in lic:
        return "non-commercial"
    if "gpl" in lic or "-sa" in lic:
        return "copyleft"
    return "permissive"


def released(lic: str | None) -> bool:
    return license_class(lic) in ("permissive", "non-commercial", "copyleft")


def _expected() -> dict[str, dict[str, Any]]:
    return {r["file"]: r for r in map(json.loads, EXPECTED.read_text().splitlines()) if r}


def _task_repo(pool: Path, task: str) -> str | None:
    """The source of a task: from its coverage file (every task has one, also those that gave no runs)."""
    p = pool / "coverage" / f"{task}.jsonl"
    if p.exists():
        with p.open() as f:
            for line in f:
                return str(json.loads(line)["repo"])
    p = pool / "index" / f"{task}.jsonl"
    if p.exists():
        with p.open() as f:
            for line in f:
                return str(json.loads(line)["repo"])
    return None


# ------------------------------------------------------------------------------------------------ maintainer


def split(pool: Path = POOL) -> dict[str, Any]:
    """``manifest/shards.jsonl``: every task of the corpus with its source, license and whether it is released, and
    its expected SHA-256; ``manifest/sources.jsonl``: every source. Written into the stage folder."""
    src, exp = sources(), _expected()
    rows = []
    for name in sorted(exp):
        task = name.removesuffix(".jsonl.zst")
        repo = _task_repo(pool, task)
        s = src.get(repo or "", {})
        e = exp[name]
        rows.append({"task": task, "file": f"shards/{name}", "repo": repo, "revision": s.get("revision"),
                     "license": s.get("license"), "license_class": license_class(s.get("license")),
                     "released": released(s.get("license")), "sha256": e["orig_sha256"], "bytes": e["orig_bytes"],
                     "lines": e["orig_lines"], "zst_bytes": e["zst_bytes"]})  # fmt: skip
    (STAGE / "manifest").mkdir(parents=True, exist_ok=True)
    with (STAGE / "manifest" / "shards.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with (STAGE / "manifest" / "sources.jsonl").open("w") as f:
        for repo, s in sorted(src.items()):
            f.write(json.dumps({"source": repo, "url": s.get("url"), "revision": s.get("revision"),
                                "license": s.get("license"), "license_class": license_class(s.get("license")),
                                "released": released(s.get("license")), "group": s.get("group"),
                                "runs": s.get("runs"), "steps": s.get("steps"),
                                "trace_bytes": s.get("trace_bytes")}) + "\n")  # fmt: skip
    rel = [r for r in rows if r["released"]]
    return {"tasks": len(rows), "released": len(rel), "restricted": len(rows) - len(rel),
            "released_zst_gb": round(sum(r["zst_bytes"] for r in rel) / 1e9, 1),
            "restricted_zst_gb": round(sum(r["zst_bytes"] for r in rows if not r["released"]) / 1e9, 1),
            "unknown_repo": sum(r["repo"] is None for r in rows)}  # fmt: skip


def manifest(stage: Path = STAGE) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (stage / "manifest" / "shards.jsonl").read_text().splitlines() if x]


def stage(pool: Path = POOL, out: Path = STAGE) -> dict[str, Any]:
    """Complete the upload folder: index, coverage and blobs of the released tasks next to their exported shards
    (``out/shards``), and empty shards for released tasks with no runs. Checks every released shard's SHA-256."""
    rows = [r for r in manifest(out) if r["released"]]
    for sub in ("shards", "index", "coverage", "blobs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    blobs: set[str] = set()
    missing, bad = [], []
    for r in rows:
        task = r["task"]
        for sub in ("index", "coverage"):
            src_p, dst = pool / sub / f"{task}.jsonl", out / sub / f"{task}.jsonl"
            if src_p.exists() and not dst.exists():
                shutil.copy2(src_p, dst)
        idx = pool / "index" / f"{task}.jsonl"
        if idx.exists():
            with idx.open() as f:
                for line in f:
                    blobs.update(json.loads(line).get("blobs") or [])
        shard = out / r["file"]
        if r["lines"] == 0 and not shard.exists():
            shard.write_bytes(b"")
        if not shard.exists():
            missing.append(task)
            continue
        if _shard_sha(shard) != r["sha256"]:
            bad.append(task)
    for b in sorted(blobs):
        src_b, dst_b = pool / "blobs" / b[:2] / b, out / "blobs" / b[:2] / b
        if not dst_b.exists():
            dst_b.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_b, dst_b)
    (out / "release.json").write_text(json.dumps(_summary(out), indent=1) + "\n")
    return {"released": len(rows), "missing": len(missing), "bad_sha": bad, "blobs": len(blobs)}


def _summary(stage_dir: Path) -> dict[str, Any]:
    rows = manifest(stage_dir)
    rel = [r for r in rows if r["released"]]
    by = Counter(r["license_class"] for r in rows if r["lines"])
    return {"name": "agent-traces-v3", "corpus": "trace_db v3 pool", "format": "canonical OTLP/JSON lines, zstd",
            "tasks": len(rows), "released_tasks": len(rel), "restricted_tasks": len(rows) - len(rel),
            "released_runs": sum(r["lines"] for r in rel), "all_runs": sum(r["lines"] for r in rows),
            "released_json_bytes": sum(r["bytes"] for r in rel), "all_json_bytes": sum(r["bytes"] for r in rows),
            "released_zst_bytes": sum(r["zst_bytes"] for r in rel),
            "all_zst_bytes": sum(r["zst_bytes"] for r in rows), "shards_by_license_class": dict(by),
            "expected_sha256": "scripts/reproduce/expected/pool_shards.sha256.jsonl (code repository)"}  # fmt: skip


def _shard_sha(p: Path) -> str:
    """SHA-256 of a shard's decompressed bytes (an empty file is an empty shard)."""
    import zstandard

    h = hashlib.sha256()
    if p.stat().st_size:
        with p.open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True) as r:
            while chunk := r.read(1 << 24):
                h.update(chunk)
    return h.hexdigest()


def stats(pool: Path = POOL) -> dict[str, Any]:
    """Size, distribution and diversity of the corpus and of the released part, from the pool index (one row per
    run: source, format, harness, spans, model calls, day, bytes) and the source list. Writes
    ``docs/dataset_stats.json``."""
    import duckdb

    src = sources()
    con = duckdb.connect()
    con.execute("SET threads = 8; SET memory_limit = '6GB'")
    con.execute("CREATE TABLE lic AS SELECT * FROM (VALUES " + ",".join(
        f"('{r.replace(chr(39), chr(39) * 2)}', {str(released(s.get('license'))).lower()}, "
        f"'{license_class(s.get('license'))}', '{(s.get('group') or '').replace(chr(39), '')}')"
        for r, s in src.items()) + ") t(repo, released, class, grp)")  # fmt: skip
    con.execute(f"""CREATE TABLE runs AS SELECT i.repo, i.format, i.harness, i.n_spans, i.calls, i.calls_usage, i.day,
        i.canonical_bytes, l.released, l.class, l.grp FROM read_json('{pool}/index/*.jsonl', format='newline_delimited',
        columns={{repo:'VARCHAR', format:'VARCHAR', harness:'VARCHAR', n_spans:'BIGINT', calls:'BIGINT',
        calls_usage:'BIGINT', day:'VARCHAR', canonical_bytes:'BIGINT'}}) i LEFT JOIN lic l USING (repo)""")

    def part(where: str) -> dict[str, Any]:
        def q(sql: str) -> list[Any]:
            return con.execute(sql.replace("WHERE_", where)).fetchall()

        (n, spans, calls, usage, nbytes, nsrc), = q("""SELECT count(*), sum(n_spans), sum(calls), sum(calls_usage),
            sum(canonical_bytes), count(DISTINCT repo) FROM runs WHERE_""")  # fmt: skip
        pct = q("""SELECT quantile_cont(n_spans, [0.1, 0.5, 0.9, 0.99]), quantile_cont(calls, [0.1, 0.5, 0.9, 0.99]),
            quantile_cont(canonical_bytes, [0.1, 0.5, 0.9, 0.99]) FROM runs WHERE_""")[0]  # fmt: skip
        top = q("""SELECT repo, count(*) n, sum(canonical_bytes) b FROM runs WHERE_ GROUP BY 1 ORDER BY 2 DESC""")
        shares = [r[1] / n for r in top]
        hhi = sum(x * x for x in shares)

        def by(col: str) -> list[dict[str, Any]]:
            sql = f"SELECT {col}, count(*), sum(canonical_bytes) FROM runs WHERE_ GROUP BY 1 ORDER BY 2 DESC"
            return [{"value": v, "runs": c, "bytes": b} for v, c, b in q(sql)]

        years = q("""SELECT CASE WHEN day IS NULL OR day < '2000' THEN 'no timestamp' ELSE substr(day, 1, 4) END y,
            count(*), sum(canonical_bytes) FROM runs WHERE_ GROUP BY 1 ORDER BY 1""")  # fmt: skip
        return {"runs": n, "spans": spans, "model_calls": calls, "calls_with_usage": usage, "json_bytes": nbytes,
                "sources_with_runs": nsrc,
                "spans_per_run": dict(zip(("p10", "p50", "p90", "p99"), pct[0], strict=True)),
                "calls_per_run": dict(zip(("p10", "p50", "p90", "p99"), pct[1], strict=True)),
                "bytes_per_run": dict(zip(("p10", "p50", "p90", "p99"), pct[2], strict=True)),
                "largest_source_share_runs": shares[0] if shares else 0,
                "top10_share_runs": sum(shares[:10]),
                "effective_sources": (1 / hhi) if hhi else 0,
                "top_sources": [{"source": r, "runs": c, "bytes": b} for r, c, b in top[:20]],
                "by_format": by("format"), "by_harness": by("harness"), "by_license_class": by("class"),
                "by_group": by("grp"),
                "by_year": [{"value": y, "runs": c, "bytes": b} for y, c, b in years]}  # fmt: skip

    out = {"all": part(""), "released": part("WHERE released"), "restricted": part("WHERE NOT released"),
           "sources_pinned": len(src)}  # fmt: skip
    STATS_JSON.write_text(json.dumps(out, indent=1, default=float) + "\n")
    return {k: (v["runs"], v["json_bytes"]) if isinstance(v, dict) else v for k, v in out.items()}


def upload(stage_dir: Path = STAGE, repo_id: str = REPO_ID, private: bool = True, only_meta: bool = False) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id, repo_type="dataset", private=private, exist_ok=True)
    if only_meta:
        allow = ["README.md", "release.json", "manifest/*"]
        api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(stage_dir), allow_patterns=allow,
                          commit_message="dataset card and manifests")  # fmt: skip
    else:
        api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(stage_dir),
                          commit_message="released shards, index, coverage and blobs")  # fmt: skip
    return f"https://huggingface.co/datasets/{repo_id}"


# ------------------------------------------------------------------------------------------------ user


def download(pool: Path = POOL, repo_id: str = REPO_ID, revision: str | None = None) -> str:
    """The released shards, index, coverage, blobs and manifests into the pool folder (resumable)."""
    from huggingface_hub import snapshot_download

    pool.mkdir(parents=True, exist_ok=True)
    return snapshot_download(repo_id, repo_type="dataset", revision=revision, local_dir=str(pool))


def _restricted(pool: Path) -> list[dict[str, Any]]:
    return [r for r in manifest(pool) if not r["released"]]


def fetch(pool: Path = POOL, workers: int = 8) -> dict[str, Any]:
    """Download every restricted source at its pinned revision: Hugging Face and URL sources with ``trace-bench
    fetch-all --only``, human-labelled ones into ``data/raw/labelled``. Gated sources need their terms accepted and
    ``hf auth login`` first. What this downloads stays on your machine."""
    from trace_db.bench.sources import labelled
    from trace_db.bench.sources.fetch import fetch_repo

    repos = sorted({r["repo"] for r in _restricted(pool) if r["repo"]})
    lab = {s.repo: s for s in labelled.SOURCES}
    plain = [r for r in repos if r not in lab]
    failed = []
    if plain:
        cmd = [sys.executable, "-m", "trace_db.bench.cli", "fetch-all", "--workers", str(workers), "--only", *plain]
        if subprocess.run(cmd, env={**os.environ, "PYTHONPATH": str(paths.ROOT / "src")}).returncode:
            failed.append("fetch-all")
    for repo in (r for r in repos if r in lab):
        s = lab[repo]
        dest = paths.SHARED / "raw" / "labelled" / repo.replace("/", "__")
        done = dest / ".fetched.json"
        if done.exists() and json.loads(done.read_text()).get("revision") == s.revision:
            continue
        dest.mkdir(parents=True, exist_ok=True)
        try:
            fetch_repo(s.repo, s.revision, dest, workers)
        except Exception as e:  # gated and not accepted, or gone: reported, the rest goes on
            failed.append(f"{repo}: {type(e).__name__}")
    return {"sources": len(repos), "failed": failed}


def convert(pool: Path = POOL, max_gb: float = 16.0, workers: int = 8) -> dict[str, Any]:
    """Convert the restricted sources into their shards, under the ids the full corpus gave them."""
    from trace_db.bench import pool as poolmod

    ids = {poolmod.task_key(r["task"]): r["task"] for r in _restricted(pool)}
    return poolmod.build(workers=workers, pool=pool, max_gb=max_gb, ids=ids)


def verify(pool: Path = POOL) -> dict[str, Any]:
    """Every shard of the corpus against the expected SHA-256 (decompressed bytes)."""
    exp = _expected()
    ok, missing, bad = 0, [], []
    for name, e in sorted(exp.items()):
        p = pool / "shards" / name
        if not p.exists():
            missing.append(name)
            continue
        if _shard_sha(p) == e["orig_sha256"]:
            ok += 1
        else:
            bad.append(name)
    return {"shards": len(exp), "identical": ok, "missing": len(missing), "different": bad[:20],
            "different_count": len(bad), "complete": ok == len(exp)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["split", "stage", "stats", "upload", "download", "fetch", "convert",
                                        "verify", "restore"])  # fmt: skip
    ap.add_argument("--pool", type=Path, default=POOL)
    ap.add_argument("--repo", default=REPO_ID)
    ap.add_argument("--revision", help="download: a dataset revision (default: the latest)")
    ap.add_argument("--max-gb", type=float, default=16.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--public", action="store_true", help="upload: create the repository public")
    ap.add_argument("--meta-only", action="store_true", help="upload: only the card and the manifests")
    a = ap.parse_args()
    if a.command == "split":
        print(json.dumps(split(a.pool)))
    elif a.command == "stage":
        print(json.dumps(stage(a.pool)))
    elif a.command == "stats":
        print(json.dumps(stats(a.pool)))
    elif a.command == "upload":
        print(upload(repo_id=a.repo, private=not a.public, only_meta=a.meta_only))
    elif a.command == "download":
        print(download(a.pool, a.repo, a.revision))
    elif a.command == "fetch":
        print(json.dumps(fetch(a.pool, a.workers)))
    elif a.command == "convert":
        print(json.dumps(convert(a.pool, a.max_gb, a.workers)))
    elif a.command == "verify":
        print(json.dumps(verify(a.pool)))
    elif a.command == "restore":
        download(a.pool, a.repo, a.revision)
        print(json.dumps(fetch(a.pool, a.workers)), flush=True)
        print(json.dumps(convert(a.pool, a.max_gb, a.workers)), flush=True)
        v = verify(a.pool)
        print(json.dumps(v))
        if not v["complete"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
