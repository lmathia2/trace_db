"""The dataset release: the v3 corpus rebuilt, byte for byte, from its pinned public sources.

The corpus (``data/corpus/v3-pool``) is 1,923 shards of canonical OTLP JSON lines (zstd, one frame per line), each
shard made from one source. No trace data is redistributed: each of the 552 sources is downloaded at the revision
pinned in ``docs/data_sources.json`` (from its own host, under its own license), converted with this repository's
converters, and every shard is checked against the SHA-256 of the corpus the paper used
(``scripts/reproduce/expected/pool_shards.sha256.jsonl``). ``docs/dataset/shards.jsonl`` maps every shard to its source
and license class; ``docs/dataset/sources.jsonl`` lists every source.

User commands (run from a clone of the repository, ``PYTHONPATH=src``)::

    python -m trace_db.bench.release fetch       # the sources at their pinned revisions -> data/raw (resumable)
    python -m trace_db.bench.release convert     # the sources -> their shards in data/corpus/v3-pool (resumable)
    python -m trace_db.bench.release verify      # all 1,923 shards against the expected SHA-256
    python -m trace_db.bench.release rebuild     # the three in order

``--only REPO ...`` restricts fetch, convert and verify to some sources (``verify --only`` checks their shards); the
shards get the names the full corpus gave them whichever sources are present. ``--released`` restricts them to the
sources whose license allows redistribution.

Maintainer commands: ``split`` (the manifests in ``docs/dataset``), ``stats`` (size, distribution and diversity, for
``docs/DATASET.md``).

Trace content is data: nothing here prints it. Outputs hold counts, sizes, hashes, source names and licenses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from trace_db.bench import paths

POOL = paths.SHARED / "corpus" / "v3-pool"
MANIFEST = paths.ROOT / "docs" / "dataset"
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
    """``docs/dataset/shards.jsonl``: every task of the corpus with its source, license and whether it is released,
    and its expected SHA-256; ``docs/dataset/sources.jsonl``: every source."""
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
    MANIFEST.mkdir(parents=True, exist_ok=True)
    with (MANIFEST / "shards.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with (MANIFEST / "sources.jsonl").open("w") as f:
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


def manifest() -> list[dict[str, Any]]:
    return [json.loads(x) for x in (MANIFEST / "shards.jsonl").read_text().splitlines() if x]


def _select(only: list[str] | None = None, released_only: bool = False) -> list[dict[str, Any]]:
    """The shards of the chosen sources (all by default)."""
    return [r for r in manifest() if (not only or r["repo"] in only) and (r["released"] or not released_only)]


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


def fetch(only: list[str] | None = None, released_only: bool = False, workers: int = 8) -> dict[str, Any]:
    """Download the sources at their pinned revisions: Hugging Face and URL sources with ``trace-bench fetch-all
    --only`` into ``data/raw/hf`` and ``data/raw/url``, human-labelled ones into ``data/raw/labelled``. Gated sources
    need their terms accepted and ``hf auth login`` first. What this downloads stays on your machine."""
    from trace_db.bench.sources import labelled
    from trace_db.bench.sources.fetch import fetch_repo

    repos = sorted({r["repo"] for r in _select(only, released_only) if r["repo"]})
    lab = {s.repo: s for s in labelled.SOURCES}
    plain = [r for r in repos if r not in lab]
    failed = []
    if plain:
        cmd = [sys.executable, "-m", "trace_db.bench.cli", "fetch-all", "--workers", str(workers), "--only", *plain]
        subprocess.run(cmd, env={**os.environ, "PYTHONPATH": str(paths.ROOT / "src")})
        # fetch-all keeps going past a failed source; a source is fetched once its folder is marked
        from trace_db.bench.pool import RAW_HF, RAW_URL

        for r in plain:
            hf, url = RAW_HF / r.replace("/", "__") / ".fetched.json", RAW_URL / r
            if not hf.exists() and not (url.is_dir() and any(url.iterdir())):
                failed.append(r)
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


def convert(
    pool: Path = POOL,
    only: list[str] | None = None,
    released_only: bool = False,
    max_gb: float = 16.0,
    workers: int = 8,
) -> dict[str, Any]:
    """Convert the fetched sources into their shards, under the ids the full corpus gave them."""
    from trace_db.bench import pool as poolmod

    ids = {poolmod.task_key(r["task"]): r["task"] for r in _select(only, released_only)}
    return poolmod.build(workers=workers, pool=pool, max_gb=max_gb, ids=ids)


def verify(pool: Path = POOL, only: list[str] | None = None, released_only: bool = False) -> dict[str, Any]:
    """The chosen shards (all 1,923 by default) against the expected SHA-256 of their decompressed bytes. A task
    that gave no runs has an empty shard."""
    rows = _select(only, released_only)
    ok, missing, bad = 0, [], []
    for r in rows:
        p = pool / r["file"]
        if not p.exists():
            missing.append(r["task"])
        elif _shard_sha(p) == r["sha256"]:
            ok += 1
        else:
            bad.append(r["task"])
    return {"shards": len(rows), "identical": ok, "missing": len(missing), "missing_first": missing[:20],
            "different": bad[:20], "different_count": len(bad), "complete": ok == len(rows)}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=["split", "stats", "fetch", "convert", "verify", "rebuild"])
    ap.add_argument("--pool", type=Path, default=POOL)
    ap.add_argument("--only", nargs="+", metavar="REPO", help="these sources only (as in docs/dataset/sources.jsonl)")
    ap.add_argument("--released", action="store_true", help="only the sources whose license allows redistribution")
    ap.add_argument("--max-gb", type=float, default=16.0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.command == "split":
        print(json.dumps(split(a.pool)))
    elif a.command == "stats":
        print(json.dumps(stats(a.pool)))
    if a.command in ("fetch", "rebuild"):
        print(json.dumps(fetch(a.only, a.released, a.workers)), flush=True)
    if a.command in ("convert", "rebuild"):
        print(json.dumps(convert(a.pool, a.only, a.released, a.max_gb, a.workers)), flush=True)
    if a.command in ("verify", "rebuild"):
        v = verify(a.pool, a.only, a.released)
        print(json.dumps(v))
        if not v["complete"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
