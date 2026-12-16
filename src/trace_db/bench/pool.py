"""Corpus v3 pool: every downloaded source converted once to canonical OTLP, with an index.

Layout under ``data/corpus/v3-pool/``::

    shards/<task>.jsonl.zst     one zstd frame per trace (offset/length random access)
    index/<task>.jsonl          one entry per converted trace (source, format, sizes, digests)
    coverage/<task>.jsonl       one entry per source file or part of one (units found, converted, skipped, why)
    blobs/<sha[:2]>/<sha>       binary payloads referenced as {"$blob": sha256}
    manifest.json               source pins and totals (written by ``finalize``)

A task is a batch of files from one repo, or a run of lines of one very large JSONL file. Tasks
are independent, so the index files together are the index of the pool. A task is done when its
index file exists, so an interrupted build resumes. Every document is checked to rebuild its
source unit exactly (``rt_ok``); only traces with at least one model call are written (others are
counted in coverage). Benchmark tiers are sampled from the pool into the standard corpus layout.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import zstandard

from trace_db.bench import guarded, paths
from trace_db.bench.memory import GB
from trace_db.otlp import attrs_index, canonical_bytes, from_any, iter_spans, text_bytes, unix_nano_to_day

POOL = paths.SHARED / "corpus" / "v3-pool"
RAW_HF = paths.SHARED / "raw" / "hf"
RAW_URL = paths.SHARED / "raw" / "url"
RAW_LABELLED = paths.SHARED / "raw" / "labelled"
RAW_BOARD = paths.SHARED / "raw" / "leaderboard"
BOARD_POOL = paths.SHARED / "corpus" / "leaderboard-pool"  # a pool of its own: the v3 pool stays as published
TASK_BYTES = 256 * 1024 * 1024
TASK_FILES = 2000
SPLIT_BYTES = 2 * TASK_BYTES  # larger one-trajectory-per-line files convert in parallel parts
SPECIAL = {"Exgentic/traces-v2": "exgentic", "agent-evals/hal_traces": "hal"}  # own adapters


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def plan(pool: Path = POOL, only: str | None = None) -> list[dict[str, Any]]:
    """Deterministic task list over all fetched repos (files sorted; batched per repo)."""
    if pool == BOARD_POOL:
        from trace_db.bench.sources import leaderboard

        return leaderboard.tasks(RAW_BOARD)
    from trace_db.bench.sources.units import is_data, one_trajectory_per_line, split_lines

    tasks: list[dict[str, Any]] = []
    hal_tasks: list[dict[str, Any]] = []
    part_tasks: list[dict[str, Any]] = []
    for d in sorted(RAW_HF.iterdir()) if RAW_HF.exists() else []:
        meta_p = d / ".fetched.json"
        if not d.is_dir() or not meta_p.exists():
            continue
        meta = json.loads(meta_p.read_text())
        repo, rev = meta["repo"], meta["revision"]
        if only and only not in repo:
            continue
        if SPECIAL.get(repo) == "hal":  # one task per encrypted run archive; ids outside the numbering
            for p in sorted(d.glob("*.zip")):
                f = (p.name, p.name, p.stat().st_size)
                key = _sha(json.dumps([repo, [p.name]]).encode())[:12]
                hal_tasks.append({"repo": repo, "revision": rev, "dir": d.name, "files": [f], "id": f"hal-{key}"})
            continue
        original = {v: k for k, v in (meta.get("case_aliases") or {}).items()}
        files = []
        for p in sorted(d.rglob("*")):
            rel = p.relative_to(d).as_posix()
            if rel.startswith(".cache/") or p.name.startswith(".") or not p.is_file():
                continue
            if not is_data(p.name.removesuffix("".join(s for s in p.suffixes if s.startswith(".~case")))):
                continue
            orig, nbytes = original.get(rel, rel), p.stat().st_size
            if nbytes > SPLIT_BYTES and orig.lower().endswith(".jsonl") and one_trajectory_per_line(p, orig):
                key = _sha(json.dumps([repo, [rel]]).encode())[:12]
                for k, part in enumerate(split_lines(p, TASK_BYTES)):  # ids outside the numbering
                    f = (rel, orig, part.end - part.start)
                    part_tasks.append({"repo": repo, "revision": rev, "dir": d.name, "files": [f],
                                       "part": asdict(part), "id": f"part-{key}-{k:03d}"})  # fmt: skip
                continue
            files.append((rel, orig, nbytes))
        batch: list[tuple[str, str, int]] = []
        size = 0
        for f in files:
            batch.append(f)
            size += f[2]
            if size >= TASK_BYTES or len(batch) >= TASK_FILES:
                tasks.append({"repo": repo, "revision": rev, "dir": d.name, "files": batch})
                batch, size = [], 0
        if batch:
            tasks.append({"repo": repo, "revision": rev, "dir": d.name, "files": batch})
    for i, t in enumerate(tasks):
        key = _sha(json.dumps([t["repo"], [f[0] for f in t["files"]]]).encode())[:12]
        t["id"] = f"{i:05d}-{key}"
    from trace_db.bench.sources.catalog import URL_SOURCES

    url_tasks = []
    for u in URL_SOURCES:  # pinned release files; revision = the catalog sha256 (checked at fetch)
        if u.format != "tracelab" or (only and only not in u.name):
            continue
        name = u.url.rsplit("/", 1)[-1]
        if (RAW_URL / u.name / name).exists():
            key = _sha(json.dumps([u.name, [name]]).encode())[:12]
            url_tasks.append({"repo": u.name, "revision": f"sha256:{u.sha256}", "dir": u.name, "root": "url",
                              "files": [(name, name, u.bytes)], "id": f"url-{key}"})  # fmt: skip
    from trace_db.bench.sources import labelled

    lab_tasks = []
    for ls in labelled.SOURCES:  # human-marked runs; ids outside the numbering
        d = RAW_LABELLED / ls.repo.replace("/", "__")
        if not (d / ".fetched.json").exists() or (only and only not in ls.repo):
            continue
        rels = sorted(p.relative_to(d).as_posix() for g in ls.files for p in d.glob(g))
        key = _sha(json.dumps([ls.repo, rels]).encode())[:12]
        lab_tasks.append({"repo": ls.repo, "revision": ls.revision, "dir": d.name, "root": "labelled",
                          "files": [(r, r, (d / r).stat().st_size) for r in rels], "id": f"label-{key}"})  # fmt: skip
    return tasks + part_tasks + hal_tasks + url_tasks + lab_tasks


def _calls(doc: dict[str, Any]) -> tuple[int, int, int, int]:
    """(spans, chat calls, calls with observed input tokens, first start ns)."""
    n = calls = usage = 0
    start = None
    for _r, _c, s in iter_spans(doc):
        n += 1
        st = int(s["startTimeUnixNano"])
        if st and (start is None or st < start):
            start = st
        a = attrs_index(s.get("attributes"))
        if "gen_ai.operation.name" in a and from_any(a["gen_ai.operation.name"]) == "chat":
            calls += 1
            usage += "gen_ai.usage.input_tokens" in a
    return n, calls, usage, start or 0


def _harness(doc: dict[str, Any]) -> str:
    for _r, _c, s in iter_spans(doc):
        if s["name"] in ("session", "trajectory"):
            h = attrs_index(s.get("attributes")).get("trace_db.harness")
            return str(from_any(h)) if h else "?"
    return "exgentic"


def _write_blobs(pool: Path, blobs: dict[str, bytes]) -> None:
    for h, b in blobs.items():
        p = pool / "blobs" / h[:2] / h
        if p.exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp{os.getpid()}")
        tmp.write_bytes(b)
        os.replace(tmp, p)


def _root(task: dict[str, Any]) -> Path:
    return {"url": RAW_URL, "labelled": RAW_LABELLED, "leaderboard": RAW_BOARD.parent}.get(
        task.get("root", ""), RAW_HF
    ) / str(task["dir"])


def run_task(task: dict[str, Any], pool: Path = POOL) -> dict[str, int]:
    from trace_db.bench.sources import agentrx, codetrace, exgentic, hal, labelled, leaderboard, sessions, tracelab
    from trace_db.bench.sources import trajectories as tj
    from trace_db.bench.sources.units import Part, iter_units

    idx_p = pool / "index" / f"{task['id']}.jsonl"
    if idx_p.exists():
        return {"skipped_done": 1}
    cctx = zstandard.ZstdCompressor(level=3)
    shard_rel = f"shards/{task['id']}.jsonl.zst"
    shard_tmp = pool / (shard_rel + ".tmp")
    index, coverage = [], []
    totals: Counter[str] = Counter()
    root = _root(task)
    part = Part(**task["part"]) if "part" in task else None
    special = "tracelab" if task.get("root") == "url" else SPECIAL.get(task["repo"])
    runs = codetrace.table(root, list(codetrace.META)) if task["repo"] == codetrace.REPO else {}
    board = {r["trial_path"]: r for r in leaderboard.trials(root)} if task.get("root") == "leaderboard" else {}
    with open(shard_tmp, "wb") as out:
        for stored, orig, size in task["files"]:
            cov: Counter[str] = Counter()
            try:
                if special == "hal":
                    scratch = shard_tmp.with_suffix(".plain.tmp")
                    units: Any = (("hal", i, x) for i, x in enumerate(hal.archive_units(root / stored, scratch)))
                elif special == "tracelab":
                    units = (("tracelab", i, u) for i, u in tracelab.iter_sessions(root / stored))
                elif task["repo"] == agentrx.REPO:
                    units = (("agentrx", i, x) for i, x in enumerate(agentrx.rows(root / stored)))
                elif board:
                    units = [("leaderboard", 0, json.loads((root / stored).read_text()))]
                elif runs:
                    units = codetrace.units(root, stored, runs)
                else:
                    units = iter_units(root / stored, name=orig.rsplit("/", 1)[-1], part=part)
                for kind, i, payload in units:
                    cov["units"] += 1
                    try:
                        src = {"repo": task["repo"], "revision": task["revision"], "path": orig, "unit": str(i)}
                        blobs: dict[str, bytes] = {}
                        if kind == "tracelab":
                            doc = tracelab.unit_to_otlp(payload, source=src)
                            rt_ok = tracelab.otlp_to_unit(doc) == payload
                            fmt = "tracelab"
                            digest = _sha(text_bytes("\n".join(x[1] for x in payload["lines"])))
                        elif kind == "hal":
                            unit, nred = payload
                            doc = hal.unit_to_otlp(unit, source=src, redactions=nred)
                            rt_ok = hal.otlp_to_unit(doc) == unit
                            fmt, digest = "hal", _sha(text_bytes(tj._dumps(unit)))
                            cov["redacted_secrets"] += nred if i == 0 else 0
                        elif special == "exgentic" and kind == "trajectory":
                            doc = exgentic.row_to_otlp(payload)
                            rt_ok = not exgentic.source_diff(payload, doc)
                            fmt, digest = "exgentic", _sha(str(payload.get("session_id")).encode())
                        elif kind == "codetrace":
                            maybe = codetrace.to_otlp(payload, source=src)
                            if maybe is None:
                                cov["no_steps"] += 1
                                continue
                            doc = maybe
                            rt_ok = tj.otlp_to_unit(doc) == payload
                            fmt, digest = "trajectory", _sha(text_bytes(tj._dumps(payload)))
                        elif kind == "leaderboard":
                            doc = leaderboard.to_otlp(payload, board[orig.removesuffix("trajectory.json")])
                            rt_ok = tj.otlp_to_unit(doc) == payload
                            fmt, digest = "trajectory", _sha(text_bytes(tj._dumps(payload)))
                        elif task.get("root") == "labelled" and orig.endswith(".parquet"):
                            run = labelled.ww_run(payload)  # the labels stop here
                            doc = labelled.ww_to_otlp(run, source=src)
                            rt_ok = tj.otlp_to_unit(doc) == run
                            fmt, digest = "trajectory", _sha(text_bytes(tj._dumps(run)))
                        elif kind == "agentrx":
                            doc = agentrx.to_otlp(payload, source=src)
                            rt_ok = agentrx.from_otlp(doc) == payload
                            fmt, digest = "trajectory", _sha(text_bytes(tj._dumps(payload)))
                        elif task.get("root") == "labelled":
                            doc = labelled.trail_to_otlp(payload, source=src)
                            rt_ok = labelled.otlp_to_trail(doc) == payload
                            fmt, digest = "openinference", _sha(text_bytes(tj._dumps(payload)))
                        elif kind == "session":
                            doc = sessions.session_to_otlp(payload, source=src)
                            rt_ok = sessions.otlp_to_lines(doc) == payload
                            fmt = "session"
                            digest = _sha(text_bytes("\n".join(payload)))
                        else:
                            unit = tj.externalize_bytes(payload, blobs)
                            maybe = tj.unit_to_otlp(unit, source=src, fmt="trajectory")
                            if maybe is None:
                                cov["no_steps"] += 1
                                continue
                            doc = maybe
                            rt_ok = tj.otlp_to_unit(doc) == unit
                            fmt = "trajectory"
                            digest = _sha(text_bytes(tj._dumps(unit)))
                        n_spans, calls, usage, start = _calls(doc)
                        if calls == 0:
                            cov["no_calls"] += 1
                            continue
                        data = canonical_bytes(doc, already_canonical=True)
                        frame = cctx.compress(data + b"\n")
                        offset = out.tell()
                        out.write(frame)
                        _write_blobs(pool, blobs)
                        trace_id = next(s["traceId"] for _r, _c, s in iter_spans(doc))
                        index.append(
                            {
                                "trace_id": trace_id,
                                "repo": task["repo"],
                                "path": orig,
                                "unit": i,
                                "format": fmt,
                                "harness": _harness(doc),
                                "n_spans": n_spans,
                                "calls": calls,
                                "calls_usage": usage,
                                "start_ns": start,
                                "day": unix_nano_to_day(start),
                                "canonical_bytes": len(data),
                                "sha256": _sha(data),
                                "source_digest": digest,
                                "blobs": sorted(blobs),
                                "rt_ok": rt_ok,
                                "file": shard_rel,
                                "offset": offset,
                                "length": len(frame),
                            }
                        )
                        cov["converted"] += 1
                        cov["rt_fail"] += not rt_ok
                    except Exception as e:  # noqa: BLE001 - a bad unit costs only itself; recorded
                        cov["error"] += 1
                        cov[f"error:{type(e).__name__}"] += 1
            except Exception as e:  # noqa: BLE001 - a bad file must not stop the build; recorded
                cov["error"] += 1
                cov[f"error:{type(e).__name__}"] += 1
            coverage.append({"repo": task["repo"], "path": orig, "bytes": size, **task.get("part", {}), **cov})
            totals.update(cov)
    os.replace(shard_tmp, pool / shard_rel)
    (pool / "coverage" / f"{task['id']}.jsonl").write_text("".join(json.dumps(c) + "\n" for c in coverage))
    idx_tmp = idx_p.with_suffix(".tmp")
    idx_tmp.write_text("".join(json.dumps(x) + "\n" for x in index))
    os.replace(idx_tmp, idx_p)  # the done marker
    return dict(totals)


# Peak process memory / uncompressed bytes of the largest file (Parquet: its largest row group),
# measured on 33 single-task runs, 2026-12-11 (docs/BENCHMARK.md). Text ranged 3-14x with one
# session at 29x; the guard in ``guarded.run`` covers what an estimate misses.
PEAK_FACTOR = {"text": 11, "parquet": 7, "hal": 5, "tracelab": 2}
BASE_BYTES = 150 * 1024 * 1024  # interpreter, pyarrow, the task's index rows


def _peak(task: dict[str, Any], stored: str, name: str, size: int) -> int:
    if task.get("root") == "url":
        kind = "tracelab"
    elif SPECIAL.get(task["repo"]) == "hal":
        return PEAK_FACTOR["hal"] * size
    else:
        kind = "parquet" if name.lower().endswith(".parquet") else "text"
    p = _root(task) / stored
    if name.lower().endswith(".gz"):
        with open(p, "rb") as fh:  # the gzip trailer holds the uncompressed size mod 2^32
            fh.seek(-4, os.SEEK_END)
            size = max(size, int.from_bytes(fh.read(4), "little"))
    elif kind == "parquet" and size > 8 * 1024 * 1024:
        import pyarrow.parquet as pq

        md = pq.ParquetFile(p).metadata
        size = max((md.row_group(i).total_byte_size for i in range(md.num_row_groups)), default=0)
    return PEAK_FACTOR[kind] * size


def estimate(task: dict[str, Any]) -> int:
    """Expected peak memory of ``run_task``: files convert one after another, so the largest counts."""
    if "part" in task:  # one line in memory at a time
        return BASE_BYTES + PEAK_FACTOR["text"] * int(task["part"]["longest"])
    peak = 0
    for stored, name, size in task["files"]:
        try:
            peak = max(peak, _peak(task, stored, name, size))
        except Exception:  # noqa: BLE001 - unreadable file: run_task records the error
            peak = max(peak, PEAK_FACTOR["text"] * size)
    return BASE_BYTES + peak


def _run(a: tuple[dict[str, Any], str]) -> dict[str, int]:
    return run_task(a[0], Path(a[1]))


def _clean_partial(pool: Path) -> None:
    """Remove temporary files of killed tasks (only safe while holding the build lock)."""
    for pat in ("shards/*.tmp", "index/*.tmp", "blobs/*/*.tmp*"):
        for p in pool.glob(pat):
            p.unlink()


def task_key(task_id: str) -> str:
    """The part of a task id that does not depend on which sources are present: the 12 hex digits after the number
    of a numbered task (``00042-0123456789ab``), the whole id of the others (``hal-``, ``part-``, ``url-``,
    ``label-``)."""
    return task_id.split("-", 1)[1] if task_id[:5].isdigit() and task_id[5:6] == "-" else task_id


def remap_ids(tasks: list[dict[str, Any]], ids: dict[str, str]) -> list[dict[str, Any]]:
    """The tasks whose key is in ``ids`` (key -> the full corpus's id), renamed to that id; the others dropped."""
    out = []
    for t in tasks:
        full = ids.get(task_key(t["id"]))
        if full is not None:
            out.append({**t, "id": full})
    return out


def build(
    workers: int = 8,
    pool: Path = POOL,
    only: str | None = None,
    exclude: str | None = None,
    max_gb: float = 16.0,
    min_free_gb: float = 8.0,
    limit: int | None = None,
    ids: dict[str, str] | None = None,
) -> dict[str, int]:
    """Convert every task that is not done yet, with all processes together under ``max_gb``.

    Tasks that do not fit even alone are listed in ``deferred.json`` and stay "to do"; they are
    tried again by the next build. ``LowMemory`` stops the build; a rerun resumes it.

    ``ids`` (the dataset release, ``trace_db.bench.release``): the full corpus's task ids by the stable part of their
    id (the 12 hex digits after the number). The number of a task depends on which sources are present, so a build of
    some sources alone takes the ids the full corpus gave them, and converts only those tasks."""
    for sub in ("shards", "index", "coverage", "blobs"):
        (pool / sub).mkdir(parents=True, exist_ok=True)
    with guarded.exclusive(pool / ".build.lock"):
        _clean_partial(pool)
        tasks = [t for t in plan(pool, only) if not (exclude and exclude in t["repo"])]
        if ids is not None:
            tasks = remap_ids(tasks, ids)
        todo = [t for t in tasks if not (pool / "index" / f"{t['id']}.jsonl").exists()]
        (pool / ("plan.json" if not only else f"plan-{_sha(only.encode())[:8]}.json")).write_text(
            json.dumps({"tasks": len(tasks), "todo": len(todo)})
        )
        todo = todo[:limit]
        limits = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=workers)
        print(f"pool: {len(tasks)} tasks, {len(todo)} to do; memory limit {max_gb:g} GB", flush=True)
        by_id = {t["id"]: t for t in todo}
        jobs = [guarded.Job(t["id"], (t, str(pool)), estimate(t)) for t in todo]
        totals: Counter[str] = Counter()
        deferred: list[dict[str, Any]] = []
        t0 = time.time()
        with open(pool / "memory.jsonl", "a") as log:  # measured peaks, to check the estimates against
            for done, r in enumerate(guarded.run(_run, jobs, limits), 1):
                t = by_id[r.id]
                rec = {"id": r.id, "repo": t["repo"], "status": r.status, "bytes": sum(f[2] for f in t["files"]),
                       "largest": max(f[2] for f in t["files"]), "estimate": r.estimate, "peak": r.peak,
                       "seconds": round(r.seconds, 2)}  # fmt: skip
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if r.status == "ok":
                    totals.update(r.value)
                else:
                    totals[f"task_{r.status}"] += 1
                    deferred.append({**rec, "detail": r.value})
                    print(f"task {r.status}: {r.id} {t['repo']} peak {r.peak / GB:.1f} GB {r.value or ''}", flush=True)
                if done % 25 == 0 or done == len(todo):
                    el = time.time() - t0
                    print(f"[{done}/{len(todo)}] {el / 60:.1f} min; converted {totals['converted']} "
                          f"rt_fail {totals['rt_fail']} errors {totals['error']}", flush=True)  # fmt: skip
        (pool / "deferred.json").write_text(json.dumps(deferred, indent=1))
        return dict(totals)
