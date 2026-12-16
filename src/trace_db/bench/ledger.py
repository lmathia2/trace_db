"""Experiment ledger: one folder per experiment, a scorecard for each, and the next arms chosen from it.

Layout (under the main checkout's gitignored ``runs/experiments/``)::

    ledger.jsonl                 one line per finished experiment: id, parent, question, headline, verdict, next arms
    <id>/experiment.json         question, parent, arms and their settings, baseline arm, status
    <id>/setup.json              how to run it again: command, cwd, PYTHONPATH, git commit, Python and engine
                                 versions, hardware, query file digest, store manifests (size per part, built.json)
    <id>/code.patch              uncommitted changes (tracked diff plus new files) at start, so the code can be restored
    <id>/arms/<arm>/queries.jsonl  one row per query and repetition, written as it finishes (partial runs survive)
    <id>/arms/<arm>/trace.jsonl  events: stage start and end, memory and I/O counters, errors
    <id>/arms/<arm>/answers.jsonl.gz  normalized answers, so two arms can be diffed query by query later
    <id>/files/                  logs and other outputs copied in (build logs, check files)
    <id>/scorecard.json, scorecard.md  computed from the rows only (``score``)
    <id>/next.json               candidate arms for the next experiment, each with the scorecard evidence behind it

Every metric in the scorecard comes from the query rows, so a scorecard can be recomputed from the folder at any time,
and ``replay`` rebuilds the code at the recorded commit plus patch and runs the recorded command again.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import paths, s3local, warmup

ROOT = paths.RUNS / "experiments"
SLOW_S = 5.0  # "querying should be in seconds": a query over this counts as slow


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sh(*cmd: str, cwd: Path | None = None) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd or paths.ROOT, capture_output=True, text=True).stdout
    except OSError:
        return ""


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for m in ("duckdb", "pyarrow", "lancedb", "lance", "zstandard", "numpy"):
        with contextlib.suppress(Exception):  # not installed in this environment
            out[m] = str(__import__(m).__version__)
    return out


def _hardware() -> dict[str, Any]:
    hw: dict[str, Any] = {"platform": platform.platform(), "machine": platform.machine(), "cpus": os.cpu_count()}
    if sys.platform == "darwin":
        for key, name in (("machdep.cpu.brand_string", "cpu"), ("hw.memsize", "mem_bytes")):
            v = _sh("sysctl", "-n", key).strip()
            hw[name] = int(v) if v.isdigit() else v
    return hw


def store_manifest(store: Path) -> dict[str, Any]:
    """Size per file kind and the build record of a store, enough to tell later whether it is the same store."""
    store = Path(store)
    kinds: dict[str, int] = {}
    files = 0
    if store.exists():
        for p in store.rglob("*"):
            if p.is_file():
                files += 1
                kinds[p.stem.split("-")[0] if p.suffix == ".parquet" else p.suffix or p.name] = (
                    kinds.get(p.stem.split("-")[0] if p.suffix == ".parquet" else p.suffix or p.name, 0)
                    + p.stat().st_size
                )
    built = [json.loads(b.read_text()) for b in sorted(store.rglob("built.json"))] if store.exists() else []
    return {"path": str(store), "files": files, "bytes": sum(kinds.values()), "bytes_by_kind": kinds, "built": built}


def _next_id() -> str:
    ROOT.mkdir(parents=True, exist_ok=True)
    n = [int(p.name[1:5]) for p in ROOT.iterdir() if p.is_dir() and p.name[:1] == "X" and p.name[1:5].isdigit()]
    return f"X{max(n, default=0) + 1:04d}"


def _jsonl(p: Path) -> list[dict[str, Any]]:
    """Rows of a JSON-lines file; a line cut short by a stopped process is skipped (its query runs again)."""
    out = []
    for x in p.read_text().splitlines() if p.exists() else []:
        try:
            out.append(json.loads(x))
        except json.JSONDecodeError:
            continue
    return out


class Arm:
    """One arm of an experiment: query rows, events and answers, each appended and flushed as it happens."""

    def __init__(self, exp: Experiment, name: str) -> None:
        self.exp, self.name = exp, name
        self.dir = exp.dir / "arms" / name
        self.dir.mkdir(parents=True, exist_ok=True)

    def _append(self, file: str, row: dict[str, Any]) -> None:
        p = self.dir / file
        torn = False  # a process stopped mid-write leaves a last line without its newline: start on a fresh line
        if p.exists() and p.stat().st_size:
            with p.open("rb") as f:
                f.seek(-1, 2)
                torn = f.read(1) != b"\n"
        with p.open("a") as f:
            f.write(("\n" if torn else "") + json.dumps(row, default=str) + "\n")

    def query(self, row: dict[str, Any]) -> None:
        """A finished query: qid, class, s, right, plus whatever was counted (requests, mb, peak_gb, error...)."""
        self._append("queries.jsonl", {"arm": self.name, "at": _now(), **row})

    def event(self, kind: str, **info: Any) -> None:
        self._append("trace.jsonl", {"at": _now(), "t": round(time.time(), 3), "kind": kind, **info})

    def answer(self, qid: str, answer: Any) -> None:
        with gzip.open(self.dir / "answers.jsonl.gz", "at") as f:
            f.write(json.dumps({"qid": qid, "answer": answer}, default=str) + "\n")

    def rows(self) -> list[dict[str, Any]]:
        return _jsonl(self.dir / "queries.jsonl")

    def requests(self, qid: str, rep: int, log: list[list[Any]]) -> None:
        """The counted run of a query as the proxy saw it: one line per query, ``req`` = [start ms, end ms, bytes out,
        file kind] per request (no keys, paths or content). Zstandard frames are appended, so the file stays one valid
        stream. Enough to re-time the run under another bandwidth model without running it again."""
        import zstandard

        line = json.dumps({"qid": qid, "rep": rep, "req": log}, separators=(",", ":")).encode() + b"\n"
        with (self.dir / "requests.jsonl.zst").open("ab") as f:
            f.write(zstandard.ZstdCompressor(level=6).compress(line))


class Experiment:
    def __init__(self, dir: Path) -> None:
        self.dir = Path(dir)
        self.id = self.dir.name

    @property
    def meta(self) -> dict[str, Any]:
        return dict(json.loads((self.dir / "experiment.json").read_text()))

    def _write_meta(self, m: dict[str, Any]) -> None:
        (self.dir / "experiment.json").write_text(json.dumps(m, indent=1, default=str))

    def arm(self, name: str) -> Arm:
        return Arm(self, name)

    def arms(self) -> list[str]:
        d = self.dir / "arms"
        return sorted(p.name for p in d.iterdir() if p.is_dir()) if d.exists() else []

    def scored_arms(self) -> list[str]:
        """Arms that make the scorecard: all but the arm only used for counts (``counts_from``)."""
        src = self.meta.get("counts_from")
        return [a for a in self.arms() if a != src]

    def primary(self) -> str:
        arms = self.scored_arms()
        return "main" if "main" in arms else arms[0]

    def attach(self, *files: Path | str) -> None:
        """Copy logs and other outputs into the experiment folder (never moves or deletes the originals)."""
        (self.dir / "files").mkdir(exist_ok=True)
        for f in map(Path, files):
            if f.is_file():
                shutil.copy2(f, self.dir / "files" / f.name)

    def finish(self, verdict: str, next_arms: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Score, record the verdict and the candidate next arms, and add the experiment to the ledger."""
        card = score(self)
        nxt = next_arms if next_arms is not None else suggest(card)
        (self.dir / "next.json").write_text(json.dumps(nxt, indent=1))
        m = self.meta | {"status": "done", "finished": _now(), "verdict": verdict}
        self._write_meta(m)
        line = {
            "id": self.id,
            "parent": m.get("parent"),
            "title": m["title"],
            "question": m["question"],
            "finished": m["finished"],
            "headline": card["headline"],
            "verdict": verdict,
            "next": [n["arm"] for n in nxt],
        }
        with (ROOT / "ledger.jsonl").open("a") as f:
            f.write(json.dumps(line) + "\n")
        return card


def start(
    title: str,
    question: str,
    arms: dict[str, dict[str, Any]],
    *,
    baseline: str | None = None,
    parent: str | None = None,
    stores: Iterable[Path | str] = (),
    queries: Path | str | None = None,
    command: list[str] | None = None,
    exp_id: str | None = None,
    total: int | None = None,
    s3_model: dict[str, Any] | None = None,
) -> Experiment:
    """Create the experiment folder and record everything needed to run it again. ``s3_model``: a model of its own
    for the simulated S3 (``s3local.override_model``); its instrument is ``s3local.override_tag`` of it, so the
    experiment is comparable only with experiments of the same model."""
    eid = exp_id or _next_id()
    warm = warmup.info() if s3local.INSTRUMENT in warmup.INSTRUMENTS and warmup.PATH.exists() else None  # service mode
    d = ROOT / eid
    d.mkdir(parents=True, exist_ok=False)
    exp = Experiment(d)
    exp._write_meta(
        {
            "id": eid,
            "title": title,
            "question": question,
            "parent": parent,
            "arms": arms,
            "baseline": baseline,
            "total": total,
            "status": "running",
            "started": _now(),
            "instrument": s3local.override_tag(s3_model) if s3_model else s3local.INSTRUMENT,
            "instrument_model": s3local.override_model(s3_model) if s3_model else s3local.MODEL,
            "warmup": warm,
            **({"s3_model": s3_model} if s3_model else {}),
        }
    )
    patch = _sh("git", "diff", "HEAD")
    for f in _sh("git", "ls-files", "--others", "--exclude-standard", "src", "tests").split():
        patch += _sh("git", "diff", "--no-index", "/dev/null", f)
    (d / "code.patch").write_text(patch)
    q = Path(queries) if queries else None
    setup = {
        "command": command if command is not None else [sys.executable, *sys.argv],
        "cwd": os.getcwd(),
        "pythonpath": os.environ.get("PYTHONPATH"),
        "checkout": str(paths.ROOT),
        "commit": _sh("git", "rev-parse", "HEAD").strip(),
        "branch": _sh("git", "rev-parse", "--abbrev-ref", "HEAD").strip(),
        "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
        "versions": _versions(),
        "hardware": _hardware(),
        "queries": {"path": str(q), "sha256": _sha256(q)} if q and q.exists() else None,
        "warmup": warm,
        "stores": [store_manifest(Path(s)) for s in stores],
    }
    (d / "setup.json").write_text(json.dumps(setup, indent=1, default=str))
    return exp


LEGACY_INSTRUMENT = "s3-v4"  # experiments from before the field existed: one proxy, 30 ms, ~3 GB/s accidental cap


class InstrumentMismatch(ValueError):
    """Two experiments were measured on different simulated S3 models: their times and verdicts do not compare."""


def instrument_of(meta_or_card: dict[str, Any]) -> str:
    return str(meta_or_card.get("instrument") or LEGACY_INSTRUMENT)


def same_instrument(a: Experiment, b: Experiment) -> None:
    if instrument_of(a.meta) != instrument_of(b.meta):
        raise InstrumentMismatch(f"{a.id} was measured on {instrument_of(a.meta)}, {b.id} on {instrument_of(b.meta)}")


def load(eid: str) -> Experiment:
    return Experiment(ROOT / eid)


# --------------------------------------------------------------------------- scorecard (v4)

LOOKUPS = ("Q1_trace_open", "Q2_call_input", "Q7_reconstruct")


def _q(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(p * len(xs)) - 1))]


def _med(xs: list[float]) -> float | None:
    xs = sorted(xs)
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


TRANSIENT = (
    "Timeout was reached",
    "retry quota",
    "Connection reset",
    "Connection refused",
    "HTTP 50",
    "Out of Memory Error",
    "TimeoutError",  # a socket read timing out against the simulated S3
    "RemoteDisconnected",  # the simulated S3 closing a connection without a response
    "exit code -15",  # SIGTERM from outside the suite (the memory guard kills with SIGKILL, -9)
)  # DuckDB hits its own limit nondeterministically; a failed rerun still fails


TIMING = "s_first"  # the timed run: each query's first run in its process (user, 2026-12-15). The repeat run ("s")
# re-executes the identical query and lets engine caches answer it, which is not a storage or retrieval gain.
# Bytes, requests and peak are still counted on the repeat run (all past rows have only those).


def secs(r: dict[str, Any]) -> float | None:
    """The timed seconds of a row (``TIMING``), or None for a failed query. The first query of each fresh process
    also pays the process's start (opening the store), and the first query of each class in a process pays that
    class's warm-up (hint tables loaded on first use): a long-running service pays both once (user, 2026-12-15), so
    those queries are timed on their repeat run, the same rule for every experiment; the start is reported once as
    ``startup_s``."""
    v = r.get("s") if r.get("process_first") or r.get("class_first") else r.get(TIMING)
    return None if v is None or r.get("error") else float(v)


def transient(r: dict[str, Any]) -> bool:
    """A failure of the simulated S3 or the machine (timeout, refused connection), not of the reader: the query is
    run again on resume, and the row is replaced."""
    return any(t in (r.get("error") or "") or t in (r.get("error_first") or "") for t in TRANSIENT)


def dedupe(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The last row of each (query, repetition): a query run again after a transient failure replaces it."""
    last: dict[tuple[str, Any], dict[str, Any]] = {}
    for r in rows:
        last[(r["qid"], r.get("rep", 0))] = r
    # a transient failure not run again is left out when the query has a real result in another repetition
    real = {r["qid"] for r in last.values() if not transient(r)}
    return [r for r in last.values() if not (transient(r) and r["qid"] in real)]


def per_query(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per query over repetitions: median seconds (a failed run counts as infinitely slow), right in every
    repetition, median requests and MB, and the seconds of each repetition."""
    rows = dedupe(rows)
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["qid"], []).append(r)
    out = {}
    for qid, rs in by.items():
        ts = [math.inf if (t := secs(r)) is None else t for r in rs]
        out[qid] = {
            "class": rs[0]["class"],
            "reps": {r.get("rep", 0): (math.inf if secs(r) is None else secs(r)) for r in rs},
            "s": _med(ts),
            "right": all(r.get("right") is True for r in rs),
            "error": any(r.get("error") for r in rs),
            "requests": _med([r["requests"] for r in rs if r.get("requests") is not None]),
            "mb": _med([r["mb"] for r in rs if r.get("mb") is not None]),
        }
    return out


def counts_valid(exp: Experiment, arm: str) -> bool:
    """Were the requests and bytes of ``arm`` (or of its counts arm) read through a proxy only that run used? False
    if any job of the trace is marked ``exclusive: false`` (the proxy was shared; its counters were reset by others).
    Older traces have no mark and count as valid."""
    src = exp.meta.get("counts_from") or arm
    if src != arm and src not in exp.arms():
        return False
    events = _jsonl(exp.arm(src).dir / "trace.jsonl")
    return not any(e.get("kind") == "job" and e.get("exclusive") is False for e in events)


def mark_firsts(exp: Experiment, arm: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark each row that ran first in its process (``process_first``) or first of its query class in its process
    (``class_first``). A long-running service pays per-process start and per-class warm-up (hint tables loaded on
    first use) once, so those rows are timed on their repeat run (``secs``). Processes are recovered from the job
    events: a new process starts at its ``first`` query (or, for older events, the query at the chunk's offset in
    suite order); a chunk retried one query per process makes every one of its queries a process of its own."""
    from trace_db.bench import suite  # suite imports this module

    order: list[str] | None = None
    starts: set[tuple[str, int]] = set()
    single: set[tuple[str, int]] = set()
    for e in _events(exp.arm(arm)):
        if e.get("kind") != "job":
            continue
        rep = e.get("rep", 0)
        if e.get("first"):
            starts.add((e["first"], rep))
        elif e.get("chunk") is not None:
            order = order or [q["qid"] for q in suite.queries(exp.dir.name)]
            c = int(e["chunk"])
            if e.get("status") == "ok":
                starts.add((order[c], rep))
            else:  # retried one query per process
                single.update((q, rep) for q in order[c : c + suite.CHUNK])
    seen: dict[int, set[str]] = {}  # per repetition: classes already run in the current process
    out = []
    for r in rows:  # file order is run order within a repetition
        rep, key = r.get("rep", 0), (r["qid"], r.get("rep", 0))
        new = key in starts or key in single or rep not in seen
        if new:
            seen[rep] = set()
        mark: dict[str, Any] = {}
        if new:
            mark["process_first"] = True
        if r["class"] not in seen[rep]:
            mark["class_first"] = True
            seen[rep].add(r["class"])
        if key in single:
            seen.pop(rep, None)
        out.append(r | mark)
    return out


def effective_rows(exp: Experiment, arm: str) -> list[dict[str, Any]]:
    """The arm's query rows with the counts that count: from the experiment's counts arm if it has one (median per
    query over its repetitions, requests and bytes do not depend on timing), and None when they are not valid.
    Rows that ran first in their process, or first of their class in it, are marked (``mark_firsts``)."""
    rows = mark_firsts(exp, arm, exp.arm(arm).rows())
    src = exp.meta.get("counts_from")
    if not src and counts_valid(exp, arm):
        return rows
    fix: dict[str, dict[str, Any]] = {}
    if src and counts_valid(exp, arm):
        for qid, q in per_query(exp.arm(src).rows()).items():
            fix[qid] = {"requests": q["requests"], "mb": q["mb"]}
    out = []
    for r in rows:
        c = fix.get(r["qid"], {"requests": None, "mb": None})
        out.append({**r, "requests": c["requests"], "mb": c["mb"], "kinds": None})
    return out


def _arm_card(rows: list[dict[str, Any]], events: list[dict[str, Any]], valid: bool = True) -> dict[str, Any]:
    rows = dedupe(rows)
    pq_ = per_query(rows)
    reps = sorted({r.get("rep", 0) for r in rows})
    full = [k for k in reps if all(k in q["reps"] for q in pq_.values())] or reps  # a stopped repetition is partial
    over = [sum(1 for q in pq_.values() if q["reps"].get(k, math.inf) > SLOW_S) for k in full]
    fin = [q["s"] for q in pq_.values() if q["s"] is not None and math.isfinite(q["s"])]
    by: dict[str, list[dict[str, Any]]] = {}
    for q in pq_.values():
        by.setdefault(q["class"], []).append(q)

    def p95(qs: list[dict[str, Any]]) -> float | None:
        v = _q([q["s"] for q in qs], 0.95)
        return None if v is None else (v if math.isfinite(v) else -1.0)  # -1: a failed query

    classes = {
        c: {"n": len(qs), "p95_s": p95(qs), "median_s": _med([q["s"] for q in qs if math.isfinite(q["s"])]),
            "mb_median": _med([q["mb"] for q in qs if q["mb"] is not None]),
            "requests_median": _med([q["requests"] for q in qs if q["requests"] is not None])}
        for c, qs in sorted(by.items())
    }  # fmt: skip
    look = [q["s"] for q in pq_.values() if q["class"] in LOOKUPS and math.isfinite(q["s"])]
    worst = sorted(pq_.items(), key=lambda kv: -kv[1]["s"])[:5]
    return {
        "queries": len(pq_),
        "reps": len(reps),
        "right": sum(q["right"] for q in pq_.values()),
        "wrong": sum(not q["right"] and not q["error"] for q in pq_.values()),
        "errors": sum(q["error"] for q in pq_.values()),
        "over5_median": _med([float(x) for x in over]),
        "over5_min": min(over, default=None),
        "over5_max": max(over, default=None),
        "median_s": _med(fin),
        "p95_s": _q(fin, 0.95),
        "max_s": max(fin, default=None),
        "lookup_median_s": _med(look),
        # a fresh process's start: its first query's first run minus its repeat run (median over processes)
        "startup_s": _med(
            [
                r["s_first"] - r["s"]
                for r in rows
                if r.get("process_first")
                and not r.get("error")
                and r.get("s_first") is not None
                and r.get("s") is not None
            ]
        ),
        # service mode (s3-v6): seconds each fresh process spent on its untimed warm-up (median over processes)
        "warmup_s": _med(
            [e["warmup_s"] for e in events if e.get("kind") == "warmup" and e.get("warmup_s") is not None]
        ),
        "counts_valid": valid,
        "requests_total": sum(q["requests"] or 0 for q in pq_.values()) if valid else None,
        "gb_read_total": round(sum(q["mb"] or 0 for q in pq_.values()) / 1e3, 2) if valid else None,
        "peak_gb": max((e["peak_gb"] for e in events if e.get("kind") == "job" and e.get("peak_gb")), default=None),
        "by_class": classes,
        "slowest": [{"qid": k, "class": v["class"], "s": v["s"] if math.isfinite(v["s"]) else None} for k, v in worst],
    }


REGRESS_TOL = 0.05  # a metric regresses only if its whole interval is more than 5% worse
CLASS_MIN_S = 0.010  # a query class regresses only if its median also slows by at least 10 ms (user, 2026-12-15)
FIXED_TOL = {"store_gb": 0.01, "index_gb": 0.01, "peak_gb": 0.10}  # single numbers, no interval: change beyond this
SPACE_TIME = 1 / 3  # exchange rate: 1% of time is worth 3% of store bytes, in both directions
DECISIVE_TIME = 0.8  # a whole-interval time ratio at or below this (20% faster) is a decisive win
DECISIVE_SPACE = 0.75  # a store at least 25% smaller is a decisive win: time costs are accepted (user, 2026-12-14)
TIME_KEYS = ("time_all", "time_lookup", "time_scan", "p95_time")
MOST = 0.5  # KEEP needs significant improvement on more than this share of the headline metrics
BOOTS = 1000
HEADLINE = ("time_all", "time_lookup", "time_scan", "p95_time", "over5", "gb_read", "requests",
            "peak_gb", "store_gb", "index_gb")  # fmt: skip


def _byq(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in dedupe(rows):
        q = out.setdefault(r["qid"], {"class": r["class"], "s": [], "mb": [], "req": []})
        if (t := secs(r)) is not None:
            q["s"].append(t)
        if r.get("mb") is not None:
            q["mb"].append(r["mb"])
            q["req"].append(r.get("requests") or 0)
    return out


def _resampled(rnd: Any, xs: list[float]) -> float:
    """Median of the query's repetitions drawn with replacement: the same statistic as the point estimate."""
    return _med([rnd.choice(xs) for _ in xs]) or 0.0


STOP_ONLY = ("p50_time",)  # measured for the stop rule only, never part of the keep decision
STOP_BAR = 0.90  # a round is progress if a kept arm reaches p50, p95 or store <= 0.90x the best (whole interval)


STOP_OVER5 = -3.0  # at least 3 fewer queries over 5 s, whole interval (user, 2026-12-16)


def progress(v: dict[str, Any]) -> list[str]:
    """Stop rule (user, 2026-12-15/16): the metrics on which a kept candidate moved the best with its whole 95%
    interval: median query time (p50), tail (p95) or store size by at least 10%, or at least 3 fewer queries over
    5 s (the slow text searches sit above p95, so p95 cannot see them). A round with none of these ends the loop."""
    m = v.get("metrics", {})
    out = [k for k in ("p50_time", "p95_time", "store_gb") if (m.get(k) or {}).get("hi", 9) <= STOP_BAR]
    return out + (["over5"] if (m.get("over5") or {}).get("hi", 9) <= STOP_OVER5 else [])


def compare(best_rows: list[dict[str, Any]], cand_rows: list[dict[str, Any]], best_card: dict[str, Any],
            cand_card: dict[str, Any], seed: int = 7) -> dict[str, Any]:  # fmt: skip
    """Every scorecard metric of the candidate against the best, as a ratio (candidate / best, lower is better; for
    queries over 5 s the difference) with a 95% bootstrap interval. Each resample draws queries with replacement and,
    for every drawn query, its repetitions of each side with replacement and their median (the point estimate's
    statistic), so the interval covers query mix and run-to-run noise. With only 3 repetitions the resampled median
    is coarse, so a point estimate can sit just outside its interval.
    Per-class time ratios are checked for regressions too. Verdict per metric: better (whole interval below 1),
    worse (whole interval above 1 + REGRESS_TOL), else same."""
    import random

    b, c = _byq(best_rows), _byq(cand_rows)
    counted_ok = best_card.get("counts_valid", True) and cand_card.get("counts_valid", True)
    qs = sorted(q for q in c if q in b and b[q]["s"] and c[q]["s"])
    if not qs:
        return {"paired": 0, "metrics": {}, "classes": {}, "better": [], "worse": [], "keep": False}
    look = [i for i, q in enumerate(qs) if c[q]["class"] in LOOKUPS]
    classes = sorted({c[q]["class"] for q in qs})
    cls_of = [classes.index(c[q]["class"]) for q in qs]
    mb_b = [_med(b[q]["mb"]) or 0.0 for q in qs]
    mb_c = [_med(c[q]["mb"]) or 0.0 for q in qs]
    rq_b = [_med(b[q]["req"]) or 0.0 for q in qs]
    rq_c = [_med(c[q]["req"]) or 0.0 for q in qs]

    def stats(idx: list[int], tb: list[float], tc: list[float]) -> dict[str, float]:
        logs = [math.log(max(tc[k], 1e-3) / max(tb[k], 1e-3)) for k in range(len(idx))]
        lk = [x for x, i in zip(logs, idx, strict=True) if i in look_set]
        sc = [x for x, i in zip(logs, idx, strict=True) if i not in look_set]
        out = {
            "time_all": math.exp(sum(logs) / len(logs)),
            "time_lookup": math.exp(sum(lk) / len(lk)) if lk else 1.0,
            "time_scan": math.exp(sum(sc) / len(sc)) if sc else 1.0,
            "p95_time": (_q(tc, 0.95) or 0) / max(_q(tb, 0.95) or 1e-3, 1e-3),
            "p50_time": (_q(tc, 0.5) or 0) / max(_q(tb, 0.5) or 1e-3, 1e-3),  # for the stop rule; not judged
            "over5": float(sum(t > SLOW_S for t in tc) - sum(t > SLOW_S for t in tb)),
        }
        if counted_ok:  # counts that are not valid (shared proxy) are left out, not compared
            out["gb_read"] = sum(mb_c[i] for i in idx) / max(sum(mb_b[i] for i in idx), 1e-6)
            out["requests"] = sum(rq_c[i] for i in idx) / max(sum(rq_b[i] for i in idx), 1e-6)
        per: dict[int, list[float]] = {}
        for x, i in zip(logs, idx, strict=True):
            per.setdefault(cls_of[i], []).append(x)
        for k, xs in per.items():
            out[f"class:{classes[k]}"] = math.exp(sum(xs) / len(xs))
        return out

    look_set = set(look)
    n = len(qs)
    allidx = list(range(n))
    point = stats(allidx, [_med(b[q]["s"]) or 0 for q in qs], [_med(c[q]["s"]) or 0 for q in qs])
    rnd = random.Random(seed)
    boots: dict[str, list[float]] = {}
    for _ in range(BOOTS):
        idx = [rnd.randrange(n) for _ in allidx]
        s = stats(idx, [_resampled(rnd, b[qs[i]]["s"]) for i in idx], [_resampled(rnd, c[qs[i]]["s"]) for i in idx])
        for k, v in s.items():
            boots.setdefault(k, []).append(v)

    def verdict(k: str, lo: float, hi: float) -> str:
        if k == "over5":
            return "better" if hi < 0 else "worse" if lo > 0 else "same"
        return "better" if hi < 1 else "worse" if lo > 1 + REGRESS_TOL else "same"

    metrics: dict[str, dict[str, Any]] = {}
    cls: dict[str, dict[str, Any]] = {}
    for k, v in point.items():
        xs = sorted(boots.get(k, [v]))
        lo, hi = xs[int(0.025 * len(xs))], xs[min(len(xs) - 1, int(0.975 * len(xs)))]
        if k.startswith("class:") and len(xs) < BOOTS // 2:  # class too small to be drawn in most resamples
            lo, hi = min(lo, v), max(hi, v)
        row = {"value": round(v, 3), "lo": round(lo, 3), "hi": round(hi, 3), "verdict": verdict(k, lo, hi)}
        if k.startswith("class:"):
            name = k.removeprefix("class:")
            mb = _med([_med(b[q]["s"]) or 0.0 for q in qs if c[q]["class"] == name]) or 0.0
            mc = _med([_med(c[q]["s"]) or 0.0 for q in qs if c[q]["class"] == name]) or 0.0
            row |= {"median_s": round(mb, 4), "cand_median_s": round(mc, 4)}
            if row["verdict"] == "worse" and mc - mb < CLASS_MIN_S:
                row["verdict"] = "minor"  # slower, but by less than CLASS_MIN_S in median: not a regression
        (cls if k.startswith("class:") else metrics)[k.removeprefix("class:")] = row
    for k, tol in FIXED_TOL.items():
        x, y = best_card.get(k), cand_card.get(k)
        if x and y is not None:
            r = y / x
            metrics[k] = {"value": round(r, 3), "lo": round(r, 3), "hi": round(r, 3),
                          "verdict": "better" if r < 1 - tol else "worse" if r > 1 + tol else "same"}  # fmt: skip
    trades = _trade(metrics)
    better = [k for k in HEADLINE if metrics.get(k, {}).get("verdict") == "better"]
    st = metrics.get("store_gb")
    if st and st["value"] <= DECISIVE_SPACE:  # the space win pays for slower time and slower classes
        for k in TIME_KEYS:
            if metrics.get(k, {}).get("verdict") == "worse":
                metrics[k]["verdict"] = "traded"
                trades.append(f"{k} x{metrics[k]['value']} accepted for a {1 - st['value']:.0%} smaller store")
        for k, x in cls.items():
            if x["verdict"] == "worse":
                x["verdict"] = "traded"
                trades.append(f"class {k} x{x['value']} accepted for the smaller store")
    worse = [k for k in metrics if metrics[k]["verdict"] == "worse" and k not in STOP_ONLY] + [
        f"class {k}" for k in cls if cls[k]["verdict"] == "worse"
    ]
    counted = [k for k in HEADLINE if k in metrics and metrics[k]["verdict"] != "traded"]
    decisive: list[str] = [k for k in ("over5", "time_all", "time_scan", "p95_time") if k in metrics and (
        metrics[k]["hi"] < 0 if k == "over5" else metrics[k]["hi"] <= DECISIVE_TIME)]  # fmt: skip
    if st and st["value"] <= DECISIVE_SPACE:
        decisive.append("store_gb")
    return {
        "paired": n,
        "metrics": metrics,
        "classes": cls,
        "better": better,
        "worse": worse,
        "counted": len(counted),
        "trades": trades,
        "decisive": decisive,
        "keep": not worse and (len(better) > MOST * len(counted) or bool(decisive)),
    }


def _trade(m: dict[str, dict[str, Any]]) -> list[str]:
    """Space against time, at SPACE_TIME. A store that grows by g is not counted worse when some time metric is
    better (point estimate, and significantly) by at least SPACE_TIME * g; a time metric that is worse by d (point
    estimate) is not counted worse when the store shrinks by at least d / SPACE_TIME. A traded metric is
    marked 'traded': it does not count as better, and it no longer blocks KEEP. Index size follows the store (the
    index is part of it). Correctness, queries over 5 s and per-class regressions are never traded."""
    out: list[str] = []
    st = m.get("store_gb")
    if not st:
        return out
    gain = max((1 - m[k]["value"] for k in TIME_KEYS if k in m and m[k]["verdict"] == "better"), default=0.0)
    if st["verdict"] == "worse":
        g = st["value"] - 1
        if gain >= SPACE_TIME * g:
            st["verdict"] = "traded"
            out.append(f"store +{g:.0%} bought with {gain:.0%} less time")
    shrink = 1 - st["value"] if st["verdict"] == "better" else 0.0
    for k in TIME_KEYS:
        if k in m and m[k]["verdict"] == "worse":
            d = m[k]["value"] - 1
            if shrink >= d / SPACE_TIME:
                m[k]["verdict"] = "traded"
                out.append(f"{k} +{d:.0%} paid for with {shrink:.0%} less store")
    ix = m.get("index_gb")
    if ix and ix["verdict"] == "worse" and st["verdict"] != "worse" and gain >= SPACE_TIME * (st["value"] - 1):
        ix["verdict"] = "traded"
        out.append(f"index +{ix['value'] - 1:.0%} within the store trade")
    return out


def _why(v: dict[str, Any]) -> str:
    m = v["metrics"]

    def f(k: str) -> str:
        x = m[k]
        return f"{k} {x['value']} [{x['lo']}, {x['hi']}]"

    s = ("decisive: " + ", ".join(v["decisive"]) + "; ") if v.get("decisive") else ""
    s += f"better on {len(v['better'])} of {v['counted']}: " + (", ".join(f(k) for k in v["better"]) or "none")
    if v.get("trades"):
        s += "; traded: " + "; ".join(v["trades"])
    if v["worse"]:
        s += "; worse: " + ", ".join(f(k) if k in m else k for k in v["worse"])
    return s


def _events(arm: Arm) -> list[dict[str, Any]]:
    return _jsonl(arm.dir / "trace.jsonl")


def score(exp: Experiment) -> dict[str, Any]:
    m = exp.meta
    card: dict[str, Any] = {"id": exp.id, "scored": _now(), "version": 4, "slow_s": SLOW_S, "arms": {},
                            "instrument": instrument_of(m), "timing": TIMING}  # fmt: skip
    if m.get("counts_from"):
        card["counts_from"] = m["counts_from"]
    for a in exp.scored_arms():
        arm = exp.arm(a)
        c = _arm_card(effective_rows(exp, a), _events(arm), counts_valid(exp, a))
        c |= {k: m.get("arms", {}).get(a, {}).get(k) for k in ("store_gb", "index_gb")}
        if m.get("counts_from"):
            c["counts_from"] = m["counts_from"]
        card["arms"][a] = c
    parent = m.get("parent")
    if parent and (ROOT / parent / "experiment.json").exists():
        p = load(parent)
        pc = json.loads((p.dir / "scorecard.json").read_text()) if (p.dir / "scorecard.json").exists() else None
        if pc and p.arms() and instrument_of(p.meta) == instrument_of(m):  # no verdict across instruments
            prow, pcard = effective_rows(p, p.primary()), next(iter(pc["arms"].values()))
            card["vs_parent"] = {a: compare(prow, effective_rows(exp, a), pcard, card["arms"][a])
                                 for a in exp.scored_arms()}  # fmt: skip
    card["headline"] = {a: {k: c.get(k) for k in ("right", "queries", "over5_median", "over5_min", "over5_max",
                                                   "lookup_median_s", "gb_read_total", "store_gb")}
                        for a, c in card["arms"].items()}  # fmt: skip
    (exp.dir / "scorecard.json").write_text(json.dumps(card, indent=1))
    (exp.dir / "scorecard.md").write_text(markdown(card, m))
    return card


def markdown(card: dict[str, Any], meta: dict[str, Any]) -> str:
    cols = ("right", "wrong", "errors", "over5_median", "over5_min", "over5_max", "lookup_median_s", "p95_s",
            "max_s", "requests_total", "gb_read_total", "store_gb", "index_gb", "peak_gb")  # fmt: skip
    out = [f"# {meta['id']}: {meta['title']}", "", meta["question"], ""]
    if meta.get("parent"):
        out += [f"Parent: {meta['parent']}", ""]
    out += ["| arm | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for a, c in card["arms"].items():
        out.append(
            f"| {a} | "
            + " | ".join(
                ("n/a" if k in ("requests_total", "gb_read_total") and not c.get("counts_valid", True) else "")
                if c.get(k) is None
                else str(c.get(k))
                for k in cols
            )
            + " |"
        )
    if card.get("counts_from"):
        out += [
            "",
            f"Requests and GB read: counts from arm {card['counts_from']} (its proxy was used by this "
            "experiment alone); times are from the main arm.",
        ]
    for a, c in card["arms"].items():
        if not c.get("counts_valid", True):
            out += ["", f"Requests and GB read of arm {a} are n/a: its proxy was shared with another run."]
    for a, v in card.get("vs_parent", {}).items():
        out += ["", f"**{a} against {meta['parent']}** ({v['paired']} queries; ratio candidate/parent, lower is "
                "better; 95% interval over queries and repetitions):", "",
                "| metric | value | 95% interval | verdict |", "|---|---|---|---|"]  # fmt: skip
        for k, x in list(v["metrics"].items()) + [(f"class {k}", x) for k, x in v["classes"].items()]:
            out.append(f"| {k} | {x['value']} | [{x['lo']}, {x['hi']}] | {x['verdict']} |")
    return "\n".join(out) + "\n"


def suggest(card: dict[str, Any]) -> list[dict[str, Any]]:
    """Placeholder next arms from the numbers; the real proposals come from the reviewer agent."""
    out: list[dict[str, Any]] = []
    for a, c in card["arms"].items():
        if c["wrong"] or c["errors"]:
            out.append({"arm": f"fix-{a}", "why": f"{c['wrong']} wrong and {c['errors']} failed", "from": a})
        if c["over5_median"]:
            w = ", ".join(f"{x['qid']} {x['s']} s" for x in c["slowest"][:3])
            out.append(
                {"arm": f"speed-{a}", "why": f"{c['over5_median']} queries over {SLOW_S:g} s; worst {w}", "from": a}
            )
    return out


def ledger() -> list[dict[str, Any]]:
    p = ROOT / "ledger.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def replay(eid: str, *, run: bool = False) -> list[str]:
    """Commands that rebuild the code as it was (commit plus patch, in a new worktree) and rerun the experiment.

    With ``run`` they are executed; the rerun writes a new experiment, so nothing recorded is overwritten."""
    exp = load(eid)
    s = json.loads((exp.dir / "setup.json").read_text())
    wt = ROOT / eid / "replay-worktree"
    cmds = [
        f"git -C {s['checkout']} worktree add --detach {wt} {s['commit']}",
        f"git -C {wt} apply {exp.dir / 'code.patch'}" if (exp.dir / "code.patch").stat().st_size else "",
        f"cd {s['cwd']} && PYTHONPATH={wt / 'src'} " + " ".join(s["command"]),
    ]
    cmds = [c for c in cmds if c]
    if run:
        for c in cmds:
            subprocess.run(c, shell=True, check=True)
    return cmds


# --------------------------------------------------------------------------- board

BOARD = paths.ROOT / "docs" / "reports" / "v3" / "EXPERIMENTS.md"


STATUSES = ("running", "next", "planned", "done", "dropped")


def queue() -> list[dict[str, Any]]:
    """Every possible arm (``runs/experiments/queue.json``), one entry each: id (X####), arm, plan, title, question,
    priority (1 = first), memory_gb, depends_on (ids that must be done), status (see STATUSES), why (the evidence)."""
    p = ROOT / "queue.json"
    return list(json.loads(p.read_text())) if p.exists() else []


def save_queue(q: list[dict[str, Any]]) -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "queue.json").write_text(json.dumps(q, indent=1))


def pick(budget_gb: float = 32.0, q: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """The entries to start now: by priority, dependencies done, and fitting beside what runs in ``budget_gb``."""
    q = queue() if q is None else q
    done = {e["id"] for e in q if e.get("status") == "done"} | {e["id"] for e in ledger()}
    free = budget_gb - sum(e.get("memory_gb", 0) for e in q if e.get("status") == "running")
    out = []
    for e in sorted(q, key=lambda e: (e.get("priority", 99), e["id"])):
        if e.get("status") not in ("next", "planned") or not set(e.get("depends_on", [])) <= done:
            continue
        if e.get("memory_gb", 0) <= free:
            out.append(e)
            free -= e.get("memory_gb", 0)
    return out


def set_status(eid: str, status: str, **extra: Any) -> None:
    assert status in STATUSES, status
    q = queue()
    for e in q:
        if e["id"] == eid:
            e.update(status=status, **extra)
    save_queue(q)


def board(out: Path | None = None) -> Path:
    """The tracker: every experiment with its status, folder, headline, verdict and next arms, then the queue."""
    rows = []
    for d in sorted(ROOT.iterdir()) if ROOT.exists() else []:
        if (d / "experiment.json").exists():
            m = json.loads((d / "experiment.json").read_text())
            card = json.loads((d / "scorecard.json").read_text()) if (d / "scorecard.json").exists() else {}
            nxt = json.loads((d / "next.json").read_text()) if (d / "next.json").exists() else []
            rows.append((m, card, nxt))
    lines = [
        "# Experiments",
        "",
        f"Generated by `trace-bench exp board` from `{ROOT}`; do not edit by hand. Each experiment's folder holds "
        "its setup (command, commit, code patch, versions, store manifests), every query row, traces, answers, "
        "copied logs, the scorecard and the candidate next arms. Planned work is in `queue.json` there.",
        "",
        "| id | status | parent | title | headline | verdict | folder |",
        "|---|---|---|---|---|---|---|",
    ]
    for m, card, _ in rows:
        head = "; ".join(
            f"{a}: {h.get('right')}/{h.get('queries')} right, median {h.get('median_s')} s, max {h.get('max_s')} s"
            + (f", {h['requests_total']:.0f} req" if h.get("requests_total") else "")
            for a, h in card.get("headline", {}).items()
        )
        lines.append(
            f"| {m['id']} | {m['status']} | {m.get('parent') or ''} | {m['title']} | {head} | {m.get('verdict') or ''} "
            f"| `{ROOT / m['id']}` |"
        )
    lines += ["", "## Next arms suggested by each scorecard", ""]
    for m, _, nxt in rows:
        for n in nxt:
            lines.append(f"- {m['id']} → **{n['arm']}**: {n['why']}")
    lines += [
        "",
        "## Queue",
        "",
        "| id | status | parent | title | question | memory GB |",
        "|---|---|---|---|---|---|",
    ]
    for q in queue():
        lines.append(
            f"| {q['id']} | {q.get('status', 'planned')} | {q.get('parent') or ''} | {q['title']} | {q['question']} "
            f"| {q.get('memory_gb', '')} |"
        )
    path = out or BOARD
    path.write_text("\n".join(lines) + "\n")
    return path


# --------------------------------------------------------------------------- keep or discard (autoresearch-style)

BUDGET_GB = 14.4  # one experiment's processes; the report's limit per process


def passes(c: dict[str, Any]) -> bool:
    """Gates: every query right in every repetition, and memory within the budget."""
    return c["right"] == c["queries"] and c["queries"] > 0 and (c.get("peak_gb") or 0) <= BUDGET_GB


def best() -> str | None:
    p = ROOT / "best.json"
    return str(json.loads(p.read_text())["id"]) if p.exists() else None


def decided_against(eid: str) -> str | None:
    """The best an experiment was first decided against (decisions.jsonl), or None if it was never decided."""
    p = ROOT / "decisions.jsonl"
    for line in p.read_text().splitlines() if p.exists() else []:
        d = json.loads(line)
        if d["id"] == eid and d.get("status") in ("KEEP", "DISCARD", "CRASH"):
            return str(d.get("best_before") or "")
    return None


def decide(eid: str, against: str | None = None) -> dict[str, Any]:
    """KEEP (becomes the current best, its code is merged), DISCARD (stays on its branch) or CRASH (failed gates),
    against the current best: KEEP needs a significant improvement on most headline metrics and no metric or query
    class significantly worse (``compare``). The first experiment that passes the gates becomes the best.
    Logged in decisions.jsonl."""
    exp = load(eid)
    card = json.loads((exp.dir / "scorecard.json").read_text())
    c = next(iter(card["arms"].values()))
    cur = against or best()
    if not passes(c):
        status, why = "CRASH", f"gates: {c['right']}/{c['queries']} right, peak {c.get('peak_gb')} GB"
    elif cur is None or cur == eid:
        status, why = "KEEP", "first to pass the gates"
    else:
        b = load(cur)
        bc = next(iter(json.loads((b.dir / "scorecard.json").read_text())["arms"].values()))
        same_instrument(b, exp)
        v = compare(effective_rows(b, b.primary()), effective_rows(exp, exp.primary()), bc, c)
        status, why = ("KEEP" if v["keep"] else "DISCARD"), _why(v)
        (exp.dir / "vs_best.json").write_text(json.dumps({"best": cur} | v, indent=1))
    if status == "KEEP":
        (ROOT / "best.json").write_text(json.dumps({"id": eid, "since": _now()}))
    out = {"id": eid, "at": _now(), "status": status, "why": why, "best_before": cur}
    with (ROOT / "decisions.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")
    exp._write_meta(exp.meta | {"decision": status, "decision_why": why})
    return out


def evaluate(eid: str, ref: str | None) -> dict[str, Any]:
    """Evaluation mode (not a loop candidate): compare a finished experiment with ``ref`` exactly as ``decide`` would,
    write the full comparison to ``vs_<ref>.json`` and record the verdict ``decide`` *would* give, as information
    only. Never touches best.json or decisions.jsonl and never sets ``decision`` (so nothing is kept or discarded).
    Without ``ref`` (a reference measurement) nothing is compared: the run is only marked as an evaluation."""
    exp = load(eid)
    card = json.loads((exp.dir / "scorecard.json").read_text())
    c = next(iter(card["arms"].values()))
    out: dict[str, Any] = {"id": eid, "reference": ref, "evaluation_only": True, "at": _now()}
    if not passes(c):
        out |= {"would_be": "CRASH", "why": f"gates: {c['right']}/{c['queries']} right, peak {c.get('peak_gb')} GB"}
        v: dict[str, Any] = {}
    elif not ref:
        out |= {"would_be": "n/a", "why": "no reference: measured only"}
        v = {}
    else:
        b = load(ref)
        bc = next(iter(json.loads((b.dir / "scorecard.json").read_text())["arms"].values()))
        same_instrument(b, exp)
        v = compare(effective_rows(b, b.primary()), effective_rows(exp, exp.primary()), bc, c)
        out |= {"would_be": "KEEP" if v["keep"] else "DISCARD", "why": _why(v)}
    if ref:
        (exp.dir / f"vs_{ref}.json").write_text(json.dumps(out | v, indent=1))
    exp._write_meta(exp.meta | {"evaluation": {"against": ref, "would_be": out["would_be"], "why": out["why"]}})
    return out


def pareto() -> dict[str, dict[str, Any]]:
    """Per query class, the experiment with the lowest p95 time among those that pass the gates (GEPA-style archive:
    a candidate that wins any class is kept for later combination)."""
    out: dict[str, dict[str, Any]] = {}
    for d in sorted(ROOT.iterdir()) if ROOT.exists() else []:
        if not (d / "scorecard.json").exists():
            continue
        if "evaluation" in json.loads((d / "experiment.json").read_text()):
            continue  # evaluation runs are not loop candidates
        c = next(iter(json.loads((d / "scorecard.json").read_text())["arms"].values()), None)
        if not c or not passes(c):
            continue
        for cls, x in c["by_class"].items():
            p = x["p95_s"]
            if p is not None and p >= 0 and (cls not in out or p < out[cls]["p95_s"]):
                out[cls] = {"id": d.name, "p95_s": p, "mb_median": x["mb_median"]}
    return out


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def stale() -> list[dict[str, Any]]:
    """Queue entries marked running whose suite process is gone (stopped, killed, machine restarted): restart them
    with ``python -m trace_db.bench.suite <id>``; finished query runs are kept and skipped."""
    out = []
    for e in queue():
        if e.get("status") != "running":
            continue
        p = ROOT / e["id"] / "run.json"
        pid = json.loads(p.read_text()).get("pid") if p.exists() else None
        if not pid or not alive(int(pid)):
            out.append(e)
    return out


MIN_REPS = 3


def enough(eid: str, arm: str = "main") -> bool:
    """After MIN_REPS repetitions, are more needed? No if there is no best to compare with yet, or if the comparison
    with the current best is already settled: KEEP, or some metric or class significantly worse (more repetitions
    narrow intervals, so they could only confirm it). Otherwise run up to the full count."""
    cur = best()
    if cur is None or cur == eid:
        return True
    exp, b = load(eid), load(cur)
    bp = b.dir / "scorecard.json"
    if not bp.exists() or not b.arms():
        return True
    bc = next(iter(json.loads(bp.read_text())["arms"].values()))
    rows = effective_rows(exp, arm)
    c = _arm_card(rows, [], counts_valid(exp, arm)) | {
        k: exp.meta.get("arms", {}).get(arm, {}).get(k) for k in ("store_gb", "index_gb")}  # fmt: skip
    if instrument_of(b.meta) != instrument_of(exp.meta):
        return True  # nothing to compare with: keep measuring
    v = compare(effective_rows(b, b.primary()), rows, bc, c)
    return bool(v["keep"] or v["worse"])


def use_counts(eid: str, arm: str) -> dict[str, Any]:
    """Take requests and GB read of experiment ``eid`` from its extra ``arm`` (measured on a proxy of its own); times
    and answers stay with the main arm. Rescores the experiment and, if it was already decided, re-evaluates the
    decision against the best then (a KEEP is not changed unless the gates fail)."""
    exp = load(eid)
    exp._write_meta(exp.meta | {"counts_from": arm})
    return score(exp)
