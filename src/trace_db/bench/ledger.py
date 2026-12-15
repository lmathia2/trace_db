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

from trace_db.bench import paths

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


class Arm:
    """One arm of an experiment: query rows, events and answers, each appended and flushed as it happens."""

    def __init__(self, exp: Experiment, name: str) -> None:
        self.exp, self.name = exp, name
        self.dir = exp.dir / "arms" / name
        self.dir.mkdir(parents=True, exist_ok=True)

    def _append(self, file: str, row: dict[str, Any]) -> None:
        with (self.dir / file).open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")

    def query(self, row: dict[str, Any]) -> None:
        """A finished query: qid, class, s, right, plus whatever was counted (requests, mb, peak_gb, error...)."""
        self._append("queries.jsonl", {"arm": self.name, "at": _now(), **row})

    def event(self, kind: str, **info: Any) -> None:
        self._append("trace.jsonl", {"at": _now(), "t": round(time.time(), 3), "kind": kind, **info})

    def answer(self, qid: str, answer: Any) -> None:
        with gzip.open(self.dir / "answers.jsonl.gz", "at") as f:
            f.write(json.dumps({"qid": qid, "answer": answer}, default=str) + "\n")

    def rows(self) -> list[dict[str, Any]]:
        p = self.dir / "queries.jsonl"
        return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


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
) -> Experiment:
    """Create the experiment folder and record everything needed to run it again."""
    eid = exp_id or _next_id()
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
        "stores": [store_manifest(Path(s)) for s in stores],
    }
    (d / "setup.json").write_text(json.dumps(setup, indent=1, default=str))
    return exp


def load(eid: str) -> Experiment:
    return Experiment(ROOT / eid)


# --------------------------------------------------------------------------- scorecard (v4)

LOOKUPS = ("Q1_trace_open", "Q2_call_input", "Q7_reconstruct")
P95_GUARD, BYTES_GUARD = 1.25, 1.10  # docs/BENCHMARK.md, hill-climbing rule 3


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


def per_query(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per query over repetitions: median seconds (a failed run counts as infinitely slow), right in every
    repetition, median requests and MB, and the seconds of each repetition."""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["qid"], []).append(r)
    out = {}
    for qid, rs in by.items():
        secs = [r["s"] if r.get("s") is not None and not r.get("error") else math.inf for r in rs]
        out[qid] = {
            "class": rs[0]["class"],
            "reps": {
                r.get("rep", 0): (r["s"] if r.get("s") is not None and not r.get("error") else math.inf) for r in rs
            },
            "s": _med(secs),
            "right": all(r.get("right") is True for r in rs),
            "error": any(r.get("error") for r in rs),
            "requests": _med([r["requests"] for r in rs if r.get("requests") is not None]),
            "mb": _med([r["mb"] for r in rs if r.get("mb") is not None]),
        }
    return out


def _arm_card(rows: list[dict[str, Any]], events: list[dict[str, Any]]) -> dict[str, Any]:
    pq_ = per_query(rows)
    reps = sorted({r.get("rep", 0) for r in rows})
    over = [sum(1 for q in pq_.values() if q["reps"].get(k, math.inf) > SLOW_S) for k in reps]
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
        "requests_total": sum(q["requests"] or 0 for q in pq_.values()),
        "gb_read_total": round(sum(q["mb"] or 0 for q in pq_.values()) / 1e3, 2),
        "peak_gb": max((e["peak_gb"] for e in events if e.get("kind") == "job" and e.get("peak_gb")), default=None),
        "by_class": classes,
        "slowest": [{"qid": k, "class": v["class"], "s": v["s"] if math.isfinite(v["s"]) else None} for k, v in worst],
    }


def _vs(base: dict[str, dict[str, Any]], cand: dict[str, dict[str, Any]], seed: int = 7) -> dict[str, Any]:
    """Paired comparison on the queries both answered: geometric mean of per-query time ratios with a 95% bootstrap
    interval over queries, and the worst class by p95 time and by median MB read (the BENCHMARK.md guards)."""
    import random

    both = [q for q in cand if q in base and math.isfinite(cand[q]["s"]) and math.isfinite(base[q]["s"])]
    logs = [math.log(max(cand[q]["s"], 1e-3) / max(base[q]["s"], 1e-3)) for q in both]
    out: dict[str, Any] = {"paired": len(both)}
    if logs:
        rnd = random.Random(seed)
        boots = sorted(sum(rnd.choice(logs) for _ in logs) / len(logs) for _ in range(1000))
        out |= {"time_ratio": round(math.exp(sum(logs) / len(logs)), 3),
                "ratio_lo": round(math.exp(boots[24]), 3), "ratio_hi": round(math.exp(boots[974]), 3)}  # fmt: skip
    worst_t, worst_b = (None, 0.0), (None, 0.0)
    for c in {v["class"] for v in cand.values()}:
        bt = _q([v["s"] for v in base.values() if v["class"] == c], 0.95)
        ct = _q([v["s"] for v in cand.values() if v["class"] == c], 0.95)
        if bt and ct and math.isfinite(bt) and bt > 0.05:
            r = ct / bt
            if r > worst_t[1]:
                worst_t = (c, r)
        bb = _med([v["mb"] for v in base.values() if v["class"] == c and v["mb"] is not None])
        cb = _med([v["mb"] for v in cand.values() if v["class"] == c and v["mb"] is not None])
        if bb and cb is not None and bb > 0.1 and cb / bb > worst_b[1]:
            worst_b = (c, cb / bb)
    failed = worst_t[0] is not None and not math.isfinite(worst_t[1])  # a query of that class failed in a repetition
    out |= {"worst_p95_class": worst_t[0], "worst_p95_failed": failed,
            "worst_p95_ratio": round(worst_t[1], 3) if worst_t[0] and not failed else None,
            "worst_mb_class": worst_b[0], "worst_mb_ratio": round(worst_b[1], 3) if worst_b[0] else None}  # fmt: skip
    out["guards_ok"] = (
        not failed and (out["worst_p95_ratio"] or 0) <= P95_GUARD and (out["worst_mb_ratio"] or 0) <= BYTES_GUARD
    )
    return out


def _events(arm: Arm) -> list[dict[str, Any]]:
    p = arm.dir / "trace.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def score(exp: Experiment) -> dict[str, Any]:
    m = exp.meta
    card: dict[str, Any] = {"id": exp.id, "scored": _now(), "version": 4, "slow_s": SLOW_S, "arms": {}}
    for a in exp.arms():
        arm = exp.arm(a)
        c = _arm_card(arm.rows(), _events(arm))
        c |= {k: m.get("arms", {}).get(a, {}).get(k) for k in ("store_gb", "index_gb")}
        card["arms"][a] = c
    parent = m.get("parent")
    if parent and (ROOT / parent / "experiment.json").exists():
        p = load(parent)
        prow = per_query(p.arm(p.arms()[0]).rows()) if p.arms() else {}
        card["vs_parent"] = {a: _vs(prow, per_query(exp.arm(a).rows())) for a in exp.arms()} if prow else {}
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
        out.append(f"| {a} | " + " | ".join("" if c.get(k) is None else str(c.get(k)) for k in cols) + " |")
    for a, v in card.get("vs_parent", {}).items():
        out += ["", f"**{a} against {meta['parent']}**: time ratio {v.get('time_ratio')} "
                f"[{v.get('ratio_lo')}, {v.get('ratio_hi')}] over {v['paired']} queries; worst class p95 "
                f"{v['worst_p95_class']} x{v['worst_p95_ratio']}, MB {v['worst_mb_class']} x{v['worst_mb_ratio']}; "
                f"guards {'ok' if v['guards_ok'] else 'FAILED'}"]  # fmt: skip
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


def better(c: dict[str, Any], v: dict[str, Any], b: dict[str, Any]) -> tuple[bool, str]:
    """Is the candidate card ``c`` (with ``v`` = its comparison with the current best) better than the best ``b``?
    In order: fewer queries over 5 s (median over repetitions); the same, and at least 10% fewer GB read from S3;
    the same, and the time ratio's whole 95% interval below 1. The per-class guards must hold in every case."""
    if not v.get("guards_ok", False):
        return False, f"guard: class {v.get('worst_p95_class')} p95 x{v.get('worst_p95_ratio')}, " \
                      f"{v.get('worst_mb_class')} MB x{v.get('worst_mb_ratio')}"  # fmt: skip
    if c["over5_median"] < b["over5_median"]:
        return True, f"over 5 s: {c['over5_median']} < {b['over5_median']}"
    if c["over5_median"] > b["over5_median"]:
        return False, f"over 5 s: {c['over5_median']} > {b['over5_median']}"
    if c["gb_read_total"] <= 0.9 * b["gb_read_total"]:
        return True, f"GB read {c['gb_read_total']} <= 0.9 x {b['gb_read_total']}"
    if (v.get("ratio_hi") or 2) < 1:
        return True, f"time ratio {v['time_ratio']} [{v['ratio_lo']}, {v['ratio_hi']}]"
    return False, "no clear gain"


def best() -> str | None:
    p = ROOT / "best.json"
    return str(json.loads(p.read_text())["id"]) if p.exists() else None


def decide(eid: str) -> dict[str, Any]:
    """KEEP (becomes the current best, its code is merged), DISCARD (stays on its branch) or CRASH (failed gates),
    against the current best. The first experiment that passes the gates becomes the best. Logged in decisions.jsonl."""
    exp = load(eid)
    card = json.loads((exp.dir / "scorecard.json").read_text())
    c = next(iter(card["arms"].values()))
    cur = best()
    if not passes(c):
        status, why = "CRASH", f"gates: {c['right']}/{c['queries']} right, peak {c.get('peak_gb')} GB"
    elif cur is None or cur == eid:
        status, why = "KEEP", "first to pass the gates"
    else:
        b = load(cur)
        bc = next(iter(json.loads((b.dir / "scorecard.json").read_text())["arms"].values()))
        v = _vs(per_query(b.arm(b.arms()[0]).rows()), per_query(exp.arm(exp.arms()[0]).rows()))
        ok, why = better(c, v, bc)
        status = "KEEP" if ok else "DISCARD"
    if status == "KEEP":
        (ROOT / "best.json").write_text(json.dumps({"id": eid, "since": _now()}))
    out = {"id": eid, "at": _now(), "status": status, "why": why, "best_before": cur}
    with (ROOT / "decisions.jsonl").open("a") as f:
        f.write(json.dumps(out) + "\n")
    exp._write_meta(exp.meta | {"decision": status, "decision_why": why})
    return out


def pareto() -> dict[str, dict[str, Any]]:
    """Per query class, the experiment with the lowest p95 time among those that pass the gates (GEPA-style archive:
    a candidate that wins any class is kept for later combination)."""
    out: dict[str, dict[str, Any]] = {}
    for d in sorted(ROOT.iterdir()) if ROOT.exists() else []:
        if not (d / "scorecard.json").exists():
            continue
        c = next(iter(json.loads((d / "scorecard.json").read_text())["arms"].values()), None)
        if not c or not passes(c):
            continue
        for cls, x in c["by_class"].items():
            p = x["p95_s"]
            if p is not None and p >= 0 and (cls not in out or p < out[cls]["p95_s"]):
                out[cls] = {"id": d.name, "p95_s": p, "mb_median": x["mb_median"]}
    return out
