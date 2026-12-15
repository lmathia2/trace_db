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


# --------------------------------------------------------------------------- scorecard


def _q(xs: list[float], p: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(p * len(xs)) - 1))]


def _last(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The counted repetition of each query: the last row written for it."""
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        out[r["qid"]] = r
    return out


def _arm_card(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    secs = [r["s"] for r in rows.values() if r.get("s") is not None]
    card: dict[str, Any] = {
        "queries": len(rows),
        "right": sum(1 for r in rows.values() if r.get("right") is True),
        "wrong": sum(1 for r in rows.values() if r.get("right") is False and not r.get("error")),
        "errors": sum(1 for r in rows.values() if r.get("error")),
        "total_s": round(sum(secs), 2),
        "median_s": _q(secs, 0.5),
        "p95_s": _q(secs, 0.95),
        "max_s": max(secs, default=None),
        "slow": sum(1 for s in secs if s > SLOW_S),
    }
    for k in ("requests", "mb", "bytes"):
        vals = [r[k] for r in rows.values() if r.get(k) is not None]
        if vals:
            card[f"{k}_total"] = round(sum(vals), 1)
            card[f"{k}_median"] = _q(vals, 0.5)
            card[f"{k}_max"] = max(vals)
    peaks = [r["peak_gb"] for r in rows.values() if r.get("peak_gb") is not None]
    if peaks:
        card["peak_gb"] = max(peaks)
    by: dict[str, list[float]] = {}
    for r in rows.values():
        if r.get("s") is not None:
            by.setdefault(r["class"], []).append(r["s"])
    card["by_class"] = {c: {"n": len(v), "median_s": _q(v, 0.5), "max_s": max(v)} for c, v in sorted(by.items())}
    worst = sorted((r for r in rows.values() if r.get("s") is not None), key=lambda r: -r["s"])[:10]
    card["slowest"] = [{k: r.get(k) for k in ("qid", "class", "variant", "s", "requests", "mb")} for r in worst]
    return card


def _paired(base: dict[str, dict[str, Any]], cand: dict[str, dict[str, Any]]) -> dict[str, Any]:
    both = [q for q in cand if q in base and base[q].get("s") and cand[q].get("s")]
    ratios = {q: cand[q]["s"] / base[q]["s"] for q in both}
    floor = 0.05  # differences under 50 ms are noise for this purpose
    real = {q: r for q, r in ratios.items() if max(base[q]["s"], cand[q]["s"]) > floor}
    g = math.exp(sum(math.log(r) for r in ratios.values()) / len(ratios)) if ratios else None
    return {
        "paired": len(both),
        "geomean_time_ratio": round(g, 3) if g else None,
        "slower_2x": sorted(q for q, r in real.items() if r > 2),
        "faster_2x": sorted(q for q, r in real.items() if r < 0.5),
        "answer_changed": sorted(
            q
            for q in both
            if base[q].get("digest") and cand[q].get("digest") and base[q]["digest"] != cand[q]["digest"]
        ),
    }


def score(exp: Experiment) -> dict[str, Any]:
    m = exp.meta
    rows = {a: _last(exp.arm(a).rows()) for a in exp.arms()}
    card: dict[str, Any] = {"id": exp.id, "scored": _now(), "slow_s": SLOW_S, "arms": {}}
    for a, r in rows.items():
        card["arms"][a] = _arm_card(r)
    base = m.get("baseline")
    if base in rows:
        card["vs_baseline"] = {a: _paired(rows[base], r) for a, r in rows.items() if a != base}
    setup = json.loads((exp.dir / "setup.json").read_text()) if (exp.dir / "setup.json").exists() else {}
    card["stores_gb"] = {s["path"]: round(s["bytes"] / 1e9, 2) for s in setup.get("stores", [])}
    card["headline"] = {
        a: {
            k: c.get(k)
            for k in ("queries", "right", "wrong", "errors", "median_s", "max_s", "slow", "requests_total", "mb_total")
        }
        for a, c in card["arms"].items()
    }
    (exp.dir / "scorecard.json").write_text(json.dumps(card, indent=1))
    (exp.dir / "scorecard.md").write_text(markdown(card, m))
    return card


def markdown(card: dict[str, Any], meta: dict[str, Any]) -> str:
    cols = (
        "queries",
        "right",
        "wrong",
        "errors",
        "median_s",
        "p95_s",
        "max_s",
        "slow",
        "requests_total",
        "mb_total",
        "peak_gb",
    )
    out = [f"# {meta['id']}: {meta['title']}", "", meta["question"], ""]
    if meta.get("parent"):
        out += [f"Parent: {meta['parent']}", ""]
    out += ["| arm | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for a, c in card["arms"].items():
        out.append(f"| {a} | " + " | ".join("" if c.get(k) is None else str(c.get(k)) for k in cols) + " |")
    for a, v in card.get("vs_baseline", {}).items():
        out += ["", f"**{a} against {meta['baseline']}**: {v['paired']} paired queries, time ratio (geometric mean) "
                f"{v['geomean_time_ratio']}; slower over 2×: {len(v['slower_2x'])}; faster over 2×: "
                f"{len(v['faster_2x'])}; answers changed: {len(v['answer_changed'])}"]  # fmt: skip
    return "\n".join(out) + "\n"


def suggest(card: dict[str, Any]) -> list[dict[str, Any]]:
    """Candidate next arms, each tied to the scorecard numbers that call for it. A starting list, edited by hand."""
    out: list[dict[str, Any]] = []
    for a, c in card["arms"].items():
        if c["wrong"] or c["errors"]:
            out.append({"arm": f"fix-{a}", "why": f"{c['wrong']} wrong and {c['errors']} failed answers", "from": a})
        if c["slow"]:
            worst = c["slowest"][:3]
            out.append(
                {
                    "arm": f"speed-{a}",
                    "why": f"{c['slow']} queries over {SLOW_S:g} s; worst {[(w['qid'], w['s']) for w in worst]}",
                    "from": a,
                }
            )
        if c.get("requests_max", 0) and c["requests_max"] > 1000:
            out.append(
                {"arm": f"fewer-requests-{a}", "why": f"up to {c['requests_max']} requests per query", "from": a}
            )
    for a, v in card.get("vs_baseline", {}).items():
        if v["slower_2x"]:
            out.append({"arm": f"regressions-{a}", "why": f"slower over 2× on {v['slower_2x'][:5]}", "from": a})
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
