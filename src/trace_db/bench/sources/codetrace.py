"""CodeTraceBench: coding-agent runs in which people marked the wrong steps.

One ``.tar.zst`` per run. Four agents, five log layouts; ``run_of`` turns each into one JSON value with a
step list, which the generic trajectory converter reads. The run keeps the agent's own log and the test
harness's ``results.json`` (an automatic outcome). Terminal recordings repeat the log and are left out, as
are request dumps (``debug.json``, of which only times are used) and the per-step copy of the whole prompt
in SWE-agent logs (``query``).

The marks come from the manifest table and never enter the run: ``META`` lists the only manifest columns a
run may carry. Marks give a step number, and about 60% also quote the step and where it is in the log. How
the numbers were assigned is not documented, and for OpenHands they drift from any count of actions. So a
mark is usable only if its quote is found where it says; the others are kept with a ``problem``.
"""

from __future__ import annotations

import io
import json
import re
import tarfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from trace_db.bench.sources.trajectories import _hex, unit_to_otlp

REPO = "NJU-LINK/CodeTraceBench"
TABLE = "bench_manifest.full.parquet"
META = ("traj_id", "agent", "model", "task_name", "difficulty", "category", "tags", "solved")
KINDS = {"incorrect_step_ids": "incorrect_step", "unuseful_step_ids": "unuseful_step"}
NOT_VERIFIABLE = "step number only: position not verifiable"

_EVENT = re.compile(r"/events/(\d+)\.json$")
_EPISODE = re.compile(r"/episode-(\d+)/(prompt\.txt|response\.txt|debug\.json)$")
_COMPLETION = re.compile(r"-\d{9,}\.\d+\.json$")


def _wanted(name: str) -> bool:
    return bool(
        name.endswith((".traj.json", ".traj", "/results.json"))
        or _EVENT.search(name)
        or _EPISODE.search(name)
        or (_COMPLETION.search(name) and name.startswith("swe_raw/openhands"))
    )


def read_archive(path: Path) -> dict[str, bytes]:
    import zstandard

    out = {}
    with (
        open(path, "rb") as f,
        zstandard.ZstdDecompressor().stream_reader(f) as z,
        tarfile.open(fileobj=io.BufferedReader(z), mode="r|") as t,
    ):
        for m in t:
            if m.isfile() and _wanted(m.name):
                g = t.extractfile(m)
                out[m.name] = g.read() if g else b""
    return out


def _json(b: bytes) -> Any:
    try:
        return json.loads(b)
    except ValueError:
        return None


def _events(files: dict[str, bytes]) -> list[dict[str, Any]]:
    """OpenHands event log in order. A damaged file stays as its text."""
    found = {int(m[1]): b for n, b in files.items() if (m := _EVENT.search(n))}
    out = []
    for i, b in sorted(found.items()):
        e = _json(b)
        out.append(e if isinstance(e, dict) else {"id": i, "unparsable": b.decode("utf-8", "replace")})
    return out


def _episodes(files: dict[str, bytes]) -> list[dict[str, Any]]:
    """Terminus log: what the terminal showed, then what the model answered, per episode."""
    parts: dict[int, dict[str, bytes]] = {}
    for n, b in files.items():
        if m := _EPISODE.search(n):
            parts.setdefault(int(m[1]), {})[m[2]] = b
    out = []
    for i, p in sorted(parts.items()):
        dbg = _json(p.get("debug.json", b""))
        dbg = dbg if isinstance(dbg, dict) else {}
        for role, name, key in (("user", "prompt.txt", "start_time"), ("assistant", "response.txt", "end_time")):
            if name in p:
                s = {"role": role, "content": p[name].decode("utf-8", "replace"), "episode": i}
                t = dbg.get(key)
                out.append({**s, "timestamp": t.replace(" ", "T")} if isinstance(t, str) and t[:2] == "20" else s)
    return out


def _completions(files: dict[str, bytes]) -> list[dict[str, Any]]:
    """OpenHands on SWE-bench kept one file per model call, each with the whole prompt. Steps: what each
    prompt adds to the one before, then the answer. If the history was shortened, the new prompt is
    repeated from where it differs."""
    calls = [d for n, b in files.items() if _COMPLETION.search(n) and isinstance(d := _json(b), dict)]
    out: list[dict[str, Any]] = []
    prev: list[Any] = []
    for d in sorted(calls, key=lambda d: d["timestamp"]):
        msgs = d["messages"]
        k = 0
        while k < min(len(prev), len(msgs)) and prev[k] == msgs[k]:
            k += 1
        new = msgs[k:]
        if prev and k == len(prev) and new and new[0].get("role") == "assistant":
            new = new[1:]  # the previous answer, already there
        out += new
        r = d["response"]
        out.append({**r["choices"][0]["message"], "usage": r.get("usage"), "model": r.get("model"),
                    "timestamp": d["timestamp"]})  # fmt: skip
        prev = msgs
    return out


def run_of(files: dict[str, bytes], meta: dict[str, Any]) -> dict[str, Any] | None:
    """The run as one JSON value, or None if the archive has no agent log."""
    if extra := set(meta) - set(META):
        raise ValueError(f"unexpected fields {sorted(extra)}")
    log: dict[str, Any] | None = None
    traj = sorted(n for n in files if n.endswith((".traj.json", ".traj")))
    if traj:
        log = json.loads(files[traj[0]])
        assert log is not None
        if "trajectory" in log:  # SWE-agent: steps with action and observation; history repeats them
            log["trajectory"] = [{k: v for k, v in s.items() if k != "query"} for s in log["trajectory"]]
            first = [m for m in log.pop("history", []) if m.get("role") != "assistant" and not m.get("is_demo")]
            log["prompt"] = first[:2]
    elif events := _events(files):
        log = {"events": events}
    elif episodes := _episodes(files):
        log = {"episodes": episodes}
    elif messages := _completions(files):
        log = {"messages": messages}
    if log is None:
        return None
    result = next((_json(b) for n, b in files.items() if n.endswith("/results.json")), None)
    return {**meta, "results": result, "log": log}


def groups_of(run: dict[str, Any]) -> list[list[int]] | None:
    """Model calls of an OpenHands event log: the agent's actions, not its set-up events."""
    events = run["log"].get("events")
    if events is None:
        return None
    skip = ("system", "recall", "condensation")
    return [[i] for i, e in enumerate(events)
            if e.get("source") == "agent" and e.get("action") and e["action"] not in skip]  # fmt: skip


def to_otlp(run: dict[str, Any], *, source: dict[str, str]) -> dict[str, Any] | None:
    return unit_to_otlp(run, source=source, fmt="trajectory", groups=groups_of(run))


def table(root: Path, columns: list[str]) -> dict[str, dict[str, Any]]:
    """Manifest rows by archive path."""
    import pyarrow.parquet as pq

    rows = pq.read_table(root / TABLE, columns=[*dict.fromkeys([*columns, "artifact_path"])]).to_pylist()
    return {r["artifact_path"]: {c: r[c] for c in columns} for r in rows if r["artifact_path"]}


def units(root: Path, rel: str, rows: dict[str, dict[str, Any]]) -> Iterator[tuple[str, int, Any]]:
    run = run_of(read_archive(root / rel), rows[rel])
    if run is not None:
        yield "codetrace", 0, run


def locate(ref: dict[str, Any], files: dict[str, bytes], run: dict[str, Any]) -> int | None:
    """Index of the step a mark quotes, if the quote is found where the mark says it is."""
    path, text, log = ref["path"] or "", (ref["content"] or "").strip(), run["log"]
    if m := _EVENT.search(path):
        want = _json(text.encode())
        hits = [i for i, e in enumerate(log.get("events", [])) if e.get("id") == int(m[1]) and e == want]
    elif m := _EPISODE.search(path):
        hits = [i for i, s in enumerate(log.get("episodes", []))
                if s["role"] == "assistant" and s["episode"] == int(m[1]) and s["content"].strip() == text]  # fmt: skip
    elif path.endswith(".traj.json") and "messages" in log:
        raw = next(b for n, b in files.items() if n.endswith(".traj.json")).decode("utf-8", "replace")
        starts = [i for i, line in enumerate(raw.split("\n"), 1) if line == "    {"]  # messages, two levels deep
        want = _json(text.rstrip(",").encode())
        if len(starts) != len(log["messages"]) or ref["line_start"] not in starts:
            return None
        i = starts.index(ref["line_start"])
        hits = [i] if log["messages"][i] == want else []
    else:
        return None
    return hits[0] if len(hits) == 1 else None


def labels(root: Path, revision: str) -> Iterator[dict[str, Any]]:
    """Every mark, in the layout of ``data/labels/failures.jsonl``."""
    for rel, row in sorted(table(root, [*META, "incorrect_stages"]).items()):
        stages = row.pop("incorrect_stages") or []
        marks = sorted({(i, KINDS[k]) for g in stages for k in KINDS for i in g[k] or []})
        if not marks:
            continue
        refs = {s["step_id"]: s["action_ref"] for g in stages for s in g["steps"] or [] if s["action_ref"]}
        files = read_archive(root / rel) if (root / rel).exists() else {}
        run = run_of(files, row)
        tid = _hex(REPO, revision, rel, "0", n=32)
        for number, kind in marks:
            at, problem = None, None
            if run is None:
                problem = "the archive has no agent log"
            elif not (refs.get(number) or {}).get("content"):
                problem = NOT_VERIFIABLE
            else:
                at = locate(refs[number], files, run)
                problem = None if at is not None else "quoted step not found in run"
            yield {"trace_id": tid, "span_id": None if at is None else _hex(tid, "step", str(at), n=16),
                   "step": at, "category": None, "impact": None, "reason": None, "evidence": None,
                   "agent": None, "kind": kind, "problem": problem, "source_step": number}  # fmt: skip
