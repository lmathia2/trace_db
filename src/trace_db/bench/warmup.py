"""Warm-up queries for instrument s3-v6 ("service mode").

The deployment target is a long-running query service, so one-off per-process costs (opening the store, loading hint
tables on the first query of a class) must not be timed. Every fresh process of an s3-v6 suite first runs this set,
untimed, then the timed queries. The set is generated once, deterministically (``SEED``), and written next to the frozen
workload as ``warmup.json``. Single-trace targets are drawn from the same per-span facts the frozen workload's Q3
filters are drawn from (``<workload>/parts``: the pool's raw shards are no longer on disk, so ``workload_pool._points``
cannot run); the rest are the frozen generators' own shapes with other values (``FIXED``, ``_q3``). It needs no
answers. No warm-up query has the parameters of any scored query, so a process never
answers a scored query from a cache the warm-up filled. Classes whose queries have no parameters to vary (Q6 cohorts,
Q12 error_above) have no warm-up queries.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from trace_db.bench import paths

SEED = 7919  # the frozen workload uses seed 0
PER_CLASS = 2  # queries per (class, variant)
INSTRUMENTS = ("s3-v6",)  # instruments whose suites warm every process up first
PATH = paths.SHARED / "workload" / "v3-full" / "warmup.json"
DAY_NS = 86_400 * 10**9
OPENHANDS = "nebius/SWE-rebench-openhands-trajectories"
HAL = "agent-evals/hal_traces"

# Hand-set alternatives to workload_search.FIXED (other tools, windows, thresholds), same shapes, none equal to a
# scored query.
FIXED: list[tuple[str, str, dict[str, Any]]] = [
    ("Q9_range", "tokens", {"t0": 1_776_000_000 * 10**9, "t1": 1_778_000_000 * 10**9, "lo": 20_000, "hi": 40_000}),
    ("Q9_range", "tokens", {"t0": 0, "t1": 2_000_000_000 * 10**9, "lo": 400_000, "hi": 600_000}),
    ("Q9_range", "duration", {"tool": "Read", "min_ns": 30 * 10**9}),
    ("Q9_range", "duration", {"tool": "Edit", "min_ns": 120 * 10**9}),
    ("Q9_range", "trace_calls", {"source": OPENHANDS, "lo": 40, "hi": 60}),
    ("Q9_range", "trace_calls", {"source": HAL, "lo": 20, "hi": 40}),
    ("Q9_range", "top_calls", {"t0": 1_776_000_000 * 10**9, "t1": 1_780_000_000 * 10**9, "k": 10}),
    ("Q9_range", "top_calls", {"t0": 0, "t1": 2_000_000_000 * 10**9, "k": 5}),
    ("Q9_range", "top_traces", {"k": 10}),
    ("Q9_range", "top_traces", {"k": 5}),
    ("Q10_sequence", "fail_streak", {"min": 3}),
    ("Q10_sequence", "fail_streak", {"min": 10}),
    ("Q10_sequence", "directly", {"a": "Read", "b": "Edit"}),
    ("Q10_sequence", "directly", {"a": "Bash", "b": "Read"}),
    ("Q10_sequence", "recovery", {"tool": "Bash"}),
    ("Q10_sequence", "recovery", {"tool": "Read"}),
    ("Q10_sequence", "unverified", {"edits": ["Edit", "Write"], "runs": ["Bash", "bash"]}),
    ("Q10_sequence", "bounds", {"first": "Read", "last": "Edit"}),
    ("Q10_sequence", "bounds", {"first": "Bash", "last": "Bash"}),
    ("Q10_sequence", "text_then", {"source": OPENHANDS, "a": "ImportError", "b": "pip install"}),
    ("Q10_sequence", "text_then", {"source": OPENHANDS, "a": "KeyError", "b": "git status"}),
    ("Q12_structure", "child_errors", {"min": 3}),
    ("Q12_structure", "child_errors", {"min": 1}),
    ("Q12_structure", "siblings", {"a": "Read", "b": "Edit"}),
    ("Q12_structure", "siblings", {"a": "Bash", "b": "Read"}),
    ("Q13_conjunction", "failed_run", {"source": HAL, "phrase": "Timeout"}),
    ("Q13_conjunction", "failed_run", {"source": HAL, "phrase": "KeyError"}),
    ("Q13_conjunction", "errors_and_tool", {"tool": "Bash"}),
    ("Q13_conjunction", "errors_and_tool", {"tool": "Read"}),
    ("Q13_conjunction", "text_without", {"source": OPENHANDS, "a": "ValueError", "b": "git status", "without": "Err"}),
    ("Q13_conjunction", "text_without", {"source": OPENHANDS, "a": "TypeError", "b": "pytest", "without": "Trace"}),
    ("Q16_pattern", "regex", {"pattern": "error: [a-z]+", "ignore_case": False}),
    ("Q16_pattern", "regex", {"pattern": "no such file", "ignore_case": True}),
    ("Q17_trend", "chat", {"t0": 1_770_000_000 * 10**9, "t1": 1_780_000_000 * 10**9, "op": "chat"}),
    ("Q17_trend", "tool", {"t0": 1_770_000_000 * 10**9, "t1": 1_780_000_000 * 10**9, "op": "execute_tool"}),
    ("Q17_trend", "none", {"t0": 1_000_000_000 * 10**9, "t1": 1_001_000_000 * 10**9, "op": "chat"}),
    ("Q4_text_search", "", {"phrase": "KeyError"}),
    ("Q4_text_search", "", {"phrase": "Connection refused"}),
]  # fmt: skip


def _key(q: dict[str, Any]) -> str:
    return json.dumps([q["class"], q["params"]], sort_keys=True)


def sha256(path: Path = PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path = PATH) -> list[dict[str, Any]]:
    """The warm-up queries (class, params, qid ``W-<class>-nnn``)."""
    if not path.exists():
        raise FileNotFoundError(f"{path}: build the warm-up set first (python -m trace_db.bench.warmup)")
    return list(json.loads(path.read_text())["queries"])


def info(path: Path = PATH) -> dict[str, Any]:
    """What a run records about the warm-up set: path, checksum and size."""
    return {"path": str(path), "sha256": sha256(path), "queries": len(load(path)), "seed": SEED}


def _q3(scored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Q3 filters from the scored ones: windows moved by days, other model/source pairs."""
    q3 = [q["params"] for q in scored if q["class"] == "Q3_filter"]
    out = []
    for p in q3:
        if p["t0"] is not None:
            out.append({**p, "t0": p["t0"] + 3 * DAY_NS, "t1": p["t1"] + 3 * DAY_NS})
    timeless = [p for p in q3 if p["t0"] is None]
    for a, b in zip(timeless, timeless[1:] + timeless[:1], strict=True):
        out.append({**a, "model": b["model"]})
    return [{"class": "Q3_filter", "params": p, "stratum": None} for p in out]


def _spans(wdir: Path, files: int = 12, per_file: int = 60) -> list[dict[str, Any]]:
    """Point-query candidates: spans sampled with a fixed seed from some of the workload's fact parts, as
    class/params/stratum (stratum = source), in a fixed order."""
    import random

    import pyarrow.parquet as pq

    rng = random.Random(f"{SEED}:warmup")
    parts = sorted((wdir / "parts").glob("*.parquet"))
    out: list[dict[str, Any]] = []
    for f in rng.sample(parts, min(files, len(parts))):
        rows = pq.read_table(f, columns=["trace_id", "span_id", "op", "status", "source"]).to_pylist()
        for r in rng.sample(rows, min(per_file, len(rows))):
            st, t, sid = r["source"], {"trace_id": r["trace_id"]}, r["span_id"]
            if r["op"] == "chat":
                out += [{"class": c, "params": p, "stratum": st} for c, p in (
                    ("Q1_trace_open", t), ("Q5_retry_chain", t), ("Q7_reconstruct", t),
                    ("Q2_call_input", t | {"span_id": sid}),
                    ("Q11_window", {"variant": "around", **t, "span_id": sid, "k": 5}))]  # fmt: skip
            elif r["op"] == "execute_tool":
                out.append({"class": "Q14_chain", "params": {"variant": "tool_result", **t, "span_id": sid},
                            "stratum": st})  # fmt: skip
                if r["status"] == 2:
                    out.append({"class": "Q11_window", "params": {"variant": "last_success", **t, "span_id": sid},
                                "stratum": st})  # fmt: skip
    return out


def pick(cands: list[dict[str, Any]], scored: list[dict[str, Any]], per: int = PER_CLASS) -> list[dict[str, Any]]:
    """Up to ``per`` candidates per (class, variant), never equal to a scored query, spread over strata, in the
    candidates' order (deterministic)."""
    taken = {_key(q) for q in scored}
    seen: set[str] = set()
    got: dict[tuple[str, Any], list[dict[str, Any]]] = {}
    for q in cands:
        k = _key(q)
        if k in taken or k in seen:
            continue
        seen.add(k)
        got.setdefault((q["class"], q["params"].get("variant")), []).append(q)
    out: list[dict[str, Any]] = []
    for lst in got.values():
        chosen: list[dict[str, Any]] = []
        for q in lst:  # one per stratum first
            if len(chosen) < per and q.get("stratum") not in {x.get("stratum") for x in chosen}:
                chosen.append(q)
        chosen += [q for q in lst if q not in chosen][: per - len(chosen)]
        out += chosen
    return out


def finish(picked: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sorted by class, numbered, answers and expected digests dropped."""
    order = sorted(picked, key=lambda q: (int(q["class"].split("_")[0][1:]), json.dumps(q["params"], sort_keys=True)))
    count: Counter[str] = Counter()
    out = []
    for q in order:
        c = q["class"].split("_")[0]
        out.append({"qid": f"W{c}-{count[c]:03d}", "class": q["class"], "params": q["params"]})
        count[c] += 1
    return out


def build(path: Path = PATH, scored_path: Path | None = None) -> Path:
    """Generate the warm-up set with the frozen workload's own generators (a different seed), plus ``FIXED``."""
    from trace_db.bench import suite

    scored = [dict(q) for q in (json.loads(scored_path.read_text())["queries"] if scored_path else suite.queries())]
    cands = _spans(path.parent if scored_path is None else scored_path.parent)
    cands += [{"class": "Q8_exact", "params": {"variant": "tool_call_id", "id": f"toolu_warmup_{i:03d}"},
               "stratum": None} for i in range(2)]  # fmt: skip
    cands += [{"class": "Q8_exact", "params": {"variant": "needle", "text": t}, "stratum": None}
              for t in ("AttributeError: 'NoneType' object has no", "No such file or directory: '/tmp/")]  # fmt: skip
    cands += [{"class": "Q15_compare", "params": {"variant": "task", "task_id": f"warmup-task-{i}"}, "stratum": None}
              for i in range(2)]  # fmt: skip
    cands += _q3(scored)
    for c, v, p in FIXED:
        cands.append({"class": c, "params": p if not v else {"variant": v, **p}, "stratum": None})
    qs = finish(pick(cands, scored))
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"schema": "trace-bench/warmup/v1", "seed": SEED, "queries": qs}, indent=1))
    tmp.replace(path)
    return path


if __name__ == "__main__":
    p = build()
    print(json.dumps(info(p) | {"classes": dict(Counter(q["class"] for q in load(p)))}))
