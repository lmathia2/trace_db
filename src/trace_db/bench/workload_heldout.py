"""A held-out query set from the generator of the frozen set (``workload_pool``, ``workload_search``).

The hill-climbing loop chose its designs on the 587 frozen queries (``data/workload/v3-full``). This module draws
a second set with another seed, the same classes and per-class counts, and the same independent oracle (a pass over
the pool in plain Python), and removes every instance whose parameters are those of a frozen query:

- sampled instances (Q1, Q2, Q5, Q7, Q11, Q14, Q8 needles and identifiers, Q15 tasks, Q3) come from the new seed, and
  no trace, tool call id, task or Q3 filter of the frozen set is drawn again;
- the fixed instances of the frozen set (Q4 phrases, Q9, Q10, Q12, Q13, Q16, Q17) are constants chosen by hand, so
  here they are other constants of the same variants (``FIXED``, ``PHRASES``), chosen from aggregates of the pool;
- Q6 (four cohort variants, no other parameters) and Q12 ``error_above`` (no parameters) cannot differ from the
  frozen instance: they are left out and the manifest says so.

``python -m trace_db.bench.workload_heldout`` builds (resumable) into ``data/workload/v3-full-heldout``.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from trace_db.bench import paths, workload_pool
from trace_db.bench.pool import POOL
from trace_db.bench.workload_search import HAL, SWE_AGENT, _t

EXPORT = paths.SHARED / "corpus" / "v3-pool-export"  # shards rebuilt from the store (rebuild_corpus export)

SEED = 20261216
TIER = "v3-full-heldout"
FROZEN = paths.SHARED / "workload" / "v3-full" / "queries.json"
PHRASES = ("ModuleNotFoundError", "Connection refused", "KeyError", "Operation timed out", "xyzzy-absent-needle-b")
LEADERBOARD = "nebius/SWE-rebench-leaderboard-trajectories"
FIXED: list[tuple[str, str, dict[str, Any], bool]] = [  # class, variant, parameters, reads all text
    ("Q9_range", "tokens", {"t0": _t("2026-06-01"), "t1": _t("2026-07-01"), "lo": 120_000, "hi": 130_000}, False),
    ("Q9_range", "tokens", {"t0": 0, "t1": _t("2030-01-01"), "lo": 800_000, "hi": 1_000_000}, False),
    ("Q9_range", "tokens", {"t0": _t("2026-02-10"), "t1": _t("2026-02-11"), "lo": 1, "hi": 3_000}, False),
    ("Q9_range", "tokens", {"t0": _t("2026-06-01"), "t1": _t("2026-07-01"), "lo": 3 * 10**9, "hi": 4 * 10**9}, False),
    ("Q9_range", "duration", {"tool": "write_stdin", "min_ns": 300 * 10**9}, False),
    ("Q9_range", "duration", {"tool": "grep", "min_ns": 30 * 10**9}, False),
    ("Q9_range", "duration", {"tool": "Edit", "min_ns": 10**15}, False),
    ("Q9_range", "trace_calls", {"source": SWE_AGENT, "lo": 40, "hi": 45}, False),
    ("Q9_range", "trace_calls", {"source": "CooperBench/trajectories", "lo": 20, "hi": 10_000}, False),
    ("Q9_range", "trace_calls", {"source": "Andromede-AI/messier", "lo": 50, "hi": 150}, False),
    ("Q9_range", "top_calls", {"t0": _t("2026-02-01"), "t1": _t("2026-03-01"), "k": 20}, False),
    ("Q9_range", "top_calls", {"t0": 0, "t1": _t("2030-01-01"), "k": 10}, False),
    ("Q9_range", "top_traces", {"k": 10}, False),
    ("Q10_sequence", "fail_streak", {"min": 8}, False),
    ("Q10_sequence", "fail_streak", {"min": 20}, False),
    ("Q10_sequence", "directly", {"a": "Read", "b": "Edit"}, False),
    ("Q10_sequence", "directly", {"a": "exec_command", "b": "write_stdin"}, False),
    ("Q10_sequence", "directly", {"a": "grep", "b": "read"}, False),
    ("Q10_sequence", "recovery", {"tool": "read"}, False),
    ("Q10_sequence", "recovery", {"tool": "grep"}, False),
    ("Q10_sequence", "unverified", {"edits": ["edit", "str_replace_editor", "Write"],
                                    "runs": ["shell", "shell_command", "run_shell_command"]}, False),
    ("Q10_sequence", "bounds", {"first": "Glob", "last": "Edit"}, False),
    ("Q10_sequence", "bounds", {"first": "read", "last": "edit"}, False),
    ("Q10_sequence", "text_then", {"source": LEADERBOARD, "a": "ImportError", "b": "pip install"}, True),
    ("Q10_sequence", "text_then", {"source": SWE_AGENT, "a": "IndentationError", "b": "python"}, True),
    ("Q12_structure", "child_errors", {"min": 3}, False),
    ("Q12_structure", "child_errors", {"min": 6}, False),
    ("Q12_structure", "siblings", {"a": "Read", "b": "Edit"}, False),
    ("Q12_structure", "siblings", {"a": "grep", "b": "exec_command"}, False),
    ("Q13_conjunction", "failed_run", {"source": HAL, "phrase": "TimeoutError"}, True),
    ("Q13_conjunction", "errors_and_tool", {"tool": "grep"}, False),
    ("Q13_conjunction", "errors_and_tool", {"tool": "exec_command"}, False),
    ("Q13_conjunction", "text_without", {"source": SWE_AGENT, "a": "ValueError", "b": "git diff",
                                         "without": "AssertionError"}, True),
    ("Q16_pattern", "regex", {"pattern": "No such file or directory", "ignore_case": False}, True),
    ("Q16_pattern", "regex", {"pattern": "timed out after [0-9]+", "ignore_case": True}, True),
    ("Q17_trend", "chat", {"t0": _t("2025-10-01"), "t1": _t("2026-04-01"), "op": "chat"}, False),
    ("Q17_trend", "tool", {"t0": _t("2026-07-01"), "t1": _t("2026-10-01"), "op": "execute_tool"}, False),
    ("Q17_trend", "none", {"t0": _t("2002-01-01"), "t1": _t("2002-02-01"), "op": "chat"}, False),
]  # fmt: skip


def key(q: dict[str, Any]) -> str:
    """The identity of a query: its class and parameters."""
    return json.dumps([q["class"], q["params"]], sort_keys=True)


def per_class(qs: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(q["class"] for q in qs).items()))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frozen_exclusions(frozen: list[dict[str, Any]]) -> dict[str, frozenset[str]]:
    q3 = {json.dumps(q["params"], sort_keys=True) for q in frozen if q["class"] == "Q3_filter"}
    traces = {q["params"]["trace_id"] for q in frozen if "trace_id" in q["params"]}
    ids = {str(q["params"][k]) for q in frozen for k in ("id", "task_id") if k in q["params"]}
    return {"q3": frozenset(q3), "traces": frozenset(traces), "ids": frozenset(ids)}


def build(seed: int = SEED, workers: int = 3, max_gb: float = 12.0) -> Path:
    wdir = paths.SHARED / "workload" / TIER
    (wdir / "queries-raw.json").unlink(missing_ok=True)  # a rebuild starts from the generator's output
    frozen = json.loads(FROZEN.read_text())
    ex = frozen_exclusions(frozen["queries"])
    t0 = time.time()
    pool = EXPORT if (EXPORT / "shards").exists() else POOL
    workload_pool.build(pool, wdir, seed, frozen["n_per_stratum"], frozen["n_search"], workers, max_gb,
                        8.0, PHRASES, FIXED, ex["traces"], ex["q3"], ex["ids"])  # fmt: skip
    return finish(wdir, seed, time.time() - t0)


def finish(wdir: Path, seed: int, seconds: float) -> Path:
    """Remove what coincides with a frozen query, check, write the manifest."""
    frozen = json.loads(FROZEN.read_text())["queries"]
    raw = wdir / "queries-raw.json"
    final = wdir / "queries.json"
    if not raw.exists():
        raw.write_text(final.read_text())  # the generator's output before the overlap filter
    built = json.loads(raw.read_text())
    fkeys = {key(q) for q in frozen}
    ftraces = {q["params"]["trace_id"] for q in frozen if "trace_id" in q["params"]}
    ids = frozen_exclusions(frozen)["ids"]
    kept, dropped = [], Counter[str]()
    for q in built["queries"]:
        p = q["params"]
        same = (key(q) in fkeys or p.get("trace_id") in ftraces
                or str(p.get("id", p.get("task_id", ""))) in ids)  # fmt: skip
        if same:
            dropped[q["class"]] += 1
        else:
            kept.append(q)
    count: Counter[str] = Counter()
    for q in kept:
        c = q["class"].split("_")[0]
        q["qid"] = f"{c}-{count[c]:03d}"
        count[c] += 1
    out = {k: v for k, v in built.items() if k != "queries"} | {"queries": kept, "heldout_of": str(FROZEN)}
    dest = wdir / "queries-heldout.json"
    dest.write_text(json.dumps(out, indent=1))
    final.write_text(dest.read_text())
    dest.unlink()
    left = {key(q) for q in kept} & fkeys
    traces_left = {q["params"]["trace_id"] for q in kept if "trace_id" in q["params"]} & ftraces
    manifest = {
        "seed": seed, "frozen": {"path": str(FROZEN), "sha256": sha256(FROZEN), "queries": len(frozen)},
        "queries_sha256": sha256(final), "queries": len(kept), "per_class": per_class(kept),
        "frozen_per_class": per_class(frozen),
        "dropped_as_overlap": dict(dropped), "oracle_seconds": round(seconds),
        "overlap_check": {"identical_instances": len(left), "shared_traces": len(traces_left),
                          "passed": not left and not traces_left},
        "left_out": "Q6 (four cohort variants) and Q12 error_above have no free parameter: identical to frozen",
    }  # fmt: skip
    (wdir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return wdir


if __name__ == "__main__":
    print(build())
