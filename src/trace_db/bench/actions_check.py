"""A second, plain-Python answer to the four questions of X0005, for checking the SQL on a sample.

It shares no query code with ``actions_queries``: it reads the Parquet files with pyarrow (filtered to the sampled
runs), the verdicts with ``json``, and computes every answer in loops.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, NamedTuple

KEY = {"exact": "args_fp", "normalized": "args_nfp"}


class Act(NamedTuple):
    pos: int
    tool: str
    args_fp: int
    args_nfp: int
    failed: bool | None


COMMON, RARE, MIN_FAILED, TOP = 0.2, 0.05, 3, 10


class Checker:
    def __init__(self, root: Path, labels: Path, runs_needed: set[int]) -> None:
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq

        self.runs = {r["run_no"]: r for r in pq.read_table(Path(root) / "runs.parquet").to_pylist()}
        self.verdict: dict[str, str] = {}
        with open(Path(labels) / "outcomes-leaderboard.jsonl") as f:
            for line in f:
                d = json.loads(line)
                self.verdict[d["trace_id"]] = d["verdict"]
        cols = ["run_no", "pos", "tool", "args_fp", "args_nfp", "failed"]
        t = ds.dataset(Path(root) / "actions.parquet").to_table(
            columns=cols, filter=ds.field("run_no").isin(sorted(runs_needed))
        )
        self.acts: dict[int, list[Act]] = defaultdict(list)
        d = t.to_pydict()
        for run, pos, tool, afp, anfp, failed in zip(*(d[c] for c in cols), strict=True):
            self.acts[run].append(Act(pos, tool, afp, anfp, failed))
        for v in self.acts.values():
            v.sort(key=lambda r: r.pos)

    def task_runs(self, benchmark: str, task: str) -> list[int]:
        return [n for n, r in self.runs.items() if r["benchmark"] == benchmark and r["task"] == task]

    def first_divergence(self, a: int, b: int, arm: str) -> dict[str, Any]:
        x, y = self.acts.get(a, []), self.acts.get(b, [])
        k = KEY[arm]
        pos = None
        for i in range(max(len(x), len(y))):
            if i >= len(x) or i >= len(y) or (x[i].tool, getattr(x[i], k)) != (y[i].tool, getattr(y[i], k)):
                pos = i
                break
        return {"pos": pos, "len_a": len(x), "len_b": len(y),
                "tool_a": x[pos].tool if pos is not None and pos < len(x) else None,
                "tool_b": y[pos].tool if pos is not None and pos < len(y) else None}  # fmt: skip

    def failed_only(self, benchmark: str, task: str, arm: str) -> list[list[Any]]:
        k = KEY[arm]
        seen: dict[int, dict[str, int]] = defaultdict(lambda: {"fail": 0, "pass": 0})
        n = {"fail": 0, "pass": 0}
        for run in self.task_runs(benchmark, task):
            v = self.verdict.get(self.runs[run]["trace_id"])
            if v not in n:
                continue
            n[v] += 1
            for key in {getattr(a, k) for a in self.acts.get(run, [])}:
                seen[key][v] += 1
        out = []
        for key, c in seen.items():
            if c["fail"] >= MIN_FAILED and c["fail"] >= COMMON * n["fail"] and c["pass"] <= RARE * max(n["pass"], 1):
                out.append((-(c["fail"] / n["fail"] - c["pass"] / max(n["pass"], 1)), key, c["fail"], c["pass"]))
        out.sort()
        return [[key, f, p] for _, key, f, p in out[:TOP]]

    def loops(self, run: int, arm: str) -> dict[str, Any]:
        k = KEY[arm]
        acts = self.acts.get(run, [])
        seen: set[tuple[Any, Any]] = set()
        repeats, first = 0, None
        longest, longest_at, cur, start = 0, None, 0, 0
        for i, a in enumerate(acts):
            key = (a.tool, getattr(a, k))
            if key in seen:
                repeats += 1
                first = a.pos if first is None else first
            seen.add(key)
            if i and key == (acts[i - 1].tool, getattr(acts[i - 1], k)):
                cur += 1
            else:
                cur, start = 1, a.pos
            if cur > longest:
                longest, longest_at = cur, start
        return {"repeats": repeats, "first_repeat": first, "longest": longest or None, "longest_at": longest_at}

    def last_failure(self, run: int, arm: str) -> dict[str, Any]:
        k = KEY[arm]
        acts = self.acts.get(run, [])
        fails = [i for i, a in enumerate(acts) if a.failed is True]
        if not fails:
            return {"last_failed": None, "after": None, "failed": 0, "next_tools": [], "next_failed": [],
                    "retried": None}  # fmt: skip
        i = fails[-1]
        f = acts[i]
        nxt = acts[i + 1 : i + 4]
        same = (f.tool, getattr(f, k))
        return {"last_failed": f.pos, "after": len(acts) - i - 1, "failed": len(fails),
                "next_tools": [a.tool for a in nxt], "next_failed": [a.failed for a in nxt],
                "retried": sum(1 for a in acts[i + 1 :] if (a.tool, getattr(a, k)) == same)}  # fmt: skip
