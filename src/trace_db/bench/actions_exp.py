"""Experiment X0005 (plan E13): comparing runs with a table of actions.

``python -m trace_db.bench.actions_exp`` (after ``actions_build``) draws a fixed sample, asks the four questions per
comparison in both arms (exact, normalized) and Q1/Q3 on today's span table, checks every answer against
``actions_check``, measures how well each signal separates failed from passed attempts of one setup (intervals: 95%
bootstrap over tasks), and how often a pointed step equals a step that TRAIL, Who&When or AgentRx marked. All of it goes
to the experiment ledger. Only counts, positions, fingerprints and tool names are written; no trace text.
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from trace_db.bench import actions_build as ab
from trace_db.bench import guarded, ledger
from trace_db.bench.actions_check import Checker
from trace_db.bench.actions_queries import Actions, Spans, bytes_for
from trace_db.bench.memory import GB

EXP = "X0005"
SEED = 5
N_PAIRS, N_TASKS, N_RUNS, N_BASE = 300, 60, 300, 100
STAGES = 9
ARMS = ("exact", "normalized")


def progress(done: int, **extra: Any) -> None:
    ledger.set_status(EXP, "running", progress={"done": done, "total": STAGES}, **extra)


def sample(con: Any) -> dict[str, Any]:
    """Seeded sample of pass/fail pairs (one per setup), tasks and runs, all from setups that both passed and failed."""
    rows = con.execute("""
        WITH rv AS (SELECT r.run_no, r.trace_id, r.benchmark, r.task, r.harness, r.model, r.effort, r.n_actions, v.verdict
                    FROM runs r JOIN verdicts v USING (trace_id))
        SELECT * FROM rv WHERE (benchmark, task, harness, model, effort) IN
            (SELECT (benchmark, task, harness, model, effort) FROM rv GROUP BY ALL HAVING count(DISTINCT verdict) = 2)
        ORDER BY run_no""").fetchall()  # noqa: E501
    setups: dict[tuple[str, ...], dict[str, list[tuple[int, str]]]] = defaultdict(lambda: {"pass": [], "fail": []})
    for run, tid, b, t, h, m, e, _n, v in rows:
        setups[b, t, h, m, e][v].append((run, tid))
    rng = random.Random(SEED)
    keys = sorted(setups)
    picked = rng.sample(keys, N_PAIRS)
    pairs = [[rng.choice(setups[k]["pass"]), rng.choice(setups[k]["fail"])] for k in picked]
    tasks = rng.sample(sorted({k[:2] for k in keys}), N_TASKS)
    runs = rng.sample([(r[0], r[1]) for r in rows], N_RUNS)
    return {"seed": SEED, "setups": len(keys), "runs_in_setups": len(rows),
            "pairs": [[p[0][0], p[1][0], p[0][1], p[1][1]] for p in pairs],
            "tasks": [list(t) for t in tasks], "runs": [[r[0], r[1]] for r in runs]}  # fmt: skip


def timed(fn: Callable[[], Any], times: int = 2) -> tuple[Any, float, float]:
    """Answer, seconds of the first call, seconds of the last call."""
    first = last = 0.0
    out = None
    for i in range(times):
        t0 = time.perf_counter()
        out = fn()
        dt = time.perf_counter() - t0
        first, last = (dt, dt) if i == 0 else (first, dt)
    return out, first, last


def _q(xs: list[float], p: float) -> float:
    return float(np.quantile(np.array(xs), p)) if xs else float("nan")


def ask(exp: ledger.Experiment, s: dict[str, Any]) -> dict[str, Any]:
    root, labels = ab.OUT, ab.LABELS
    act = Actions(root, labels)
    need = {p[0] for p in s["pairs"]} | {p[1] for p in s["pairs"]} | {r[0] for r in s["runs"]}
    for b, t in s["tasks"]:
        lo, hi = act.task_range[b, t]
        need |= set(range(lo, hi + 1))
    t0 = time.time()
    chk = Checker(root, labels, need)
    exp.arm("normalized").event("checker_loaded", runs=len(need), s=round(time.time() - t0, 1))
    afile = str(root / "actions.parquet")
    summary: dict[str, Any] = {}
    stage = 3

    def one(arm: str, q: str, it: Any) -> tuple[str, Callable[[], Any], Any, float]:
        """qid, the SQL call, the checker's answer and the bytes the call has to read."""
        k = KEY_COL[arm]
        if q == "Q1":
            return (f"Q1:{it[0]}-{it[1]}", lambda: act.first_divergence(it[0], it[1], arm),
                    chk.first_divergence(it[0], it[1], arm),
                    bytes_for(afile, "run_no", [it[0], it[1]], ("run_no", "pos", "tool", k)))  # fmt: skip
        if q == "Q2":
            lo, hi = act.task_range[it[0], it[1]]
            return (f"Q2:{it[0]}/{it[1]}", lambda: act.failed_only(it[0], it[1], arm),
                    chk.failed_only(it[0], it[1], arm),
                    bytes_for(afile, "run_no", [lo, hi], ("run_no", k), span=True))  # fmt: skip
        if q == "Q3":
            return (f"Q3:{it[0]}", lambda: act.loops(it[0], arm), chk.loops(it[0], arm),
                    bytes_for(afile, "run_no", [it[0]], ("run_no", "pos", "tool", k)))  # fmt: skip
        return (f"Q4:{it[0]}", lambda: act.last_failure(it[0], arm), chk.last_failure(it[0], arm),
                bytes_for(afile, "run_no", [it[0]], ("run_no", "pos", "tool", "failed", k)))  # fmt: skip

    for q in ("Q1", "Q2", "Q3", "Q4"):
        for arm in ARMS:
            items: list[Any] = s["pairs"] if q == "Q1" else s["tasks"] if q == "Q2" else s["runs"]
            summary[f"{q}/{arm}"] = _measure(exp.arm(arm), q, [one(arm, q, it) for it in items])
            print(f"{datetime.now():%H:%M} {q} {arm}: {summary[f'{q}/{arm}']}", flush=True)
        stage += 1
        progress(stage)
    act.close()
    # today's span table: Q1 and Q3, exact only
    sp = Spans(ab.BOARD)

    def base(q: str, it: Any) -> tuple[str, Callable[[], Any], Any, float]:
        cols = ("trace_id", "name", "step", "record")
        if q == "Q1":
            ref = chk.first_divergence(it[0], it[1], "exact")
            return (f"Q1:{it[0]}-{it[1]}", lambda: sp.first_divergence(it[2], it[3]),
                    {k: ref[k] for k in ("pos", "len_a", "len_b")},
                    sum(bytes_for(sp.where[t], "trace_id", [t], cols) for t in (it[2], it[3])))  # fmt: skip
        ref = chk.loops(it[0], "exact")
        return (f"Q3:{it[0]}", lambda: sp.loops(it[1]), {k: ref[k] for k in ("repeats", "first_repeat")},
                bytes_for(sp.where[it[1]], "trace_id", [it[1]], cols))  # fmt: skip

    for q, items in (("Q1", s["pairs"][:N_BASE]), ("Q3", s["runs"][:N_BASE])):
        summary[f"{q}/baseline"] = _measure(exp.arm("steps-table baseline"), q, [base(q, it) for it in items])
        print(f"{datetime.now():%H:%M} {q} baseline: {summary[f'{q}/baseline']}", flush=True)
    sp.close()
    return summary


def _measure(a: ledger.Arm, q: str, calls: list[tuple[str, Callable[[], Any], Any, float]]) -> dict[str, Any]:
    """Run each call (twice: the second, warm, counts), compare with the checker and write a ledger row."""
    secs: list[float] = []
    wrong = 0
    for qid, call, check, nbytes in calls:
        try:
            got, first, last = timed(call)
            right = _same(got, check)
            a.query({"qid": qid, "class": q, "s": round(last, 5), "s_first": round(first, 5), "right": right,
                     "mb": round(nbytes / 1e6, 4), "digest": _digest(got)})  # fmt: skip
            a.answer(qid, got)
            secs.append(last)
            wrong += not right
        except Exception as e:  # recorded, counted as an error
            a.query({"qid": qid, "class": q, "s": None, "right": False, "error": f"{type(e).__name__}: {e}"[:300]})
            wrong += 1
    return {"n": len(calls), "wrong": wrong, "median_s": _q(secs, 0.5), "p95_s": _q(secs, 0.95),
            "max_s": max(secs, default=float("nan"))}  # fmt: skip


KEY_COL = {"exact": "args_fp", "normalized": "args_nfp"}


def _same(a: Any, b: Any) -> bool:
    return json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str)


def _digest(a: Any) -> str:
    import hashlib

    return hashlib.sha256(json.dumps(a, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------- separation


def _boot(per_task: dict[Any, list[float]], samples: int = 1000) -> dict[str, float]:
    """per_task: task -> [score sum, pairs]. Value and 95% bootstrap interval over tasks."""
    rng = np.random.default_rng(SEED)
    m = np.array(list(per_task.values()), dtype=float)
    if not len(m) or m[:, 1].sum() == 0:
        return {"value": float("nan"), "lo": float("nan"), "hi": float("nan"), "tasks": 0, "pairs": 0}
    draws = m[rng.integers(len(m), size=(samples, len(m)))].sum(1)
    r = draws[:, 0] / np.maximum(draws[:, 1], 1)
    return {"value": round(float(m[:, 0].sum() / m[:, 1].sum()), 4), "lo": round(float(np.percentile(r, 2.5)), 4),
            "hi": round(float(np.percentile(r, 97.5)), 4), "tasks": len(m), "pairs": int(m[:, 1].sum())}  # fmt: skip


SIGNALS: dict[str, Callable[[dict[str, Any]], float]] = {
    "actions": lambda r: r["n"],
    "failed actions": lambda r: r["nf"],
    "failed share (of known)": lambda r: r["nf"] / r["known"] if r["known"] else 0.0,
    "repeated actions": lambda r: r["repeats"],
    "longest repeat streak": lambda r: r["longest"],
    "failed in last 5 actions": lambda r: r["tail_failed"],
    "last action failed": lambda r: float(r["last_failed"] is not None and r["last_failed"] == r["last"]),
    "failed-only actions of the task (cross-fitted)": lambda r: r["markers"],
}


def separation(arm: str) -> dict[str, Any]:
    """AUC within setups: P(signal of a failed attempt > signal of a passed attempt of the same setup), ties 1/2."""
    act = Actions(ab.OUT, ab.LABELS)
    t0 = time.perf_counter()
    sig = act.signals(arm)
    t_sig = time.perf_counter() - t0
    t0 = time.perf_counter()
    div = act.divergences(arm)
    t_div = time.perf_counter() - t0
    act.close()
    by: dict[tuple[str, ...], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"pass": [], "fail": []})
    for r in sig:
        by[r["benchmark"], r["task"], r["harness"], r["model"], r["effort"]][r["verdict"]].append(r)
    out: dict[str, Any] = {
        "runs": len(sig),
        "setups": len(by),
        "signals_s": round(t_sig, 2),
        "pairs_s": round(t_div, 2),
    }
    for name, f in SIGNALS.items():
        per: dict[tuple[str, ...], list[float]] = defaultdict(lambda: [0.0, 0.0])
        for k, v in by.items():
            for x in v["fail"]:
                for y in v["pass"]:
                    a, b = f(x), f(y)
                    per[k[:2]][0] += 1.0 if a > b else 0.5 if a == b else 0.0
                    per[k[:2]][1] += 1
        out[name] = _boot(per)
    # first divergence: do a passed attempt and a failed one part earlier than two passed attempts?
    d: dict[tuple[int, int], int] = {}
    pf, at0, rel = [], 0, []
    for a, b, va, vb, pos, la, lb in div:
        p = pos if pos is not None else max(la, lb)
        d[a, b] = d[b, a] = p
        if va != vb:
            pf.append(p)
            at0 += p == 0
            if min(la, lb):
                rel.append(min(p / min(la, lb), 1.0))
    per2: dict[tuple[str, ...], list[float]] = defaultdict(lambda: [0.0, 0.0])
    for k, v in by.items():
        ps, fs = [r["run_no"] for r in v["pass"]], [r["run_no"] for r in v["fail"]]
        if len(ps) < 2:
            continue
        for p in ps:
            for q in ps:
                if q == p:
                    continue
                for f in fs:
                    dx, dy = d[p, f], d[p, q]
                    per2[k[:2]][0] += 1.0 if dx < dy else 0.5 if dx == dy else 0.0
                    per2[k[:2]][1] += 1
    out["divergence earlier for pass-fail than pass-pass"] = _boot(per2)
    out["pass-fail pairs"] = {"pairs": len(pf), "at_first_action": round(at0 / max(len(pf), 1), 4),
                              "median_pos": statistics.median(pf) if pf else None,
                              "median_relative": round(statistics.median(rel), 4) if rel else None}  # fmt: skip
    return out


def baseline_batch() -> dict[str, Any]:
    """Q1 (exact) for all pairs of mixed setups on today's span table, against the action table's exact answers."""
    act = Actions(ab.OUT, ab.LABELS)
    ids = dict(act.con.execute("SELECT run_no, trace_id FROM runs").fetchall())
    mine = {(ids[a], ids[b]): pos for a, b, _va, _vb, pos, _la, _lb in act.divergences("exact")}
    act.close()
    sp = Spans(ab.BOARD)
    t0 = time.perf_counter()
    got = sp.divergences_all(ab.LABELS, ab.OUT / "tmp")
    s = time.perf_counter() - t0
    sp.close()
    theirs = {(min(a, b), max(a, b)): pos for a, b, pos in got}
    ours = {(min(a, b), max(a, b)): pos for (a, b), pos in mine.items()}
    both = set(theirs) & set(ours)
    same = sum(theirs[k] == ours[k] for k in both)
    return {"s": round(s, 2), "pairs": len(theirs), "pairs_actions": len(ours), "both": len(both),
            "agree": round(same / max(len(both), 1), 5), "differ": len(both) - same}  # fmt: skip


CRUDE = r"(?i)(?:exit(?:ed)?(?: with)?(?: code| status)[: ]*|returncode\"?: ?|exit_?code\"?: ?)(-?\d+)"


def parser_check(per_harness: int = 50) -> dict[str, Any]:
    """On 50 runs per harness, the parser's recorded outcome against a crude, independent detector (any exit-code-like
    text anywhere in the result). Counts only: where they agree, and where one sees a code the other does not."""
    import re
    from collections import Counter

    import pyarrow.parquet as pq

    from trace_db.bench import actions as A

    crude = re.compile(CRUDE)
    runs = pq.read_table(ab.OUT / "runs.parquet", columns=["trace_id", "harness"]).to_pylist()
    rng = random.Random(SEED)
    by: dict[str, list[str]] = defaultdict(list)
    for r in runs:
        by[r["harness"]].append(r["trace_id"])
    pick = {t: h for h, ts in sorted(by.items()) for t in rng.sample(sorted(ts), min(per_harness, len(ts)))}
    where = dict(pq.read_table(ab.BOARD / "traces.parquet", columns=["trace_id", "day", "part"]).to_pydict().items())
    loc = {
        t: f"{ab.BOARD}/date={d}/part-{p:05d}.parquet"
        for t, d, p in zip(where["trace_id"], where["day"], where["part"], strict=True)
        if t in pick
    }  # noqa: E501
    out: dict[str, Counter[str]] = defaultdict(Counter)
    for f in sorted(set(loc.values())):
        mine = {t for t, x in loc.items() if x == f}
        t = pq.read_table(f, columns=["trace_id", "name", "record"], filters=[("trace_id", "in", sorted(mine))])
        for tid, name, rec in zip(*(t.column(i).to_pylist() for i in range(3)), strict=True):
            if name != "message agent" or not rec:
                continue
            h = pick[tid]
            d = json.loads(rec)
            c = out[h]
            calls = d.get("tool_calls") or []
            c["calls"] += len(calls)
            c["args_parsed"] += sum(isinstance(x.get("arguments"), dict) for x in calls if isinstance(x, dict))
            for r in (d.get("observation") or {}).get("results") or []:
                text = r.get("content") if isinstance(r.get("content"), str) else json.dumps(r.get("content"))
                code, failed, _how = A.outcome(
                    h, r.get("extra") if isinstance(r.get("extra"), dict) else None, r.get("content")
                )  # noqa: E501
                m = crude.search(text or "")
                c["results"] += 1
                c["known"] += failed is not None
                c["failed"] += failed is True
                if m and code is not None:
                    c["both_code_same" if int(m.group(1)) == code else "both_code_differ"] += 1
                elif m:
                    c["crude_only"] += 1
                elif code is not None:
                    c["parser_only"] += 1
    return {h: dict(c) | {"runs": sum(1 for x in pick.values() if x == h)} for h, c in sorted(out.items())}


# ---------------------------------------------------------------------- step marks


def marks() -> dict[str, Any]:
    """How often a pointed step is a marked step, against a uniformly random step among the trace's action steps."""
    import duckdb

    con = duckdb.connect(config={"memory_limit": "2GB", "threads": 2})
    m = ab.OUT / "marks"
    rows = con.execute(f"""
        WITH a AS (SELECT trace_id, pos, step, failed,
                          row_number() OVER (PARTITION BY trace_id, tool, args_nfp ORDER BY pos) AS nth
                   FROM read_parquet('{m}/actions.parquet')),
             p AS (SELECT trace_id,
                          arg_min(step, pos) FILTER (WHERE failed) AS first_failed,
                          arg_max(step, pos) FILTER (WHERE failed) AS last_failed,
                          arg_min(step, pos) FILTER (WHERE nth > 1) AS first_repeat,
                          arg_max(step, pos) AS last_action,
                          list(DISTINCT step) AS cand, count(*) FILTER (WHERE failed IS NOT NULL) AS known, count(*) AS n
                   FROM a GROUP BY trace_id),
             l AS (SELECT source, trace_id, list(DISTINCT step) AS marked
                   FROM read_json_auto('{ab.LABELS}/failures.jsonl') WHERE source IN {ab.MARKED} AND step IS NOT NULL
                   GROUP BY ALL)
        SELECT l.source, l.trace_id, l.marked, p.cand, p.first_failed, p.last_failed, p.first_repeat, p.last_action,
               p.known, p.n
        FROM l LEFT JOIN p USING (trace_id)""").fetchall()  # noqa: E501
    con.close()
    out: dict[str, Any] = {}
    rng = np.random.default_rng(SEED)
    for src in sorted({r[0] for r in rows}):
        mine = [r for r in rows if r[0] == src]
        res: dict[str, Any] = {"traces": len(mine), "with_actions": sum(1 for r in mine if r[3]),
                               "actions": sum(r[9] or 0 for r in mine),
                               "outcome_known": sum(r[8] or 0 for r in mine)}  # fmt: skip
        for i, name in ((4, "first failed"), (5, "last failed"), (6, "first repeat"), (7, "last action")):
            hit, rnd = [], []
            for r in mine:
                cand = [c for c in (r[3] or []) if c is not None]
                if r[i] is None or not cand:
                    continue
                marked = set(r[2])
                hit.append(float(r[i] in marked))
                rnd.append(len(marked & set(cand)) / len(cand))
            if not hit:
                res[name] = {"traces": 0}
                continue
            h, q = np.array(hit), np.array(rnd)
            idx = rng.integers(len(h), size=(1000, len(h)))
            dh, dq = h[idx].mean(1), q[idx].mean(1)
            res[name] = {"traces": len(h), "hit": round(float(h.mean()), 4),
                         "hit_ci": [round(float(np.percentile(dh, 2.5)), 4), round(float(np.percentile(dh, 97.5)), 4)],
                         "random": round(float(q.mean()), 4),
                         "diff_ci": [round(float(np.percentile(dh - dq, 2.5)), 4), round(float(np.percentile(dh - dq, 97.5)), 4)]}  # fmt: skip  # noqa: E501
        out[src] = res
    return out


# ---------------------------------------------------------------------- driver


def main(job: dict[str, Any]) -> dict[str, Any]:
    exp = ledger.load(EXP)
    built = json.loads((ab.OUT / "built.json").read_text())
    for arm in ARMS:
        exp.arm(arm).event("build", **{k: v for k, v in built.items() if k != "marks"})
    s = json.loads(Path(job["sample"]).read_text())
    pc = parser_check()
    exp.arm("normalized").event("parser_check", **pc)
    summary = ask(exp, s)
    progress(7)
    sep = {arm: separation(arm) for arm in ARMS}
    for arm in ARMS:
        exp.arm(arm).event("separation", **sep[arm])
        exp.arm(arm).query({"qid": "signals-all-runs", "class": "batch", "s": sep[arm]["signals_s"], "right": None})
        exp.arm(arm).query({"qid": "divergence-all-pairs", "class": "batch", "s": sep[arm]["pairs_s"], "right": None})
    base = baseline_batch()
    exp.arm("steps-table baseline").event("divergence-all-pairs", **base)
    exp.arm("steps-table baseline").query({"qid": "divergence-all-pairs", "class": "batch", "s": base["s"],
                                           "right": base["agree"] == 1.0, "agree": base["agree"]})  # fmt: skip
    progress(8)
    mk = marks()
    exp.arm("normalized").event("marks", **mk)
    result = {
        "summary": summary,
        "separation": sep,
        "baseline_batch": base,
        "marks": mk,
        "parser_check": pc,
        "built": built,
    }
    (ab.OUT / "results.json").write_text(json.dumps(result, indent=1, default=str))
    return result


def extra(job: dict[str, Any]) -> dict[str, Any]:
    """Second pass, after the first showed (a) the baseline batch found no pairs (it grouped by a task field the root
    span does not have) and (b) almost every pass/fail pair parts at the first action: the corrected baseline batch,
    and two coarser keys as probes for the next experiment (tool alone; tool and first word of a shell command)."""
    exp = ledger.load(EXP)
    out: dict[str, Any] = {"baseline_batch": baseline_batch()}
    b = out["baseline_batch"]
    arm = exp.arm("steps-table baseline")
    arm.event("divergence-all-pairs", **b)
    arm.query({"qid": "divergence-all-pairs", "class": "batch", "s": b["s"], "right": b["agree"] >= 0.99,
               "agree": b["agree"], "pairs": b["pairs"]})  # fmt: skip
    act = Actions(ab.OUT, ab.LABELS)
    for k in ("exact", "normalized", "coarse"):
        for by in (False, True):
            t0 = time.perf_counter()
            c = act.failed_only_counts(k, by)
            out[f"Q2 all {'task+harness' if by else 'task'} {k}"] = c | {"s": round(time.perf_counter() - t0, 2)}
    act.close()
    for k in ("tool", "coarse"):
        out[f"separation {k}"] = separation(k)
    exp.arm("normalized").event("probes", **{k: v for k, v in out.items() if k != "baseline_batch"})
    res = json.loads((ab.OUT / "results.json").read_text())
    (ab.OUT / "results.json").write_text(json.dumps(res | {"extra": out}, indent=1, default=str))
    return out


def start() -> tuple[ledger.Experiment, Path]:
    import duckdb

    con = duckdb.connect(config={"memory_limit": "2GB", "threads": 2})
    con.execute(f"CREATE VIEW runs AS SELECT * FROM read_parquet('{ab.OUT}/runs.parquet')")
    con.execute(f"""CREATE TEMP TABLE verdicts AS SELECT trace_id, verdict
        FROM read_json('{ab.LABELS}/outcomes-leaderboard.jsonl', columns={{'trace_id': 'VARCHAR', 'verdict': 'VARCHAR'}})""")  # noqa: E501
    s = sample(con)
    con.close()
    f = ab.OUT / "sample.json"
    f.write_text(json.dumps(s))
    total = 2 * (N_PAIRS + N_TASKS + 2 * N_RUNS) + 2 * N_BASE + 4  # query rows of both arms, baseline, batch
    exp = ledger.start(
        "Comparing runs: one row per action",
        "Can a table of actions (tool, normalized arguments, fingerprints, recorded failure) show where a failed "
        "attempt left a passed one, in under a second per comparison, on the leaderboard setups that both passed and "
        "failed? Does each signal separate failed from passed attempts within a setup?",
        {"exact": {"key": "tool + exact arguments (args_fp)"},
         "normalized": {"key": "tool + normal form (args_nfp): paths, numbers, ids, hashes, timestamps replaced"},
         "steps-table baseline": {"key": "tool calls taken out of the step JSON at query time, exact arguments"}},
        baseline="steps-table baseline", parent="X0001", stores=[ab.OUT, ab.BOARD], queries=f,
        command=[sys.executable, "-m", "trace_db.bench.actions_exp"], exp_id=EXP, total=total,
    )  # fmt: skip
    return exp, f


if __name__ == "__main__":
    if "--extra" in sys.argv:
        lim = guarded.Limits(budget=8 * GB, min_free=8 * GB, workers=1)
        (r,) = guarded.run(extra, [guarded.Job("x0005-extra", {}, 6 * GB)], lim)
        ledger.load(EXP).arm("normalized").event("job-extra", status=r.status, peak_gb=round(r.peak / GB, 2),
                                                  seconds=round(r.seconds, 1))  # fmt: skip
        print(json.dumps(r.value, indent=1, default=str))
        raise SystemExit(0 if r.status == "ok" else 1)
    exp, f = start()
    progress(2)
    lim = guarded.Limits(budget=8 * GB, min_free=8 * GB, workers=1)
    (r,) = guarded.run(main, [guarded.Job("x0005", {"sample": str(f)}, 6 * GB)], lim)
    exp.arm("normalized").event("job", status=r.status, peak_gb=round(r.peak / GB, 2), seconds=round(r.seconds, 1))
    if r.status != "ok":
        raise SystemExit(f"{r.status}: {r.value}")
    print(json.dumps({k: v for k, v in r.value.items() if k != "built"}, indent=1, default=str))
