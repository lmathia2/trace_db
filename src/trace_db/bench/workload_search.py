"""Search queries on the full pool beyond lookup, filter and aggregate (classes Q8-Q17).

Each class is a search type that published trace, process-mining or evidence-retrieval work uses,
kept only where the answer is exact, so that a store can be checked against it:

  Q8  exact         a known identifier or a rare string, no trace given
  Q9  range         numeric ranges (tokens, duration, trace size) and top-k
  Q10 sequence      order within a trace: directly / eventually follows, absence, streaks, first and
                    last activity [process query languages; procedural search over agent traces]
  Q11 window        the records around a step; the last success before a failure
  Q12 structure     child, sibling, ancestor of failing spans [TraceQL structural operators]
  Q13 conjunction   several independent pieces of evidence in one trace, or one missing
  Q14 chain         tool call -> its result -> the model calls that saw the result
  Q15 compare       every run of one task, side by side [comparison queries in multi-hop retrieval]
  Q16 pattern       regular expression and case-insensitive text
  Q17 trend         calls and errors per day

Most classes contain instances whose correct answer is empty (null queries). Ranked and semantic
search are not here: they need relevance labels, not an exact answer.

The oracle evaluates every query on one trace at a time (``TraceView``) while streaming the pool;
its definitions are the specification, and stores must reproduce them.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

from trace_db.bench import guarded
from trace_db.bench.memory import GB
from trace_db.bench.workload import DAY_NS
from trace_db.bench.workload_pool import (
    Q3_MAX_ROWS,
    Q5_MAX_INPUT_REFS,
    SCAN_BYTES,
    STRATA,
    TraceOracle,
    _any,
    _docs,
    _entry,
    _sample,
    _source,
    text,
)
from trace_db.otlp import attrs_index, iso_to_unix_nano, iter_spans

VERSION = 1
HAL = "agent-evals/hal_traces"
OPENHANDS = "nebius/SWE-rebench-openhands-trajectories"
SWE_AGENT = "nebius/SWE-agent-trajectories"


def _t(day: str) -> int:
    return iso_to_unix_nano(f"{day}T00:00:00Z")


# Fixed queries. Constants were chosen by looking at the data once; none returns over Q3_MAX_ROWS rows.
FIXED: list[tuple[str, str, dict[str, Any], bool]] = [  # class, variant, parameters, reads all text
    ("Q9_range", "tokens", {"t0": _t("2026-04-01"), "t1": _t("2026-05-01"), "lo": 150_000, "hi": 160_000}, False),
    ("Q9_range", "tokens", {"t0": 0, "t1": _t("2030-01-01"), "lo": 1_000_000, "hi": 5_000_000}, False),
    ("Q9_range", "tokens", {"t0": _t("2026-04-20"), "t1": _t("2026-04-21"), "lo": 1, "hi": 2_000}, False),
    ("Q9_range", "tokens", {"t0": _t("2026-04-01"), "t1": _t("2026-05-01"), "lo": 10**9, "hi": 2 * 10**9}, False),
    ("Q9_range", "duration", {"tool": "Bash", "min_ns": 600 * 10**9}, False),
    ("Q9_range", "duration", {"tool": "webfetch", "min_ns": 60 * 10**9}, False),
    ("Q9_range", "duration", {"tool": "apply_patch", "min_ns": 10**15}, False),
    ("Q9_range", "trace_calls", {"source": OPENHANDS, "lo": 95, "hi": 100}, False),
    ("Q9_range", "trace_calls", {"source": "AlienKevin/SWE-ZERO-12M-trajectories", "lo": 16, "hi": 10_000}, False),
    ("Q9_range", "trace_calls", {"source": HAL, "lo": 100, "hi": 200}, False),
    ("Q9_range", "top_calls", {"t0": _t("2026-04-01"), "t1": _t("2026-05-01"), "k": 20}, False),
    ("Q9_range", "top_calls", {"t0": 0, "t1": _t("2030-01-01"), "k": 20}, False),
    ("Q9_range", "top_traces", {"k": 20}, False),
    ("Q10_sequence", "fail_streak", {"min": 5}, False),
    ("Q10_sequence", "fail_streak", {"min": 50}, False),
    ("Q10_sequence", "directly", {"a": "Edit", "b": "Bash"}, False),
    ("Q10_sequence", "directly", {"a": "webfetch", "b": "webfetch"}, False),
    ("Q10_sequence", "directly", {"a": "apply_patch", "b": "Bash"}, False),
    ("Q10_sequence", "recovery", {"tool": "Edit"}, False),
    ("Q10_sequence", "recovery", {"tool": "webfetch"}, False),
    ("Q10_sequence", "unverified", {"edits": ["Edit", "Write", "MultiEdit", "edit", "write", "apply_patch"],
                                    "runs": ["Bash", "bash", "exec", "exec_command"]}, False),
    ("Q10_sequence", "bounds", {"first": "Read", "last": "Write"}, False),
    ("Q10_sequence", "bounds", {"first": "apply_patch", "last": "webfetch"}, False),
    ("Q10_sequence", "text_then", {"source": OPENHANDS, "a": "ModuleNotFoundError", "b": "pip install"}, True),
    ("Q10_sequence", "text_then", {"source": SWE_AGENT, "a": "SyntaxError", "b": "submit"}, True),
    ("Q12_structure", "child_errors", {"min": 2}, False),
    ("Q12_structure", "siblings", {"a": "Read", "b": "Bash"}, False),
    ("Q12_structure", "siblings", {"a": "webfetch", "b": "apply_patch"}, False),
    ("Q12_structure", "error_above", {}, False),
    ("Q13_conjunction", "failed_run", {"source": HAL, "phrase": "RateLimitError"}, True),
    ("Q13_conjunction", "errors_and_tool", {"tool": "webfetch"}, False),
    ("Q13_conjunction", "errors_and_tool", {"tool": "WebSearch"}, False),
    ("Q13_conjunction", "text_without", {"source": OPENHANDS, "a": "AssertionError", "b": "git diff",
                                         "without": "Traceback"}, True),
    ("Q16_pattern", "regex", {"pattern": "exit code:? [1-9][0-9]*", "ignore_case": False}, True),
    ("Q16_pattern", "regex", {"pattern": "permission denied", "ignore_case": True}, True),
    ("Q17_trend", "chat", {"t0": _t("2026-01-01"), "t1": _t("2027-01-01"), "op": "chat"}, False),
    ("Q17_trend", "tool", {"t0": _t("2026-04-01"), "t1": _t("2026-07-01"), "op": "execute_tool"}, False),
    ("Q17_trend", "none", {"t0": _t("2001-01-01"), "t1": _t("2001-02-01"), "op": "chat"}, False),
]  # fmt: skip
SEARCH_CLASSES = ("Q8_exact", "Q9_range", "Q10_sequence", "Q11_window", "Q12_structure", "Q13_conjunction",
                  "Q14_chain", "Q15_compare", "Q16_pattern", "Q17_trend")  # fmt: skip


def md5(s: str) -> str:
    return hashlib.md5(text(s).encode(), usedforsecurity=False).hexdigest()


# --------------------------------------------------------------------------- one trace


class Span:
    __slots__ = ("a", "end", "err", "op", "parent", "rec", "sid", "start", "status", "tool")

    def __init__(self, s: dict[str, Any]):
        self.a = attrs_index(s.get("attributes"))
        self.sid, self.parent = s["spanId"], s.get("parentSpanId", "")
        self.start, self.end = int(s["startTimeUnixNano"]), int(s["endTimeUnixNano"])
        self.status = int((s.get("status") or {}).get("code", 0))
        self.err = self.status == 2
        self.op = self.s("gen_ai.operation.name")
        self.tool = self.s("gen_ai.tool.name") if self.op == "execute_tool" else None
        self.rec = self.s("trace_db.record")

    def s(self, key: str) -> str | None:
        v = self.a.get(key)
        return v.get("stringValue") if v else None

    def i(self, key: str) -> int | None:
        v = self.a.get(key)
        return int(v["intValue"]) if v and "intValue" in v else None


class TraceView:
    """All spans of one trace id."""

    def __init__(self, tid: str, source: str, spans: list[Span]):
        self.tid, self.source, self.spans = tid, source, spans
        self.chats = [s for s in spans if s.op == "chat"]
        self.tools = sorted((s for s in spans if s.op == "execute_tool"), key=lambda s: (s.start, s.sid))
        self.names = {s.tool for s in self.tools}

    def steps(self, phrase: str) -> list[int]:
        """Steps of the messages that contain the phrase, ascending."""
        out = []
        for s in self.spans:
            if s.rec and phrase in s.rec and (k := s.i("trace_db.step")) is not None:
                out.append(k)
        return sorted(out)


def views(doc: dict[str, Any]) -> list[TraceView]:
    by: dict[str, list[Span]] = defaultdict(list)
    source = ""
    for rattrs, _c, s in iter_spans(doc):
        source = source or _source(rattrs)
        by[s["traceId"]].append(Span(s))
    return [TraceView(t, source, spans) for t, spans in by.items()]


Rows = list[list[Any]]


def _tokens(v: TraceView, p: dict[str, Any]) -> Rows:
    return [[v.tid, s.sid] for s in v.chats if p["t0"] <= s.start < p["t1"]
            and (n := s.i("gen_ai.usage.input_tokens")) is not None and p["lo"] <= n <= p["hi"]]  # fmt: skip


def _duration(v: TraceView, p: dict[str, Any]) -> Rows:
    if p["tool"] not in v.names:
        return []
    return [[v.tid, s.sid] for s in v.tools if s.tool == p["tool"] and s.end - s.start >= p["min_ns"]]


def _trace_calls(v: TraceView, p: dict[str, Any]) -> Rows:
    return [[v.tid, len(v.chats)]] if v.source == p["source"] and p["lo"] <= len(v.chats) <= p["hi"] else []


def _top_calls(v: TraceView, p: dict[str, Any]) -> Rows:
    rows = [[n, v.tid, s.sid] for s in v.chats if p["t0"] <= s.start < p["t1"]
            and (n := s.i("gen_ai.usage.input_tokens")) is not None]  # fmt: skip
    return _top(rows, p["k"])


def _top(rows: Rows, k: int) -> Rows:
    return sorted(rows, key=lambda r: (-r[0], *r[1:]))[:k]


def _fail_streak(v: TraceView, p: dict[str, Any]) -> Rows:
    best = run = 0
    for s in v.tools:
        run = run + 1 if s.err else 0
        best = max(best, run)
    return [[v.tid, best]] if best >= p["min"] else []


def _directly(v: TraceView, p: dict[str, Any]) -> Rows:
    if p["a"] not in v.names or p["b"] not in v.names:
        return []
    n = sum(x.tool == p["a"] and y.tool == p["b"] for x, y in zip(v.tools, v.tools[1:], strict=False))
    return [[v.tid, n]] if n else []


def _recovery(v: TraceView, p: dict[str, Any]) -> Rows:
    if p["tool"] not in v.names:
        return []
    failed = [s.start for s in v.tools if s.tool == p["tool"] and s.err]
    if not failed:
        return []
    ok = [s.start for s in v.tools if s.tool == p["tool"] and not s.err and s.start > failed[0]]
    return [[v.tid, failed[0], ok[0]]] if ok else []


def _unverified(v: TraceView, p: dict[str, Any]) -> Rows:
    edits = [i for i, s in enumerate(v.tools) if s.tool in p["edits"]]
    return [[v.tid]] if edits and not any(s.tool in p["runs"] for s in v.tools[edits[-1] + 1 :]) else []


def _bounds(v: TraceView, p: dict[str, Any]) -> Rows:
    return [[v.tid]] if v.tools and v.tools[0].tool == p["first"] and v.tools[-1].tool == p["last"] else []


def _text_then(v: TraceView, p: dict[str, Any]) -> Rows:
    if v.source != p["source"] or not (a := v.steps(p["a"])):
        return []
    b = [k for k in v.steps(p["b"]) if k > a[0]]
    return [[v.tid, a[0], b[0]]] if b else []


def _child_errors(v: TraceView, p: dict[str, Any]) -> Rows:
    n = Counter(s.parent for s in v.tools if s.err)
    return [[v.tid, s.sid, n[s.sid]] for s in v.chats if n[s.sid] >= p["min"]]


def _siblings(v: TraceView, p: dict[str, Any]) -> Rows:
    if p["a"] not in v.names or p["b"] not in v.names:
        return []
    kids: dict[str, set[str | None]] = defaultdict(set)
    for s in v.tools:
        kids[s.parent].add(s.tool)
    return [[v.tid, s.sid] for s in v.chats if {p["a"], p["b"]} <= kids[s.sid]]


def _error_above(v: TraceView, p: dict[str, Any]) -> Rows:
    """Failing spans that are not model calls, with the number of failing model calls beneath them."""
    by = {s.sid: s for s in v.spans}
    n: Counter[str] = Counter()
    for c in v.chats:
        seen = {c.sid}
        up = by.get(c.parent) if c.err else None
        while up and up.sid not in seen:
            seen.add(up.sid)
            if up.err and up.op != "chat":
                n[up.sid] += 1
            up = by.get(up.parent)
    return [[v.tid, sid, k] for sid, k in n.items()]


def _failed_run(v: TraceView, p: dict[str, Any]) -> Rows:
    if v.source != p["source"] or not any(not s.parent and s.s("trace_db.outcome") == "failure" for s in v.spans):
        return []
    errs = sum(s.err for s in v.chats)
    hits = sum(bool(s.rec and p["phrase"] in s.rec) for s in v.spans)
    return [[v.tid, errs, hits]] if errs and hits else []


def _errors_and_tool(v: TraceView, p: dict[str, Any]) -> Rows:
    if p["tool"] not in v.names:
        return []
    c, t = sum(s.err for s in v.chats), sum(s.err for s in v.tools)
    return [[v.tid, c, t]] if c and t else []


def _text_without(v: TraceView, p: dict[str, Any]) -> Rows:
    if v.source != p["source"]:
        return []
    has = [any(s.rec and ph in s.rec for s in v.spans) for ph in (p["a"], p["b"], p["without"])]
    return [[v.tid]] if has == [True, True, False] else []


def _regex(v: TraceView, p: dict[str, Any]) -> Rows:
    if p["ignore_case"]:  # used with plain words only; folding the text is 10x faster than re.IGNORECASE
        low = p["pattern"].lower()
        n = sum(bool(s.rec and low in s.rec.lower()) for s in v.spans)
    else:
        rx = re.compile(p["pattern"])
        n = sum(bool(s.rec and rx.search(s.rec)) for s in v.spans)
    return [[v.source, n, 1]] if n else []


def _trend(v: TraceView, p: dict[str, Any]) -> Rows:
    days: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for s in v.chats if p["op"] == "chat" else v.tools:
        if p["t0"] <= s.start < p["t1"]:
            d = days[s.start // DAY_NS]
            d[0] += 1
            d[1] += s.err
    return [[d, *x] for d, x in days.items()]


def _tool_call_id(v: TraceView, p: dict[str, Any]) -> Rows:
    return [[v.tid, s.sid, s.tool, s.status] for s in v.tools if s.s("gen_ai.tool.call.id") == p["id"]]


def _needle(v: TraceView, p: dict[str, Any]) -> Rows:
    return [[v.tid, s.sid] for s in v.spans if s.rec and p["text"] in s.rec]


def _compare(v: TraceView, p: dict[str, Any]) -> Rows:
    out = []
    for r in v.spans:
        if not r.parent and r.s("trace_db.task_id") == p["task_id"]:
            toks = [n for s in v.chats if (n := s.i("gen_ai.usage.input_tokens")) is not None]
            out.append([v.tid, r.s("trace_db.outcome"), len(v.chats), sum(s.err for s in v.chats),
                        sum(toks) if toks else None, r.end - r.start])  # fmt: skip
    return out


EVAL: dict[tuple[str, str], Callable[[TraceView, dict[str, Any]], Rows]] = {
    ("Q8_exact", "tool_call_id"): _tool_call_id, ("Q8_exact", "needle"): _needle,
    ("Q9_range", "tokens"): _tokens, ("Q9_range", "duration"): _duration, ("Q9_range", "trace_calls"): _trace_calls,
    ("Q9_range", "top_calls"): _top_calls, ("Q9_range", "top_traces"): lambda v, p: [[len(v.spans), v.tid]],
    ("Q10_sequence", "fail_streak"): _fail_streak, ("Q10_sequence", "directly"): _directly,
    ("Q10_sequence", "recovery"): _recovery, ("Q10_sequence", "unverified"): _unverified,
    ("Q10_sequence", "bounds"): _bounds, ("Q10_sequence", "text_then"): _text_then,
    ("Q12_structure", "child_errors"): _child_errors, ("Q12_structure", "siblings"): _siblings,
    ("Q12_structure", "error_above"): _error_above, ("Q13_conjunction", "failed_run"): _failed_run,
    ("Q13_conjunction", "errors_and_tool"): _errors_and_tool, ("Q13_conjunction", "text_without"): _text_without,
    ("Q15_compare", "task"): _compare, ("Q16_pattern", "regex"): _regex,
    **{("Q17_trend", k): _trend for k in ("chat", "tool", "none")},
}  # fmt: skip
SUMS = {"Q16_pattern": 1, "Q17_trend": 1}  # class -> key columns; the other columns add up


def reduce_rows(q: dict[str, Any], rows: Rows) -> Rows:
    """Combine rows of several traces (or shards) into the answer. Applying it twice changes nothing."""
    if n := SUMS.get(q["class"]):
        acc: dict[tuple[Any, ...], list[int]] = {}
        for r in rows:
            k = tuple(r[:n])
            acc[k] = [a + b for a, b in zip(acc.get(k, [0] * (len(r) - n)), r[n:], strict=True)]
        return [[*k, *v] for k, v in acc.items()]
    return _top(rows, q["params"]["k"]) if "k" in q["params"] and q["class"] == "Q9_range" else rows


# --------------------------------------------------------------------------- one trace, known in advance


def window(o: TraceOracle, sid: str, k: int) -> Rows:
    """The records up to ``k`` places before and after a record, in log order."""
    recs = []
    for x, (s, a) in o.spans.items():
        r = _any(a, "trace_db.record")
        if r is not None:
            pos = _any(a, "trace_db.step")
            pos = _any(a, "trace_db.line") if pos is None else pos
            recs.append((int(s["startTimeUnixNano"]), -1 if pos is None else pos, x, _any(a, "trace_db.message.role"),
                         md5(str(r))))  # fmt: skip
    recs.sort(key=lambda r: r[:3])
    at = next(i for i, r in enumerate(recs) if r[2] == sid)
    return [[r[2], r[3], r[4]] for r in recs[max(0, at - k) : at + k + 1]]


def last_success(v: TraceView, sid: str) -> Rows:
    """The latest successful call of the same tool that started before this one."""
    me = next(s for s in v.tools if s.sid == sid)
    ok = [s for s in v.tools if s.tool == me.tool and not s.err and s.start < me.start]
    return [[ok[-1].sid, ok[-1].start]] if ok else []


def chain(o: TraceOracle, v: TraceView, sid: str) -> Rows:
    """Tool span -> (call record, result record, how many later model calls saw the result, the first)."""
    a = o.spans[sid][1]
    call, result = (_any(a, f"trace_db.tool.{k}_record") for k in ("call", "result"))
    users = sorted((c.start, c.sid) for c in v.chats if result and o.has_refs(c.sid) and result in o.refs(c.sid))
    recs = [md5(str(_any(o.spans[r][1], "trace_db.record"))) if r else None for r in (call, result)]
    return [[*recs, len(users), users[0][1] if users else None]]


def _draw(a: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Sampled instances. Single-trace ones carry their answer; the others wait for the scan."""
    import zstandard

    pool, seed, n = Path(a[0]), a[1], a[2]
    exclude: frozenset[str] = a[4] if len(a) > 4 else frozenset()  # traces of another query set: never drawn
    rng = random.Random(f"{seed}:search")
    out: list[dict[str, Any]] = []

    def scanned(cls: str, variant: str, params: dict[str, Any], heavy: bool = False) -> None:
        out.append({"class": cls, "params": {"variant": variant, **params}, "stratum": None, "heavy": heavy})

    def point(cls: str, variant: str, params: dict[str, Any], answer: Rows, stratum: str) -> None:
        out.append(_entry(cls, {"variant": variant, **params}, answer, stratum))

    tasks: list[str] = []
    drawn: set[str | None] = set(a[5]) if len(a) > 5 else set()  # tool call ids of another query set
    for stratum, metas in _sample(pool, seed, 6 * n, exclude).items():
        done: Counter[str] = Counter()
        for m in metas:
            with open(pool / m["file"], "rb") as f:
                f.seek(m["offset"])
                doc = json.loads(zstandard.ZstdDecompressor().decompress(f.read(m["length"])))
            o = TraceOracle(doc)
            if o.ids != {m["trace_id"]}:
                continue
            (v,) = views(doc)
            p = {"trace_id": v.tid}
            recs = sorted(s.sid for s in v.spans if s.rec is not None and s.parent)
            if recs and done["around"] < n and stratum != "training_rows":
                sid = rng.choice(recs)
                point("Q11_window", "around", {**p, "span_id": sid, "k": 5}, window(o, sid, 5), stratum)
                done["around"] += 1
            if recs and not done["needle"] and stratum in ("hal", "session", "trajectory", "swe_zero"):
                rec = next(s.rec for s in v.spans if s.sid == recs[len(recs) // 2]) or ""
                at = rng.randrange(max(1, len(rec) - 60))
                piece = rec[at : at + 60]
                if len(piece) == 60 and piece.isascii() and len(set(piece)) > 15:
                    scanned("Q8_exact", "needle", {"text": piece}, heavy=True)
                    done["needle"] += 1
            failed = [s for s in v.tools if s.err]
            if failed and done["last"] < n:
                sid = rng.choice(failed).sid
                point("Q11_window", "last_success", {**p, "span_id": sid}, last_success(v, sid), stratum)
                done["last"] += 1
            ids = [s for s in v.tools if s.s("gen_ai.tool.call.id")]
            if ids and done["id"] < n and (x := rng.choice(ids).s("gen_ai.tool.call.id")) not in drawn:
                drawn.add(x)  # one query per identifier
                scanned("Q8_exact", "tool_call_id", {"id": x})
                done["id"] += 1
            linked = [s for s in ids if "trace_db.tool.call_record" in s.a]
            if linked and done["chain"] < 2 * n and o.input_refs() <= Q5_MAX_INPUT_REFS:
                sid = rng.choice(linked).sid
                point("Q14_chain", "tool_result", {**p, "span_id": sid}, chain(o, v, sid), stratum)
                done["chain"] += 1
            if stratum == "hal" and len(tasks) < 2 * n:
                tasks += [
                    t
                    for s in v.spans
                    if not s.parent and (t := s.s("trace_db.task_id")) and t not in tasks and t not in drawn
                ]
    for t in tasks:
        scanned("Q15_compare", "task", {"task_id": t})
    absent = "-b" if "no-such-task" in drawn else ""  # a held-out set draws other negative controls
    scanned("Q15_compare", "task", {"task_id": f"no-such-task{absent}"})
    scanned("Q8_exact", "tool_call_id", {"id": f"toolu_no_such_call{absent}"})
    for cls, variant, params, heavy in a[3]:
        scanned(cls, variant, params, heavy)
    return out


# --------------------------------------------------------------------------- one pass over the pool


def scan_shard(a: tuple[str, str, str]) -> None:
    """Evaluate every open query on every trace of one shard."""
    src, qfile, out = Path(a[0]), Path(a[1]), Path(a[2])
    qs = [(i, q) for i, q in enumerate(json.loads(qfile.read_text())) if "expected" not in q]
    # identifiers and tasks by value, so thousands of traces do not each test every instance
    ids = {q["params"]["id"]: i for i, q in qs if q["params"]["variant"] == "tool_call_id"}
    tasks = {q["params"]["task_id"]: i for i, q in qs if q["class"] == "Q15_compare"}
    rest = [(i, q, EVAL[(q["class"], q["params"]["variant"])]) for i, q in qs
            if q["params"]["variant"] not in ("tool_call_id", "task")]  # fmt: skip
    got: dict[int, Rows] = defaultdict(list)
    by_i = dict(qs)
    for doc in _docs(src):
        for v in views(doc):
            for i, q, f in rest:
                if r := f(v, q["params"]):
                    got[i] += r
            for i in {ids[x] for s in v.tools if (x := s.s("gen_ai.tool.call.id")) in ids}:
                got[i] += _tool_call_id(v, by_i[i]["params"])
            for i in {tasks[x] for s in v.spans if not s.parent and (x := s.s("trace_db.task_id")) in tasks}:
                got[i] += _compare(v, by_i[i]["params"])
            for i in [i for i, r in got.items() if len(r) > 10_000]:
                got[i] = reduce_rows(by_i[i], got[i])
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps({i: reduce_rows(by_i[i], r) for i, r in got.items()}))
    os.replace(tmp, out)


def _finish(a: tuple[str, str]) -> list[dict[str, Any]]:
    qs: list[dict[str, Any]] = json.loads(Path(a[0]).read_text())
    rows: dict[int, Rows] = defaultdict(list)
    for p in sorted(Path(a[1]).glob("*.json")):
        for i, r in json.loads(p.read_text()).items():
            rows[int(i)] += r
            if len(rows[int(i)]) > 10_000:
                rows[int(i)] = reduce_rows(qs[int(i)], rows[int(i)])
    out = []
    for i, q in enumerate(qs):
        if "expected" not in q:
            r = reduce_rows(q, rows[i])
            if len(r) > Q3_MAX_ROWS:
                print(f"note: {q['class']} {q['params']} returns {len(r)} rows", flush=True)
            q = {**_entry(q["class"], q["params"], r), "heavy": q["heavy"]}
        out.append(q)
    return out


def build(
    pool: Path,
    wdir: Path,
    seed: int,
    limits: guarded.Limits,
    n: int = 4,
    fixed: list[tuple[str, str, dict[str, Any], bool]] | None = None,
    exclude_traces: frozenset[str] = frozenset(),
    exclude_ids: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Q8-Q17 instances with expected answers. Resumable; the caller holds the workload lock."""
    est = int(min(9.0, limits.budget / GB * 0.75) * GB)

    def one(target: Callable[[Any], Any], payload: Any) -> list[dict[str, Any]]:
        (r,) = guarded.run(target, [guarded.Job(target.__name__, payload, est)], limits)
        if r.status != "ok":
            raise RuntimeError(f"{r.id} {r.status}: {r.value}")
        value: list[dict[str, Any]] = r.value
        return value

    fixed = FIXED if fixed is None else fixed
    key = hashlib.sha256(json.dumps([VERSION, seed, n, fixed]).encode()).hexdigest()[:12]
    parts = wdir / f"search-{key}"  # a changed query set starts a new pass
    parts.mkdir(exist_ok=True)
    qfile = wdir / f"search-{key}.open.json"
    if not qfile.exists():
        tmp = qfile.with_suffix(".tmp")
        tmp.write_text(json.dumps(one(_draw, (str(pool), seed, n, fixed, exclude_traces, exclude_ids))))
        os.replace(tmp, qfile)
    jobs = []
    for p in sorted((pool / "shards").glob("*.jsonl.zst")):
        out = parts / (p.name.removesuffix(".jsonl.zst") + ".json")
        if not out.exists():
            jobs.append(guarded.Job(p.name, (str(p), str(qfile), str(out)), SCAN_BYTES))
    print(f"search scan: {len(jobs)} shards to do", flush=True)
    for k, r in enumerate(guarded.run(scan_shard, jobs, limits), 1):
        if r.status != "ok":
            raise RuntimeError(f"search scan {r.status}: {r.id} peak {r.peak / GB:.1f} GB {r.value}")
        if k % 100 == 0 or k == len(jobs):
            print(f"[{k}/{len(jobs)}]", flush=True)
    qs = one(_finish, (str(qfile), str(parts)))
    return sorted(qs, key=lambda q: (SEARCH_CLASSES.index(q["class"]), q["params"]["variant"],
                                     STRATA.index(q["stratum"]) if q["stratum"] else -1))  # fmt: skip
