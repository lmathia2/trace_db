"""What a model could use of the stored runs (E5): tokens, what fits, and which evidence survives a cut.

Sizes of the stored runs are exact, for every run. The rest is measured on a random sample per stratum (the
workload's strata; one source is 74% of the runs) and weighted back to the population, with bootstrap intervals.

Views of one run:
  stored    its OTLP spans in log order, as the store returns them
  logged    the same with every model input written out in full at its call, as Exgentic and HAL log it
            (inputs are rebuilt from the log; ``input_check`` compares them with the providers' token counts)
  last      input and output of the last model call
  outline   one line per span: ids, names, status, and at most ``CAP`` characters of text

Evidence counts as kept only if the whole text of the item is inside the view's budget.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths, runner, workload_pool
from trace_db.bench.adapters import parquet_pool
from trace_db.bench.memory import GB
from trace_db.bench.pool import POOL
from trace_db.bench.semconv import promoted_value, score_outcome
from trace_db.bench.workload_pool import EXGENTIC, STRATA, SWE_ZERO
from trace_db.manifests import ADD, BASE, KEEP
from trace_db.otlp import attrs_index, from_any, iter_spans

BUDGETS = {"8k": 8_000, "32k": 32_000, "128k": 128_000, "1m": 1_000_000}
CAP = 300
ERRORS = ("Traceback", "Error")  # as in the first paper
ASSISTANT = {"assistant", "ai", "gpt", "agent", "model"}
VIEWS = ("stored", "logged", "last", "outline")
CUTS = ("stored_head", "stored_tail", "last_tail", "outline_head")
QUESTIONS = {
    "outcome": "How did the run end? (recorded outcome or score)",
    "failed_calls": "Which model calls failed? (status error)",
    "tool_errors": "Which tool outputs report an error? (Traceback or Error, or status error)",
    "final_answer": "What did the agent say last? (last model message)",
}
TOKENIZER = "Qwen__Qwen3-Embedding-0.6B"
TOKENIZED = 150  # runs per stratum whose stored view is tokenized
TOKENIZE_MAX = 4_000_000


def dumps(v: Any) -> str:
    return json.dumps(v, separators=(",", ":"), ensure_ascii=False, sort_keys=True)


def _n(s: str) -> int:
    return len(s.encode("utf-8", "replace"))


def _messages(s: Any) -> list[Any]:
    try:
        v = json.loads(s)
    except (TypeError, ValueError):
        return []
    return v if isinstance(v, list) else []


def _hal_io(record: str) -> tuple[list[Any], str]:
    """Input messages and output text of a logged HAL call."""
    try:
        d = json.loads(record)
    except ValueError:
        return [], ""
    if not isinstance(d, dict):
        return [], ""
    inp, out = d.get("inputs"), d.get("output")
    msgs = inp.get("messages") if isinstance(inp, dict) else None
    while isinstance(msgs, list) and len(msgs) == 1 and isinstance(msgs[0], list):  # LangChain nests them
        msgs = msgs[0]
    return (msgs if isinstance(msgs, list) else []), dumps(out) if out else ""


def _counted(a: dict[str, Any]) -> int:
    """Input tokens the provider counted. Only Codex, Exgentic and HAL include cached tokens in the first number."""
    keys = ["input_tokens"]
    harness = from_any(a["trace_db.harness"]) if "trace_db.harness" in a else None
    if harness not in (None, "codex", "hal"):
        keys += ["cache_read_input_tokens", "cache_creation_input_tokens"]
    got = [from_any(a[f"gen_ai.usage.{k}"]) for k in keys if f"gen_ai.usage.{k}" in a]
    return sum(int(x) for x in got if isinstance(x, int))


class Growth:
    """Repeated input of calls that log their messages: the longest prefix already sent in the run."""

    def __init__(self) -> None:
        self.seen: set[bytes] = set()

    def add(self, msgs: list[Any]) -> tuple[int, int]:
        """(bytes of the input, bytes of its prefix already sent)."""
        h, total, repeated, new = b"", 0, 0, False
        for m in msgs:
            b = dumps(m).encode("utf-8", "replace")
            h = hashlib.sha256(h + hashlib.sha256(b).digest()).digest()
            total += len(b)
            new = new or h not in self.seen
            repeated = repeated if new else total
            self.seen.add(h)
        return total, repeated


class References:
    """Inputs given as references: a trie of records, so shared prefixes are sized without expanding lists."""

    def __init__(self, deltas: dict[str, tuple[str, int, list[str]]], size: dict[str, int]) -> None:
        self.deltas, self.size = deltas, size
        self.parent, self.depth, self.cum, self.rec = [0], [0], [0], [""]
        self.kids: dict[tuple[int, str], int] = {}
        self.end: dict[str, int] = {}
        self.sent = {0}

    def node(self, call: str) -> int:
        chain = []
        c = call
        while c and c not in self.end:
            chain.append(c)
            c = self.deltas[c][0]
        for c in reversed(chain):
            base, keep, add = self.deltas[c]
            at = self.end[base] if base else 0
            while self.depth[at] > keep:
                at = self.parent[at]
            for x in add:
                k = self.kids.get((at, x))
                if k is None:
                    k = self.kids[(at, x)] = len(self.parent)
                    self.parent.append(at)
                    self.depth.append(self.depth[at] + 1)
                    self.cum.append(self.cum[at] + self.size.get(x, 0))
                    self.rec.append(x)
                at = k
            self.end[c] = at
        return self.end[call]

    def add(self, at: int) -> tuple[int, int]:
        """(bytes of the input ending at ``at``, bytes of its prefix already sent)."""
        k = at
        while k not in self.sent:
            self.sent.add(k)
            k = self.parent[k]
        return self.cum[at], self.cum[k]

    def spans(self, at: int) -> dict[str, tuple[int, int]]:
        """Record -> its byte range in the input ending at ``at``."""
        out: dict[str, tuple[int, int]] = {}
        while at:
            out[self.rec[at]] = (self.cum[self.parent[at]], self.cum[at])
            at = self.parent[at]
        return out


def _item(value: str, capped: bool, text: str, at: int, span: str, outline: tuple[int, int]) -> dict[str, Any]:
    """Where ``value`` lies: in the stored span ``text`` that starts at ``at``, or else that whole span."""
    needle = json.dumps(value, ensure_ascii=False)[1:-1]
    k = text.find(needle) if needle else -1
    lo = at + _n(text[:k]) if k >= 0 else at
    hi = lo + _n(needle) if k >= 0 else at + _n(text)
    return {"stored": (lo, hi), "outline": None if capped else outline, "span": span, "value": value}


def _in_order(doc: dict[str, Any]) -> list[tuple[int, float, str, dict[str, Any], dict[str, Any]]]:
    """(start, position, id, span, attributes) in log order. Calls rebuilt from a log have no step of their
    own, and many logs have no times: such a call belongs right before the first message it produced."""
    rows = [(s, attrs_index(s.get("attributes"))) for _r, _c, s in iter_spans(doc)]
    step = {s["spanId"]: int(from_any(a["trace_db.step"])) for s, a in rows if "trace_db.step" in a}

    def at(s: dict[str, Any], a: dict[str, Any]) -> float:
        if s["spanId"] in step:
            return float(step[s["spanId"]])
        out = _messages(from_any(a["trace_db.output.records"])) if "trace_db.output.records" in a else []
        known = [step[x] for x in out if x in step]
        return min(known) - 0.5 if known else -1.0

    return sorted(((int(s["startTimeUnixNano"]), at(s, a), s["spanId"], s, a) for s, a in rows), key=lambda x: x[:3])


def view(doc: dict[str, Any]) -> dict[str, Any]:
    """Sizes in bytes of every view, per-call input growth, and where the evidence lies."""
    spans = _in_order(doc)
    size: dict[str, int] = {}
    deltas: dict[str, tuple[str, int, list[str]]] = {}
    for _t, _step, sid, _s, a in spans:
        if "trace_db.record" in a:
            size[sid] = _n(str(from_any(a["trace_db.record"])))
        if ADD in a:
            deltas[sid] = (str(from_any(a[BASE])), int(from_any(a[KEEP])), json.loads(str(from_any(a[ADD]))))
    refs, growth = References(deltas, size), Growth()
    calls: list[tuple[int, int]] = []
    reported: list[tuple[int, int]] = []  # (bytes of the input, input tokens the provider counted)
    counts: list[int] = []  # the same counts for every call, 0 if there is none
    logged_extra = pos = outline = 0
    seen_model = False
    gold: dict[str, list[dict[str, Any]]] = defaultdict(list)
    final: dict[str, Any] | None = None
    last_node: int | None = None
    last_text: tuple[str, str] | None = None
    steps: list[dict[str, Any]] = []
    for t, _step, sid, s, a in spans:
        text = dumps(s)
        op = promoted_value(a, "gen_ai.operation.name")
        role = str(from_any(a["trace_db.message.role"])) if "trace_db.message.role" in a else None
        record = str(from_any(a["trace_db.record"])) if "trace_db.record" in a else ""
        failed = int((s.get("status") or {}).get("code", 0)) == 2
        result = promoted_value(a, "gen_ai.tool.call.result") or ""
        output = promoted_value(a, "gen_ai.output.messages") or ""
        body = result or output or (record if role is not None else "")
        outcome: Any = None
        if "trace_db.outcome" in a:
            outcome = str(from_any(a["trace_db.outcome"]))
        elif not s.get("parentSpanId"):
            outcome = score_outcome(s.get("events"))
        line = {"id": sid[:8], "name": s.get("name", ""), "status": int(failed), "t": t // 1_000_000,
                "text": body[:CAP]}  # fmt: skip
        if outcome:
            line["outcome"] = outcome
        here = (outline, outline + _n(dumps(line)))
        outline = here[1] + 1
        if outcome:
            gold["outcome"].append(_item(outcome if isinstance(outcome, str) else "", False, text, pos, sid, here))
        if op == "chat":
            if failed:
                gold["failed_calls"].append(_item("", False, text, pos, sid, here))
            call: tuple[int, int] | None = None
            if sid in deltas:
                last_node, last_text = refs.node(sid), None
                call = refs.add(last_node)
                logged_extra += call[0]
            else:
                logged = promoted_value(a, "gen_ai.input.messages")
                msgs, said = (_messages(logged), output) if logged else _hal_io(record)
                if msgs:
                    call = growth.add(msgs)
                    last_node, last_text = None, (logged or dumps(msgs), said)
                if said and not failed:
                    final = _item(said, len(said) > CAP, text, pos, sid, here)
            if call:
                calls.append(call)
                used = _counted(a)
                counts.append(used)
                if used > 0:
                    reported.append((call[0], used))
            steps.append({"kind": "model call", "name": promoted_value(a, "gen_ai.request.model"), "failed": failed,
                          "input": call[0] if call else 0, "repeated": call[1] if call else 0,
                          "output": _n(output)})  # fmt: skip
        elif op == "execute_tool":
            steps.append({"kind": "tool call", "name": promoted_value(a, "gen_ai.tool.name"), "failed": failed,
                          "output": _n(result)})  # fmt: skip
            if failed or any(e in result for e in ERRORS):
                gold["tool_errors"].append(_item(result, len(result) > CAP, text, pos, sid, here))
        elif role is not None:
            if role in ASSISTANT:
                seen_model = True
                final = _item(record, len(record) > CAP, text, pos, sid, here)
            elif seen_model and role not in ("system", "developer") and any(e in record for e in ERRORS):
                # sources log tool output under many roles, often "user": anything after a model message counts
                gold["tool_errors"].append(_item(record, len(record) > CAP, text, pos, sid, here))
        pos += _n(text) + 1
    if final:
        gold["final_answer"] = [final]

    last, where, whole = 0, {}, ""
    if last_node is not None:
        last, where = refs.cum[last_node], refs.spans(last_node)
        if final and final["span"] not in where:  # the answer to the last call follows its input
            where[final["span"]] = (last, last + size.get(final["span"], 0))
            last = where[final["span"]][1]
    elif last_text is not None:
        whole = last_text[0] + last_text[1]
        last = _n(whole)
    kept = []
    for q, items in gold.items():
        for g in items:
            iv = where.get(g["span"])
            if iv is None and whole and g["value"]:
                for needle in (json.dumps(g["value"], ensure_ascii=False)[1:-1], g["value"]):
                    k = whole.rfind(needle)
                    if k >= 0:
                        lo = _n(whole[:k])
                        iv = (lo, lo + _n(needle))
                        break
            kept.append((q, g["stored"], iv, g["outline"]))
    return {"stored": pos, "logged": pos + logged_extra, "last": last, "outline": outline, "calls": calls,
            "gold": kept, "spans": len(spans), "steps": steps, "reported": reported, "counts": counts}  # fmt: skip


def limit_inputs(r: dict[str, Any], bpt: float) -> dict[str, Any]:
    """A rebuilt input holds all the log says came before the call. Some harnesses drop old context without
    logging it, so an input is at most what the provider counted, with the newest content kept. Calls without a
    count stay as rebuilt: an upper bound."""
    calls = []
    for (total, repeated), used in zip(r["calls"], r["counts"], strict=True):
        kept = min(total, round(used * bpt)) if used else total
        calls.append((kept, max(0, kept - (total - repeated))))
    if not calls:
        return r
    cut = [a[0] - b[0] for a, b in zip(r["calls"], calls, strict=True)]
    return {**r, "calls": calls, "logged": r["logged"] - sum(cut), "last_dropped": min(cut[-1], r["last"])}


def survives(v: dict[str, Any], cut: str, budget: float) -> dict[str, tuple[int, int]]:
    """Question -> (items kept, items) when ``cut`` of the run is limited to ``budget`` bytes."""
    name, end = cut.split("_")
    total = v[name]
    lo, hi = (0.0, budget) if end == "head" else (max(0.0, total - budget), float(total))
    if name == "last":
        lo = max(lo, v.get("last_dropped", 0))
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for q, stored, last, outline in v["gold"]:
        iv = {"stored": stored, "last": last, "outline": outline}[name]
        out[q][1] += 1
        out[q][0] += bool(iv and lo <= iv[0] and iv[1] <= hi)
    return {q: (a, b) for q, (a, b) in out.items()}


# --------------------------------------------------------------------------- jobs


def stratum_sql(traces: str) -> str:
    return (f"SELECT *, CASE WHEN repo IS NULL OR repo = '{EXGENTIC}' THEN 'exgentic' WHEN format <> 'trajectory' "
            f"THEN format WHEN repo = '{SWE_ZERO}' THEN 'swe_zero' WHEN training_rows THEN 'training_rows' "
            f"ELSE 'trajectory' END AS stratum FROM read_parquet('{traces}')")  # fmt: skip


def _census(a: dict[str, Any]) -> dict[str, Any]:
    """Exact statistics of every run, and the sample."""
    import duckdb

    con = duckdb.connect(config={"memory_limit": "4GB", "threads": 4, "temp_directory": a["tmp"]})
    con.execute("SET preserve_insertion_order = false")
    con.execute(f"CREATE VIEW t AS {stratum_sql(a['traces'])}")
    qs = [0.1, 0.25, 0.5, 0.75, 0.9, 0.99]
    cols = ("runs", "sources", "spans", "calls", "bytes", "compressed", "spans_q", "calls_q", "bytes_q", "bytes_max",
            "first", "last")  # fmt: skip
    body = (f"count(*), count(DISTINCT repo), sum(n_spans)::BIGINT, sum(calls)::BIGINT, sum(canonical_bytes)::BIGINT, "
            f"sum(length)::BIGINT, quantile_disc(n_spans, {qs}), quantile_disc(calls, {qs}), "
            f"quantile_disc(canonical_bytes, {qs}), max(canonical_bytes), "
            f"min(day) FILTER (WHERE day > '2000'), max(day) FROM t")  # fmt: skip
    total = con.execute(f"SELECT {body}").fetchone()
    assert total
    by = con.execute(f"SELECT stratum, {body} GROUP BY 1").fetchall()
    top = con.execute(f"""SELECT coalesce(repo, '{EXGENTIC}'), any_value(stratum), count(*), sum(n_spans)::BIGINT,
                          sum(canonical_bytes)::BIGINT FROM t GROUP BY 1 ORDER BY 3 DESC""").fetchall()  # fmt: skip
    steps = [i / 100 for i in range(1, 100)]
    cdf = con.execute(f"""SELECT stratum, quantile_disc(canonical_bytes, {steps})
                          FROM t GROUP BY GROUPING SETS ((stratum), ())""").fetchall()  # fmt: skip
    sample = con.execute(
        f"""SELECT stratum, repo, trace_id, file, "offset", length, canonical_bytes, n_spans FROM t
            QUALIFY row_number() OVER (PARTITION BY stratum ORDER BY md5('{a["seed"]}:' || trace_id)) <= {a["n"]}
            ORDER BY file, "offset" """
    ).fetchall()
    con.close()
    keys = ("stratum", "repo", "trace_id", "file", "offset", "length", "canonical_bytes", "n_spans")
    return {"quantiles": qs, "all": dict(zip(cols, total, strict=True)),
            "by": {r[0]: dict(zip(cols, r[1:], strict=True)) for r in by}, "sources": [list(x) for x in top],
            "cdf": {k or "all": v for k, v in cdf},
            "sample": [dict(zip(keys, r, strict=True)) for r in sample]}  # fmt: skip


def _views(a: dict[str, Any]) -> list[dict[str, Any]]:
    import zstandard

    d = zstandard.ZstdDecompressor()
    tok: Any = None
    out = []
    for m in a["metas"]:
        with open(Path(a["pool"]) / m["file"], "rb") as fh:
            fh.seek(m["offset"])
            data = d.decompress(fh.read(m["length"]))
        v = view(json.loads(data))
        if m["tokenize"]:
            if tok is None:
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(a["tokenizer"])
                tok.no_truncation()
            v["tokens"], v["tokenized_bytes"] = len(tok.encode(data.decode("utf-8", "replace")).ids), len(data)
        if m["stratum"] != "exgentic":  # only the example run needs its steps
            del v["steps"]
        out.append({**v, "stratum": m["stratum"], "trace_id": m["trace_id"], "repo": m["repo"]})
    return out


# --------------------------------------------------------------------------- statistics


def _interval(value: float, draws: Any, n: int) -> dict[str, float]:
    import numpy as np

    lo, hi = np.nanquantile(draws, [0.025, 0.975])
    return {"value": float(value), "lo": float(lo), "hi": float(hi), "n": n}


def ratio(groups: dict[str, Any], weight: dict[str, float], draws: int = 500) -> dict[str, float] | None:
    """Weighted ratio of sums over strata of (numerator, denominator) rows, with a 95% bootstrap interval."""
    import numpy as np

    rng = np.random.default_rng(0)
    point, boot, n = np.zeros(2), np.zeros((draws, 2)), 0
    for s, rows in groups.items():
        if not rows:
            continue
        x = np.asarray(rows, dtype=float)
        n += len(x)
        point += weight[s] * x.sum(0)
        boot += weight[s] * np.stack([x[rng.integers(0, len(x), len(x))].sum(0) for _ in range(draws)])
    if not n or point[1] <= 0:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        return _interval(point[0] / point[1], boot[:, 0] / boot[:, 1], n)


def wquantile(x: Any, w: Any, p: float) -> float:
    import numpy as np

    o = np.argsort(x, kind="stable")
    c = np.cumsum(np.asarray(w, dtype=float)[o])
    return float(np.asarray(x)[o][min(len(o) - 1, int(np.searchsorted(c, p * c[-1] - 1e-9)))])


def median(groups: dict[str, list[float]], weight: dict[str, float], draws: int = 200) -> dict[str, float] | None:
    """Weighted median over strata with a 95% bootstrap interval."""
    import numpy as np

    gs = [(weight[s], np.asarray(v, dtype=float)) for s, v in groups.items() if v]
    if not gs:
        return None
    w = np.concatenate([np.full(len(v), k) for k, v in gs])
    rng = np.random.default_rng(0)
    boot = [wquantile(np.concatenate([v[rng.integers(0, len(v), len(v))] for _k, v in gs]), w, 0.5)
            for _ in range(draws)]  # fmt: skip
    return _interval(wquantile(np.concatenate([v for _k, v in gs]), w, 0.5), boot, len(w))


def example(rows: list[dict[str, Any]], bpt: float) -> dict[str, Any] | None:
    """A small typical run for the paper, sizes only: 6 to 12 model calls that only ever extend their input, a
    tool call, and a failed call sent again unchanged. The median by size among those."""

    def typical(r: dict[str, Any]) -> bool:
        ms = [x for x in r.get("steps", []) if x["kind"] == "model call"]
        size = [x["input"] for x in ms]
        retried = any(
            x["failed"] and y["input"] == x["input"] == y["repeated"] for x, y in zip(ms, ms[1:], strict=False)
        )
        return (6 <= len(ms) <= 12 and len(r["steps"]) > len(ms) and all(size)
                and size == sorted(size) and retried)  # fmt: skip

    ok = [r for r in rows if typical(r)]
    if not ok:
        return None
    ok.sort(key=lambda r: (r["stored"], r["trace_id"]))
    r = ok[len(ok) // 2]
    tokens = ("input", "repeated", "output")
    return {"trace_id": r["trace_id"], "source": r["repo"] or EXGENTIC, "candidates": len(ok),
            "stored_tokens": round(r["stored"] / bpt),
            "steps": [{k: round(v / bpt) if k in tokens else v for k, v in s.items()} for s in r["steps"]]}  # fmt: skip


def summarize(rows: list[dict[str, Any]], runs: dict[str, int]) -> dict[str, Any]:
    """``runs``: true number of runs per stratum."""
    import numpy as np

    by = {s: v for s in STRATA if (v := [r for r in rows if r["stratum"] == s])}
    weight = {s: runs[s] / len(v) for s, v in by.items()}
    bpt = {}
    for s, v in by.items():
        x = [r["tokenized_bytes"] / r["tokens"] for r in v if r.get("tokens")]
        bpt[s] = wquantile(x, [1.0] * len(x), 0.5) if x else 4.0
    if "session" in by:  # the only rebuilt inputs whose counts are known to include cached tokens
        by["session"] = [limit_inputs(r, bpt["session"]) for r in by["session"]]
    scopes: dict[str, list[str]] = {"all": list(by), **{s: [s] for s in by}}

    def pick(scope: str, f: Callable[[dict[str, Any], float], Any]) -> dict[str, list[Any]]:
        return {s: [x for r in by[s] if (x := f(r, bpt[s])) is not None] for s in scopes[scope]}

    def size(r: dict[str, Any], view: str) -> int:
        return int(r[view]) - (r.get("last_dropped", 0) if view == "last" else 0)

    def sent(r: dict[str, Any], _b: float) -> tuple[int, int] | None:
        total = sum(c[0] for c in r["calls"])
        return (sum(c[1] for c in r["calls"]), total) if total else None

    def one(r: dict[str, Any], b: float) -> float | None:
        x = sent(r, b)
        return x[0] / x[1] if x else None

    tokens: dict[str, Any] = {}
    fit: dict[str, Any] = {}
    coverage: dict[str, Any] = {}
    resent: dict[str, Any] = {}
    for sc in scopes:
        tokens[sc], fit[sc] = {}, {}
        for view in VIEWS:
            sizes = {s: [x / bpt[s] for r in by[s] if (x := size(r, view))] for s in scopes[sc]}
            tokens[sc][view] = median(sizes, weight)
            fit[sc][view] = {k: ratio({s: [(x <= n, 1) for x in xs] for s, xs in sizes.items()}, weight)
                          for k, n in BUDGETS.items()}  # fmt: skip
        resent[sc] = {"share_of_input_bytes": ratio(pick(sc, sent), weight),
                      "median_run": median(pick(sc, one), weight),
                      "logged_vs_stored": ratio(pick(sc, lambda r, _: (r["logged"], r["stored"])), weight)}  # fmt: skip
        coverage[sc] = {}
        for cut in CUTS:
            for k, n in BUDGETS.items():
                got: dict[str, dict[str, list[Any]]] = {q: {s: [] for s in scopes[sc]} for q in QUESTIONS}
                for s in scopes[sc]:
                    for r in by[s]:
                        for q, kept in survives(r, cut, n * bpt[s]).items():
                            got[q][s].append(kept)
                coverage[sc].setdefault(cut, {})[k] = {
                    q: {"items": ratio(g, weight),
                        "runs_complete": ratio({s: [(a == b, 1) for a, b in v] for s, v in g.items()}, weight)}
                    for q, g in got.items() if any(g.values())}  # fmt: skip
    check: dict[str, dict[str, Any]] = {}  # the inputs as rebuilt, before any limit
    for s, v in by.items():
        x = [n / bpt[s] / t for r in v for n, t in r["reported"]]
        if x:
            check[s] = {"calls": len(x), **{f"p{q}": round(wquantile(x, [1.0] * len(x), q / 100), 3)
                                            for q in (10, 25, 50, 75, 90)},
                        "total": round(sum(n / bpt[s] for r in v for n, _t in r["reported"])
                                       / sum(t for r in v for _n, t in r["reported"]), 3),
                        "calls_without_count": sum(not u for r in v for u in r["counts"]),
                        "runs_over_5x": sum(wquantile([n / bpt[s] / t for n, t in r["reported"]],
                                                      [1.0] * len(r["reported"]), 0.5) > 5
                                            for r in v if r["reported"]),
                        "runs": sum(bool(r["reported"]) for r in v)}  # fmt: skip
    cdf = {}
    for name in VIEWS:
        xs = np.array([size(r, name) / bpt[s] for s in by for r in by[s] if size(r, name)])
        ws = np.array([weight[s] for s in by for r in by[s] if size(r, name)])
        cdf[name] = [{"q": q / 50, "tokens": round(wquantile(xs, ws, q / 50))} for q in range(1, 50)] if len(xs) else []
    return {"bytes_per_token": bpt, "tokens": tokens, "fit": fit, "coverage": coverage, "resent": resent, "cdf": cdf,
            "input_check": check,
            "sampled": {s: len(v) for s, v in by.items()},
            "example": example(rows, bpt.get("exgentic", 4.0))}  # fmt: skip


def run(store: Path | None = None, pool: Path | None = None, out_root: Path | None = None, n: int = 5000,
        seed: int = 0, workers: int = 6, max_gb: float = 12.0, min_free_gb: float = 8.0,
        tokenizer: Path | None = None, tokenized: int = TOKENIZED) -> Path:  # fmt: skip
    store, pool = store or parquet_pool.store_dir(), pool or POOL
    tokenizer = tokenizer or paths.SHARED / "raw" / "models" / TOKENIZER / "tokenizer.json"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    lim = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=workers)
    job = guarded.Job("census", {"traces": str(store / "traces.parquet"), "n": n, "seed": seed,
                                 "tmp": str(store / ".census.tmp")}, int(min(5.0, max_gb * 0.7) * GB))  # fmt: skip
    (r,) = guarded.run(_census, [job], lim)
    if r.status != "ok":
        raise RuntimeError(f"census {r.status}: {r.value}")
    census, peak = r.value, r.peak
    metas = census.pop("sample")
    seen: Counter[str] = Counter()
    for m in sorted(metas, key=lambda m: hashlib.sha256(m["trace_id"].encode()).digest()):
        m["tokenize"] = m["canonical_bytes"] <= TOKENIZE_MAX and seen[m["stratum"]] < tokenized
        seen[m["stratum"]] += m["tokenize"]
    jobs: list[guarded.Job] = []
    batch: list[dict[str, Any]] = []
    for m in [*metas, None]:
        if batch and (m is None or sum(x["canonical_bytes"] for x in batch) + m["canonical_bytes"] > 256 << 20):
            big = max(x["canonical_bytes"] for x in batch)
            payload = {"metas": batch, "pool": str(pool), "tokenizer": str(tokenizer)}
            jobs.append(guarded.Job(f"views-{len(jobs):04d}", payload, int(0.5 * GB) + 9 * big))
            batch = []
        if m is not None:
            batch.append(m)
    rows: list[dict[str, Any]] = []
    for k, r in enumerate(guarded.run(_views, jobs, lim), 1):
        if r.status != "ok":
            raise RuntimeError(f"{r.id} {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
        rows += r.value
        peak = max(peak, r.peak)
        if k % 50 == 0 or k == len(jobs):
            print(f"views [{k}/{len(jobs)}] largest job {peak / GB:.1f} GB", flush=True)
    rows.sort(key=lambda r: (r["stratum"], r["trace_id"]))
    sc = {"schema": "trace-bench/pool-context/v1", "census": census,
          **summarize(rows, {k: v["runs"] for k, v in census["by"].items()}),
          "questions": QUESTIONS, "budgets": BUDGETS,
          "manifest": {"n_per_stratum": n, "seed": seed, "tokenizer": TOKENIZER, "peak_bytes": peak,
                       "git": runner._git(), "hardware": runner._hardware()}}  # fmt: skip
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = (out_root or paths.RUNS / workload_pool.TIER / "context") / f"{stamp}_{paths.EXPERIMENT}"
    out.mkdir(parents=True)
    (out / "scorecard.json").write_text(json.dumps(sc, indent=1))
    return out
