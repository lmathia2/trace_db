"""Frozen queries and their answers for the whole v3 pool.

The tier workload (``workload.py``) keeps every span's facts in memory and reads the ``gen_ai.*``
payload fields, which 99.8% of the pool's model calls do not have. Here the answers are computed by
streaming the pool's OTLP files with plain Python (no query engine, no store), one process per
shard under the memory limit; each shard leaves a small partial result, so a rerun resumes.

What each class means on this data:
  Q1 trace_open      timeline of one trace, in (start, step, span_id) order, with message roles
  Q2 call_input      the input of one model call: the logged ``gen_ai.input.messages``; else the
                     records its input manifest lists, in order (reconstructed); else the call's own
                     log record, which holds the input (HAL). Sizes-only calls have no input.
  Q3 filter          spans by (day or week, op, model + error / tool), or by (source, op, model)
  Q4 text_search     spans and traces per source whose text contains a phrase; text = the source
                     record, tool result, error type, status message
  Q5 retry_chain     chat calls of one trace with the same parent and the same input; run outcome
  Q6 cohort          aggregates over every trace: by source, source x model, tool, outcome
  Q7 reconstruct     one trace rebuilt exactly (canonical digest)

Point queries are drawn equally from seven strata, because one source is 74% of the pool. Within a
stratum sources take turns in hashed order. Unpaired surrogates compare as U+FFFD (text queries only).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths
from trace_db.bench.memory import GB
from trace_db.bench.pool import POOL
from trace_db.bench.semconv import promoted_value, score_outcome
from trace_db.bench.workload import DAY_NS, MISSING_TRACE, digest, result_bytes
from trace_db.otlp import attrs_index, from_any, iter_spans, trace_digest

TIER = "v3-full"
EXGENTIC = "Exgentic/traces-v2"  # its documents carry no trace_db.source.repo
SWE_ZERO = "AlienKevin/SWE-ZERO-12M-trajectories"
STRATA = ("exgentic", "hal", "session", "tracelab", "swe_zero", "training_rows", "trajectory", "openinference")
PHRASES = ("Segmentation fault", "Traceback (most recent call last)", "Permission denied", "RateLimitError",
           "xyzzy-no-such-phrase")  # fmt: skip
Q6_VARIANTS = ("by_source", "by_source_model", "by_tool", "by_outcome")
UNORDERED = (
    "Q8_exact",
    "Q9_range",
    "Q10_sequence",
    "Q12_structure",
    "Q13_conjunction",
    "Q15_compare",
    "Q16_pattern",
    "Q17_trend",
)  # search classes (workload_search) whose answer is a set
SCANS = ("Q3_filter", "Q4_text_search", "Q6_cohort")  # classes that are not single-trace lookups
Q3_MAX_ROWS = 200_000  # a filter returning more than this is an export, not a query
Q5_MAX_INPUT_REFS = 20_000_000  # the oracle expands every input list of a Q5 trace
SCAN_BYTES = 1200 << 20

_SURROGATE = re.compile("[\ud800-\udfff]")


def text(s: str) -> str:
    return _SURROGATE.sub("�", s)


def input_digest(parts: Iterable[str]) -> dict[str, Any]:
    h, n, k = hashlib.sha256(), 0, 0
    for p in parts:
        b = p.encode()
        h.update(len(b).to_bytes(8, "big") + b)
        n, k = n + len(b), k + 1
    return {"sha256": h.hexdigest(), "bytes": n, "parts": k}


def normalize(qclass: str, result: Any) -> Any:
    if qclass == "Q5_retry_chain" and result:
        return {**result, "groups": sorted(result["groups"], key=lambda g: g["spans"])}
    if qclass in SCANS or qclass in UNORDERED:
        return sorted(([*r] for r in result), key=lambda r: [(v is not None, v) for v in r])
    return result


def _any(a: dict[str, Any], key: str) -> Any:
    return from_any(a[key]) if key in a else None


def _source(rattrs: list[dict[str, Any]]) -> str:
    repo = _any(attrs_index(rattrs), "trace_db.source.repo")
    return EXGENTIC if repo is None else str(repo)


# --------------------------------------------------------------------------- answers for one trace


class TraceOracle:
    """Answers about one trace from its OTLP document."""

    def __init__(self, doc: dict[str, Any]):
        self.doc = doc
        self.spans: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
        self.ids = set()
        for _r, _c, s in iter_spans(doc):
            self.spans[s["spanId"]] = (s, attrs_index(s.get("attributes")))
            self.ids.add(s["traceId"])
        self._lists: dict[str, list[str]] = {}

    def timeline(self) -> list[list[Any]]:
        rows = []
        for sid, (s, a) in self.spans.items():
            step = _any(a, "trace_db.step")
            rows.append((int(s["startTimeUnixNano"]), -1 if step is None else step, sid,
                         [sid, s.get("parentSpanId", ""), s.get("name", ""), int(s.get("kind", 0)),
                          int(s["startTimeUnixNano"]), int(s["endTimeUnixNano"]),
                          int((s.get("status") or {}).get("code", 0)), promoted_value(a, "gen_ai.operation.name"),
                          promoted_value(a, "gen_ai.request.model"), promoted_value(a, "gen_ai.usage.input_tokens"),
                          promoted_value(a, "gen_ai.usage.output_tokens"), promoted_value(a, "gen_ai.tool.name"),
                          step, _any(a, "trace_db.message.role")]))  # fmt: skip
        return [r[3] for r in sorted(rows, key=lambda r: r[:3])]

    def refs(self, sid: str) -> list[str]:
        """The full input list of a call, by plain copying (deliberately not the library's method)."""
        todo = [sid]
        while todo[-1] not in self._lists:
            a = self.spans[todo[-1]][1]
            base = str(_any(a, "trace_db.input.manifest.base"))
            if base and base not in self._lists:
                todo.append(base)
                continue
            kept = self._lists[base][: int(_any(a, "trace_db.input.manifest.keep"))] if base else []
            self._lists[todo[-1]] = kept + json.loads(str(_any(a, "trace_db.input.manifest.add")))
            if len(todo) > 1:
                todo.pop()
        return self._lists[sid]

    def calls(self) -> list[str]:
        return sorted(k for k, (_s, a) in self.spans.items() if promoted_value(a, "gen_ai.operation.name") == "chat")

    def has_refs(self, sid: str) -> bool:
        return "trace_db.input.manifest.add" in self.spans[sid][1]

    def call_input(self, sid: str) -> Any:
        a = self.spans[sid][1]
        if inp := promoted_value(a, "gen_ai.input.messages"):
            return input_digest([text(inp)])
        if self.has_refs(sid):
            return input_digest(text(str(_any(self.spans[r][1], "trace_db.record"))) for r in self.refs(sid))
        if _any(a, "trace_db.input.provenance") == "observed":
            return input_digest([text(str(_any(a, "trace_db.record")))])
        return None

    def input_refs(self) -> int:
        return sum(int(_any(a, "trace_db.input.manifest.length") or 0) for _s, a in self.spans.values())

    def retry_chain(self) -> dict[str, Any]:
        groups: dict[Any, list[tuple[int, str, int]]] = defaultdict(list)
        for sid in self.calls():
            s, a = self.spans[sid]
            key: Any = promoted_value(a, "gen_ai.input.messages") or (
                tuple(self.refs(sid)) if self.has_refs(sid) else None
            )
            if key:
                groups[(s.get("parentSpanId", ""), key)].append(
                    (int(s["startTimeUnixNano"]), sid, int((s.get("status") or {}).get("code", 0)))
                )
        out = [{"spans": [x[1] for x in sorted(g)], "status": [x[2] for x in sorted(g)]}
               for g in groups.values() if len(g) > 1]  # fmt: skip
        roots = sorted((int(s["startTimeUnixNano"]), sid) for sid, (s, _a) in self.spans.items()
                       if not s.get("parentSpanId"))  # fmt: skip
        outcome = None
        if roots:
            s, a = self.spans[roots[0][1]]
            label = _any(a, "trace_db.outcome")
            outcome = {"label": label, "value": None} if label is not None else score_outcome(s.get("events"))
        return normalize("Q5_retry_chain", {"groups": out, "outcome": outcome})  # type: ignore[no-any-return]


# --------------------------------------------------------------------------- one pass over the pool


def _docs(path: Path) -> Iterator[dict[str, Any]]:
    import io

    import zstandard

    with open(path, "rb") as f, zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True) as r:
        for line in io.BufferedReader(r, 1 << 20):
            yield json.loads(line)


def scan_shard(a: tuple[str, str] | tuple[str, str, tuple[str, ...]]) -> None:
    """Partial aggregates of one shard (``.json``) and its filterable spans (``.parquet``)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    src, out = Path(a[0]), Path(a[1])
    phrases = a[2] if len(a) > 2 else PHRASES
    by_source: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0, 0])
    by_model: dict[tuple[str, Any], list[Any]] = {}
    by_tool: dict[Any, list[int]] = defaultdict(lambda: [0, 0])
    outcomes: Counter[tuple[str, str]] = Counter()
    hits: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    schema = pa.schema([("start", pa.int64()), ("trace_id", pa.string()), ("span_id", pa.string()),
                        ("op", pa.string()), ("model", pa.string()), ("tool", pa.string()), ("status", pa.int8()),
                        ("source", pa.string())])  # fmt: skip
    rows: list[tuple[Any, ...]] = []
    pq_tmp = out.with_suffix(".parquet.tmp")

    def flush() -> None:
        w.write_table(pa.table([pa.array(c, t) for c, t in zip(zip(*rows, strict=True), schema.types, strict=True)],
                               schema=schema))  # fmt: skip
        rows.clear()

    with pq.ParquetWriter(pq_tmp, schema) as w:
        for doc in _docs(src):
            ids: dict[str, set[str]] = defaultdict(set)
            found: dict[tuple[str, str], set[str]] = defaultdict(set)
            for rattrs, _scope, s in iter_spans(doc):
                source, tid = _source(rattrs), s["traceId"]
                at = attrs_index(s.get("attributes"))
                status = s.get("status") or {}
                err = int(status.get("code", 0)) == 2
                op = promoted_value(at, "gen_ai.operation.name")
                ids[source].add(tid)
                tot = by_source[source]
                tot[1] += 1
                start = int(s["startTimeUnixNano"])
                model = tool = None
                if op == "chat":
                    model = promoted_value(at, "gen_ai.request.model")
                    tot[2] += 1
                    tot[3] += err
                    m = by_model.setdefault((source, model), [0, 0, None, None, None])
                    m[0] += 1
                    m[1] += err
                    i, o = (promoted_value(at, f"gen_ai.usage.{k}_tokens") for k in ("input", "output"))
                    if i is not None:
                        m[2] = (m[2] or 0) + i
                        m[4] = i if m[4] is None else max(m[4], i)
                    if o is not None:
                        m[3] = (m[3] or 0) + o
                elif op == "execute_tool":
                    tool = promoted_value(at, "gen_ai.tool.name")
                    tot[4] += 1
                    by_tool[tool][0] += 1
                    by_tool[tool][1] += err
                if op is not None and (start or model or tool):
                    rows.append((start, tid, s["spanId"], op, model, tool, int(status.get("code", 0)), source))
                label = at.get("trace_db.outcome", {}).get("stringValue")
                if label is not None:
                    outcomes[(source, label)] += 1
                fields = [status.get("message"), at.get("trace_db.record", {}).get("stringValue"),
                          promoted_value(at, "gen_ai.tool.call.result"), promoted_value(at, "error.type")]  # fmt: skip
                for ph in phrases:
                    if any(f and ph in f for f in fields):
                        hits[(ph, source)][0] += 1
                        found[(ph, source)].add(tid)
            for source, t in ids.items():
                by_source[source][0] += len(t)
            for k, t in found.items():
                hits[k][1] += len(t)
            if len(rows) >= 200_000:
                flush()
        if rows:
            flush()
    os.replace(pq_tmp, out.with_suffix(".parquet"))
    part = {"by_source": [[k, *v] for k, v in by_source.items()], "by_model": [[*k, *v] for k, v in by_model.items()],
            "by_tool": [[k, *v] for k, v in by_tool.items()], "outcomes": [[*k, v] for k, v in outcomes.items()],
            "hits": [[*k, *v] for k, v in hits.items()]}  # fmt: skip
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(part))
    os.replace(tmp, out.with_suffix(".json"))  # the done marker


def scan(pool: Path, wdir: Path, limits: guarded.Limits, phrases: tuple[str, ...] = PHRASES) -> None:
    parts = wdir / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    jobs = []
    for p in sorted((pool / "shards").glob("*.jsonl.zst")):
        out = parts / p.name.removesuffix(".jsonl.zst")
        if not Path(f"{out}.json").exists():
            jobs.append(
                guarded.Job(
                    p.name, (str(p), str(out)) if phrases == PHRASES else (str(p), str(out), phrases), SCAN_BYTES
                )
            )
    print(f"scan: {len(jobs)} shards to do", flush=True)
    for n, r in enumerate(guarded.run(scan_shard, jobs, limits), 1):
        if r.status != "ok":
            raise RuntimeError(f"scan {r.status}: {r.id} peak {r.peak / GB:.1f} GB {r.value}")
        if n % 100 == 0 or n == len(jobs):
            print(f"[{n}/{len(jobs)}]", flush=True)


def _cohorts(wdir: Path, phrases: tuple[str, ...] = PHRASES) -> dict[str, list[list[Any]]]:
    """Reduce: add up the partial aggregates."""
    src: dict[Any, list[int]] = {}
    model: dict[Any, list[Any]] = {}
    tool: dict[Any, list[int]] = {}
    outc: Counter[Any] = Counter()
    hits: dict[Any, list[int]] = {}

    def add(into: dict[Any, list[int]], key: Any, vals: list[int]) -> None:
        into[key] = [x + y for x, y in zip(into.get(key, [0] * len(vals)), vals, strict=True)]

    def opt(f: Any, x: Any, y: Any) -> Any:
        return y if x is None else x if y is None else f(x, y)

    for p in sorted((wdir / "parts").glob("*.json")):
        d = json.loads(p.read_text())
        for k, *v in d["by_source"]:
            add(src, k, v)
        for s, m, n, e, i, o, mx in d["by_model"]:
            t = model.setdefault((s, m), [0, 0, None, None, None])
            model[(s, m)] = [t[0] + n, t[1] + e, opt(int.__add__, t[2], i), opt(int.__add__, t[3], o),
                             opt(max, t[4], mx)]  # fmt: skip
        for k, *v in d["by_tool"]:
            add(tool, k, v)
        for s, label, n in d["outcomes"]:
            outc[(s, label)] += n
        for ph, s, *v in d["hits"]:
            add(hits, (ph, s), v)
    return {
        "by_source": [[k, *v] for k, v in src.items()],
        "by_source_model": [[*k, *v] for k, v in model.items()],
        "by_tool": [[k, *v] for k, v in tool.items()],
        "by_outcome": [[*k, v] for k, v in outc.items()],
        **{f"phrase:{ph}": [[s, *v] for (p_, s), v in hits.items() if p_ == ph] for ph in phrases},
    }


# --------------------------------------------------------------------------- filters (Q3)


def _filter_queries(
    wdir: Path, seed: int, skip: frozenset[str] = frozenset()
) -> tuple[list[dict[str, Any]], list[list[list[str]]]]:
    """Choose Q3 instances from what occurs in the data, then answer them by scanning the facts."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    errs: dict[str, Counter[Any]] = defaultdict(Counter)
    tools: dict[str, Counter[Any]] = defaultdict(Counter)
    models: Counter[Any] = Counter()
    day_err: Counter[Any] = Counter()
    day_tool: Counter[Any] = Counter()
    files = sorted((wdir / "parts").glob("*.parquet"))

    def grouped(t: pa.Table, keys: list[str]) -> Iterator[tuple[Any, ...]]:
        g = t.group_by(keys).aggregate([([], "count_all")])
        yield from zip(*(g.column(k).to_pylist() for k in [*keys, "count_all"]), strict=True)

    def kind(source: str) -> str:
        return source if source in (EXGENTIC, "agent-evals/hal_traces") or "TraceLab" in source else "other"

    for f in files:
        t = pq.read_table(f)
        t = t.append_column("day", pc.divide(t["start"], DAY_NS))
        for s, d, m, n in grouped(t.filter((pc.field("op") == "chat") & (pc.field("status") == 2)
                                           & (pc.field("start") > 0) & (pc.field("model") != "")),
                                  ["source", "day", "model"]):  # fmt: skip
            errs[kind(s)][(d, m)] += n
            day_err[(d, m)] += n
        for s, d, tl, n in grouped(t.filter((pc.field("op") == "execute_tool") & (pc.field("start") > 0)
                                            & (pc.field("tool") != "")), ["source", "day", "tool"]):  # fmt: skip
            tools[kind(s)][(d, tl)] += n
            day_tool[(d, tl)] += n
        for s, m, n in grouped(t.filter((pc.field("op") == "chat") & (pc.field("model") != "")),
                               ["source", "model"]):  # fmt: skip
            models[(s, m)] += n
    rng = random.Random(f"{seed}:Q3")

    def pick(c: Counter[Any], n: int, size: Any, params: Any) -> list[Any]:
        """``params(k)`` is the instance of a key; instances in ``skip`` (canonical JSON) are never drawn."""
        ok = sorted(k for k in c if size(k) <= Q3_MAX_ROWS and json.dumps(params(k), sort_keys=True) not in skip)
        return rng.sample(ok, min(n, len(ok)))

    qs: list[dict[str, Any]] = []
    none = {"model": None, "status": None, "tool": None, "source": None}
    for k in sorted(errs):

        def err_q(x: Any) -> dict[str, Any]:
            return {**none, "t0": x[0] * DAY_NS, "t1": (x[0] + 1) * DAY_NS, "op": "chat", "model": x[1], "status": 2}

        for d, m in pick(errs[k], 4, lambda x: day_err[x], err_q):
            qs.append(err_q((d, m)))
    for k in sorted(tools):

        def tool_q(x: Any) -> dict[str, Any]:
            return {**none, "t0": x[0] * DAY_NS, "t1": (x[0] + 7) * DAY_NS, "op": "execute_tool", "tool": x[1]}

        for d, tl in pick(tools[k], 4, lambda x: sum(day_tool[(x[0] + i, x[1])] for i in range(7)), tool_q):
            qs.append(tool_q((d, tl)))

    def model_q(x: Any) -> dict[str, Any]:
        return {**none, "t0": None, "t1": None, "op": "chat", "model": x[1], "source": x[0]}

    for s, m in pick(models, 10, lambda x: models[x], model_q):
        qs.append(model_q((s, m)))
    answers: list[list[list[str]]] = [[] for _ in qs]
    for f in files:
        t = pq.read_table(f)
        for q, out in zip(qs, answers, strict=True):
            cond = pc.field("op") == q["op"]
            if q["t0"] is not None:
                cond = cond & (pc.field("start") >= q["t0"]) & (pc.field("start") < q["t1"])
            for k in ("model", "status", "tool", "source"):
                if q[k] is not None:
                    cond = cond & (pc.field(k) == q[k])
            hit = t.filter(cond)
            out += [list(x) for x in zip(hit["trace_id"].to_pylist(), hit["span_id"].to_pylist(), strict=True)]
    return qs, answers


# --------------------------------------------------------------------------- point queries


def _sample(
    pool: Path, seed: int, per_stratum: int, exclude: frozenset[str] = frozenset()
) -> dict[str, list[dict[str, Any]]]:
    """Traces per stratum in a fixed pseudo-random order, sources taking turns."""
    import duckdb

    from trace_db.bench.adapters.parquet_pool import TRAINING_MIN_ROWS, TRAINING_REPOS

    con = duckdb.connect(config={"memory_limit": "5GB", "threads": 4})
    con.execute("SET enable_progress_bar = false")
    repos = ", ".join(f"'{r}'" for r in TRAINING_REPOS)
    rows = con.execute(
        f"""WITH i AS (SELECT trace_id, repo, path, format, file, "offset", length, canonical_bytes, sha256
                       FROM read_json('{pool}/index/*.jsonl', format='newline_delimited',
                            maximum_object_size=67108864, columns={{trace_id: 'VARCHAR', repo: 'VARCHAR',
                            path: 'VARCHAR', format: 'VARCHAR', file: 'VARCHAR', "offset": 'BIGINT',
                            length: 'BIGINT', canonical_bytes: 'BIGINT', sha256: 'VARCHAR'}})),
               f AS (SELECT repo, path FROM i WHERE repo IN ({repos}) GROUP BY ALL
                     HAVING count(*) > {TRAINING_MIN_ROWS}),
               s AS (SELECT i.* EXCLUDE (path), CASE WHEN format <> 'trajectory' THEN format
                       WHEN repo = '{SWE_ZERO}' THEN 'swe_zero' WHEN f.path IS NOT NULL THEN 'training_rows'
                       ELSE 'trajectory' END AS stratum, md5('{seed}:' || trace_id) AS h
                     FROM i LEFT JOIN f USING (repo, path)),
               r AS (SELECT *, row_number() OVER (PARTITION BY stratum, repo ORDER BY h) AS turn FROM s)
            SELECT stratum, repo, trace_id, file, "offset", length, canonical_bytes, sha256
            FROM r WHERE turn <= {per_stratum}
            QUALIFY row_number() OVER (PARTITION BY stratum ORDER BY turn, md5('{seed}:' || repo)) <= {per_stratum}
            ORDER BY stratum, turn, md5('{seed}:' || repo)"""
    ).fetchall()
    con.close()
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in STRATA}
    for s, *v in rows:
        keys = ("source", "trace_id", "file", "offset", "length", "canonical_bytes", "sha256")
        if v[1] not in exclude:  # traces of another query set (a held-out set) are never drawn
            out[s].append(dict(zip(keys, v, strict=True)))
    return out


def _entry(qclass: str, params: dict[str, Any], answer: Any, stratum: str | None = None) -> dict[str, Any]:
    r = normalize(qclass, answer)
    size = len(r) if isinstance(r, list) else len(r["groups"]) if r and "groups" in r else int(r is not None)
    nbytes = int(r["bytes"]) if qclass == "Q2_call_input" and r else result_bytes({"class": qclass}, r)
    return {"class": qclass, "params": params, "stratum": stratum,
            "expected": {"digest": digest(r), "size": size, "result_bytes": nbytes}}  # fmt: skip


def _points(a: tuple[str, int, int] | tuple[str, int, int, frozenset[str]]) -> list[dict[str, Any]]:
    """Q1, Q2, Q5 and Q7 instances with answers, ``n`` per stratum."""
    import zstandard

    pool, seed, n = Path(a[0]), a[1], a[2]
    exclude = a[3] if len(a) > 3 else frozenset()
    rng = random.Random(f"{seed}:points")
    out: list[dict[str, Any]] = []
    for stratum, metas in _sample(pool, seed, 6 * n, exclude).items():
        done: Counter[str] = Counter()
        plain: list[dict[str, Any]] = []
        for m in metas:
            with open(pool / m["file"], "rb") as f:
                f.seek(m["offset"])
                doc = json.loads(zstandard.ZstdDecompressor().decompress(f.read(m["length"])))
            o = TraceOracle(doc)
            if o.ids != {m["trace_id"]}:  # recorded under two trace ids: not one trace to open
                continue
            p = {"trace_id": m["trace_id"]}
            if done["Q1"] < n:
                out.append(_entry("Q1_trace_open", p, o.timeline(), stratum))
                done["Q1"] += 1
            if done["Q7"] < n:
                full = {"sha256": trace_digest(doc), "bytes": m["canonical_bytes"]}
                if full["sha256"] != m["sha256"]:
                    raise RuntimeError(f"pool index and document differ: {m['trace_id']}")
                out.append(_entry("Q7_reconstruct", p, full, stratum))
                done["Q7"] += 1
            if done["Q2"] < n and stratum != "tracelab":
                calls = o.calls()
                sid = rng.choice(calls) if calls else ""
                if sid and (ans := o.call_input(sid)) and ans["bytes"]:
                    out.append(_entry("Q2_call_input", {**p, "span_id": sid}, ans, stratum))
                    done["Q2"] += 1
            if o.input_refs() <= Q5_MAX_INPUT_REFS and stratum not in ("tracelab", "training_rows"):
                e = _entry("Q5_retry_chain", p, o.retry_chain(), stratum)
                if e["expected"]["size"] and done["Q5"] < n - n // 2:  # about half with a repeated input
                    out.append(e)
                    done["Q5"] += 1
                elif not e["expected"]["size"]:
                    plain.append(e)
        out += plain[: n - done["Q5"]]
    missing = (
        MISSING_TRACE
        if MISSING_TRACE not in exclude
        else MISSING_TRACE[:-1] + ("1" if MISSING_TRACE[-1] != "1" else "2")
    )
    out.append(_entry("Q1_trace_open", {"trace_id": missing}, []))  # a trace that is not there
    return out


# --------------------------------------------------------------------------- build


def _reduce(a: tuple[str, int] | tuple[str, int, frozenset[str], tuple[str, ...]]) -> list[dict[str, Any]]:
    wdir = Path(a[0])
    skip, phrases = (a[2], a[3]) if len(a) > 2 else (frozenset(), PHRASES)
    co = _cohorts(wdir, phrases)
    qs, answers = _filter_queries(wdir, a[1], skip)
    out = [_entry("Q3_filter", q, r) for q, r in zip(qs, answers, strict=True)]
    out += [_entry("Q4_text_search", {"phrase": ph}, co[f"phrase:{ph}"]) for ph in phrases]
    out += [_entry("Q6_cohort", {"variant": v}, co[v]) for v in Q6_VARIANTS]
    (wdir / "cohorts.json").write_text(json.dumps({k: normalize("Q6_cohort", v) for k, v in co.items()}))
    return out


def workload_dir() -> Path:
    return paths.SHARED / "workload" / TIER


def build(
    pool: Path = POOL,
    wdir: Path | None = None,
    seed: int = 0,
    n: int = 15,
    n_search: int = 4,
    workers: int = 8,
    max_gb: float = 16.0,
    min_free_gb: float = 8.0,
    phrases: tuple[str, ...] = PHRASES,
    fixed: list[tuple[str, str, dict[str, Any], bool]] | None = None,
    exclude_traces: frozenset[str] = frozenset(),
    skip_q3: frozenset[str] = frozenset(),
    exclude_ids: frozenset[str] = frozenset(),
) -> Path:
    """Write ``queries.json`` (instances with expected digests). Resumable; when the pool gained
    sources, only their shards are scanned. The last five arguments make another query set from the same
    generator (``workload_heldout``): its own Q4 phrases and fixed search queries, and what must not be drawn
    (trace ids, Q3 instances as canonical JSON, tool call ids)."""
    from trace_db.bench.adapters.parquet_pool import _files_id, _pool_files, added_files

    wdir = wdir or workload_dir()
    wdir.mkdir(parents=True, exist_ok=True)
    limits = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=workers)
    with guarded.exclusive(wdir / ".lock"):
        files = _pool_files(pool)
        ident = {"pool": _files_id(files), "phrases": list(phrases), "schema": "trace-bench/pool-queries/v1"}
        ident_p = wdir / "parts.json"
        if ident_p.exists() and (new := added_files(pool, ident_p, ident, files)):
            print(f"the pool gained {len(new)} shards", flush=True)
        ident_p.write_text(json.dumps({**ident, "index": files}))
        scan(pool, wdir, limits, phrases)
        queries: list[dict[str, Any]] = []
        est = int(min(9.0, max_gb * 0.75) * GB)  # one at a time: both are large
        for target, payload in (
            (_points, (str(pool), seed, n, exclude_traces)),
            (_reduce, (str(wdir), seed, skip_q3, phrases)),
        ):
            (r,) = guarded.run(target, [guarded.Job(target.__name__, payload, est)], limits)
            if r.status != "ok":
                raise RuntimeError(f"{r.id} {r.status}: {r.value}")
            print(f"{r.id}: {len(r.value)} queries, peak {r.peak / GB:.1f} GB", flush=True)
            queries += r.value
        from trace_db.bench import workload_search

        queries.sort(key=lambda q: (q["class"], STRATA.index(q["stratum"]) if q["stratum"] else -1))
        queries += workload_search.build(pool, wdir, seed, limits, n_search, fixed, exclude_traces, exclude_ids)
        count: Counter[str] = Counter()
        for q in queries:
            c = q["class"].split("_")[0]
            q["qid"] = f"{c}-{count[c]:03d}"
            count[c] += 1
        tmp = wdir / "queries.json.tmp"
        tmp.write_text(
            json.dumps({**ident, "seed": seed, "n_per_stratum": n, "n_search": n_search, "queries": queries}, indent=1)
        )
        os.replace(tmp, wdir / "queries.json")
    return wdir
