"""Frozen query workload and its oracle.

The oracle reads the B0 canonical OTLP corpus with plain Python (no query engine) and
computes the expected answer to every query instance. Adapters must reproduce the
canonical result exactly (compared by digest) before their timings count.

Query classes (see AGENTS.md / docs for rationale):
  Q1 trace_open     span tree of one trace (skinny columns, no payloads)
  Q2 call_input     exact input messages of one LLM call (sha256 + length)
  Q3 filter         spans in a time window by op + model/status or tool name
  Q4 text_search    exact-substring search over error.type / tool results / status msg
  Q5 retry_chain    chat retry groups (same parent + identical input) and run outcome
  Q6 cohort         full-corpus aggregates (by benchmark x model, harness, tool)
"""

from __future__ import annotations

import hashlib
import json
import pickle
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from trace_db.bench import corpus, paths
from trace_db.bench.semconv import (
    RES_BENCHMARK,
    RES_HARNESS,
    RES_SUCCESS,
    SEARCH_KEYS,
    promoted_value,
    score_outcome,
)
from trace_db.otlp import attrs_index, iter_spans

DAY_NS = 86_400 * 10**9
MISSING_TRACE = "0" * 32
Q4_PHRASES = [
    "RateLimitError", "BadGatewayError", "Traceback", "Exception", "not found",
    "429", "timeout", "Permission", "xyzzy-no-such-phrase",
]  # fmt: skip
Q6_VARIANTS = ["by_benchmark_model", "by_benchmark_harness", "by_tool"]
QUERY_CLASSES = [
    "Q1_trace_open",
    "Q2_call_input",
    "Q3_filter",
    "Q4_text_search",
    "Q5_retry_chain",
    "Q6_cohort",
    "Q7_reconstruct",
]
MISSING_TRACE_RECON = "f" * 32
ZSTD_LEVEL = 3  # compressed result size uses the corpus codec, so 1x is the floor of a store that returns zstd


# --------------------------------------------------------------------------- facts


def _zstd(b: bytes) -> bytes:
    import zstandard

    return zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(b)


def _trace_facts(doc: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for rattrs, _scope, s in iter_spans(doc):
        a = attrs_index(s.get("attributes"))
        r = attrs_index(rattrs)
        inp = promoted_value(a, "gen_ai.input.messages")
        bench = r.get(RES_BENCHMARK, {})
        harness = r.get(RES_HARNESS, {})
        status = s.get("status") or {}
        out.append(
            {
                "trace_id": s["traceId"],
                "span_id": s["spanId"],
                "parent": s.get("parentSpanId", ""),
                "name": s.get("name", ""),
                "kind": int(s.get("kind", 0)),
                "start": int(s["startTimeUnixNano"]),
                "end": int(s["endTimeUnixNano"]),
                "status": int(status.get("code", 0)),
                "status_message": status.get("message", ""),
                "op": promoted_value(a, "gen_ai.operation.name"),
                "model": promoted_value(a, "gen_ai.request.model"),
                "in_tok": promoted_value(a, "gen_ai.usage.input_tokens"),
                "out_tok": promoted_value(a, "gen_ai.usage.output_tokens"),
                "tool": promoted_value(a, "gen_ai.tool.name"),
                "search": [promoted_value(a, k) for k in SEARCH_KEYS],
                "input_sha": hashlib.sha256(inp.encode()).hexdigest() if inp else None,
                "input_len": len(inp.encode()) if isinstance(inp, str) else None,
                "input_zstd_len": len(_zstd(inp.encode())) if isinstance(inp, str) else None,
                "outcome": score_outcome(s.get("events")) if not s.get("parentSpanId") else None,
                "benchmark": bench.get("stringValue"),
                "harness": harness.get("stringValue"),
                "success": r.get(RES_SUCCESS) == {"boolValue": True},
            }
        )
    return out


def _file_facts(path: str) -> list[dict[str, Any]]:
    facts: list[dict[str, Any]] = []
    for doc in corpus.iter_file_traces(Path(path)):
        facts.extend(_trace_facts(doc))
    return facts


def extract_facts(tier: str, workers: int | None = None) -> list[dict[str, Any]]:
    cdir = paths.corpus_dir(tier)
    files = sorted(str(p) for p in (cdir / "otlp").glob("*.jsonl.zst"))
    facts: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in ex.map(_file_facts, files):
            facts.extend(f)
    return facts


# --------------------------------------------------------------------------- results


def _k(v: Any) -> tuple[int, Any]:
    return (0, "") if v is None else (1, v)


def _recon_public(r: Any) -> Any:
    """The part of a Q7 answer a store must reproduce: canonical digest and size."""
    return {"sha256": r["sha256"], "bytes": r["bytes"]} if r else None


def normalize(qclass: str, result: Any) -> Any:
    """Put a raw result in canonical form (sorted where the answer is a set)."""
    if qclass == "Q7_reconstruct":
        return _recon_public(result)
    if qclass in ("Q3_filter", "Q4_text_search"):
        return sorted([list(r) for r in result])
    if qclass == "Q5_retry_chain":
        groups = sorted(({"spans": list(g["spans"]), "status": list(g["status"])} for g in result["groups"]),
                        key=lambda g: g["spans"])  # fmt: skip
        return {"groups": groups, "outcome": result["outcome"]}
    if qclass == "Q6_cohort":
        return sorted([list(r) for r in result], key=lambda r: [_k(v) for v in r])
    return result


def digest(result: Any) -> str:
    return hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def result_size(result: Any) -> int:
    if isinstance(result, list):
        return len(result)
    if isinstance(result, dict) and "groups" in result:
        return len(result["groups"])
    return 0 if result is None else 1


def result_zstd_bytes(q: dict[str, Any], result: Any, facts_input_zstd: int | None = None) -> int:
    """zstd-3 size of the result: the floor for bytes a store must read to return it uncompressed."""
    if not result:
        return 0
    if q["class"] == "Q2_call_input":
        return int(facts_input_zstd or 0)
    if q["class"] == "Q7_reconstruct":
        return int(result.get("zstd_bytes", 0))
    return len(_zstd(json.dumps(result, separators=(",", ":")).encode()))


def result_bytes(q: dict[str, Any], result: Any) -> int:
    """Logical bytes a query returns to its caller (denominator of read amplification).

    Q2 returns the prompt itself, so its size is the prompt's bytes, not the digest's.
    """
    if q["class"] in ("Q2_call_input", "Q7_reconstruct"):
        return int(result["bytes"]) if result else 0
    return len(json.dumps(result, separators=(",", ":")).encode()) if result else 0


class Oracle:
    def __init__(self, facts: list[dict[str, Any]]):
        self.facts = facts
        self.by_trace: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for f in facts:
            self.by_trace[f["trace_id"]].append(f)

    def answer(self, q: dict[str, Any]) -> Any:
        c, p = q["class"], q["params"]
        if c == "Q1_trace_open":
            spans = sorted(self.by_trace.get(p["trace_id"], []), key=lambda f: (f["start"], f["span_id"]))
            return [
                [f["span_id"], f["parent"], f["name"], f["kind"], f["start"], f["end"], f["status"],
                 f["op"], f["model"], f["in_tok"], f["out_tok"], f["tool"]]
                for f in spans
            ]  # fmt: skip
        if c == "Q2_call_input":
            for f in self.by_trace.get(p["trace_id"], []):
                if f["span_id"] == p["span_id"] and f["input_sha"]:
                    return {"sha256": f["input_sha"], "bytes": f["input_len"]}
            return None
        if c == "Q3_filter":
            return normalize(c, [
                [f["trace_id"], f["span_id"]] for f in self.facts
                if p["t0"] <= f["start"] < p["t1"] and f["op"] == p["op"]
                and (p.get("model") is None or f["model"] == p["model"])
                and (p.get("status") is None or f["status"] == p["status"])
                and (p.get("tool") is None or f["tool"] == p["tool"])
            ])  # fmt: skip
        if c == "Q4_text_search":
            hits: dict[str, int] = defaultdict(int)
            ph = p["phrase"]
            for f in self.facts:
                fields = [f["status_message"], *f["search"]]
                if any(isinstance(v, str) and ph in v for v in fields):
                    hits[f["trace_id"]] += 1
            return normalize(c, [[t, n] for t, n in hits.items()])
        if c == "Q5_retry_chain":
            spans = self.by_trace.get(p["trace_id"], [])
            groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
            for f in spans:
                if f["op"] == "chat" and f["input_sha"]:
                    groups[(f["parent"], f["input_sha"])].append(f)
            out = []
            for g in groups.values():
                if len(g) >= 2:
                    g.sort(key=lambda f: (f["start"], f["span_id"]))
                    out.append({"spans": [f["span_id"] for f in g], "status": [f["status"] for f in g]})
            roots = sorted((f for f in spans if not f["parent"]), key=lambda f: (f["start"], f["span_id"]))
            return normalize(c, {"groups": out, "outcome": roots[0]["outcome"] if roots else None})
        if c == "Q6_cohort":
            return normalize(c, self._cohort(p["variant"]))
        raise ValueError(c)

    def _cohort(self, variant: str) -> list[list[Any]]:
        def s(vals: list[Any]) -> Any:
            vals = [v for v in vals if v is not None]
            return sum(vals) if vals else None

        def mx(vals: list[Any]) -> Any:
            vals = [v for v in vals if v is not None]
            return max(vals) if vals else None

        if variant == "by_benchmark_model":
            g: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
            for f in self.facts:
                if f["op"] == "chat":
                    g[(f["benchmark"], f["model"])].append(f)
            return [[b, m, len(fs), sum(f["status"] == 2 for f in fs), s([f["in_tok"] for f in fs]),
                     s([f["out_tok"] for f in fs]), mx([f["in_tok"] for f in fs])]
                    for (b, m), fs in g.items()]  # fmt: skip
        if variant == "by_benchmark_harness":
            runs: dict[tuple[Any, ...], set[str]] = defaultdict(set)
            ok: dict[tuple[Any, ...], set[str]] = defaultdict(set)
            for f in self.facts:
                runs[(f["benchmark"], f["harness"])].add(f["trace_id"])
                if f["success"]:
                    ok[(f["benchmark"], f["harness"])].add(f["trace_id"])
            return [[b, h, len(ts), len(ok[(b, h)])] for (b, h), ts in runs.items()]
        if variant == "by_tool":
            g2: dict[Any, list[dict[str, Any]]] = defaultdict(list)
            for f in self.facts:
                if f["op"] == "execute_tool":
                    g2[f["tool"]].append(f)
            return [[t, len(fs), sum(f["status"] == 2 for f in fs)] for t, fs in g2.items()]
        raise ValueError(variant)


# --------------------------------------------------------------------------- generation


def generate(facts: list[dict[str, Any]], seed: int = 0, n: int = 100) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    oracle = Oracle(facts)
    trace_ids = sorted(oracle.by_trace)
    qs: list[dict[str, Any]] = []

    def add(cls: str, **params: Any) -> None:
        qs.append({"qid": f"{cls.split('_')[0]}-{sum(q['class'] == cls for q in qs):03d}", "class": cls,
                   "params": params})  # fmt: skip

    for t in rng.sample(trace_ids, min(n, len(trace_ids))):
        add("Q1_trace_open", trace_id=t)
    add("Q1_trace_open", trace_id=MISSING_TRACE)

    calls = sorted((f["trace_id"], f["span_id"]) for f in facts if f["op"] == "chat" and f["input_sha"])
    for t, s in rng.sample(calls, min(n, len(calls))):
        add("Q2_call_input", trace_id=t, span_id=s)

    errs = sorted((f["start"], f["model"]) for f in facts if f["op"] == "chat" and f["status"] == 2 and f["model"])
    for start, model in rng.sample(errs, min(15, len(errs))):
        t0 = start - start % DAY_NS
        add("Q3_filter", t0=t0, t1=t0 + DAY_NS, op="chat", model=model, status=2, tool=None)
    tools = sorted((f["start"], f["tool"]) for f in facts if f["op"] == "execute_tool" and f["tool"])
    for start, tool in rng.sample(tools, min(15, len(tools))):
        t0 = start - start % DAY_NS
        add(
            "Q3_filter",
            t0=t0,
            t1=t0 + 7 * DAY_NS,
            op="execute_tool",
            model=None,
            status=None,
            tool=tool,
        )

    for ph in Q4_PHRASES:
        add("Q4_text_search", phrase=ph)

    with_retries = [
        t for t in trace_ids if oracle.answer({"class": "Q5_retry_chain", "params": {"trace_id": t}})["groups"]
    ]
    picked = rng.sample(with_retries, min(n // 2, len(with_retries)))
    rest = [t for t in trace_ids if t not in set(picked)]
    picked += rng.sample(rest, min(n - len(picked), len(rest)))
    for t in picked:
        add("Q5_retry_chain", trace_id=t)

    for v in Q6_VARIANTS:
        add("Q6_cohort", variant=v)
    return qs


def reconstruct_queries(manifest: dict[str, Any], seed: int, n: int) -> list[tuple[dict[str, Any], Any]]:
    """Q7: full lossless reconstruction of one trace; the oracle is the corpus's canonical digest."""
    rng = random.Random(f"{seed}:Q7")
    traces = sorted(manifest["traces"], key=lambda t: t["trace_id"])
    out: list[tuple[dict[str, Any], Any]] = []
    for i, t in enumerate(rng.sample(traces, min(n, len(traces)))):
        q = {"qid": f"Q7-{i:03d}", "class": "Q7_reconstruct", "params": {"trace_id": t["trace_id"]}}
        out.append((q, {"sha256": t["sha256"], "bytes": t["canonical_bytes"], "zstd_bytes": t.get("length", 0)}))
    out.append(({"qid": f"Q7-{len(out):03d}", "class": "Q7_reconstruct", "params": {"trace_id": MISSING_TRACE_RECON}},
                None))  # fmt: skip
    return out


def build(tier: str, seed: int = 0, n: int = 100) -> Path:
    facts = extract_facts(tier)
    queries = generate(facts, seed=seed, n=n)
    oracle = Oracle(facts)
    in_zstd = {(f["trace_id"], f["span_id"]): f["input_zstd_len"] for f in facts if f["op"] == "chat"}
    expected = {}
    for q in queries:
        r = oracle.answer(q)
        z = in_zstd.get((q["params"].get("trace_id"), q["params"].get("span_id")))
        expected[q["qid"]] = {"digest": digest(r), "size": result_size(r), "result_bytes": result_bytes(q, r),
                              "result_zstd_bytes": result_zstd_bytes(q, r, z)}  # fmt: skip
    for q, r in reconstruct_queries(corpus.load_manifest(tier), seed, n // 2):
        queries.append(q)
        expected[q["qid"]] = {
            "digest": digest(normalize(q["class"], _recon_public(r))), "size": result_size(r),
            "result_bytes": result_bytes(q, r), "result_zstd_bytes": result_zstd_bytes(q, r),
        }  # fmt: skip
    wdir = paths.workload_dir(tier)
    wdir.mkdir(parents=True, exist_ok=True)
    (wdir / "queries.json").write_text(json.dumps({"schema": "trace-bench/queries/v1", "tier": tier, "seed": seed,
                                                   "queries": queries}, indent=1))  # fmt: skip
    (wdir / "expected.json").write_text(json.dumps(expected, indent=1))
    with open(wdir / "facts.pkl", "wb") as fh:
        pickle.dump(facts, fh)
    return wdir


def load(tier: str) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    wdir = paths.workload_dir(tier)
    if not (wdir / "queries.json").exists():
        raise SystemExit(f"workload for {tier!r} not built; run `trace-bench workload --tier {tier}`")
    qs = json.loads((wdir / "queries.json").read_text())["queries"]
    return qs, json.loads((wdir / "expected.json").read_text())


def load_oracle(tier: str) -> Oracle:
    with open(paths.workload_dir(tier) / "facts.pkl", "rb") as fh:
        return Oracle(pickle.load(fh))  # self-generated local file
