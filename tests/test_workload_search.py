"""Q8-Q17: the plain-Python definitions and the store's SQL agree on random traces."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

import zstandard

from trace_db.bench import workload_pool as wp
from trace_db.bench import workload_search as ws
from trace_db.bench.adapters import parquet_pool as pp
from trace_db.bench.workload import DAY_NS, digest
from trace_db.manifests import attributes, calls_containing
from trace_db.otlp import attrs_from_mapping, canonical_bytes, canonicalize

T0 = 20_000 * DAY_NS
S = 10**9
TOOLS = ["Read", "Edit", "Bash"]
WORDS = ["alpha", "exit code: 3", "Permission DENIED", "beta", "cut \ud835"]
FIXED: list[tuple[str, str, dict[str, Any], bool]] = [
    ("Q9_range", "tokens", {"t0": T0, "t1": T0 + 2 * DAY_NS, "lo": 10, "hi": 60}, False),
    ("Q9_range", "duration", {"tool": "Bash", "min_ns": 3 * S}, False),
    ("Q9_range", "trace_calls", {"source": "org/a", "lo": 2, "hi": 4}, False),
    ("Q9_range", "top_calls", {"t0": T0, "t1": T0 + 3 * DAY_NS, "k": 7}, False),
    ("Q9_range", "top_traces", {"k": 5}, False),
    ("Q10_sequence", "fail_streak", {"min": 2}, False),
    ("Q10_sequence", "directly", {"a": "Edit", "b": "Bash"}, False),
    ("Q10_sequence", "directly", {"a": "Bash", "b": "Bash"}, False),
    ("Q10_sequence", "recovery", {"tool": "Edit"}, False),
    ("Q10_sequence", "unverified", {"edits": ["Edit"], "runs": ["Bash"]}, False),
    ("Q10_sequence", "bounds", {"first": "Read", "last": "Bash"}, False),
    ("Q10_sequence", "text_then", {"source": "org/a", "a": "alpha", "b": "beta"}, True),
    ("Q12_structure", "child_errors", {"min": 2}, False),
    ("Q12_structure", "siblings", {"a": "Read", "b": "Bash"}, False),
    ("Q12_structure", "error_above", {}, False),
    ("Q13_conjunction", "failed_run", {"source": "org/a", "phrase": "alpha"}, True),
    ("Q13_conjunction", "errors_and_tool", {"tool": "Edit"}, False),
    ("Q13_conjunction", "text_without", {"source": "org/b", "a": "alpha", "b": "beta", "without": "exit"}, True),
    ("Q16_pattern", "regex", {"pattern": "exit code:? [1-9][0-9]*", "ignore_case": False}, True),
    ("Q16_pattern", "regex", {"pattern": "permission denied", "ignore_case": True}, True),
    ("Q17_trend", "chat", {"t0": T0, "t1": T0 + 2 * DAY_NS, "op": "chat"}, False),
    ("Q17_trend", "tool", {"t0": T0, "t1": T0 + 9 * DAY_NS, "op": "execute_tool"}, False),
]


def _doc(rng: random.Random, i: int, source: str) -> dict[str, Any]:
    """Messages, model calls with delta manifests, linked tools and nested operations, with time ties."""
    tid = hashlib.md5(f"t{i}".encode()).hexdigest()
    spans: list[dict[str, Any]] = []
    now = 0 if rng.random() < 0.2 else T0 + rng.randrange(3 * DAY_NS)

    def span(name: str, parent: str, a: dict[str, Any], err: bool = False, ns: int = 0) -> str:
        sid = hashlib.md5(f"{i}.{len(spans)}".encode()).hexdigest()[:16]
        spans.append({"traceId": tid, "spanId": sid, "parentSpanId": parent, "name": name, "kind": 1,
                      "startTimeUnixNano": str(now), "endTimeUnixNano": str(now + ns),
                      "attributes": attrs_from_mapping(a), "status": {"code": 2} if err else {}})  # fmt: skip
        return sid

    root = span("root", "", {"trace_db.outcome": rng.choice(["success", "failure"]), "trace_db.record": "{}",
                             "trace_db.task_id": f"task{i % 4}"}, ns=rng.randrange(100) * S)  # fmt: skip
    seen: list[str] = []
    base, kept = "", 0
    order_key = rng.choice(["trace_db.step", "trace_db.line"])

    def message(role: str) -> str:
        sid = span(f"message {role}", root, {order_key: len(seen), "trace_db.message.role": role,
                                             "trace_db.record": " ".join(rng.choices(WORDS, k=2)) + f" {i}"})  # fmt: skip
        seen.append(sid)
        return sid

    message("user")
    for _ in range(rng.randint(1, 5)):
        now += rng.choice([0, S]) if now else 0
        op = span("op", root, {"trace_db.op": "step"}, err=rng.random() < 0.4)
        parent = rng.choice([root, op, span("inner", op, {}, err=rng.random() < 0.3)])
        a = {"gen_ai.operation.name": "chat", "gen_ai.request.model": "m", **attributes(base, kept, seen[kept:])}
        if rng.random() < 0.8:
            a["gen_ai.usage.input_tokens"] = rng.randrange(100)
        chat = span("chat", parent, a, err=rng.random() < 0.3)
        base, kept = chat, len(seen)
        call = message("assistant")
        for _ in range(rng.randint(0, 3)):
            now += rng.choice([0, S]) if now else 0
            tool = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": rng.choice(TOOLS),
                    "gen_ai.tool.call.id": f"call{rng.randrange(60)}", "trace_db.tool.call_record": call}  # fmt: skip
            if rng.random() < 0.8:
                tool["trace_db.tool.result_record"] = message("tool")
            span("tool", rng.choice([root, chat, chat]), tool, err=rng.random() < 0.5, ns=rng.randrange(6) * S)
    return canonicalize({"resourceSpans": [{
        "resource": {"attributes": attrs_from_mapping({"trace_db.source.repo": source})},
        "scopeSpans": [{"scope": {"name": "t"}, "spans": spans}]}]})  # fmt: skip


def _write_pool(root: Path, n: int) -> Path:
    rng = random.Random(7)
    for d in ("shards", "index"):
        (root / d).mkdir(parents=True)
    for k in range(3):
        out, index = b"", []
        for i in range(k * n, (k + 1) * n):
            source, fmt = rng.choice([("org/a", "hal"), ("org/b", "session"), ("org/c", "trajectory")])
            doc = _doc(rng, i, source)
            data = canonical_bytes(doc)
            frame = zstandard.compress(data + b"\n")
            spans = doc["resourceSpans"][0]["scopeSpans"][0]["spans"]
            start = min((int(s["startTimeUnixNano"]) for s in spans), default=0)
            calls = sum(s["name"] == "chat" for s in spans)
            index.append({"trace_id": spans[0]["traceId"], "repo": source, "path": "p", "unit": i, "format": fmt,
                          "harness": "h", "n_spans": len(spans), "calls": calls, "start_ns": start,
                          "day": "1970-01-01" if not start else "2024-10-04", "canonical_bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest(), "rt_ok": True, "file": f"shards/s{k}.jsonl.zst",
                          "offset": len(out), "length": len(frame)})  # fmt: skip
            out += frame
        (root / "shards" / f"s{k}.jsonl.zst").write_bytes(out)
        (root / "index" / f"s{k}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in index))
    return root


def test_every_search_matches_the_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ws, "FIXED", FIXED)
    src, store, wdir = _write_pool(tmp_path / "pool", 60), tmp_path / "store", tmp_path / "w"
    assert pp.load(src, store, workers=2, min_free_gb=0, part_bytes=400_000)["failed"] == 0
    wp.build(src, wdir, n=3, n_search=6, workers=2, min_free_gb=0)
    qs = json.loads((wdir / "queries.json").read_text())["queries"]
    size: dict[tuple[str, str], int] = defaultdict(int)
    conn = pp.ParquetPool(store).connect("x", "warm", 2, 1.0)
    bad = []
    for q in qs:
        got = wp.normalize(q["class"], conn.run(q))
        if digest(got) != q["expected"]["digest"]:
            bad.append((q["class"], q["params"], str(got)[:200]))
        size[(q["class"], q["params"].get("variant", ""))] += q["expected"]["size"]
    conn.close()
    assert not bad, f"{len(bad)} wrong, e.g. {bad[:3]}"
    searches = {k: n for k, n in size.items() if k[0] in ws.SEARCH_CLASSES}
    assert {k[0] for k in searches} == set(ws.SEARCH_CLASSES)
    assert not [k for k, n in searches.items() if n == 0], searches  # every variant finds something


def test_calls_containing_agrees_with_plain_expansion() -> None:
    rng = random.Random(1)
    for _ in range(200):
        deltas: dict[str, tuple[str, int, list[str]]] = {}
        full: dict[str, list[str]] = {"": []}
        for c in range(12):
            base = rng.choice(list(full))
            keep = rng.randint(0, len(full[base]))
            add = [rng.choice("wxyz") for _ in range(rng.randint(0, 3))]
            deltas[f"c{c}"] = (base, keep, add)
            full[f"c{c}"] = full[base][:keep] + add
        for ref in "wxyz":
            assert calls_containing(deltas, ref) == {c for c in deltas if ref in full[c]}
