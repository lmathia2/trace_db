"""Agent runs whose failures people marked (TRAIL, Who&When; see also ``codetrace``, ``agentrx``).

The runs join the pool like any other source. The marks never do: the run converters below drop
every label field, and ``build_labels`` writes the marks to ``data/labels/`` (outside the pool and
every store), keyed by trace and span id. TRAIL's terms forbid resharing it publicly, so neither
the runs nor the labels may leave this machine; ``data/`` is gitignored.

Downloads live in ``raw/labelled/``, not ``raw/hf/``: pool task ids of ordinary sources are
numbered over that folder, so adding one there would rename every task after it.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any, NamedTuple

from trace_db.bench.sources import agentrx, codetrace
from trace_db.bench.sources.trajectories import CLIENT, INTERNAL, _dumps, _hex, unit_to_otlp
from trace_db.otlp import attrs_from_mapping, attrs_index, canonicalize, from_any, iso_to_unix_nano, iter_spans


class LabelledSource(NamedTuple):
    repo: str
    revision: str
    license: str | None
    format: str
    files: tuple[str, ...]  # globs of the run files


SOURCES = (
    LabelledSource("PatronusAI/TRAIL", "b424ce63d5973d5dcd7169b1bc3c07ccdee276d1", "mit (gated: no public resharing)",
                   "openinference", ("GAIA/*.json", "SWE Bench/*.json")),
    LabelledSource("Kevin355/Who_and_When", "59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c", None,
                   "who_and_when", ("*.parquet",)),
    LabelledSource(codetrace.REPO, "aa213b84ffb6690fc37ca15766d6ca174ec36d4d", "mit",
                   "codetrace", ("bench_artifacts/full/*.tar.zst",)),
    LabelledSource(agentrx.REPO, "88e871fecb58b2d090449f37ec80b8865594e0b5", "cc-by-4.0 (gated)",
                   "agentrx", (agentrx.TAU_RUNS,)),  # its other runs are Who&When's
)  # fmt: skip

# --------------------------------------------------------------------------- TRAIL runs

_DURATION = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:([\d.]+)S)?")
_USAGE = {"llm.token_count.prompt": "gen_ai.usage.input_tokens",
          "llm.token_count.completion": "gen_ai.usage.output_tokens"}  # fmt: skip
_STATUS = {"Unset": 0, "Ok": 1, "Error": 2}


def _duration_ns(v: str) -> int:
    m = _DURATION.fullmatch(v)
    if not m:
        raise ValueError(f"duration {v!r}")
    h, mi, s = m.groups()
    return int((int(h or 0) * 3600 + int(mi or 0) * 60 + Decimal(s or 0)) * 10**9)


def _walk(spans: list[dict[str, Any]], parent: int = -1, at: int = 0) -> Iterator[tuple[int, int, dict[str, Any]]]:
    """(index, parent index, span) in file order, parents first."""
    for s in spans:
        me = at
        yield me, parent, s
        at += 1
        for x in _walk(s["child_spans"], me, at):
            yield x
            at += 1


def trail_to_otlp(unit: dict[str, Any], *, source: dict[str, str]) -> dict[str, Any]:
    """One TRAIL run (nested OpenInference spans) -> OTLP. Each span keeps its source record verbatim,
    its own ids and its logged times; model calls were logged with their full input."""
    if set(unit) != {"trace_id", "spans"}:  # anything else could be a label
        raise ValueError(f"unexpected fields {sorted(set(unit) - {'trace_id', 'spans'})}")
    tid = unit["trace_id"]
    out, seen = [], set()
    for i, parent, s in _walk(unit["spans"]):
        for log in s["logs"]:
            if log["annotations"] or log["evaluations"]:
                raise ValueError("a log entry holds annotations")
        src = s["span_attributes"]
        kind = src.get("openinference.span.kind")
        a: dict[str, Any] = {"trace_db.step": i, "trace_db.parent_step": parent, "trace_db.op": s["span_name"],
                             "trace_db.record": _dumps({k: v for k, v in s.items() if k != "child_spans"}),
                             "trace_db.harness": "openinference"}  # fmt: skip
        name = s["span_name"]
        if kind == "LLM":
            model = src.get("llm.model_name", "")
            name = f"chat {model}".strip()
            a |= {"gen_ai.operation.name": "chat", "gen_ai.request.model": model,
                  "trace_db.input.provenance": "observed"}  # fmt: skip
            a |= {key: int(src[k]) for k, key in _USAGE.items() if k in src}
        elif kind == "TOOL":
            a |= {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": src.get("tool.name") or s["span_name"]}
        start = iso_to_unix_nano(s["timestamp"])
        sid = s["span_id"]
        if sid in seen:  # one run logged the same call twice
            sid = _hex(tid, sid, str(i), n=16)
        seen.add(sid)
        out.append({"traceId": tid, "spanId": sid, "parentSpanId": s["parent_span_id"] or "", "name": name,
                    "kind": CLIENT if kind == "LLM" else INTERNAL, "startTimeUnixNano": str(start),
                    "endTimeUnixNano": str(start + _duration_ns(s["duration"])), "attributes": attrs_from_mapping(a),
                    "status": {"code": _STATUS[s["status_code"]], "message": s["status_message"]}})  # fmt: skip
    resource = attrs_from_mapping({"trace_db.source.repo": source["repo"],
                                   "trace_db.source.revision": source["revision"],
                                   "trace_db.source.path": source["path"], "trace_db.source.unit": 0,
                                   "trace_db.source.format": "openinference"})  # fmt: skip
    return canonicalize({"resourceSpans": [{"resource": {"attributes": resource},
                                            "scopeSpans": [{"scope": {"name": "trace_db.labelled.import"},
                                                            "spans": out}]}]})  # fmt: skip


def otlp_to_trail(doc: dict[str, Any]) -> dict[str, Any]:
    """Inverse of ``trail_to_otlp``."""
    rows = []
    tid = ""
    for _r, _c, s in iter_spans(doc):
        a = {k: from_any(v) for k, v in attrs_index(s.get("attributes")).items()}
        rows.append((int(a["trace_db.step"]), int(a["trace_db.parent_step"]), json.loads(a["trace_db.record"])))
        tid = s["traceId"]
    by: dict[int, dict[str, Any]] = {}
    top: list[dict[str, Any]] = []
    for i, parent, rec in sorted(rows, key=lambda r: r[0]):
        by[i] = {**rec, "child_spans": []}
        (top if parent < 0 else by[parent]["child_spans"]).append(by[i])
    return {"trace_id": tid, "spans": top}


# --------------------------------------------------------------------------- Who&When runs

WW_LABELS = {"mistake_agent", "mistake_step", "mistake_reason", "mistake_type", "is_correct", "is_corrected",
             "ground_truth", "groundtruth"}  # fmt: skip
WW_RUN = {"history", "question", "question_ID"}


def ww_run(row: dict[str, Any]) -> dict[str, Any]:
    """The run alone. Fields that are neither run nor label stop the import."""
    if extra := set(row) - WW_LABELS - WW_RUN:
        raise ValueError(f"unexpected fields {sorted(extra)}")
    return {k: v for k, v in row.items() if k in WW_RUN}


def ww_calls(history: list[dict[str, Any]]) -> list[list[int]]:
    """Model calls as groups of steps. CaptainAgent logs name each speaker: all but the opening task
    and the code executor are models. In Magentic-One logs an orchestrator's instruction to an agent
    is part of the plan ("thought") it wrote just before."""
    out: list[list[int]] = []
    for i, s in enumerate(history):
        role = s["role"]
        if s.get("name"):
            if i and s["name"] != "Computer_terminal":
                out.append([i])
        elif role.startswith("Orchestrator (->") and i and history[i - 1]["role"] == "Orchestrator (thought)":
            out[-1].append(i)
        elif role != "human":
            out.append([i])
    return out


def ww_to_otlp(run: dict[str, Any], *, source: dict[str, str]) -> dict[str, Any]:
    doc = unit_to_otlp(run, source=source, fmt="trajectory", groups=ww_calls(run["history"]))
    if doc is None:
        raise ValueError("no steps")
    return doc


# --------------------------------------------------------------------------- labels

_CATEGORY = {"context handling failure": "context handling failures", "formatting error": "formatting errors",
             "instruction non complience": "instruction non-compliance",
             "task orchestration error": "task orchestration",
             "task orchestration errors": "task orchestration", "tool selection": "tool selection errors"}  # fmt: skip


def category(v: str) -> str:
    """One spelling per error type (the source has variants in case, plural and typos)."""
    v = v.strip().lower()
    return _CATEGORY.get(v, v)


def trail_labels(run: dict[str, Any], text: str) -> list[dict[str, Any]]:
    """Marks of one run. One source file has trailing commas, which JSON does not allow."""
    ann = json.loads(re.sub(r",(\s*[\]}])", r"\1", text))
    if ann.get("trace_id") not in (None, run["trace_id"]):
        raise ValueError("labels of another trace")
    step: dict[str, int] = {}
    for i, _p, s in _walk(run["spans"]):
        step.setdefault(s["span_id"], i)
    return [{"trace_id": run["trace_id"], "span_id": e["location"], "step": step.get(e["location"]),
             "category": category(e["category"]), "impact": e.get("impact"), "reason": e.get("description"),
             "evidence": e.get("evidence"), "agent": None, "kind": "error",
             "problem": None if e["location"] in step else "span not in run"}
            for e in ann["errors"]]  # fmt: skip


def ww_label(row: dict[str, Any], source: dict[str, str]) -> dict[str, Any]:
    h = row["history"]
    i = int(row["mistake_step"])  # zero-based: the named agent speaks at that step in all but a few runs
    tid = _hex(source["repo"], source["revision"], source["path"], source["unit"], n=32)
    inside = 0 <= i < len(h)
    speaker = f"{h[i].get('name') or ''} {h[i]['role']}".lower() if inside else ""
    problem = "step not in run" if not inside else None
    if inside and row["mistake_agent"].lower() not in speaker:
        problem = "another agent speaks at that step"
    return {"trace_id": tid, "span_id": _hex(tid, "step", str(i), n=16) if inside else None, "step": i,
            "category": None, "impact": None, "reason": row["mistake_reason"], "evidence": None,
            "agent": row["mistake_agent"], "kind": "decisive_error", "problem": problem}  # fmt: skip


def build_labels(raw: Path, out: Path) -> dict[str, Any]:
    """Write every mark to ``out`` (JSONL). ``problem`` is set on marks that cannot be scored."""
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    trail, ww, ct, arx = SOURCES
    d = raw / trail.repo.replace("/", "__")
    for folder, marks in (("GAIA", "gaia"), ("SWE Bench", "swe_bench")):
        for p in sorted((d / folder).glob("*.json")):
            text = (d / f"processed_annotations_{marks}" / p.name).read_text()
            rows += [{"source": trail.repo, **x} for x in trail_labels(json.loads(p.read_text()), text)]
    d = raw / ww.repo.replace("/", "__")
    crafted: dict[str, tuple[str, dict[str, Any]]] = {}
    for p in sorted(d.glob("*.parquet")):
        for i, row in enumerate(pq.read_table(p).to_pylist()):
            src = {"repo": ww.repo, "revision": ww.revision, "path": p.name, "unit": str(i)}
            rows.append({"source": ww.repo, **ww_label(row, src)})
            if p.stem == "Hand-Crafted":
                crafted[row["question_ID"]] = (rows[-1]["trace_id"], ww_run(row))
    d = raw / ct.repo.replace("/", "__")
    if (d / codetrace.TABLE).exists():
        rows += [{"source": ct.repo, **x} for x in codetrace.labels(d, ct.revision)]
    d = raw / arx.repo.replace("/", "__")
    if (d / agentrx.TAU_MARKS).exists():
        rows += [{"source": arx.repo, **x} for x in agentrx.labels(d, arx.revision, crafted)]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.replace(tmp, out)
    return {"labels": dict(Counter(r["source"] for r in rows)), "runs": len({r["trace_id"] for r in rows}),
            "unusable": dict(Counter(r["problem"] for r in rows if r["problem"]))}  # fmt: skip
