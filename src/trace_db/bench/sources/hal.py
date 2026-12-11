"""HAL (Holistic Agent Leaderboard) trace archives -> JSON run documents.

Source: https://huggingface.co/datasets/agent-evals/hal_traces. Each ``<run>_UPLOAD.zip``
holds ``<run>_UPLOAD.json.encrypted``: ``{"encrypted_data": b64(Fernet token), "salt": b64}``.
The encryption keeps benchmark answers out of web crawls (contamination), not access
control: the key is PBKDF2-HMAC-SHA256(password, salt, 480000 iterations) with the password
published in HAL's harness (``hal/utils/decrypt.py``, princeton-pli/hal-harness@16bb03e).
Reimplemented here from that description; decrypted runs stay local and are never
republished. Needs the ``hal`` extra (``cryptography``).
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

HAL_PASSWORD = b"hal1234"  # published by HAL for researchers; see module docstring
PBKDF2_ITERATIONS = 480_000


def _fernet(salt: bytes) -> Any:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

    kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=PBKDF2_ITERATIONS)
    return Fernet(base64.urlsafe_b64encode(kdf.derive(HAL_PASSWORD)))


def decrypt_bytes(envelope: dict[str, str]) -> bytes:
    salt = base64.b64decode(envelope["salt"])
    token = base64.b64decode(envelope["encrypted_data"])
    out: bytes = _fernet(salt).decrypt(token)
    return out


def read_archive(path: Path) -> tuple[str, bytes]:
    """(inner file name, decrypted bytes) for one HAL ``_UPLOAD.zip``."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".encrypted")]
        if len(names) != 1:
            raise ValueError(f"{path.name}: expected one .encrypted entry, got {len(names)}")
        envelope = json.loads(z.read(names[0]))
    return names[0], decrypt_bytes(envelope)


# --- secrets ---------------------------------------------------------------------------------

# Whole tokens only: a key never continues a word ("task-...", "disk-..." are not keys).
KEYLIKE = re.compile(
    rb"(?<![A-Za-z0-9_\-])(sk-ant-[A-Za-z0-9_\-]{16,}|sk-[A-Za-z0-9_\-]{16,}|AIza[0-9A-Za-z_\-]{30,}|hf_[A-Za-z0-9]{30,})"
)


def redact(raw: bytes) -> tuple[bytes, int]:
    """Replace API-key-shaped strings (a prefix kept) before parsing; (bytes, replacements)."""
    n = 0

    def sub(m: re.Match[bytes]) -> bytes:
        nonlocal n
        n += 1
        return m.group(0)[:3] + b"[REDACTED]"

    return KEYLIKE.sub(sub, raw), n


# --- run document -> units -------------------------------------------------------------------

PROVIDER_OPS = (
    "litellm.completion", "litellm.acompletion", "chat.completions.create", "responses.create",
    "Messages.create", "messages.create", "generate_content", "converse",
)  # fmt: skip
WRAPPER_LLM_OPS = ("langchain.Llm.", "langchain.ChatModel.")


def _op(rec: dict[str, Any]) -> str:
    """'weave:///ent/proj/op/litellm.completion:abc' -> 'litellm.completion'."""
    return str(rec.get("op_name") or "").rsplit("/", 1)[-1].split(":", 1)[0]


def is_llm_op(op: str) -> bool:
    return any(op.endswith(p) or f".{p}" in op for p in PROVIDER_OPS) or op.startswith(WRAPPER_LLM_OPS)


def run_units(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """One unit per task: {"run": header, "task_id", "eval", "outcome", "calls": [[log_index, record]]}.

    The header is the run document without its two per-task maps (identical in every unit of a
    run); the run is rebuilt from its units by merging calls on log_index and evals by task."""
    logs = doc.get("raw_logging_results") or []
    evals = doc.get("raw_eval_results") or {}
    header = {k: v for k, v in doc.items() if k not in ("raw_logging_results", "raw_eval_results")}
    results = doc.get("results") or {}
    ok = set(results.get("successful_tasks") or [])
    bad = set(results.get("failed_tasks") or [])
    by_task: dict[str, list[list[Any]]] = {}
    for i, rec in enumerate(logs):
        r = rec if isinstance(rec, dict) else {}
        attrs = r.get("attributes")
        attrs = attrs if isinstance(attrs, dict) else {}
        t = str(attrs.get("weave_task_id") or r.get("weave_task_id") or "")
        by_task.setdefault(t, []).append([i, rec])
    units = []
    for t in sorted(by_task):
        outcome = "success" if t in ok else "failure" if t in bad else "unknown"
        u = {"run": header, "task_id": t, "eval": evals.get(t) if isinstance(evals, dict) else None,
             "outcome": outcome, "calls": by_task[t]}  # fmt: skip
        units.append(u)
    return units


# --- unit -> OTLP ----------------------------------------------------------------------------

SCOPE = {"name": "trace_db.hal.import"}
INTERNAL, CLIENT = 1, 3
USAGE_MAP = {
    "prompt_tokens": "gen_ai.usage.input_tokens",
    "input_tokens": "gen_ai.usage.input_tokens",
    "completion_tokens": "gen_ai.usage.output_tokens",
    "output_tokens": "gen_ai.usage.output_tokens",
    "cache_read_input_tokens": "gen_ai.usage.cache_read_input_tokens",
    "cache_creation_input_tokens": "gen_ai.usage.cache_creation_input_tokens",
}


def _hex(*parts: str, n: int) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:n]


def _dumps(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def usage(v: Any, depth: int = 0) -> dict[str, int]:
    """Observed token usage from a logged call output (OpenAI, LiteLLM, Anthropic, LangChain)."""
    if depth > 4:
        return {}
    if isinstance(v, list):
        for x in v[:4]:
            u = usage(x, depth + 1)
            if u:
                return u
        return {}
    if not isinstance(v, dict):
        return {}
    out = {a: v[k] for k, a in USAGE_MAP.items() if _int(v.get(k))}
    if "gen_ai.usage.input_tokens" in out:
        ptd, ctd = v.get("prompt_tokens_details"), v.get("completion_tokens_details")
        if isinstance(ptd, dict) and _int(ptd.get("cached_tokens")):
            out.setdefault("gen_ai.usage.cache_read_input_tokens", ptd["cached_tokens"])
        if isinstance(ctd, dict) and _int(ctd.get("reasoning_tokens")):
            out["gen_ai.usage.reasoning_tokens"] = ctd["reasoning_tokens"]
        return out
    for k in ("usage", "usage_metadata", "token_usage", "llm_output", "response_metadata", "generations", "message"):
        u = usage(v.get(k), depth + 1)
        if u:
            return u
    return {}


def _model(rec: dict[str, Any]) -> str:
    for d in (rec.get("inputs"), rec.get("output")):
        if isinstance(d, dict) and isinstance(d.get("model"), str):
            return str(d["model"])
    return ""


def _n_messages(rec: dict[str, Any]) -> int | None:
    inp = rec.get("inputs")
    if isinstance(inp, dict) and isinstance(inp.get("messages"), list):
        return len(inp["messages"])
    return None


def unit_to_otlp(unit: dict[str, Any], *, source: dict[str, str], redactions: int = 0) -> dict[str, Any]:
    """One HAL task unit -> OTLP doc. Every Weave record is one span holding the record verbatim;
    LLM calls with no LLM call beneath them are ``chat`` spans whose input was logged in full
    (``trace_db.input.provenance = "observed"``); start/end times are the logged ones."""
    from trace_db.otlp import attrs_from_mapping, canonicalize, iso_to_unix_nano

    def ns(v: Any) -> int | None:
        try:
            return iso_to_unix_nano(v) if isinstance(v, str) else None
        except ValueError:
            return None

    trace_id = _hex(source["repo"], source["revision"], source["path"], unit["task_id"], n=32)
    root_id = _hex(trace_id, "root", n=16)
    calls = unit["calls"]
    sid = {}
    for li, rec in calls:
        wid = rec.get("id") if isinstance(rec, dict) else None
        if isinstance(wid, str):
            sid[wid] = _hex(trace_id, "rec", str(li), n=16)
    ops = [_op(r) if isinstance(r, dict) else "" for _li, r in calls]
    llm_ids = {r.get("id") for (_li, r), op in zip(calls, ops, strict=True) if isinstance(r, dict) and is_llm_op(op)}
    has_llm_child = {r.get("parent_id") for _li, r in calls if isinstance(r, dict) and r.get("id") in llm_ids}
    starts = [ns(r.get("started_at")) if isinstance(r, dict) else None for _li, r in calls]
    ends = [ns(r.get("ended_at")) if isinstance(r, dict) else None for _li, r in calls]
    known = [t for t in starts + ends if t]
    t0, t1 = (min(known), max(known)) if known else (0, 0)
    spans: list[dict[str, Any]] = []
    n_chat = 0
    for k, ((li, rec), op) in enumerate(zip(calls, ops, strict=True)):
        r = rec if isinstance(rec, dict) else {}
        a: dict[str, Any] = {"trace_db.step": k, "trace_db.log_index": li, "trace_db.record": _dumps(rec),
                             "trace_db.op": op}  # fmt: skip
        st, en = starts[k], ends[k]
        a["trace_db.time.start"] = "observed" if st else "unknown"
        a["trace_db.time.end"] = "observed" if en else "unknown"
        chat = r.get("id") in llm_ids and r.get("id") not in has_llm_child
        if chat:
            n_chat += 1
            model = _model(r)
            a.update({"gen_ai.operation.name": "chat", "gen_ai.request.model": model,
                      "trace_db.input.provenance": "observed", "trace_db.harness": "hal",
                      **usage(r.get("output"))})  # fmt: skip
            nm = _n_messages(r)
            if nm is not None:
                a["trace_db.input.messages"] = nm
        parent = sid.get(str(r.get("parent_id")), root_id) if r.get("parent_id") else root_id
        err = r.get("exception")
        spans.append(
            {
                "traceId": trace_id,
                "spanId": sid.get(str(r.get("id")), _hex(trace_id, "rec", str(li), n=16)),
                "parentSpanId": parent,
                "name": f"chat {a['gen_ai.request.model']}".strip() if chat else op or "record",
                "kind": CLIENT if chat else INTERNAL,
                "startTimeUnixNano": str(st or en or t0),
                "endTimeUnixNano": str(en or st or t0),
                "attributes": attrs_from_mapping(a),
                "status": {"code": 2, "message": str(err)[:200]} if err else {"code": 0, "message": ""},
            }
        )
    shell = {k: v for k, v in unit.items() if k != "calls"}
    ra = {
        "trace_db.harness": "hal",
        "trace_db.task_id": unit["task_id"],
        "trace_db.outcome": unit["outcome"],
        "trace_db.outcome.provenance": "observed" if unit["outcome"] != "unknown" else "unknown",
        "trace_db.steps": len(calls),
        "trace_db.model_calls": n_chat,
        "trace_db.redacted_secrets": redactions,
        "trace_db.record": _dumps(shell),
    }
    root = {
        "traceId": trace_id,
        "spanId": root_id,
        "parentSpanId": "",
        "name": "trajectory",
        "kind": INTERNAL,
        "startTimeUnixNano": str(t0),
        "endTimeUnixNano": str(t1),
        "attributes": attrs_from_mapping(ra),
        "status": {"code": 0, "message": ""},
    }
    resource = attrs_from_mapping(
        {
            "trace_db.source.repo": source["repo"],
            "trace_db.source.revision": source["revision"],
            "trace_db.source.path": source["path"],
            "trace_db.source.unit": int(source.get("unit", 0)),
            "trace_db.source.format": "hal",
        }
    )
    return canonicalize(
        {
            "resourceSpans": [
                {"resource": {"attributes": resource}, "scopeSpans": [{"scope": SCOPE, "spans": [root, *spans]}]}
            ]
        }
    )


def otlp_to_unit(doc: dict[str, Any]) -> dict[str, Any]:
    """Inverse of ``unit_to_otlp``."""
    from trace_db.otlp import attrs_index, from_any, iter_spans

    steps: dict[int, list[Any]] = {}
    shell: dict[str, Any] = {}
    for _r, _sc, s in iter_spans(doc):
        a = {k: from_any(v) for k, v in attrs_index(s.get("attributes")).items()}
        if "trace_db.step" in a:
            steps[int(a["trace_db.step"])] = [int(a["trace_db.log_index"]), json.loads(a["trace_db.record"])]
        elif s.get("name") == "trajectory":
            shell = json.loads(a["trace_db.record"])
    return {**shell, "calls": [steps[i] for i in range(len(steps))]}
