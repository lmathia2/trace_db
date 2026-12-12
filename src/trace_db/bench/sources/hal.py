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
import hmac
import json
import mmap
import re
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

HAL_PASSWORD = b"hal1234"  # published by HAL for researchers; see module docstring
PBKDF2_ITERATIONS = 480_000


def _key(salt: bytes) -> bytes:
    """32 bytes: HMAC-SHA256 signing key, then AES-128 key (the Fernet spec's layout)."""
    return hashlib.pbkdf2_hmac("sha256", HAL_PASSWORD, salt, PBKDF2_ITERATIONS, 32)


CHUNK = 12 << 20  # a multiple of 4 (base64) and of 16 (AES blocks)
_VALUE = re.compile(rb'"(encrypted_data|salt)"\s*:\s*"')


def _envelope(z: zipfile.ZipFile, name: str) -> Iterator[tuple[str, bytes]]:
    """(field, base64 chunk) pairs of the two-field JSON envelope, read as a stream."""
    with z.open(name) as fh:
        buf, field = b"", None
        while True:
            more = fh.read(CHUNK)
            buf += more
            while True:
                if field is None:
                    m = _VALUE.search(buf)
                    if m is None:
                        break
                    field, buf = m.group(1).decode(), buf[m.end() :]
                end = buf.find(b'"')
                if end < 0:
                    yield field, buf
                    buf = b""
                    break
                yield field, buf[:end]
                field, buf = None, buf[end + 1 :]
            if not more:
                return


def _b64(chunks: Iterable[bytes], altchars: bytes | None = None) -> Iterator[bytes]:
    buf = b""
    for c in chunks:
        buf += c
        n = len(buf) // 4 * 4
        yield base64.b64decode(buf[:n], altchars, validate=True)
        buf = buf[n:]
    if buf:
        raise ValueError("truncated base64")


def decrypt_stream(path: Path) -> Iterator[bytes]:
    """Plaintext chunks of one HAL ``_UPLOAD.zip``. The signature is checked after the last chunk:
    a consumer must not use the text before the iterator ends without an error."""
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".encrypted")]
        if len(names) != 1:
            raise ValueError(f"{path.name}: expected one .encrypted entry, got {len(names)}")
        # the salt may follow the data, so it needs its own pass
        key = _key(base64.b64decode(b"".join(c for f, c in _envelope(z, names[0]) if f == "salt")))
        token = _b64(_b64(c for f, c in _envelope(z, names[0]) if f == "encrypted_data"), b"-_")
        mac = hmac.new(key[:16], digestmod="sha256")
        dec, buf, held = None, b"", b""
        for c in token:
            buf += c
            if dec is None:
                if len(buf) < 25:
                    continue
                if buf[0] != 0x80:
                    raise ValueError("not a Fernet token")
                mac.update(buf[:25])  # version, timestamp, IV
                dec = Cipher(algorithms.AES(key[16:]), modes.CBC(buf[9:25])).decryptor()
                buf = buf[25:]
            n = max(0, len(buf) - 32) // 16 * 16  # the last 32 bytes are the signature
            mac.update(buf[:n])
            out = held + dec.update(buf[:n])
            out, held = out[:-16], out[-16:]  # the last block carries the padding
            buf = buf[n:]
            if out:
                yield out
        if dec is None or len(buf) != 32 or not hmac.compare_digest(mac.digest(), buf) or len(held) != 16:
            raise ValueError(f"{path.name}: bad signature")
        if not 1 <= held[-1] <= 16 or held[-held[-1] :] != held[-1:] * held[-1]:
            raise ValueError(f"{path.name}: bad padding")
        yield held[: -held[-1]]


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


_TOKEN_CHARS = rb"A-Za-z0-9_\-"
_LAST_BREAK = re.compile(rb"[^" + _TOKEN_CHARS + rb"](?=[" + _TOKEN_CHARS + rb"]*\Z)")


def redact_stream(chunks: Iterable[bytes], out: Any) -> int:
    """``redact`` over a stream, written to ``out``: cuts only where no key can span the cut."""
    n, buf = 0, b""
    for c in chunks:
        buf += c
        tail = len(buf) - 4096  # look for the cut near the end first
        m = _LAST_BREAK.search(buf, max(0, tail)) or _LAST_BREAK.search(buf)
        if m is None:
            continue
        done, k = redact(buf[: m.end()])
        out.write(done)
        n, buf = n + k, buf[m.end() :]
    done, k = redact(buf)
    out.write(done)
    return n + k


# --- JSON spans ------------------------------------------------------------------------------

# Possessive repeats: no backtracking state, so a 100 MB string costs no extra memory.
_STR = rb'"[^"\\]*+(?:\\.[^"\\]*+)*+"'
_STRING = re.compile(_STR, re.S)
_NEST = re.compile(_STR + rb"|[{}\[\]]", re.S)
_SCALAR = re.compile(rb"[^\s,\]}]+")
_WS = re.compile(rb"\s*")


def _skip(b: Any, i: int) -> int:
    m = _WS.match(b, i)
    assert m is not None
    return m.end()


def _value_end(b: Any, i: int) -> int:
    """End offset of the JSON value starting at ``i``."""
    c = b[i : i + 1]
    if c in (b"{", b"["):
        depth = 0
        for m in _NEST.finditer(b, i):
            t = b[m.start()]
            if t in b"{[":
                depth += 1
            elif t in b"}]":
                depth -= 1
                if depth == 0:
                    return m.end()
        raise ValueError("unterminated JSON value")
    v = (_STRING if c == b'"' else _SCALAR).match(b, i)
    if v is None:
        raise ValueError(f"bad JSON at byte {i}")
    return v.end()


def _items(b: Any, i: int) -> Iterator[tuple[int, int]]:
    """Spans of the elements of the array at ``i``, or of its keys and values for an object."""
    close = b"]" if b[i : i + 1] == b"[" else b"}"
    i = _skip(b, i + 1)
    while b[i : i + 1] != close:
        end = _value_end(b, i)
        yield i, end
        i = _skip(b, end)
        if b[i : i + 1] in (b",", b":"):
            i = _skip(b, i + 1)
        elif b[i : i + 1] != close:
            raise ValueError(f"bad JSON at byte {i}")


def archive_units(path: Path, scratch: Path) -> Iterator[tuple[dict[str, Any], int]]:
    """(unit, redactions in the run) for one archive, holding one task in memory at a time.

    The decrypted, redacted text goes to ``scratch`` (removed at once; the mapping keeps it
    readable), so memory follows the largest task, not the run: runs reach 10 GB."""
    with open(scratch, "w+b") as fh:
        try:
            nred = redact_stream(decrypt_stream(path), fh)
            fh.flush()
            text = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        finally:
            scratch.unlink()
        with text:
            start = _skip(text, 0)
            if text[start : start + 1] != b"{":
                raise ValueError(f"{path.name}: the run is not a JSON object")
            spans = iter(_items(text, start))
            doc: dict[str, Any] = {}
            logs: list[tuple[int, int]] | None = None
            for (a, b), (c, d) in zip(spans, spans, strict=True):
                k = json.loads(text[a:b])
                if k == "raw_logging_results" and text[c : c + 1] == b"[":
                    logs = list(_items(text, c))
                    doc[k] = []
                else:
                    doc[k] = json.loads(text[c:d])
            if logs is None:
                for u in run_units(doc):
                    yield u, nred
                return
            by_task: dict[str, list[int]] = {}
            for i, (a, b) in enumerate(logs):
                by_task.setdefault(_task_of(json.loads(text[a:b])), []).append(i)
            for t in sorted(by_task):
                calls = [[i, json.loads(text[slice(*logs[i])])] for i in by_task[t]]
                yield _unit(doc, t, calls), nred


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
    by_task: dict[str, list[list[Any]]] = {}
    for i, rec in enumerate(doc.get("raw_logging_results") or []):
        by_task.setdefault(_task_of(rec), []).append([i, rec])
    return [_unit(doc, t, by_task[t]) for t in sorted(by_task)]


def _task_of(rec: Any) -> str:
    r = rec if isinstance(rec, dict) else {}
    attrs = r.get("attributes")
    attrs = attrs if isinstance(attrs, dict) else {}
    return str(attrs.get("weave_task_id") or r.get("weave_task_id") or "")


def _unit(doc: dict[str, Any], task: str, calls: list[list[Any]]) -> dict[str, Any]:
    evals = doc.get("raw_eval_results") or {}
    results = doc.get("results") or {}
    ok, bad = set(results.get("successful_tasks") or []), set(results.get("failed_tasks") or [])
    return {
        "run": {k: v for k, v in doc.items() if k not in ("raw_logging_results", "raw_eval_results")},
        "task_id": task,
        "eval": evals.get(task) if isinstance(evals, dict) else None,
        "outcome": "success" if task in ok else "failure" if task in bad else "unknown",
        "calls": calls,
    }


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
