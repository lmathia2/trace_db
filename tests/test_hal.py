"""HAL run archives: decryption, task units, call detection, round trip, redaction."""

from __future__ import annotations

import base64
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from trace_db.bench.sources import hal
from trace_db.otlp import attrs_index, from_any, iter_spans

SRC = {"repo": "agent-evals/hal_traces", "revision": "r", "path": "run_UPLOAD.zip", "unit": "0"}


def _rec(i: str, op: str, task: str, parent: str | None = None, out: Any = None) -> dict[str, Any]:
    return {
        "id": i,
        "op_name": f"weave:///e/p/op/{op}:abc",
        "parent_id": parent,
        "started_at": f"2025-05-01T00:00:0{i[-1]}Z",
        "ended_at": f"2025-05-01T00:00:0{i[-1]}Z",
        "attributes": {"weave_task_id": task},
        "inputs": {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
        "output": out,
        "exception": None,
    }


USAGE = {"usage": {"prompt_tokens": 100, "completion_tokens": 5,
                   "prompt_tokens_details": {"cached_tokens": 80},
                   "completion_tokens_details": {"reasoning_tokens": 3}}}  # fmt: skip


def _run() -> dict[str, Any]:
    return {
        "config": {"agent_name": "a", "benchmark_name": "b"},
        "results": {"successful_tasks": ["t1"], "failed_tasks": ["t2"]},
        "raw_eval_results": {"t1": {"score": 1}, "t2": {"score": 0}},
        "raw_logging_results": [
            _rec("1", "langchain.Llm.ChatOpenAI", "t1"),  # wrapper around the provider call below
            _rec("2", "openai.chat.completions.create", "t1", parent="1", out=USAGE),
            _rec("3", "litellm.completion", "t2", out=USAGE),
            _rec("4", "tool.run", "t2"),
            _rec("5", "litellm.completion", "t1", out=USAGE),
        ],
    }


def _chats(doc: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for _r, _c, s in iter_spans(doc):
        a = {k: from_any(v) for k, v in attrs_index(s.get("attributes")).items()}
        if a.get("gen_ai.operation.name") == "chat":
            out.append(a)
    return out


def test_units_calls_and_round_trip() -> None:
    units = hal.run_units(_run())
    assert [u["task_id"] for u in units] == ["t1", "t2"]
    assert [u["outcome"] for u in units] == ["success", "failure"]
    assert [li for li, _ in units[0]["calls"]] == [0, 1, 4]  # log order kept, indices recorded
    d1 = hal.unit_to_otlp(units[0], source=SRC)
    chats = _chats(d1)
    assert sorted(c["trace_db.op"] for c in chats) == ["litellm.completion", "openai.chat.completions.create"]
    c = chats[0]
    assert c["trace_db.input.provenance"] == "observed"
    assert c["gen_ai.usage.input_tokens"] == 100
    assert c["gen_ai.usage.cache_read_input_tokens"] == 80
    assert c["gen_ai.usage.reasoning_tokens"] == 3
    spans = {s["spanId"]: s for _r, _c, s in iter_spans(d1)}
    child = next(s for s in spans.values() if s["name"].startswith("chat") and s["parentSpanId"] in spans
                 and spans[s["parentSpanId"]]["name"] == "langchain.Llm.ChatOpenAI")  # fmt: skip
    assert child is not None  # Weave parent links become span parents
    for u in units:
        assert hal.otlp_to_unit(hal.unit_to_otlp(u, source=SRC)) == u
    assert len(_chats(hal.unit_to_otlp(units[1], source=SRC))) == 1  # the tool op is not a call


def test_trace_ids_deterministic() -> None:
    u = hal.run_units(_run())[0]
    assert hal.unit_to_otlp(u, source=SRC) == hal.unit_to_otlp(u, source=SRC)


def test_redact() -> None:
    raw = b'{"a": "key sk-abcdefghijklmnopqrstuvwx end", "b": "sk-short", "c": "task-abcdefghijklmnopqrstuvwx"}'
    out, n = hal.redact(raw)
    assert n == 1 and b"key sk-[REDACTED] end" in out and b"sk-short" in out
    assert b"task-abcdefghijklmnopqrstuvwx" in out  # inside a word: not a key
    json.loads(out)


def test_decrypt_archive(tmp_path: Path) -> None:
    pytest.importorskip("cryptography")
    salt = b"0123456789abcdef"
    token = hal._fernet(salt).encrypt(json.dumps(_run()).encode())
    env = {"encrypted_data": base64.b64encode(token).decode(), "salt": base64.b64encode(salt).decode()}
    z = tmp_path / "run_UPLOAD.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("run_UPLOAD.json.encrypted", json.dumps(env))
    name, raw = hal.read_archive(z)
    assert name == "run_UPLOAD.json.encrypted" and json.loads(raw) == _run()
