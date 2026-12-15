"""Action table (X0005): normal form, recorded outcomes per harness, ATIF parsing, and SQL answers equal to the
plain-Python checker on synthetic runs."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from trace_db.bench import actions as A


def test_normalize_replaces_volatile_parts() -> None:
    s = "cat /app/src/x_1.py && sleep 30 && git show 3f2a9c1d && echo 2026-12-14T10:00:00Z 7d0c2a6e-1b2c-4d5e-8f90-123456789abc"  # noqa: E501
    n = A.normalize(s)
    assert "/app" not in n and "30" not in n and "3f2a9c1d" not in n and "2026" not in n and "7d0c" not in n
    assert n == "cat <PATH> && sleep <N> && git show <HASH> && echo <TS> <ID>"
    assert A.normalize("ls   src/a.py\n\nfoo") == "ls <PATH> foo"


def test_normal_args_drops_cosmetic_fields_and_numbers() -> None:
    a = A.normal_args({"command": "ls /tmp/a", "description": "list", "timeout": 30})
    b = A.normal_args({"command": "ls /tmp/b", "description": "other", "timeout": 60})
    assert a == b == '{"command":"ls <PATH>"}'
    assert A.fp(a) == A.fp(b)
    assert A.normal_args('{"x": 1}') == '{"x":"<N>"}'


@pytest.mark.parametrize(
    ("harness", "extra", "content", "code", "failed"),
    [
        ("claude-code", {"tool_result_is_error": True}, "boom", None, True),
        ("claude-code", {"tool_result_is_error": False}, "ok", None, False),
        ("copilot-cli", {"shellExecution": {"exitCode": 2}, "success": True}, "x", 2, True),
        ("deepseek-harness", {"status": "completed"}, "x", None, False),
        ("fx", {"status": "failure"}, "x", None, True),
        ("codex", None, "Chunk ID: 1\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\nhi", 0, False),
        ("codex", None, "Chunk ID: 1\nWall time: 0.1 seconds\nProcess exited with code 1\nOutput:\n", 1, True),
        ("hermes", None, '{"output": "x", "exit_code": 127, "error": null}', 127, True),
        ("mini-swe-agent", None, '{\n  "returncode": 0,\n  "output": "x"\n}', 0, False),
        ("mistral-vibe", None, '{"stdout":"","stderr":"","output":"","truncated":false}', None, None),
        ("reasonix", None, "error: command exited: exit status 2\n...", 2, True),
        ("reasonix", None, "plain output", None, None),
        ("zcode", {"success": True}, "fine", None, None),
        ("zcode", {"success": True}, "Exit code 1\nTraceback", 1, True),
        ("grok-build", None, "exit: 0\nok", 0, False),
        ("kimi-code", None, "x\nCommand failed with exit code: 3.", 3, True),
        ("opencode", None, "Error: nothing recorded", None, None),
        ("cline", None, '[{"query": "q", "result": "", "success": false}]', None, True),
    ],
)
def test_outcome_as_recorded(
    harness: str, extra: dict[str, object] | None, content: str, code: int | None, failed: bool | None
) -> None:  # noqa: E501
    got = A.outcome(harness, extra, content)
    assert got[:2] == (code, failed)


def test_atif_pairs_by_call_id_then_by_order() -> None:
    steps: list[tuple[int | None, dict[str, Any]]] = [
        (1, {"tool_calls": [{"tool_call_id": "a", "function_name": "bash", "arguments": {"command": "ls /x"}},
                            {"tool_call_id": "b", "function_name": "read", "arguments": {"path": "/y"}}],
             "observation": {"results": [{"source_call_id": "b", "content": "yy", "extra": {"is_error": True}},
                                         {"source_call_id": "a", "content": "xx", "extra": {"is_error": False}}]}}),
        (2, {"message": "thinking only"}),
        (3, {"tool_calls": [{"tool_call_id": None, "function_name": "bash", "arguments": {"command": "ls /z"}}],
             "observation": {"results": [{"content": '{"returncode": 1, "output": ""}'}]}}),
        (4, {"tool_calls": [{"tool_call_id": "c", "function_name": "bash", "arguments": "not json"}]}),
    ]  # fmt: skip
    acts = list(A.atif_actions("t", "oh-my-pi", steps))
    assert [a.pos for a in acts] == [0, 1, 2, 3]
    assert [a.step for a in acts] == [1, 1, 3, 4]
    assert [a.failed for a in acts] == [False, True, None, None]  # oh-my-pi records no exit code in JSON
    assert acts[0].args_nfp == acts[2].args_nfp and acts[0].args_fp != acts[2].args_fp
    assert acts[3].res_fp is None and acts[3].how == "no_result" and not acts[3].parsed
    m = list(A.atif_actions("t", "mini-swe-agent", steps[2:3]))
    assert m[0].exit_code == 1 and m[0].failed is True


def test_magentic_and_openinference() -> None:
    m = list(A.magentic_actions("t", [(0, "message user", {"content": "q"}), (1, "message websurfer", {"content": "a 1"}),
                                      (2, "message websurfer", {"content": "a 2"})]))  # fmt: skip
    assert [a.tool for a in m] == ["websurfer", "websurfer"] and m[0].args_nfp == m[1].args_nfp
    assert all(a.failed is None for a in m)
    o = list(A.openinference_actions("t", [
        (0, "chat x", 0, {"span_attributes": {"openinference.span.kind": "LLM"}}),
        (1, "Step 1", 2, {"span_attributes": {"openinference.span.kind": "CHAIN", "output.value": "x"}}),
        (2, "VisitTool", 1, {"span_attributes": {"openinference.span.kind": "TOOL", "input.value": '{"u": 1}'}}),
    ]))  # fmt: skip
    assert [(a.tool, a.failed) for a in o] == [("Step", True), ("VisitTool", False)]


def _synthetic(root: Path, labels: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = random.Random(1)
    runs, rows, verdicts = [], [], []
    no = 0
    for task in ("t1", "t2"):
        for h in ("h1", "h2"):
            for att in range(4):
                no += 1
                tid = f"{task}{h}{att}"
                runs.append({"run_no": no, "trace_id": tid, "harness": h, "model": "m", "effort": "low",
                             "benchmark": "b", "task": task, "attempt": str(att)})  # fmt: skip
                v = "fail" if att % 2 else "pass"
                verdicts.append({"trace_id": tid, "verdict": v})
                n = rng.randint(0, 12)
                for p in range(n):
                    k = rng.randint(0, 3) if v == "pass" else rng.randint(0, 5)
                    rows.append({"run_no": no, "pos": p, "step": p, "tool": rng.choice(["bash", "read"]),
                                 "args_fp": k * 10 + rng.randint(0, 1), "args_nfp": k,
                                 "args_norm": f'{{"command":"cd <PATH> && cmd{k} <PATH>"}}',
                                 "failed": rng.choice([True, False, None])})  # fmt: skip
    root.mkdir()
    pq.write_table(pa.Table.from_pylist(runs), root / "runs.parquet")
    pq.write_table(pa.Table.from_pylist(rows), root / "actions.parquet", row_group_size=7)
    labels.mkdir()
    (labels / "outcomes-leaderboard.jsonl").write_text("".join(json.dumps(v) + "\n" for v in verdicts))


@pytest.mark.engines
def test_sql_matches_plain_python(tmp_path: Path) -> None:
    pytest.importorskip("duckdb")
    from trace_db.bench.actions_check import Checker
    from trace_db.bench.actions_queries import Actions, bytes_for

    root, labels = tmp_path / "a", tmp_path / "l"
    _synthetic(root, labels)
    q = Actions(root, labels, mem_gb=1, threads=1)
    c = Checker(root, labels, set(range(1, 17)))
    for arm in ("exact", "normalized"):
        for a in range(1, 17):
            assert q.loops(a, arm) == c.loops(a, arm)
            assert q.last_failure(a, arm) == c.last_failure(a, arm)
            for b in range(a + 1, 17):
                assert q.first_divergence(a, b, arm) == c.first_divergence(a, b, arm)
        for t in ("t1", "t2"):
            assert q.failed_only("b", t, arm) == c.failed_only("b", t, arm)
        sig = q.signals(arm)
        assert sig and all(r["verdict"] in ("pass", "fail") for r in sig)
        div = q.divergences(arm)
        for a, b, _va, _vb, pos, _la, _lb in div:
            assert pos == c.first_divergence(a, b, arm)["pos"]
    for probe in ("tool", "coarse"):
        assert len(q.signals(probe)) == len(q.signals("exact"))
        assert len(q.divergences(probe)) == len(q.divergences("exact"))
    assert q.failed_only_counts("normalized", True)["groups_with_both"] == 4
    full = bytes_for(root / "actions.parquet", "run_no", [1, 16], ("run_no",), span=True)
    one = bytes_for(root / "actions.parquet", "run_no", [3], ("run_no",))
    assert 0 < one < full
    q.close()
