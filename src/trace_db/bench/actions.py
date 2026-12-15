"""One short row per action, for comparing runs (plan E13, experiment X0005).

An *action* is one tool call of an agent, with its result. Each row holds the run, the position of the action in
the run, the step (span) it came from, the tool, the arguments in a normal form, fingerprints of the arguments and of
the result (exact and normalized), and whether the action failed *as recorded*: an exit code or an error field that
the harness wrote. Nothing is inferred from absence: when a format records nothing, ``failed`` is null.

Parsers per recording format:

- ``atif``: Harness Leaderboard trajectories (ATIF steps with ``tool_calls`` and ``observation.results``). The
  harnesses write the outcome of a call in different places, so ``outcome`` has one rule per harness.
- ``openinference``: TRAIL (tool spans; failed when the span status is ERROR, ok when OK).
- ``magentic``: Who&When and AgentRx (Magentic-One messages; one action per agent message; no outcome recorded).

Pass/fail verdicts are never read here; they stay in ``data/labels`` and are joined at query time.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from typing import Any

# --------------------------------------------------------------------------- normal form

_SUBS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<ID>"),
    (re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?"), "<TS>"),
    (re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,64}\b"), "<HASH>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<N>"),
    (re.compile(r"(?:https?://)[^\s\"'<>]+"), "<URL>"),
    (re.compile(r"(?:~|\.{1,2})?(?:/[\w.@+\-]+)+/?|\b[\w.\-]+(?:/[\w.\-]+)+/?"), "<PATH>"),
    (re.compile(r"(?<![\w.<])-?\d+(?:\.\d+)?(?![\w.>])"), "<N>"),
    (re.compile(r"\s+"), " "),
]
# Argument fields that describe a call rather than make it: dropped from the normal form only.
COSMETIC = frozenset({"description", "timeout", "timeout_ms", "explanation", "thought", "reasoning", "summary",
                      "is_background", "run_in_background", "yield_time_ms", "max_output_tokens"})  # fmt: skip
SHOW = 160  # characters of the normal form kept in the table, for reading; the fingerprint covers all of it


def normalize(text: str) -> str:
    """Paths, numbers, ids, hashes, timestamps and URLs replaced by placeholders; whitespace collapsed."""
    for pat, rep in _SUBS:
        text = pat.sub(rep, text)
    return text.strip()


def _norm_value(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _norm_value(x) for k, x in v.items() if k not in COSMETIC}
    if isinstance(v, list):
        return [_norm_value(x) for x in v]
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return "<N>"
    return normalize(str(v))


def canonical(v: Any) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def fp(text: str) -> int:
    """A signed 64-bit fingerprint (BLAKE2b), stable across runs and machines."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "big",
                          signed=True)  # fmt: skip


def normal_args(args: Any) -> str:
    if isinstance(args, str):  # arguments recorded as a JSON string, or as plain text
        try:
            args = json.loads(args)
        except ValueError:
            return normalize(args)
    return canonical(_norm_value(args))


# --------------------------------------------------------------------------- recorded outcome

_EXIT = {
    # harness -> (pattern, where): where is "head" (first 400 chars), "tail" (last 400) or "any"
    "codex": [(re.compile(r"(?m)^Process exited with code (-?\d+)$"), "head"),
              (re.compile(r"(?m)^Exit code: (-?\d+)$"), "head")],
    "copilot-cli": [(re.compile(r"<(?:shellId: \d+ )?(?:exited|completed) with exit code (-?\d+)>"), "any")],
    "cline": [(re.compile(r"\[?Command exited with code (-?\d+)\]?"), "any")],
    "grok-build": [(re.compile(r"\Aexit: (-?\d+)$", re.M), "head")],
    "qwen-code": [(re.compile(r"(?m)^Exit Code: (-?\d+)$"), "tail")],
    "reasonix": [(re.compile(r"\Aerror: command exited: exit status (-?\d+)"), "head")],
    "kimi-code": [(re.compile(r"failed with exit code: (-?\d+)\.\s*\Z"), "tail"),
                  (re.compile(r"(?m)^Process exited with code (-?\d+)$"), "head")],
    "oh-my-pi": [(re.compile(r"\(no output, exit code (-?\d+)\)"), "any"),
                 (re.compile(r"Command exited with code (-?\d+)\)?\s*\Z"), "tail")],
    "pi": [(re.compile(r"Command exited with code (-?\d+)\)?\s*\Z"), "tail")],
    "openclaw": [(re.compile(r"\(Command exited with code (-?\d+)\)\s*\Z"), "tail")],
    "openhands-sdk": [(re.compile(r"(?:completed|finished) with exit code (-?\d+)[.\]]"), "tail")],
    "zcode": [(re.compile(r"\AExit code (-?\d+)"), "head")],
    "antigravity": [(re.compile(r"(?m)^Command exited with code (-?\d+)\.?$"), "any")],
}  # fmt: skip
# The harness's own error messages at the start of a result: recorded, not inferred.
_ERR_HEAD = {
    "grok-build": ("Failed to parse arguments for ",),
    "kimi-code": ("Invalid args for tool ",),
    "deepseek-harness": ("Error: invalid arguments",),
    "reasonix": ("error: ",),
}
_OK_HEAD = {"kimi-code": ("Command executed successfully.",)}
_JSON = {"hermes", "mini-swe-agent", "mistral-vibe", "fx", "cline"}


def _region(text: str, where: str) -> str:
    return text[:400] if where == "head" else text[-400:] if where == "tail" else text


def _json_outcome(d: Any) -> tuple[int | None, list[bool]]:
    """Exit code and error flags from a result that is JSON (hermes, mini-swe-agent, mistral-vibe, fx, cline)."""
    code: int | None = None
    flags: list[bool] = []
    items = d if isinstance(d, list) else [d]
    for x in items:
        if not isinstance(x, dict):
            continue
        for k in ("exit_code", "returncode", "exitCode"):
            if isinstance(x.get(k), int) and not isinstance(x.get(k), bool):
                code = x[k] if code in (None, 0) else code
        if isinstance(x.get("success"), bool):
            flags.append(not x["success"])
        if "error" in x and x["error"] not in (None, "", False):
            flags.append(True)
        if x.get("status") in ("error", "failed", "failure", "timeout"):
            flags.append(True)
        elif x.get("status") in ("success", "ok", "completed"):
            flags.append(False)
    return code, flags


def outcome(harness: str, extra: dict[str, Any] | None, content: Any) -> tuple[int | None, bool | None, str]:
    """(exit code, failed, how) of one tool result as the harness recorded it; failed is None if nothing is recorded."""
    e = extra or {}
    code: int | None = None
    flags: list[bool] = []
    how: list[str] = []
    # fields the harness put next to the result
    for k in ("is_error", "tool_result_is_error", "error"):
        if isinstance(e.get(k), bool):
            flags.append(e[k])
            how.append("field")
        elif k == "error" and isinstance(e.get(k), (str, dict)) and e.get(k):
            flags.append(True)
            how.append("field")
    meta = e.get("tool_result_metadata")
    if isinstance(meta, dict) and isinstance(meta.get("is_error"), bool) and "tool_result_is_error" not in e:
        flags.append(meta["is_error"])
        how.append("field")
    if isinstance(e.get("success"), bool) and harness != "zcode":  # zcode writes success=true for every call
        flags.append(not e["success"])
        how.append("field")
    st = e.get("status")
    if isinstance(st, str):
        s = st.lower()
        if s in ("error", "failed", "failure", "invalid"):
            flags.append(True)
            how.append("field")
        elif s in ("done", "success", "completed"):
            flags.append(False)
            how.append("field")
    if e.get("result_type") == "tool_failed":
        flags.append(True)
        how.append("field")
    sh = e.get("shellExecution")
    if isinstance(sh, dict) and isinstance(sh.get("exitCode"), int):
        code = sh["exitCode"]
        how.append("exit")
    # what the harness wrote into the result text
    text = content if isinstance(content, str) else canonical(content) if content is not None else ""
    if code is None:
        for pat, where in _EXIT.get(harness, []):
            m = pat.search(_region(text, where))
            if m:
                code = int(m.group(1))
                how.append("exit")
                break
    if code is None and harness in _JSON and text[:1] in "{[":
        try:
            c2, f2 = _json_outcome(json.loads(text))
        except ValueError:
            c2, f2 = None, []
        if c2 is not None:
            code = c2
            how.append("exit")
        if f2:
            flags += f2
            how.append("json")
    if any(text.startswith(p) for p in _ERR_HEAD.get(harness, ())):
        flags.append(True)
        how.append("message")
    if any(text.startswith(p) for p in _OK_HEAD.get(harness, ())):
        code = 0 if code is None else code
        how.append("message")
    if code is not None and code != 0 or any(flags):
        failed: bool | None = True
    elif code == 0 or flags:
        failed = False
    else:
        failed = None
    return code, failed, "+".join(sorted(set(how)))


# --------------------------------------------------------------------------- rows


@dataclass
class Action:
    trace_id: str
    pos: int
    step: int | None
    tool: str
    args_norm: str
    args_fp: int
    args_nfp: int
    res_fp: int | None
    res_nfp: int | None
    res_len: int | None
    exit_code: int | None
    failed: bool | None
    how: str
    parsed: bool  # arguments were a JSON object (or plain text, for messages)

    def row(self) -> dict[str, Any]:
        return asdict(self)


def _action(
    trace_id: str,
    pos: int,
    step: int | None,
    tool: str,
    args: Any,
    result: Any,
    outcome_: tuple[int | None, bool | None, str],
    parsed: bool,
) -> Action:  # noqa: E501
    exact = canonical(args) if not isinstance(args, str) else args
    norm = normal_args(args)
    res = None if result is None else (result if isinstance(result, str) else canonical(result))
    return Action(trace_id, pos, step, tool, norm[:SHOW], fp(exact), fp(tool + "\x00" + norm) if tool else fp(norm),
                  None if res is None else fp(res), None if res is None else fp(normalize(res)),
                  None if res is None else len(res), *outcome_, parsed)  # fmt: skip


def atif_actions(trace_id: str, harness: str, steps: Iterable[tuple[int | None, dict[str, Any]]]) -> Iterator[Action]:
    """Actions of one ATIF trajectory: ``steps`` are (store step, ATIF step record) of the agent steps, in order."""
    pos = 0
    for step, rec in steps:
        calls = [c for c in rec.get("tool_calls") or [] if isinstance(c, dict)]
        if not calls:
            continue
        results = [r for r in (rec.get("observation") or {}).get("results") or [] if isinstance(r, dict)]
        by_id = {r.get("source_call_id"): r for r in results if r.get("source_call_id")}
        for i, c in enumerate(calls):
            r = by_id.get(c.get("tool_call_id"))
            if r is None and not by_id and i < len(results):  # results without call ids: in call order
                r = results[i]
            args = c.get("arguments")
            parsed = isinstance(args, dict)
            if r is None:
                oc: tuple[int | None, bool | None, str] = (None, None, "no_result")
                content = None
            else:
                content = r.get("content")
                oc = outcome(harness, r.get("extra") if isinstance(r.get("extra"), dict) else None, content)
            yield _action(trace_id, pos, step, str(c.get("function_name") or ""), args if args is not None else {},
                          content, oc, parsed)  # fmt: skip
            pos += 1


def openinference_actions(
    trace_id: str, spans: Iterable[tuple[int | None, str, int, dict[str, Any]]]
) -> Iterator[Action]:  # noqa: E501
    """TRAIL: tool spans and agent steps ('Step N'); ``spans`` are (step, name, status_code, record) in time order."""
    pos = 0
    for step, name, status, rec in spans:
        attrs = rec.get("span_attributes") or {}
        kind = attrs.get("openinference.span.kind")
        is_step = re.fullmatch(r"Step \d+", name) is not None
        if kind != "TOOL" and not is_step:
            continue
        args = attrs.get("output.value" if is_step else "input.value") or ""
        failed = True if status == 2 else False if status == 1 else None
        oc = (None, failed, "status" if failed is not None else "")
        yield _action(trace_id, pos, step, "Step" if is_step else name, args, attrs.get("output.value"), oc, True)
        pos += 1


_SKIP_ROLES = ("message user", "message human", "message system", "trajectory")


def magentic_actions(trace_id: str, spans: Iterable[tuple[int | None, str, dict[str, Any]]]) -> Iterator[Action]:
    """Who&When and AgentRx: one action per agent message; these records hold no outcome, so failed stays null."""
    pos = 0
    for step, name, rec in spans:
        if not name.startswith("message ") or name in _SKIP_ROLES:
            continue
        tool = re.sub(r"\s+", "", name[len("message ") :])
        content = rec.get("content")
        yield _action(trace_id, pos, step, tool, content if isinstance(content, str) else canonical(content), None,
                      (None, None, ""), isinstance(content, str))  # fmt: skip
        pos += 1


ACTION_FIELDS = tuple(Action.__dataclass_fields__)
