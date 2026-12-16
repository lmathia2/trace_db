"""Take JSON out of JSON, so that text is stored and searched as a person reads it.

A record is JSON text whose strings may hold text (escaped once) or JSON again (escaped twice). ``split`` cuts a
record into its *shape*, the JSON with every longer string replaced by a mark, and the list of those strings,
unescaped. ``join`` gives back exactly the text that went in. A string is opened only if writing it again in one of a
few known styles reproduces it; anything else is kept as it is, so nothing is ever guessed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from typing import Any

MIN = 24  # shorter strings stay in the shape, unless JSON would have to escape them
DEPTH = 5
TEXT = "\x01"  # in the shape: a string that was taken out
OPENED = "\x02"  # in the shape: [mark + style, value], a string that held JSON
_ESCAPED = re.compile(r'[\x00-\x1f"\\]')
_ASCII = re.compile(r"\\u[0-9a-f]{4}")

_ENC: tuple[Callable[[Any], str], ...] = tuple(
    json.JSONEncoder(ensure_ascii=a, separators=s, check_circular=False).encode
    for s in ((",", ":"), (", ", ": "))
    for a in (False, True)
)


def _open(s: str) -> tuple[int, Any] | None:
    """The style and value of a string that holds a JSON object or list, if it can be written again exactly."""
    if len(s) < 3 or s[0] + s[-1] not in ("{}", "[]"):
        return None
    if "\\u0001" in s or "\\u0002" in s:  # our marks, which JSON can only hold escaped
        return None
    try:
        v = json.loads(s)
    except (ValueError, RecursionError):
        return None
    first = 1 if _ASCII.search(s) else 0
    for k in (first, first + 2, 1 - first, 3 - first):
        if _ENC[k](v) == s:
            return k, v
    return None


def _storable(s: str) -> bool:
    try:
        s.encode()
    except UnicodeEncodeError:  # half of a surrogate pair cannot be written as UTF-8
        return False
    return True


def _take(v: Any, out: list[str], depth: int) -> Any:
    if type(v) is str:
        if len(v) < MIN and not _ESCAPED.search(v):
            return v
        if depth and v[0] in "{[":
            got = _open(v)
            if got is not None:
                return [OPENED + str(got[0]), _take(got[1], out, depth - 1)]
        if not v.isascii() and not _storable(v):
            return v
        out.append(v)
        return TEXT
    if type(v) is dict:
        return {k: _take(x, out, depth) for k, x in v.items()}
    if type(v) is list:
        return [_take(x, out, depth) for x in v]
    return v


def split(record: str) -> tuple[str, list[str]] | None:
    """(shape, texts), or None if the record is not JSON that can be restored exactly."""
    got = _open(record)
    if got is None:
        return None
    out: list[str] = []
    left = _take(got[1], out, DEPTH)
    shape = _ENC[0](left)
    return str(got[0]) + (shape if _storable(shape) else _ENC[1](left)), out


def _put(v: Any, texts: Iterator[str]) -> Any:
    if type(v) is str:
        return next(texts) if v == TEXT else v
    if type(v) is dict:
        return {k: _put(x, texts) for k, x in v.items()}
    if type(v) is list:
        if len(v) == 2 and type(v[0]) is str and v[0][:1] == OPENED:
            return _ENC[int(v[0][1:])](_put(v[1], texts))
        return [_put(x, texts) for x in v]
    return v


def join(shape: str, texts: list[str]) -> str:
    return _ENC[int(shape[0])](_put(json.loads(shape[1:]), iter(texts)))


# Characters JSON writes between strings: separators, brackets, numbers, true, false and null; and the separators
# and brackets, where the shape differs from the record (no spaces, a bracket around a string that held JSON).
_STRUCTURE = frozenset("{}[],: 0123456789.eE+-truefalsn")
_SEPARATORS = frozenset("{}[],: ")
_MARKS = tuple(json.dumps(m)[2:-1] for m in (TEXT, *(OPENED + str(k) for k in range(len(_ENC)))))  # u0001, u00020..
_CUT = re.compile(r'\\+(?:u[0-9a-fA-F]{0,4}|.)?|"|, |: |[^\x20-\x7e]', re.DOTALL)
_TAIL = re.compile(r"[nrt]|u[0-9a-fA-F]{0,4}|[0-9a-fA-F]{1,4}")  # what may end an escape cut off before a phrase


def plain(phrase: str) -> bool:
    """Whether a record's JSON text holds ``phrase`` exactly when one of its pieces (a string taken out, the shape,
    or a record kept whole) does. True for printable ASCII without quotes or backslashes that lies inside one
    string, where it is written the same at every depth, or inside one number or literal: one with a character
    JSON never writes between strings, or without separators and brackets. Anything else may straddle a string's
    quotes, an escape or the separators of the record's style; and a part of a mark is found in every shape.

    Not covered: a phrase that starts with the end of an escape cut off before it (``nfoo`` in ``\\nfoo``) is only
    found where it also occurs without the backslash."""
    chars = set(phrase)
    return (phrase.isascii() and phrase.isprintable() and '"' not in chars and "\\" not in chars
            and not (chars <= _STRUCTURE and chars & _SEPARATORS) and not any(phrase in m for m in _MARKS))  # fmt: skip


def pieces(phrase: str) -> list[str]:
    """Parts of ``phrase`` (a part of a record's JSON text) that every record holding it has in one of its pieces,
    as they stand: the phrase cut at quotes, at escapes (with the letter or the ``uXXXX`` after the backslash), at
    the separators ``", "`` and ``": "`` (the shape is always compact) and at characters other than printable
    ASCII (the shape may be written in either ASCII style). The first part loses what may be the end of a
    separator or of an escape that began before the phrase."""
    out = _CUT.split(phrase)
    out[0] = out[0].lstrip(" ")
    tail = _TAIL.match(out[0])
    out[0] = out[0][tail.end() :] if tail else out[0]
    return [p for p in out if p]
