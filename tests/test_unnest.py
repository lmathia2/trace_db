import json
import random
from typing import Any

import pytest

from trace_db.unnest import join, pieces, plain, split

INNER = json.dumps({"command": 'print("hi")\nraise ValueError', "timeout": 1.0}, separators=(",", ":"))


@pytest.mark.parametrize("style", [{}, {"separators": (",", ":")}, {"ensure_ascii": False}])
def test_exact_and_readable(style: dict[str, Any]) -> None:
    rec = json.dumps({"role": "assistant", "tool_calls": [{"name": "bash", "arguments": INNER}],
                      "content": "é first line of the text\nError: second line"}, **style)  # fmt: skip
    got = split(rec)
    assert got is not None
    shape, texts = got
    assert join(shape, texts) == rec
    assert 'print("hi")\nraise ValueError' in texts  # two levels of escaping are gone
    assert "Error: second line" in texts[-1] and "\\n" not in texts[-1]


@pytest.mark.parametrize(
    "rec", ["", "plain text", '{"a":1,"a":2}', '{"a": 1,"b":2}', '{"a":1e3}', "[]", '"text"', '{"a":"\\u0001"}']
)
def test_left_alone(rec: str) -> None:
    assert split(rec) is None


def test_marks_in_the_text_and_odd_characters() -> None:
    for s in ("\x01", "\x02" + "1" * 40, "\ud800" + "x" * 40, " " * 30, "\x00" * 30, '{"a":"\\u0001"}' + " " * 30):
        rec = json.dumps({"a": s, "b": [s, ["\x020", s]]}, separators=(",", ":"))
        got = split(rec)
        assert got is None or join(*got) == rec


def test_random() -> None:
    r = random.Random(4)

    def value(d: int) -> Any:
        k = r.randrange(8 if d else 5)
        if k < 3:
            return "".join(r.choice('ab"\\\n\t{}[]:,é𝄞 /') for _ in range(r.randrange(60)))
        if k == 3:
            return r.choice([1, 1.5, -0.0, 1e30, 10**30, True, None])
        if k == 4:
            return []
        if k == 5:
            return {str(i): value(d - 1) for i in range(r.randrange(4))}
        if k == 6:
            return [value(d - 1) for _ in range(r.randrange(4))]
        return json.dumps(value(d - 1), ensure_ascii=r.random() < 0.5)

    for _ in range(3000):
        rec = json.dumps({"x": value(4), "y": value(3)}, separators=(",", ":"), ensure_ascii=r.random() < 0.5)
        got = split(rec)
        assert got is not None
        assert join(*got) == rec


def test_nothing_escaped_stays_in_the_shape() -> None:
    got = split(json.dumps({"a": 'print("hi")', "b": "x\ny", "c": "short"}, separators=(",", ":")))
    assert got is not None
    assert got[1] == ['print("hi")', "x\ny"] and '"short"' in got[0]


def test_phrases_of_the_json_text_and_of_its_pieces() -> None:
    """``plain``: a phrase of a record's JSON text is in one of its stored pieces (the shape with its style, or a
    string taken out) exactly when it is in the record. ``pieces``: the longest part of any phrase of the record is
    in one of them. Phrases that start right after a backslash are what ``plain`` leaves out."""
    r = random.Random(11)

    def value(d: int) -> Any:
        k = r.randrange(8 if d else 5)
        if k < 3:
            return "".join(r.choice('abc xyz019"\\\n\t{}[]:,é/') for _ in range(r.randrange(60)))
        if k == 3:
            return r.choice([1, 1.5, -2, 10**30, True, False, None])
        if k == 4:
            return []
        if k == 5:
            return {f"k{i}": value(d - 1) for i in range(r.randrange(4))}
        if k == 6:
            return [value(d - 1) for _ in range(r.randrange(4))]
        return json.dumps(value(d - 1), ensure_ascii=r.random() < 0.5, separators=r.choice([(",", ":"), None]))

    checked = 0
    for _ in range(1500):
        style = {"separators": r.choice([(",", ":"), None]), "ensure_ascii": r.random() < 0.5}
        rec = json.dumps({"x": value(4), "y": value(3)}, **style)  # type: ignore[arg-type]
        got = split(rec)
        stored = [got[0], *got[1]] if got else [rec]
        for _ in range(20):
            a = r.randrange(len(rec))
            p = rec[a : a + r.randrange(1, 30)]
            key = max(pieces(p), key=len, default="")
            assert any(key in s for s in stored), (rec, p, key)
            if plain(p) and "\\" not in rec[max(0, a - 6) : a]:
                assert any(p in s for s in stored), (rec, p)
                checked += 1
        for s in stored:  # phrases of the pieces: in the record if they are plain
            a = r.randrange(len(s) or 1)
            p = s[a : a + r.randrange(1, 30)]
            if p and plain(p):
                assert p in rec, (rec, s, p)
                checked += 1
    assert checked > 1000
