import json
import random
from typing import Any

import pytest

from trace_db.unnest import join, split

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
