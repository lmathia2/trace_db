"""String match kernels for the text check: Arrow (the default) or Polars (memchr for literals, Rust ``regex``).

Polars is imported lazily (``bench`` extra). A mask is a boolean Arrow array, null where the string is null, as
Arrow's own kernels give. Patterns are RE2 patterns: ``\\d \\w \\s`` are ASCII classes there and ``\\b`` is an ASCII
word boundary, so they are rewritten for Rust's Unicode mode. A pattern the rewrite does not cover, or one Rust's
``regex`` rejects, runs on Arrow.
"""

from __future__ import annotations

from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

_CLASS = {"d": "0-9", "w": "0-9A-Za-z_", "s": "\\t\\n\\f\\r "}


def rust_pattern(pat: str) -> str | None:
    """``pat`` (RE2) as a Rust ``regex`` pattern with the same ASCII meaning, or None if not covered."""
    out: list[str] = []
    i, inside = 0, False
    while i < len(pat):
        c = pat[i]
        if c == "\\":
            if i + 1 >= len(pat):
                return None
            n = pat[i + 1]
            i += 2
            if n in _CLASS:
                out.append(_CLASS[n] if inside else f"[{_CLASS[n]}]")
            elif n in "DWS":
                if inside:
                    return None
                out.append(f"[^{_CLASS[n.lower()]}]")
            elif n in "bB":
                if inside:
                    return None
                out.append(f"(?-u:\\{n})")
            elif n in "pPxXzACQEGZ" or n.isdigit() or n == "u":
                return None  # classes and escapes with other meanings in the two engines
            else:
                out.append("\\" + n)
            continue
        if c == "[":
            if inside:
                return None  # a POSIX class, or a literal bracket: leave it to Arrow
            inside = True
        elif c == "]" and inside:
            inside = False
        elif c == "(" and pat.startswith("(?", i) and not pat.startswith("(?:", i):
            return None  # inline flags and named groups differ
        out.append(c)
        i += 1
    return "".join(out)


def mask(col: Any, phrase: str | None, regex: str | None, ignore_case: bool, kernel: str = "arrow") -> Any:
    """Which strings of ``col`` contain the phrase, or match the pattern."""
    if kernel == "polars":
        import polars as pl

        if phrase is not None:
            s: Any = pl.from_arrow(col)
            return s.str.contains(phrase, literal=True).to_arrow()
        assert regex is not None
        rx = rust_pattern(regex)
        if rx is not None:
            try:
                s = pl.from_arrow(col)
                return s.str.contains(("(?i)" if ignore_case else "") + rx).to_arrow()
            except pl.exceptions.PolarsError:
                pass
    if phrase is not None:
        return pc.match_substring(col, phrase)
    return pc.match_substring_regex(col, regex, ignore_case=ignore_case)


__all__ = ["mask", "rust_pattern", "pa"]
