"""Split a raw source file into trace units and pick the adapter for each.

- ``session``: a JSONL agent session log (Claude Code, pi, Codex) -> ``sessions.session_to_otlp``;
  JSONL files whose lines are steps but some lines do not parse also go here (kept verbatim).
- ``trajectory``: a JSON value holding a step list -> ``trajectories.unit_to_otlp``. One per
  Parquet row, per JSONL line (when lines are whole trajectories), per element of a top-level
  JSON array of trajectories, or the whole file (when its lines / its array are the steps).

Needs ``pyarrow`` for Parquet (bench extra). Never executes anything found in the data.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trace_db.bench.sources.sessions import detect
from trace_db.bench.sources.trajectories import find_steps

DATA_SUFFIXES = (".parquet", ".jsonl", ".jsonl.gz", ".json", ".json.gz")
MAX_JSON_BYTES = 512 * 1024 * 1024


def is_data(name: str) -> bool:
    return name.lower().endswith(DATA_SUFFIXES)


def _open_text(p: Path, name: str) -> Any:
    if name.endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8", errors="surrogateescape", newline="")
    return open(p, encoding="utf-8", errors="surrogateescape", newline="")


@dataclass(frozen=True)
class Part:
    """A run of whole lines of one JSONL file; parts of a file convert independently."""

    start: int  # byte range [start, end)
    end: int
    first_line: int
    longest: int  # bytes of the longest line


def _lines(p: Path, name: str, part: Part | None = None) -> Iterator[str]:
    """The lines of a JSONL file (or of one part) one at a time, split on LF only and without it."""
    with gzip.open(p, "rb") if name.endswith(".gz") else open(p, "rb") as fh:
        pos, end = (part.start, part.end) if part else (0, None)
        fh.seek(pos)
        for raw in fh:
            if end is not None and pos >= end:
                return
            pos += len(raw)
            yield raw.removesuffix(b"\n").decode("utf-8", "surrogateescape")


def one_trajectory_per_line(p: Path, name: str) -> bool:
    """Decided on the first 50 lines (not a session log) and the first 20 that parse."""
    sample: list[bool] = []
    for i, x in enumerate(_lines(p, name.lower())):  # keeps no record: single lines reach 400 MB
        if i >= 50 and len(sample) >= 20:
            break
        v = _parse(x)
        if i < 50 and isinstance(v, dict) and detect([v]) != "generic":
            return False
        if v is not None and len(sample) < 20:
            sample.append(_is_whole_traj(v))
    return sum(sample) * 2 > len(sample)


def split_lines(p: Path, part_bytes: int) -> list[Part]:
    """Cut a JSONL file into parts of at least ``part_bytes`` at line ends (the last may be smaller)."""
    parts: list[Part] = []
    start = pos = first = n = longest = 0
    with open(p, "rb") as fh:
        for raw in fh:
            pos += len(raw)
            n += 1
            longest = max(longest, len(raw))
            if pos - start >= part_bytes:
                parts.append(Part(start, pos, first, longest))
                start, first, longest = pos, n, 0
    if pos > start:
        parts.append(Part(start, pos, first, longest))
    return parts


def _parse(line: str) -> Any:
    try:
        return json.loads(line)
    except ValueError:
        return None


def _is_whole_traj(v: Any) -> bool:
    """A value that is itself a trajectory (its step list is inside, not the value itself)."""
    f = find_steps(v)
    return f is not None and bool(f[0]) and len(f[1]) >= 2


def iter_units(p: Path, name: str | None = None, part: Part | None = None) -> Iterator[tuple[str, int, Any]]:
    """Yield (kind, unit_index, payload): kind 'session' -> list[str] lines; 'trajectory' -> JSON value.

    ``name``: the file's name in the source repo when stored under another name (case aliases).
    ``part``: only these lines, for a file with one trajectory per line (indexes stay file-wide)."""
    name = (name or p.name).lower()
    if name.endswith(".parquet"):
        import pyarrow.parquet as pq

        f = pq.ParquetFile(p)
        i = 0
        for rg in range(f.num_row_groups):
            for row in f.read_row_group(rg).to_pylist():
                yield "trajectory", i, row
                i += 1
        return
    if name.endswith((".jsonl", ".jsonl.gz")):
        if part is not None or one_trajectory_per_line(p, name):
            # one record in memory at a time: these files can be larger than memory
            for i, x in enumerate(_lines(p, name, part), part.first_line if part else 0):
                v = _parse(x)
                if v is not None:
                    yield "trajectory", i, v
            return
        with _open_text(p, name) as fh:
            text = fh.read()
        lines = text.split("\n")
        if lines and lines[-1] == "":
            lines = lines[:-1]
        head = [_parse(x) for x in lines[:50]]
        dicts = [h if isinstance(h, dict) else None for h in head]
        if detect(dicts) != "generic":
            yield "session", 0, lines
            return
        parsed = [_parse(x) for x in lines]
        good = [x for x in parsed if x is not None]
        if not good:
            return
        if len(good) == len(lines):
            yield "trajectory", 0, parsed  # the lines are the steps
        else:
            yield "session", 0, lines  # unparseable lines: keep every line verbatim
        return
    if name.endswith((".json", ".json.gz")):
        if p.stat().st_size > MAX_JSON_BYTES:
            return
        with _open_text(p, name) as fh:
            try:
                doc = json.load(fh)
            except ValueError:
                return
        if isinstance(doc, list) and doc and sum(_is_whole_traj(x) for x in doc[:20]) * 2 > min(len(doc), 20):
            for i, x in enumerate(doc):
                yield "trajectory", i, x
            return
        yield "trajectory", 0, doc
