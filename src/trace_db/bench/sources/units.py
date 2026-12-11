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


def _parse(line: str) -> Any:
    try:
        return json.loads(line)
    except ValueError:
        return None


def _is_whole_traj(v: Any) -> bool:
    """A value that is itself a trajectory (its step list is inside, not the value itself)."""
    f = find_steps(v)
    return f is not None and bool(f[0]) and len(f[1]) >= 2


def iter_units(p: Path, name: str | None = None) -> Iterator[tuple[str, int, Any]]:
    """Yield (kind, unit_index, payload): kind 'session' -> list[str] lines; 'trajectory' -> JSON value.

    ``name``: the file's name in the source repo when stored under another name (case aliases)."""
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
        sample = good[:20]
        if sum(_is_whole_traj(x) for x in sample) * 2 > len(sample):
            for i, x in enumerate(parsed):
                if x is not None:
                    yield "trajectory", i, x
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
