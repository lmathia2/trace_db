"""Registered store adapters. Add a candidate here to benchmark it."""

from __future__ import annotations

from typing import Any


def get_adapter(name: str) -> Any:
    if name == "parquet_spans":
        from trace_db.bench.adapters.parquet_spans import ParquetSpans

        return ParquetSpans()
    raise SystemExit(f"unknown adapter {name!r}; known: {', '.join(ADAPTERS)}")


ADAPTERS = ["parquet_spans"]
