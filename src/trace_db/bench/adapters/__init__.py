"""Registered store adapters. Add a candidate here to benchmark it."""

from __future__ import annotations

from typing import Any


def get_adapter(name: str, root: Any = None) -> Any:
    if name == "parquet_spans":
        from trace_db.bench.adapters.parquet_spans import ParquetSpans

        return ParquetSpans(root)
    if name == "parquet_pool":
        from trace_db.bench.adapters.parquet_pool import ParquetPool

        return ParquetPool(root)
    if name == "parquet_indexed":
        from trace_db.bench.adapters.parquet_indexed import ParquetIndexed

        return ParquetIndexed(root)
    if name.startswith("parquet_spans@"):
        from trace_db.bench.adapters.parquet_spans import layout_variant

        return layout_variant(name.split("@", 1)[1], root)
    raise SystemExit(f"unknown adapter {name!r}; known: {', '.join(ADAPTERS)}")


ADAPTERS = ["parquet_spans", "parquet_pool", "parquet_indexed", "parquet_spans@<rg=MiB,pi=0|1,bloom=ndv>"]
