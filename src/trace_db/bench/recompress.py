"""Rewrite one Parquet file at another zstd level with the same row groups (X0026).

Every source row group becomes one row group of the copy (same rows, same order), so row group numbers kept in
``runloc``, ``rungroups`` and candidate lists stay valid. Column settings follow the source file: no dictionary,
statistics only where the source has them.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def rewrite(src: Path, dst: Path, level: int) -> dict[str, Any]:
    import pyarrow.parquet as pq

    f = pq.ParquetFile(src)
    md = f.metadata
    schema = f.schema_arrow
    stats = [
        md.row_group(0).column(i).path_in_schema
        for i in range(md.num_columns)
        if md.row_group(0).column(i).is_stats_set
    ]
    tmp = dst.with_name(dst.name + ".tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(tmp, schema, compression="zstd", compression_level=level, use_dictionary=False,
                          write_statistics=stats) as w:  # fmt: skip
        for g in range(md.num_row_groups):
            t = f.read_row_group(g)
            w.write_table(t, row_group_size=max(1, t.num_rows))
    tmp.replace(dst)
    return {"src": src.stat().st_size, "dst": dst.stat().st_size, "rows": md.num_rows, "groups": md.num_row_groups}


def _feed(h: Any, arr: Any) -> None:
    import numpy as np
    import pyarrow as pa

    arr = arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr
    h.update(str(arr.null_count).encode())
    if (
        pa.types.is_string(arr.type)
        or pa.types.is_large_string(arr.type)
        or pa.types.is_binary(arr.type)
        or pa.types.is_large_binary(arr.type)
    ):
        dt = np.int64 if pa.types.is_large_string(arr.type) or pa.types.is_large_binary(arr.type) else np.int32
        off = np.frombuffer(arr.buffers()[1], dtype=dt)[arr.offset : arr.offset + len(arr) + 1]
        h.update((off - off[0]).tobytes())
        if len(arr):
            h.update(memoryview(arr.buffers()[2])[int(off[0]) : int(off[-1])])
    elif pa.types.is_list(arr.type) or pa.types.is_large_list(arr.type):
        off = arr.offsets.to_numpy()
        h.update((off - off[0]).tobytes())
        _feed(h, arr.values.slice(int(off[0]), int(off[-1] - off[0])))
    else:
        h.update(arr.fill_null(0).to_numpy(zero_copy_only=False).tobytes())


def digest(path: Path) -> tuple[int, int, str]:
    """(rows, row groups, sha256 over every row group's column values in order, with group boundaries)."""
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    h = hashlib.sha256()
    for g in range(f.metadata.num_row_groups):
        t = f.read_row_group(g)
        h.update(str(t.num_rows).encode())
        for c in t.columns:
            _feed(h, c)
    return f.metadata.num_rows, f.metadata.num_row_groups, h.hexdigest()
