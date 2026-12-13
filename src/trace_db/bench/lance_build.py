"""The LanceDB candidate: the runs, steps and distinct texts of an indexed store, as four Lance tables.

``steps`` and ``texts`` are sorted like the Parquet store and carry a 64-bit key, the shard number above the number of
the run (``rk``) or text (``tk``) in its shard. Lance's own indexes take the place of the word lists: an n-gram index
answers "which texts contain this phrase" exactly, because Lance checks its candidates against the text."""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from trace_db.bench import guarded
from trace_db.bench.memory import GB

VERSION: Literal["2.2"] = "2.2"  # the first file format with maps
TABLES = ("runs", "by_source", "steps", "texts")
INDEXES = {
    "runs": {"trace_id": "BTREE"},
    "by_source": {"trace_id": "BTREE"},
    "steps": {
        "rk": "ZONEMAP",
        "shard": "ZONEMAP",
        "status_code": "BITMAP",
        "source": "BITMAP",
        "gen_ai_operation_name": "BITMAP",
        "gen_ai_request_model": "BITMAP",
        "gen_ai_tool_name": "BITMAP",
    },
    "texts": {"tk": "BTREE", "t": "NGRAM"},
}
ZSTD = {"lance-encoding:compression": "zstd", "lance-encoding:compression-level": "3"}


def zstd(f: pa.Field) -> pa.Field:
    """The field with zstd asked for on every leaf; Lance reads the request only there."""
    t = f.type
    if pa.types.is_map(t):
        t = pa.map_(zstd(t.key_field), zstd(t.item_field))
    elif pa.types.is_struct(t):
        t = pa.struct([zstd(x) for x in t])
    elif pa.types.is_list(t):
        t = pa.list_(zstd(t.value_field))
    return pa.field(f.name, t, f.nullable, ZSTD)


def _batches(home: str, table: str, dirs: list[tuple[int, str]]) -> Iterator[pa.Table]:
    """The rows of a table; ``dirs`` are the shards, or for the two run tables the batches."""
    for n, d in dirs:
        f = pq.ParquetFile(f"{home}/{d}/{table}.parquet")
        for g in range(0, f.num_row_groups, 16 if table == "texts" else 1):
            t = f.read_row_groups(list(range(g, min(g + 16, f.num_row_groups))) if table == "texts" else [g])
            if table in ("runs", "by_source"):
                if "shard" in t.column_names:
                    at = t.schema.get_field_index("shard")
                    t = t.set_column(at, "shard", pc.add(t["shard"], pa.scalar(n, t["shard"].type)))
                yield t
                continue
            key = pc.bit_wise_or(
                pa.scalar(n << 32, pa.int64()), t["run" if table == "steps" else "text"].cast(pa.int64())
            )
            if table == "texts":
                yield pa.table({"tk": key, "t": t["t"].cast(pa.large_string())})
            else:
                yield t.append_column("shard", pa.array([n] * t.num_rows, pa.int32())).append_column("rk", key)


def _write(a: dict[str, Any]) -> dict[str, Any]:
    import lance

    t0 = time.time()
    rows = _batches(a["home"], a["table"], a["dirs"])
    first = next(rows)
    schema = pa.schema([zstd(f) for f in first.schema])

    def stream() -> Iterator[pa.RecordBatch]:
        yield from first.cast(schema).to_batches()
        for t in rows:
            yield from t.cast(schema).to_batches()

    per_file = 2_000_000  # DuckDB's extension reads files side by side, but each with one thread
    ds = lance.write_dataset(pa.RecordBatchReader.from_batches(schema, stream()), a["out"], mode="create",
                             data_storage_version=VERSION, max_rows_per_file=per_file)  # fmt: skip
    return {"rows": ds.count_rows(), "seconds": round(time.time() - t0, 1)}


def _index(a: dict[str, Any]) -> dict[str, Any]:
    import lance

    t0 = time.time()
    lance.dataset(a["out"]).create_scalar_index(a["column"], a["kind"], name=f"{a['column']}_{a['kind'].lower()}")
    return {"seconds": round(time.time() - t0, 1)}


def size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def build(home: Path, out: Path, max_gb: float = 12.0) -> dict[str, Any]:
    """Make the Lance tables from the published batches of an indexed store."""
    cat = json.loads((home / "catalog.json").read_text())
    shards, batches, n = [], [], 0
    for b in cat["batches"]:
        if b.get("continued"):
            raise RuntimeError("merge the batches first: one of them continues runs of another")
        batches.append((n, b["dir"]))
        shards += [(n + i, f"{b['dir']}/shards/{s:05d}") for i, s in enumerate(b["shards"])]
        n += len(b["shards"])
    log: dict[str, Any] = {}

    def step(name: str, fn: Any, a: dict[str, Any]) -> dict[str, Any]:
        lim = guarded.Limits(budget=int(max_gb * GB), workers=1)
        (r,) = guarded.run(fn, [guarded.Job(name, a, int(max_gb * 0.9 * GB))], lim)
        if r.status != "ok":
            raise RuntimeError(f"{name}: {r.status} {r.value}, peak {r.peak / GB:.1f} GB")
        return {**r.value, "peak_gb": round(r.peak / GB, 2)}

    for table in TABLES:
        done = out / f"{table}.json"
        if done.exists():
            log[table] = json.loads(done.read_text())
            continue
        ds = out / f"{table}.lance"
        made = out / f"{table}.written.json"
        if made.exists():
            got = json.loads(made.read_text())
        else:
            shutil.rmtree(ds, ignore_errors=True)
            ds.parent.mkdir(parents=True, exist_ok=True)
            dirs = batches if table in ("runs", "by_source") else shards
            got = step(table, _write, {"home": str(home), "table": table, "dirs": dirs, "out": str(ds)})
            got = {"write": got, "data_bytes": size(ds), "index": {}}
            made.write_text(json.dumps(got))
        for column, kind in INDEXES[table].items():
            if column in got["index"]:
                continue
            before = size(ds)
            x = step(f"{table}.{column}", _index, {"out": str(ds), "column": column, "kind": kind})
            got["index"][column] = {**x, "kind": kind, "bytes": size(ds) - before}
            made.write_text(json.dumps(got))
        done.write_text(json.dumps(got))
        log[table] = got
        print(table, json.dumps(got), flush=True)
    (out / "built.json").write_text(
        json.dumps({"tables": log, "shards": n, "source": str(home), "version": cat["version"]})
    )
    return log
