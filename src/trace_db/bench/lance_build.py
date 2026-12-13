"""The LanceDB candidate: the runs, steps and distinct texts of an indexed store, as four Lance tables.

``steps`` and ``texts`` are sorted like the Parquet store and carry a 64-bit key, the shard number above the number of
the run (``rk``) or text (``tk``) in its shard. Lance's own indexes take the place of the word lists: an n-gram index
answers "which texts contain this phrase" exactly, because Lance checks its candidates against the text."""

from __future__ import annotations

import json
import pickle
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
        "gen_ai_usage_input_tokens": "BTREE",
    },
    "texts": {"tk": "BTREE", "t": "NGRAM"},
}
FILE_ROWS = 2_000_000
FILE_TEXT = 2 << 30  # bytes of text, uncompressed
PIECE_S = 900  # a piece of the text index that takes longer is stuck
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

    if a["table"] != "texts":
        # DuckDB's extension reads files side by side, but each with one thread
        ds = lance.write_dataset(pa.RecordBatchReader.from_batches(schema, stream()), a["out"], mode="create",
                                 data_storage_version=VERSION, max_rows_per_file=FILE_ROWS)  # fmt: skip
    else:  # files with about the same amount of text: the index is made from a few files at a time
        batches, files, more = stream(), [], True

        def one_file() -> Iterator[pa.RecordBatch]:
            nonlocal more
            n = size = 0
            while n < 2 * FILE_ROWS and size < FILE_TEXT:
                b = next(batches, None)
                if b is None:
                    more = False
                    return
                n, size = n + b.num_rows, size + b.nbytes
                yield b

        while more:
            reader = pa.RecordBatchReader.from_batches(schema, one_file())
            files += lance.fragment.write_fragments(reader, a["out"], schema=schema, data_storage_version=VERSION,
                                                    max_rows_per_file=4 * FILE_ROWS)  # fmt: skip
        ds = lance.LanceDataset.commit(a["out"], lance.LanceOperation.Overwrite(schema, files))
    return {"rows": ds.count_rows(), "seconds": round(time.time() - t0, 1)}


def _index(a: dict[str, Any]) -> dict[str, Any]:
    import lance

    t0 = time.time()
    lance.dataset(a["out"]).create_scalar_index(a["column"], a["kind"], name=f"{a['column']}_{a['kind'].lower()}")
    return {"seconds": round(time.time() - t0, 1)}


def _segment(a: dict[str, Any]) -> dict[str, Any]:
    """Index the texts of a few files, without publishing it yet."""
    import os
    import signal

    import lance

    t0 = time.time()
    signal.alarm(PIECE_S)  # ends this process
    os.environ["TMPDIR"] = a["tmp"]
    ds = lance.dataset(a["out"])
    x = ds.create_index_uncommitted(a["column"], a["kind"], name=a["name"], fragment_ids=a["fragments"])
    tmp = Path(a["keep"]).with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(x))
    tmp.replace(a["keep"])
    return {"seconds": round(time.time() - t0, 1)}


def _publish(a: dict[str, Any]) -> dict[str, Any]:
    import lance

    t0 = time.time()
    segments = [pickle.loads(Path(f).read_bytes()) for f in a["keep"]]
    lance.dataset(a["out"]).commit_existing_index_segments(a["name"], a["column"], segments)
    return {"seconds": round(time.time() - t0, 1)}


def size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def build(home: Path, out: Path, max_gb: float = 12.0, files: int = 4) -> dict[str, Any]:
    """Make the Lance tables from the published batches of an indexed store. The text index is made ``files`` data files
    at a time: made in one go it needs memory in proportion to the texts."""
    import lance

    cat = json.loads((home / "catalog.json").read_text())
    shards, batches, n = [], [], 0
    for b in cat["batches"]:
        if b.get("continued"):
            raise RuntimeError("merge the batches first: one of them continues runs of another")
        batches.append((n, b["dir"]))
        shards += [(n + i, f"{b['dir']}/shards/{s:05d}") for i, s in enumerate(b["shards"])]
        n += len(b["shards"])
    log: dict[str, Any] = {}

    lim = guarded.Limits(budget=int(max_gb * GB), workers=1)

    def attempt(name: str, fn: Any, a: dict[str, Any]) -> guarded.Result:
        (r,) = guarded.run(fn, [guarded.Job(name, a, int(max_gb * 0.9 * GB))], lim)
        return r

    def step(name: str, fn: Any, a: dict[str, Any]) -> dict[str, Any]:
        r = attempt(name, fn, a)
        if r.status != "ok":
            raise RuntimeError(f"{name}: {r.status} {r.value}, peak {r.peak / GB:.1f} GB")
        return {**r.value, "peak_gb": round(r.peak / GB, 2)}

    def pieces(ds: Path, a: dict[str, Any]) -> dict[str, Any]:
        """Make an index some files at a time. Files that are too much together are split up."""
        ids = [f.fragment_id for f in lance.dataset(str(ds)).get_fragments()]
        home_of, tmp = out / "segments", out / "tmp"
        home_of.mkdir(exist_ok=True)
        todo = [ids[i : i + files] for i in range(0, len(ids), files)]
        done: list[dict[str, Any]] = []
        failed = 0
        while todo:
            part = todo.pop(0)
            keep = home_of / f"{part[0]:05d}-{part[-1]:05d}.pkl"
            told = keep.with_suffix(".json")
            if not told.exists():
                shutil.rmtree(tmp, ignore_errors=True)
                tmp.mkdir()
                before = {p.name for p in (ds / "_indices").glob("*")}
                r = attempt(f"{ds.name} {part}", _segment, {**a, "fragments": part, "keep": str(keep), "tmp": str(tmp)})
                shutil.rmtree(tmp, ignore_errors=True)
                if r.status != "ok":
                    failed += 1
                    print(f"pieces {part}: {r.status} {r.value}, peak {r.peak / GB:.1f} GB", flush=True)
                    for p in (ds / "_indices").glob("*"):  # what the stopped process left
                        if p.name not in before:
                            shutil.rmtree(p)
                    if len(part) == 1:
                        raise RuntimeError(f"file {part[0]} alone is too much")
                    todo = [part[: len(part) // 2], part[len(part) // 2 :], *todo]
                    continue
                told.write_text(json.dumps({**r.value, "peak_gb": round(r.peak / GB, 2)}))
            done.append({**json.loads(told.read_text()), "keep": str(keep)})
        last = step("publish", _publish, {**a, "keep": [x["keep"] for x in done]})
        return {"seconds": round(sum(x["seconds"] for x in [*done, last]), 1), "segments": len(done), "split": failed,
                "peak_gb": max(x["peak_gb"] for x in done)}  # fmt: skip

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
            a = {"out": str(ds), "column": column, "kind": kind, "name": f"{column}_{kind.lower()}"}
            x = pieces(ds, a) if kind == "NGRAM" else step(f"{table}.{column}", _index, a)
            got["index"][column] = {**x, "kind": kind, "bytes": size(ds) - before}
            made.write_text(json.dumps(got))
        done.write_text(json.dumps(got))
        log[table] = got
        print(table, json.dumps(got), flush=True)
    (out / "built.json").write_text(
        json.dumps({"tables": log, "shards": n, "source": str(home), "version": cat["version"]})
    )
    return log


def _append(a: dict[str, Any]) -> dict[str, Any]:
    """Add one batch to the four tables and index just the new rows. The run tables come last: a reader finds a run
    only once its steps and texts are there. Each table changes atomically, the four together do not."""
    import lance

    t0 = time.time()
    out: dict[str, Any] = {}
    for table in ("texts", "steps", "by_source", "runs"):
        t1 = time.time()
        ds = lance.dataset(f"{a['out']}/{table}.lance")
        dirs = a["shards"] if table in ("texts", "steps") else [(a["first"], a["dir"])]
        schema = ds.schema
        rows = (b for t in _batches(a["home"], table, dirs) for b in t.cast(schema).to_batches())
        lance.write_dataset(
            pa.RecordBatchReader.from_batches(schema, rows), ds, mode="append", max_rows_per_file=FILE_ROWS
        )
        t2 = time.time()
        ds = lance.dataset(f"{a['out']}/{table}.lance")
        ds.optimize.optimize_indices(num_indices_to_merge=0)
        out[table] = {"write_s": round(t2 - t1, 2), "index_s": round(time.time() - t2, 2)}
    return {"seconds": round(time.time() - t0, 2), "tables": out}


def append(home: Path, batch: str, out: Path, max_gb: float = 8.0) -> dict[str, Any]:
    """Add a batch of an indexed store (``batches/00007``) to the Lance tables."""
    built = json.loads((out / "built.json").read_text())
    first = built["shards"]
    names = sorted(int(p.name) for p in (home / batch / "shards").iterdir() if p.is_dir())
    a = {"home": str(home), "dir": batch, "out": str(out), "first": first,
         "shards": [(first + i, f"{batch}/shards/{s:05d}") for i, s in enumerate(names)]}  # fmt: skip
    lim = guarded.Limits(budget=int(max_gb * GB), workers=1)
    (r,) = guarded.run(_append, [guarded.Job(batch, a, int(max_gb * 0.9 * GB))], lim)
    if r.status != "ok":
        raise RuntimeError(f"{batch}: {r.status} {r.value}, peak {r.peak / GB:.1f} GB")
    built["shards"] = first + len(names)
    tmp = out / "built.json.tmp"
    tmp.write_text(json.dumps(built))
    tmp.replace(out / "built.json")
    return {**r.value, "peak_gb": round(r.peak / GB, 2)}
