"""Add, publish and merge batches of the indexed store (``indexed_build``, ``adapters/parquet_indexed``).

A batch arrives as a *landing* directory of span rows: ``date=*/part-*.parquet`` in the schema of the span table,
and ``traces.parquet`` with one row per run. ``append`` turns it into a batch directory with the same builder that
makes the whole store, so its cost follows the size of the batch. Nothing is visible until ``publish`` replaces
``catalog.json``; readers keep the catalog they opened.

Delivered twice: a run whose digest the store already has is skipped. A run that goes on in a later batch: spans the
store already has are dropped, the others become a further piece of the run, and the run table's view adds the
pieces up. ``merge`` rewrites several batches as one, which removes the duplicate texts and the pieces.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from trace_db.bench import guarded, indexed_build
from trace_db.bench.memory import GB
from trace_db.bench.s3local import Place


class Conflict(RuntimeError):
    """Someone else published first."""


def _catalog(home: Path | str) -> tuple[dict[str, Any], str]:
    data, tag = Place(home).get("catalog.json")
    return (json.loads(data) if data else {"version": 0, "batches": []}), tag


def catalog(home: Path | str) -> dict[str, Any]:
    return _catalog(home)[0]


def publish(home: Path | str, batches: list[dict[str, Any]], seen: int) -> int:
    """Make exactly ``batches`` the store, if its version is still ``seen``. On S3 this is one PUT with If-Match."""
    place = Place(home)
    cat, tag = _catalog(home)
    if cat["version"] != seen:
        raise Conflict(f"expected version {seen}, found {cat['version']}")
    old = {b["dir"] for b in cat["batches"]}  # checked when they were published
    for b in batches:
        for s in b["shards"] if b["dir"] not in old else []:
            if not place.exists(f"{b['dir']}/shards/{s:05d}/postings.parquet"):
                raise RuntimeError(f"batch {b['id']} lacks shard {s}")
        if b["shards"] != list(range(len(b["shards"]))):  # readers number the shards of all batches in a row
            raise RuntimeError(f"the shards of batch {b['id']} are not numbered from 0 without gaps")
    new = {"version": seen + 1, "published": time.time(), "batches": batches}
    if not place.swap("catalog.json", json.dumps(new).encode(), tag):
        raise Conflict(f"version {seen} was replaced")
    return seen + 1


def entry(home: Path, number: int, name: str = "") -> dict[str, Any]:
    name = name or f"batches/{number:05d}"
    root = home / name
    built = json.loads((root / "built.json").read_text())
    continued = root / "continued.parquet"
    return {"id": number, "dir": name, "shards": sorted(int(p.name) for p in (root / "shards").iterdir() if p.is_dir()),
            "runs": built["runs"], "bytes": sum(built["bytes"].values()) + built["runs_bytes"],
            "continued": continued.exists()}  # fmt: skip


def batch_files(root: Path) -> list[Path]:
    """What readers of a batch need; the rest of its directory is left over from building it."""
    top = ("runs", "by_source", "rterms", "continued")
    files = [root / "built.json", *(p for n in top if (p := root / f"{n}.parquet").exists())]
    return files + sorted((root / "shards").glob("*/*.parquet"))


def _next(home: Path) -> int:
    return max([int(p.name) for p in (home / "batches").glob("[0-9]*")], default=-1) + 1


def _known(a: dict[str, Any]) -> dict[str, int]:
    """Write to ``out`` what of the landing is new, and to ``continued`` the runs the store has a part of."""
    landing, out = Path(a["landing"]), Path(a["out"])
    con = indexed_build._con(a["mem"], 4, out / "spill")
    Place(a["home"]).prepare(con)
    runs = [f"{a['home']}/{b['dir']}/runs.parquet" for b in a["batches"]]
    con.execute(f"CREATE TABLE t AS SELECT * FROM read_parquet('{landing}/traces.parquet')")
    con.execute("CREATE TABLE have (trace_id VARCHAR, sha256 VARCHAR, file VARCHAR, run INTEGER)")
    for b, r in zip(a["batches"], runs, strict=True):
        con.execute(f"""INSERT INTO have SELECT r.trace_id, r.sha256,
                        '{a["home"]}/{b["dir"]}/shards/' || lpad(r.shard::VARCHAR, 5, '0') || '/steps.parquet', r.run
                        FROM read_parquet('{r}') r SEMI JOIN t USING (trace_id)""")
    con.execute("CREATE TABLE same AS SELECT DISTINCT t.trace_id FROM t JOIN have h USING (trace_id, sha256)")
    con.execute("CREATE TABLE part AS SELECT DISTINCT trace_id FROM have ANTI JOIN same USING (trace_id)")
    n, same, part = con.execute(
        "SELECT (SELECT count(*) FROM t), (SELECT count(*) FROM same), (SELECT count(*) FROM part)"
    ).fetchall()[0]
    con.execute("CREATE TABLE old (trace_id VARCHAR, span_id VARCHAR)")
    if part:
        files = [r[0] for r in con.execute("SELECT DISTINCT file FROM have SEMI JOIN part USING (trace_id)").fetchall()]
        con.execute(
            f"INSERT INTO old SELECT trace_id, span_id FROM read_parquet({files}) SEMI JOIN part USING (trace_id)"
        )
        con.execute(f"COPY part TO '{out}/continued.parquet' (FORMAT parquet)")
    con.execute("SET preserve_insertion_order = true")
    for f in sorted(landing.glob("date=*/*.parquet")):
        to = out / f.relative_to(landing)
        to.parent.mkdir(parents=True, exist_ok=True)
        con.execute(f"""COPY (SELECT * FROM read_parquet('{f}', hive_partitioning = false) s
                              ANTI JOIN same USING (trace_id) ANTI JOIN old USING (trace_id, span_id))
                        TO '{to}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 50000)""")
    con.execute(f"COPY (SELECT * FROM t ANTI JOIN same USING (trace_id)) TO '{out}/traces.parquet' (FORMAT parquet)")
    con.close()
    return {"delivered": n, "already_there": same, "continued": part, "new": n - same}


def _one(fn: Any, payload: Any, max_gb: float, what: str) -> Any:
    lim = guarded.Limits(budget=int(max_gb * GB), workers=1)
    (r,) = guarded.run(fn, [guarded.Job(what, payload, int(max_gb * 0.9 * GB))], lim)
    if r.status != "ok":
        raise RuntimeError(f"{what} {r.status}: {r.value}")
    return r.value


def append(home: Path | str, landing: Path, max_gb: float = 3.0, shard_bytes: int = 512 << 20,
           work: Path | None = None) -> dict[str, Any]:  # fmt: skip
    """Build the new part of ``landing`` as a batch and publish it. For a store on S3 the batch is built in the
    local directory ``work``, copied, and removed again."""
    t0 = time.time()
    place = Place(home)
    cat = catalog(home)
    if place.s3:
        # a name of its own for other content, so that an interrupted or competing copy is never mixed in
        number = max([b["id"] for b in cat["batches"]], default=-1) + 1
        name = f"batches/{number:05d}-{hashlib.sha256((landing / 'traces.parquet').read_bytes()).hexdigest()[:12]}"
        if work is None:
            raise ValueError("a store on S3 needs a local work directory")
        local = work
        shutil.rmtree(local / name, ignore_errors=True)
    else:
        local = Path(home)
        number = _next(local)
        name = f"batches/{number:05d}"
    root, fresh = local / name, local / f"landing-{number:05d}"
    shutil.rmtree(fresh, ignore_errors=True)
    fresh.mkdir(parents=True)
    n = _one(_known, {"landing": str(landing), "out": str(fresh), "home": place.root, "batches": cat["batches"],
                      "mem": max_gb * 0.6}, max_gb, "known")  # fmt: skip
    if not n["new"]:
        shutil.rmtree(fresh)
        return {**n, "version": cat["version"], "seconds": round(time.time() - t0, 2)}
    known = time.time()
    (fresh / "files.jsonl").write_text(
        (landing / "files.jsonl").read_text() if (landing / "files.jsonl").exists() else ""
    )
    indexed_build.run(root, fresh, max_gb=max_gb, quiet=True, shard_bytes=shard_bytes)
    if n["continued"]:
        shutil.copy(fresh / "continued.parquet", root / "continued.parquet")
    shutil.rmtree(fresh)
    built = time.time()
    new = entry(local, number, name)
    if place.s3:
        place.upload(root, name, batch_files(root))
        shutil.rmtree(root)
    copied = time.time()
    while True:  # another batch may have been published meanwhile; batches are independent, so just retry
        cat = catalog(home)
        try:
            version = publish(home, [*cat["batches"], new], cat["version"])
            break
        except Conflict:
            continue
    return {**n, "batch": number, "version": version, "known_s": round(known - t0, 2),
            "build_s": round(built - known, 2), "copy_s": round(copied - built, 2),
            "seconds": round(time.time() - t0, 2), "bytes": new["bytes"]}  # fmt: skip


def _portions(path: str, texts: pa.ChunkedArray, size: int = 128 << 20) -> Iterator[pa.Table]:
    """The steps of a shard, in portions whose texts, written out for every step, have about ``size`` bytes."""
    lengths = np.append(pc.binary_length(texts).to_numpy(), 0)  # the last one stands for "no text"
    for batch in pq.ParquetFile(path).iter_batches(20_000):
        t = pa.Table.from_batches([batch])
        total = np.zeros(t.num_rows, np.int64)
        for c in indexed_build.TEXT_COLS:
            total += lengths[pc.fill_null(t.column(f"{c}_id"), len(lengths) - 1).to_numpy()]
        part = np.cumsum(total) // size
        ends = [0, *(np.flatnonzero(part[1:] != part[:-1]) + 1).tolist(), t.num_rows]
        for lo, hi in zip(ends, ends[1:], strict=False):
            yield t.slice(lo, hi - lo)


def _export(a: dict[str, Any]) -> int:
    """Span rows of some batches, as a landing directory."""
    out = Path(a["out"])
    con = indexed_build._con(a["mem"], 4, out / "spill")
    con.execute("SET preserve_insertion_order = true")
    dirs = [f"{a['home']}/{b['dir']}" for b in a["batches"]]
    runs = [f"{d}/runs.parquet" for d in dirs]
    con.execute(f"CREATE TABLE r AS SELECT * FROM read_parquet({runs})")
    con.execute("CREATE TABLE many AS SELECT trace_id FROM r GROUP BY 1 HAVING count(*) > 1")
    many = pa.array([r[0] for r in con.execute("SELECT trace_id FROM many").fetchall()], pa.string())
    schema = pq.read_schema(a["schema"])
    (out / "date=0000-00-00").mkdir(parents=True)

    def rows(steps: pa.Table, texts: pa.ChunkedArray) -> pa.Table:
        """Steps with their texts put back, in the columns of the span table."""
        cols = [texts.take(steps.column(f"{c}_id")) if c in indexed_build.TEXT_COLS else steps.column(c)
                for c in schema.names]  # fmt: skip
        return pa.table(cols, names=schema.names).cast(schema)

    n, pieces = 0, []
    for b, d in zip(a["batches"], dirs, strict=True):
        for s in b["shards"]:
            shard = f"{d}/shards/{s:05d}"
            texts = pq.read_table(f"{shard}/texts.parquet", columns=["t"]).column("t")  # row number = text number
            with pq.ParquetWriter(f"{out}/date=0000-00-00/part-{n:05d}.parquet", schema, compression="zstd") as w:
                for t in _portions(f"{shard}/steps.parquet", texts):
                    in_pieces = pc.is_in(t.column("trace_id").cast(pa.string()), many)
                    if pc.any(in_pieces).as_py():
                        pieces.append(rows(t.filter(in_pieces), texts))
                        t = t.filter(pc.invert(in_pieces))
                    if t.num_rows:
                        w.write_table(rows(t, texts))
            n += 1
    if pieces:  # all pieces of a run must lie in one file, in order
        keys = [("trace_id", "ascending"), ("start_time", "ascending"), ("step", "ascending"), ("span_id", "ascending")]
        whole = pa.concat_tables(pieces).sort_by(keys)
        pq.write_table(whole, f"{out}/date=0000-00-00/part-{n:05d}.parquet", compression="zstd", row_group_size=5000)
    con.execute(f"""COPY (SELECT trace_id, any_value(source) AS repo, '0000-00-00' AS day, 0 AS part,
                          arg_max(canonical_bytes, coalesce(n_spans, 0)) AS canonical_bytes,
                          arg_max(sha256, coalesce(n_spans, 0)) AS sha256, max(n_spans) AS n_spans,
                          any_value(format) AS format, any_value(harness) AS harness
                          FROM r WHERE main = trace_id GROUP BY 1) TO '{out}/traces.parquet' (FORMAT parquet)""")
    mixed: dict[str, list[str]] = {}
    for other, main in con.execute("SELECT DISTINCT trace_id, main FROM r WHERE main <> trace_id").fetchall():
        mixed.setdefault(main, []).append(other)
    (out / "files.jsonl").write_text(json.dumps({"file": "all", "mixed_ids": mixed}) + "\n")
    con.close()
    return n


def merge(
    home: Path, numbers: list[int], schema: Path, max_gb: float = 6.0, shard_bytes: int = indexed_build.SHARD_BYTES
) -> dict[str, Any]:
    """Rewrite these batches as one. ``schema``: any file of the span table, for its columns.

    The old directories stay for readers that opened an earlier catalog; ``sweep`` removes them."""
    t0 = time.time()
    chosen = [b for b in catalog(home)["batches"] if b["id"] in numbers]
    if len(chosen) != len(set(numbers)):
        raise ValueError("not all of these batches are in the store")
    number = _next(home)
    root, landing = home / "batches" / f"{number:05d}", home / f"landing-{number:05d}"
    shutil.rmtree(landing, ignore_errors=True)
    landing.mkdir(parents=True)
    _one(_export, {"home": str(home), "batches": chosen, "out": str(landing), "schema": str(schema),
                   "mem": max_gb * 0.6}, max_gb, "export")  # fmt: skip
    indexed_build.run(root, landing, max_gb=max_gb, quiet=True, shard_bytes=shard_bytes)
    shutil.rmtree(landing)
    while True:
        cat = catalog(home)
        rest = [b for b in cat["batches"] if b["id"] not in numbers]
        if len(rest) + len(chosen) != len(cat["batches"]):
            raise Conflict("one of the merged batches was replaced meanwhile")
        try:
            version = publish(home, sorted([*rest, entry(home, number)], key=lambda b: b["id"]), cat["version"])
            break
        except Conflict:
            continue
    return {"merged": len(chosen), "into": number, "version": version, "bytes_before": sum(b["bytes"] for b in chosen),
            "bytes_after": entry(home, number)["bytes"], "seconds": round(time.time() - t0, 2)}  # fmt: skip


def sweep(home: Path) -> int:
    """Delete batch directories that the catalog does not name. Only when no reader uses an older catalog."""
    keep = {b["dir"] for b in catalog(home)["batches"]}
    gone = [p for p in (home / "batches").iterdir() if p.is_dir() and f"batches/{p.name}" not in keep]
    for p in gone:
        shutil.rmtree(p)
    return len(gone)


KIND_FILES = {"runs": ("runs.parquet", "by_source.parquet", "rterms.parquet", "continued.parquet", "built.json")}


def sync(home: Path | str, cache: Path, kinds: tuple[str, ...]) -> dict[str, Any]:
    """Copy what ``cache`` lacks of these kinds of files from a store on S3, batch by batch, and drop batches that
    are no longer in the catalog. Readers use a copy only once all files of its kind are there."""
    from concurrent.futures import ThreadPoolExecutor

    place, cat, t0 = Place(home), catalog(home), time.time()

    def fetch(name: str) -> int:
        to = cache / name
        to.parent.mkdir(parents=True, exist_ok=True)
        with place.open(f"{place.root}/{name}") as src, open(f"{to}.part", "wb") as out:
            while data := src.read(8 << 20):
                out.write(data)
        os.replace(f"{to}.part", to)
        return to.stat().st_size

    size = 0
    for b in cat["batches"]:
        for k in kinds:
            mark = cache / b["dir"] / f".has-{k}"
            if mark.exists():
                continue
            names = [f"{b['dir']}/shards/{s:05d}/{k}.parquet" for s in b["shards"]]
            if k in KIND_FILES:
                optional = () if b["continued"] else ("continued.parquet",)
                names = [f"{b['dir']}/{n}" for n in KIND_FILES[k] if n not in optional]
            with ThreadPoolExecutor(16) as ex:
                size += sum(ex.map(fetch, names))
            mark.touch()
    keep = {b["dir"] for b in cat["batches"]}
    for p in (cache / "batches").glob("*"):
        if p.is_dir() and f"batches/{p.name}" not in keep:
            shutil.rmtree(p)
    return {"bytes": size, "seconds": round(time.time() - t0, 2), "version": cat["version"]}
