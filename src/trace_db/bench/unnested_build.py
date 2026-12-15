"""Build the unnested store (``adapters/parquet_unnested.py``) from a batch of the indexed store.

Runs, shards and steps stay as they are (hard links): a step still names its texts by number. What changes is
behind the number, and the index:

- ``records``  for every text of the old shard the numbers of its parts: first its shape (-1: kept as it is), then
  its strings
  (``trace_db.unnest``).
- ``strings``  every distinct string and shape of the shard once, in order of first use, in blocks of about 1 MB that
  end between two records.
- ``index/``   one inverted index for the whole batch: a row per (word, shard) with its strings, sorted by word and
  cut into
  files by ranges of words. ``index.parquet`` lists the row groups of these files.
- ``vocab``    every word once, spelled backwards, for words of which only the end is known.

Every record is put together again from the finished files and compared with the original.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths
from trace_db.bench.indexed_build import FOLD_SQL, LONG, MAX_TERM, WORD, _con, gram_hashes
from trace_db.bench.memory import GB

BLOCK_BYTES = 1 << 20
LEVEL = 9
RECORD_ROWS = 20_000
GROUP_POSTINGS, GROUP_ROWS = 500_000, 30_000  # of the merged index
PARTS = 256


def store_dir() -> Path:
    return paths.SHARED / "stores" / "v3-full" / "parquet_unnested"


def _records(path: Path, rows: int = 64) -> Iterator[str]:
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    for i in range(0, f.metadata.num_row_groups, rows):
        t = f.read_row_groups(range(i, min(f.metadata.num_row_groups, i + rows)), columns=["t"], use_threads=False)
        for c in t.column("t").chunks:
            for j in range(0, len(c), 2000):
                yield from c.slice(j, 2000).to_pylist()


def _shard(a: dict[str, Any]) -> dict[str, Any]:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from trace_db.unnest import join, split

    t0 = time.time()
    src, out = Path(a["src"]), Path(a["out"])
    tmp = out.with_suffix(".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    os.link(src / "steps.parquet", tmp / "steps.parquet")

    # 1. take the records apart
    seen: dict[bytes, int] = {}
    block: list[str] = []
    held = first = raw = as_is = n = 0
    n_strings = a["n_strings"]  # searched records of the old shard come first
    searched = None
    texts_of: list[list[int]] = []
    s_schema = pa.schema([("text", pa.int32()), ("t", pa.large_string())])
    r_schema = pa.schema([("text", pa.int32()), ("parts", pa.list_(pa.int32()))])
    sw = pq.ParquetWriter(tmp / "strings.parquet", s_schema, compression="zstd", compression_level=LEVEL,
                          use_dictionary=False, write_statistics=["text"], data_page_size=1 << 30)  # fmt: skip
    rw = pq.ParquetWriter(tmp / "records.parquet", r_schema, compression="zstd", use_dictionary=False,
                          column_encoding={"text": "DELTA_BINARY_PACKED", "parts.list.element": "DELTA_BINARY_PACKED"},
                          write_statistics=["text"])  # fmt: skip

    def number(s: str) -> int:
        nonlocal held, raw
        data = s.encode()
        key = hashlib.blake2b(data, digest_size=16).digest()
        k = seen.get(key)
        if k is None:
            k = seen[key] = len(seen)
            block.append(s)
            held += len(data)
            raw += len(data)
        return k

    def flush() -> None:
        nonlocal held, first
        if block:
            t = pa.table({"text": pa.array(range(first, first + len(block)), pa.int32()),
                          "t": pa.array(block, pa.large_string())})  # fmt: skip
            sw.write_table(t, row_group_size=len(block))
            first += len(block)
            block.clear()
            held = 0

    def flush_records() -> None:
        lo = n - len(texts_of)
        rw.write_table(
            pa.table({"text": pa.array(range(lo, n), pa.int32()), "parts": pa.array(texts_of, pa.list_(pa.int32()))})
        )
        texts_of.clear()

    for r in _records(src / "texts.parquet"):
        if n == n_strings:
            searched = len(seen)
        got = split(r)
        if got is None:
            as_is += 1
            texts_of.append([-1, number(r)])
        else:
            texts_of.append([number(got[0]), *map(number, got[1])])
        n += 1
        if held >= BLOCK_BYTES:
            flush()
        if len(texts_of) == RECORD_ROWS:
            flush_records()
    if searched is None:
        searched = len(seen)
    flush()
    flush_records()
    sw.close()
    rw.close()
    strings = len(seen)
    seen.clear()

    # 2. put every record together again, from the files
    f = pq.ParquetFile(tmp / "strings.parquet")
    ends = [0]
    for i in range(f.metadata.num_row_groups):
        ends.append(ends[-1] + f.metadata.row_group(i).num_rows)
    everything = f.read(columns=["t"]).column("t").combine_chunks()
    recs = pq.ParquetFile(tmp / "records.parquet")
    old = _records(src / "texts.parquet")
    back = 0
    for i in range(recs.metadata.num_row_groups):
        parts = recs.read_row_group(i, columns=["parts"]).column("parts").combine_chunks()
        for j in range(0, len(parts), 500):
            some = parts.slice(j, 500)
            ids = pc.unique(some.flatten())
            ids = ids.filter(pc.greater_equal(ids, 0))
            at = dict(zip(ids.to_pylist(), everything.take(ids).to_pylist(), strict=True))
            for p in some.to_pylist():
                rec = at[p[1]] if p[0] < 0 else join(at[p[0]], [at[x] for x in p[1:]])
                if rec != next(old):
                    raise RuntimeError(f"shard {a['shard']}: record {back} differs")
                back += 1
    if back != n or next(old, None) is not None:
        raise RuntimeError(f"shard {a['shard']}: {back} of {n} records")
    del everything

    # 3. the words of the searched strings, one row per word
    con = _con(a["mem"], a["threads"], tmp / "spill")
    con.execute("CREATE TEMP TABLE w (term VARCHAR, text INTEGER)")
    cuts = [0]
    size = 0
    for i in range(f.metadata.num_row_groups):
        size += f.metadata.row_group(i).total_byte_size
        if size > 192 << 20:
            cuts.append(ends[i + 1])
            size = 0
    for lo, hi in zip(cuts, [*cuts[1:], strings], strict=True):
        hi = min(hi, searched)
        if lo < hi:
            con.execute(f"""INSERT INTO w SELECT DISTINCT CASE WHEN strlen(x) > {MAX_TERM} THEN '{LONG}' ELSE x END,
                       text
                FROM (SELECT text, unnest(list_distinct(regexp_extract_all({FOLD_SQL}, '{WORD}'))) AS x
                      FROM read_parquet('{tmp}/strings.parquet') WHERE text >= {lo} AND text < {hi})""")
    posts = con.execute("SELECT count(*) FROM w").fetchall()[0][0]
    con.execute("SET preserve_insertion_order = true")
    con.execute(f"""COPY (SELECT term, {a["shard"]}::INTEGER AS shard, count(*)::INTEGER AS n,
                          list(text ORDER BY text) AS ids
                          FROM w GROUP BY 1 ORDER BY 1)
                    TO '{tmp}/words.parquet' (FORMAT parquet, COMPRESSION zstd, PARQUET_VERSION v2,
                                                     ROW_GROUP_SIZE 20000)""")
    _long(con, tmp, LONG)
    con.close()
    shutil.rmtree(tmp / "spill", ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    return {"shard": a["shard"], "records": n, "as_is": as_is, "strings": strings, "searched": searched, "raw": raw,
            "postings": posts, "bytes": {p.stem: p.stat().st_size for p in out.glob("*.parquet")},
            "seconds": round(time.time() - t0, 1)}  # fmt: skip


def _long(con: Any, tmp: Path, word: str) -> None:
    """``long.parquet``: fingerprints of the words too long for the index, as in ``indexed_build.long_words``."""
    import re

    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from trace_db.bench.indexed_build import fold

    pattern = re.compile(rf"[a-z0-9_]{{{MAX_TERM + 1},}}")
    out, done = [], []
    ids = [r[0] for r in con.execute("SELECT text FROM w WHERE term = $1 ORDER BY 1", [word]).fetchall()]
    f = pq.ParquetFile(tmp / "strings.parquet")
    ends = np.cumsum([f.metadata.row_group(i).num_rows for i in range(f.metadata.num_row_groups)])
    groups = np.searchsorted(ends, np.array(ids, np.int64), side="right")
    for g in np.unique(groups).tolist():
        t = f.read_row_group(g, use_threads=False)
        lo = t.column("text")[0].as_py()
        for k in np.array(ids)[groups == g].tolist():
            x = t.column("t")[k - lo].as_py()
            h = np.unique(gram_hashes(("^" + "$^".join(pattern.findall(fold(x))) + "$").encode()))
            size = max(8, int(len(h) * 1.44 / 8) + 1)
            bits = np.zeros(size * 8, np.uint8)
            bits[(h * np.uint64(size * 8)) >> np.uint64(32)] = 1
            out.append(np.packbits(bits, bitorder="little").tobytes())
            done.append(k)
    t = pa.table({"text": pa.array(done, pa.int32()), "bits": pa.array(out, pa.large_binary())})
    pq.write_table(t, tmp / "long.parquet", compression="none", use_dictionary=False, write_statistics=False)


def _merge(a: dict[str, Any]) -> dict[str, Any]:
    """One file of the merged index: the words from ``lo`` up to ``hi``, of all shards.

    ``name``: the shards' lists to merge (``words``; ``pairs`` for ``pairs_build``); ``vocab``: also list the words."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out = Path(a["out"])
    con = _con(a["mem"], a["threads"], out.with_suffix(".spill"))
    con.execute("SET preserve_insertion_order = true")
    q = "'{}'".format  # a pair of words may hold quotes and control characters
    where = f"term >= {q(a['lo'].replace(chr(39), chr(39) * 2))}" + (
        f" AND term < {q(a['hi'].replace(chr(39), chr(39) * 2))}" if a["hi"] else ""
    )
    files = f"{a['root']}/shards/*/{a.get('name', 'words')}.parquet"
    reader = con.sql(f"SELECT term, shard, n, ids FROM read_parquet('{files}') WHERE {where} "
                     "ORDER BY term, shard").to_arrow_reader(20_000)  # fmt: skip
    schema = pa.schema([("term", pa.string()), ("shard", pa.int32()), ("n", pa.int32()), ("ids", pa.list_(pa.int32()))])
    rows = posts = 0
    firsts: list[tuple[str, str, int, int]] = []
    words = []
    with pq.ParquetWriter(f"{out}.tmp", schema, compression="zstd", use_dictionary=["term"], write_statistics=["term"],
                          column_encoding={"shard": "DELTA_BINARY_PACKED", "ids.list.element": "DELTA_BINARY_PACKED"},
                          data_page_size=1 << 18) as w:  # fmt: skip
        hold: list[Any] = []
        held = held_rows = 0

        def flush() -> None:
            nonlocal held, held_rows
            if hold:
                t = pa.Table.from_batches(hold).cast(schema).combine_chunks()
                w.write_table(t, row_group_size=t.num_rows)
                firsts.append((t.column("term")[0].as_py(), t.column("term")[-1].as_py(), t.num_rows, held))
                hold.clear()
                held = held_rows = 0

        for b in reader:
            if a.get("vocab", True):
                words.append(
                    pa.table({"term": b.column(0), "n": b.column(2)}).group_by("term").aggregate([("n", "sum")])
                )
            rows += b.num_rows
            total = pc.cumulative_sum(b.column(2).cast(pa.int64())).to_numpy()
            at = 0
            while at < b.num_rows:
                base = int(total[at - 1]) if at else 0
                to = int(total.searchsorted(base + GROUP_POSTINGS - held, side="left")) + 1
                to = min(to, b.num_rows, at + GROUP_ROWS - held_rows)
                hold.append(b.slice(at, to - at))
                held += int(total[to - 1]) - base
                held_rows += to - at
                posts += int(total[to - 1]) - base
                at = to
                if held >= GROUP_POSTINGS or held_rows >= GROUP_ROWS:
                    flush()
        flush()
    if words:
        v = pa.concat_tables(words)
        con.register("v", v)
        con.execute(f"""COPY (SELECT reverse(term) AS term, sum(n_sum)::BIGINT AS n FROM v GROUP BY 1 ORDER BY 1)
                        TO '{out}.vocab' (FORMAT parquet, COMPRESSION zstd)""")
    con.close()
    shutil.rmtree(out.with_suffix(".spill"), ignore_errors=True)
    os.replace(f"{out}.tmp", out)
    return {"part": a["part"], "rows": rows, "postings": posts, "bytes": out.stat().st_size, "groups": firsts}


def _finish(a: dict[str, Any]) -> int:
    root = Path(a["root"])
    con = _con(a["mem"], a["threads"], root / "vocab.spill")
    con.execute("SET preserve_insertion_order = true")
    con.execute(f"""COPY (SELECT term, n FROM read_parquet('{root}/index/*.vocab') ORDER BY 1)
                    TO '{root}/vocab.parquet' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 60000)""")
    con.close()
    shutil.rmtree(root / "vocab.spill", ignore_errors=True)
    return (root / "vocab.parquet").stat().st_size


def _bounds(root: Path, parts: int, name: str = "words") -> list[str]:
    """Words that cut the index into parts of about equal work, from the statistics of the shards' files."""
    import duckdb

    con = duckdb.connect(config={"memory_limit": "4GB"})
    rows = con.execute(f"""SELECT stats_min_value AS t, sum(row_group_bytes) AS b
        FROM parquet_metadata('{root}/shards/*/{name}.parquet') WHERE path_in_schema = 'term' GROUP BY 1 ORDER BY 1""").fetchall()  # noqa: E501
    total, out, acc = sum(r[1] for r in rows), [""], 0
    for t, b in rows:
        if acc >= total * len(out) / parts and t > out[-1]:
            out.append(t)
        acc += b
    return out


def run(
    src: Path, root: Path, only: list[int] | None = None, max_gb: float = 12.0, workers: int = 10
) -> dict[str, Any]:
    (root / "shards").mkdir(parents=True, exist_ok=True)
    (root / "index").mkdir(exist_ok=True)
    old: dict[int, Any] = {}
    for line in (src / "shards.jsonl").read_text().splitlines():
        v = json.loads(line)
        old[v["shard"]] = v
    t0 = time.time()
    peak = 0

    def each(fn: Any, jobs: list[guarded.Job], what: str, n: int) -> Iterator[Any]:
        nonlocal peak
        lim = guarded.Limits(budget=int(max_gb * GB), min_free=8 * GB, workers=n, large=0.5)
        for k, r in enumerate(guarded.run(fn, jobs, lim), 1):
            if r.status != "ok":
                raise RuntimeError(f"{what} {r.id} {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
            peak = max(peak, r.peak)
            if k % max(1, len(jobs) // 20) == 0 or k == len(jobs):
                print(f"{datetime.now():%H:%M} {what} [{k}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min, "
                      f"largest job {peak / GB:.1f} GB", flush=True)  # fmt: skip
            yield r.value

    jobs = []
    for s, v in sorted(old.items()):
        if (only and s not in only) or (root / "shards" / f"{s:05d}").exists():
            continue
        a = {"shard": s, "src": str(src / "shards" / f"{s:05d}"), "out": str(root / "shards" / f"{s:05d}"),
             "n_strings": v["searched"], "mem": 1.2, "threads": 2}  # fmt: skip
        jobs.append(guarded.Job(f"{s:05d}", a, int((0.5 + 1.1 * v["raw"] / GB) * GB)))
    with (root / "shards.jsonl").open("a") as f:
        for v in each(_shard, jobs, "shard", workers):
            f.write(json.dumps(v) + "\n")
            f.flush()
    done = root / "index" / "parts.json"
    if not done.exists():
        bounds = _bounds(root, 8 if only else PARTS)
        jobs = [guarded.Job(f"{i:03d}", {"part": i, "lo": lo, "hi": hi, "root": str(root), "out": str(root / "index" / f"{i:03d}.parquet"),  # noqa: E501
                                         "mem": 3.5, "threads": 2}, int(4.6 * GB))
                for i, (lo, hi) in enumerate(zip(bounds, [*bounds[1:], ""], strict=True))]  # fmt: skip
        parts = sorted(each(_merge, jobs, "index", 3), key=lambda p: p["part"])
        list(each(_finish, [guarded.Job("vocab", {"root": str(root), "mem": 8.0, "threads": 8}, 10 * GB)], "vocab", 1))
        done.write_text(json.dumps(parts))
    parts = json.loads(done.read_text())
    import pyarrow as pa
    import pyarrow.parquet as pq

    groups = [(p["part"], g, *x) for p in parts for g, x in enumerate(p["groups"])]
    names = ("part", "grp", "lo", "hi", "rows", "postings")
    pq.write_table(
        pa.table({k: [g[i] for g in groups] for i, k in enumerate(names)}), root / "index.parquet", compression="zstd"
    )
    by = {v["shard"]: v for v in map(json.loads, (root / "shards.jsonl").read_text().splitlines())}
    if sum(v["postings"] for v in by.values()) != sum(p["postings"] for p in parts):
        raise RuntimeError("the merged index does not hold the postings of the shards")
    pq.write_table(
        pa.table({"shard": sorted(by), "searched": [by[s]["searched"] for s in sorted(by)]}), root / "sizes.parquet"
    )
    for name in ("runs.parquet", "by_source.parquet"):
        if not (root / name).exists():
            os.link(src / name, root / name)
    for p in (root / "index").glob("*.vocab"):
        p.unlink()
    size: dict[str, int] = {}
    for v in by.values():
        for k, b in v["bytes"].items():
            if k != "words":  # the shards' own lists are only input for the merged index
                size[k] = size.get(k, 0) + b
    size |= {"index": sum(p["bytes"] for p in parts), "vocab": (root / "vocab.parquet").stat().st_size,
             "runs": sum((root / x).stat().st_size for x in ("runs.parquet", "by_source.parquet"))}  # fmt: skip
    out = {"built": datetime.now(UTC).isoformat(timespec="seconds"), "shards": len(by), "bytes": size, "total_bytes": sum(size.values()),  # noqa: E501
           **{k: sum(v[k] for v in by.values()) for k in ("records", "as_is", "strings", "raw", "postings")},
           "minutes": round((time.time() - t0) / 60, 1), "largest_job_bytes": peak}  # fmt: skip
    (root / "built.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", type=Path, default=store_dir())
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    source = paths.SHARED / "stores" / "v3-full" / "parquet_indexed" / "batches" / "00000"
    print(
        json.dumps(run(source, args.out, [int(x) for x in args.only.split(",") if x], workers=args.workers)), flush=True
    )
