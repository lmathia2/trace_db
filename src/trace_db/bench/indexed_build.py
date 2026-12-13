"""Build the indexed Parquet store (``adapters/parquet_indexed.py``) from the loaded span table.

Runs are cut into shards by (source, first prompt, trace id), so that runs of the same task lie together.
A shard is self-contained and holds four ordinary Parquet files:

- ``steps``     one row per span, small columns only; each large text is replaced by its number in ``texts``.
- ``texts``     every distinct text of the shard once, in order of first use, in small row groups.
- ``terms``     the words of the searchable texts and how many texts hold each.
- ``postings``  (term, text), sorted: the inverted index.

``runs.parquet`` has one row per run: where it is, and the facts that cohort questions ask for.

Two passes over the data, each a set of independent files: ``_scatter`` cuts every file of the old store by
shard, ``_build`` makes one shard. The old store was checked against the pool's digests run by run, so a shard
is checked against it by comparing a digest of every row (``_digest``).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths
from trace_db.bench.adapters import parquet_pool
from trace_db.bench.memory import GB

SHARD_BYTES = 1 << 30  # canonical JSON per shard
BLOCK_BYTES = 256 << 10  # raw text per row group of ``texts``
STEP_ROWS = 60_000
POSTING_ROWS = 100_000
TERM_ROWS = 20_000
MAX_TERM = 64  # longer words are indexed only as "this text holds a long word"
LONG = "~long"  # "~" never occurs in a word
SEARCHED = ("record", "gen_ai_tool_call_result")
PAYLOAD = ("gen_ai_input_messages", "gen_ai_output_messages", "gen_ai_system_instructions",
           "gen_ai_tool_definitions", "gen_ai_tool_call_arguments")  # fmt: skip
TEXT_COLS = (*SEARCHED, *PAYLOAD)
WORD = "[a-z0-9_]+"


def fold(text: str) -> str:
    """The form in which words are compared. Must agree with ``FOLD_SQL``."""
    return text.replace("İ", "i").lower().replace("ſ", "s")  # like DuckDB, one letter for one


FOLD_SQL = "replace(lower(t), 'ſ', 's')"


def words(text: str) -> list[str]:
    return re.findall(WORD, fold(text))


def store_dir() -> Path:
    """The store: ``catalog.json`` and one directory per batch of runs under ``batches``."""
    return paths.SHARED / "stores" / parquet_pool.TIER / "parquet_indexed"


def _con(mem: float, threads: int, tmp: Path) -> Any:
    import duckdb

    con = duckdb.connect(config={"memory_limit": f"{mem}GB", "threads": threads, "temp_directory": str(tmp)})
    con.execute("SET preserve_insertion_order = false")
    con.execute("SET enable_progress_bar = false")
    return con


# --------------------------------------------------------------------------- plan


def _prompts(a: dict[str, Any]) -> None:
    """Per run of some files: a hash of its first user message, which names the task, and its root span's facts."""
    con = _con(a["mem"], 1, Path(a["out"]).with_suffix(".spill"))
    con.execute(f"""COPY (
        SELECT trace_id,
               min_by(hash(record), (start_time, coalesce(step, -1), span_id))
                 FILTER (WHERE message_role = 'user' AND record <> '') AS prompt,
               min_by(attributes['trace_db.task_id'], (start_time, span_id)) FILTER (WHERE parent_span_id IS NULL) AS task_id,
               min_by(attributes['trace_db.outcome'], (start_time, span_id)) FILTER (WHERE parent_span_id IS NULL) AS outcome
        FROM read_parquet({a["files"]}) GROUP BY 1)
        TO '{a["out"]}.tmp' (FORMAT parquet)""")  # fmt: skip
    con.close()
    os.replace(f"{a['out']}.tmp", a["out"])


def _plan(a: dict[str, Any]) -> None:
    """``plan.parquet``: every trace id, its run number and shard. Run numbers follow the shard order."""
    out = Path(a["out"])
    con = _con(a["mem"], 4, out.with_suffix(".spill"))
    con.execute("CREATE TABLE alias (trace_id VARCHAR, main VARCHAR)")
    if a["mixed"]:
        con.executemany("INSERT INTO alias VALUES (?, ?)", a["mixed"])
    pick = f"WHERE t.day || '/' || t.part IN (SELECT unnest({a['parts']}))" if a["parts"] else ""
    con.execute(f"""CREATE TABLE r AS
        SELECT t.trace_id, coalesce(t.repo, 'Exgentic/traces-v2') AS source, p.prompt, t.canonical_bytes AS bytes
        FROM read_parquet('{a["traces"]}') t LEFT JOIN read_parquet('{a["prompts"]}/*.parquet') p USING (trace_id) {pick}""")
    con.execute(f"""CREATE TABLE o AS SELECT *,
          (row_number() OVER w - 1)::INTEGER AS run, ((sum(bytes) OVER w - bytes) // {a["shard_bytes"]})::INTEGER AS cut
        FROM r WINDOW w AS (ORDER BY source, prompt NULLS FIRST, trace_id ROWS UNBOUNDED PRECEDING)""")
    runs, ids = con.execute("SELECT count(*), count(DISTINCT trace_id) FROM o").fetchall()[0]
    if runs != ids:
        raise RuntimeError(f"{runs} planned runs but {ids} trace ids")
    con.execute(f"""COPY (
        SELECT trace_id, run, (dense_rank() OVER (ORDER BY cut) - 1)::INTEGER AS shard, source, trace_id AS main FROM o
        UNION ALL SELECT a.trace_id, o.run, o.shard, o.source, a.main
        FROM alias a JOIN (SELECT *, (dense_rank() OVER (ORDER BY cut) - 1)::INTEGER AS shard FROM o) o
          ON o.trace_id = a.main
        ORDER BY trace_id) TO '{out}.tmp' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 50000)""")  # fmt: skip
    con.close()
    os.replace(f"{out}.tmp", out)


# --------------------------------------------------------------------------- first pass


def _large(t: Any) -> Any:
    """Texts with 64-bit offsets: a shard can hold more than 2 GB of them."""
    import pyarrow as pa

    for c in TEXT_COLS:
        i = t.schema.get_field_index(c)
        t = t.set_column(i, pa.field(c, pa.large_string()), t.column(c).cast(pa.large_string()))
    return t


def _scatter(a: dict[str, Any]) -> list[tuple[int, int, int]]:
    """Cut one file into one Arrow batch per shard. Returns (shard, batch number, raw bytes)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    out = Path(a["out"])
    src = pq.read_table(a["file"], partitioning=None)
    src = _large(src).combine_chunks()
    con = _con(1.0, 2, out.with_suffix(".spill"))
    ids = pa.table({"trace_id": src.column("trace_id").unique().cast(pa.string())})
    con.register("ids", ids)
    plan = con.sql(f"SELECT trace_id, run, shard, source FROM read_parquet('{a['plan']}') "
                       "WHERE trace_id IN (SELECT trace_id FROM ids)").to_arrow_table()  # fmt: skip
    con.close()
    at = pc.index_in(src.column("trace_id").cast(pa.string()), plan.column("trace_id").combine_chunks())
    if at.null_count:
        raise RuntimeError(f"{at.null_count} rows of {a['file']} belong to no planned run")
    run, shard = plan.column("run").take(at), plan.column("shard").take(at)
    src = src.append_column("run", run).append_column("source", plan.column("source").take(at))
    n = pa.array(range(src.num_rows), pa.int64())  # rows of a run keep their order
    order = pc.sort_indices(pa.table({"s": shard, "r": run, "n": n}),
                            sort_keys=[("s", "ascending"), ("r", "ascending"), ("n", "ascending")])  # fmt: skip
    counts = sorted((x["values"], x["counts"]) for x in pc.value_counts(shard.combine_chunks()).to_pylist())
    pieces: list[Any] = []
    pos = 0
    tmp = out.with_suffix(".tmp")
    opts = pa.ipc.IpcWriteOptions(compression="zstd")
    with pa.OSFile(str(tmp), "wb") as f, pa.ipc.new_file(f, src.schema, options=opts) as w:
        for s, k in counts:
            t = src.take(order.slice(pos, k)).combine_chunks()
            pos += k
            (batch,) = t.to_batches()
            w.write_batch(batch)
            pieces.append((s, len(pieces), batch.nbytes))
    os.replace(tmp, out)
    out.with_suffix(".json").write_text(json.dumps(pieces))
    return pieces


# --------------------------------------------------------------------------- second pass

_ROW = """hash(run, source, trace_id, span_id, parent_span_id, trace_state, flags, name, kind, epoch_ns(start_time), epoch_ns(end_time),
    status_code, status_message, service_name, resource_attributes::VARCHAR, resource_attributes_typed::VARCHAR,
    scope_name, scope_version, gen_ai_operation_name, gen_ai_request_model, gen_ai_response_model, gen_ai_provider_name,
    gen_ai_conversation_id, gen_ai_usage_input_tokens, gen_ai_usage_output_tokens, gen_ai_tool_name, gen_ai_tool_call_id,
    error_type, message_role, step, attributes::VARCHAR, attributes_typed::VARCHAR, events::VARCHAR, links::VARCHAR,
    {texts})"""  # fmt: skip


def _digest(con: Any, rel: str, texts: list[str]) -> tuple[Any, ...]:
    """Order-free digest of all rows: every column, texts by their hash."""
    row = _ROW.format(texts=", ".join(texts))
    out: tuple[Any, ...] = con.execute(f"SELECT count(*), sum({row}::HUGEINT), bit_xor({row}) FROM {rel}").fetchall()[0]
    return out


def _gather(a: dict[str, Any]) -> Any:
    import pyarrow as pa

    got = []
    for name, i in a["pieces"]:
        with pa.memory_map(f"{a['cut']}/{name}.arrow") as f:
            got.append(pa.ipc.open_file(f).get_batch(i))
    return pa.Table.from_batches(got)


def _build(a: dict[str, Any]) -> dict[str, Any]:
    """One shard. Steps are sorted by run; texts are numbered in order of first use."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    t0 = time.time()
    out, tmp = Path(a["out"]), Path(a["out"]).with_suffix(".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    con = _con(a["mem"], a["threads"], tmp / "spill")
    rows = _gather(a)
    n = pa.array(range(rows.num_rows), pa.int64())
    # a run lies in one piece, so (run, position) restores its order
    order = pc.sort_indices(pa.table({"r": rows.column("run"), "n": n}),
                            sort_keys=[("r", "ascending"), ("n", "ascending")])  # fmt: skip
    small = rows.select([c for c in rows.column_names if c not in TEXT_COLS]).take(order)

    # 1. number the distinct texts; nothing copies a text more than once
    uses, sizes = [], {}
    for k, c in enumerate(TEXT_COLS):
        col = rows.column(c)
        if col.null_count == len(col):
            continue
        con.register("col", pa.table({"n": n, "t": col}))
        con.execute(f"CREATE OR REPLACE TEMP TABLE h{k} AS SELECT n, md5_number(t) AS h, strlen(t) AS len FROM col "
                    "WHERE t IS NOT NULL")  # fmt: skip
        con.unregister("col")
        uses.append(f"SELECT {k} AS k, n, h, len FROM h{k}")
        sizes[c] = con.execute(f"SELECT count(*), coalesce(sum(len), 0)::BIGINT FROM h{k}").fetchall()[0]
    con.register("ord", pa.table({"n": order.cast(pa.int64()), "pos": n}))
    con.execute(
        f"""CREATE TEMP TABLE u AS SELECT k, n, pos, h, len FROM ({" UNION ALL ".join(uses)}) JOIN ord USING (n)"""
    )
    # searchable texts first, so that their numbers are dense
    con.execute(f"""CREATE TEMP TABLE d AS
        SELECT h, len, searched, (row_number() OVER (ORDER BY searched DESC, pos, k) - 1)::INTEGER AS text,
               n, k, ((sum(len) OVER (ORDER BY searched DESC, pos, k) - len) // {BLOCK_BYTES})::INTEGER AS cut
        FROM (SELECT h, len, min(k) < {len(SEARCHED)} AS searched, min(pos) AS pos,
                     arg_min(k, (pos, k)) AS k, arg_min(n, (pos, k)) AS n
              FROM u GROUP BY h, len)""")
    ids = con.sql("SELECT u.pos, u.k, d.text FROM u JOIN d USING (h, len)").to_arrow_table()
    n_texts, n_searched, raw = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE searched), coalesce(sum(len), 0)::BIGINT FROM d").fetchall()[0]  # fmt: skip

    # 2. steps
    for k, c in enumerate(TEXT_COLS):
        mine = ids.filter(pc.equal(ids.column("k"), k))
        pos = pc.index_in(n, mine.column("pos").cast(pa.int64()).combine_chunks())
        small = small.append_column(f"{c}_id", mine.column("text").combine_chunks().take(pos))
    pq.write_table(small, tmp / "steps.parquet", compression="zstd", compression_level=3, row_group_size=STEP_ROWS,
                   use_dictionary=[c for c in small.column_names if c != "span_id"])  # fmt: skip

    # 3. texts, in small row groups
    tidx = con.sql("SELECT text, k, n, cut FROM d ORDER BY text").to_arrow_table().combine_chunks()
    cols = [rows.column(c) for c in TEXT_COLS]
    schema = pa.schema([("text", pa.int32()), ("t", pa.large_string())])
    cuts = tidx.column("cut").to_numpy()
    starts = [0, *(int(i) + 1 for i in (cuts[1:] != cuts[:-1]).nonzero()[0]), len(cuts)] if len(cuts) else [0]
    kn, nn = tidx.column("k").to_numpy(), tidx.column("n").to_numpy()
    with pq.ParquetWriter(tmp / "texts.parquet", schema, compression="zstd", compression_level=3,
                          use_dictionary=False, write_statistics=["text"]) as w:  # fmt: skip
        for i in range(0, len(starts) - 1, 128):  # taking many blocks at once: each call costs the same
            ends = starts[i : i + 129]
            lo, hi = ends[0], ends[-1]
            parts = []
            for k in sorted(set(kn[lo:hi].tolist())):
                at = (kn[lo:hi] == k).nonzero()[0]
                got = cols[k].take(pa.array(nn[lo:hi][at]))
                parts.append(pa.table({"text": pa.array(at + lo, pa.int32()), "t": got}))
            t = pa.concat_tables(parts)
            if len(parts) > 1:
                t = t.sort_by("text")
            t = t.cast(schema).combine_chunks()
            for x, y in zip(ends, ends[1:], strict=False):
                w.write_table(t.slice(x - lo, y - x), row_group_size=y - x)

    # 4. the inverted index of the searchable texts
    con.register("orig", rows)
    before = _digest(con, "orig", [f"md5_number({c})" for c in TEXT_COLS])
    con.unregister("orig")
    del rows, cols, small, ids, tidx
    last = n_searched - 1
    src = f"read_parquet('{tmp}/texts.parquet')"
    con.execute("CREATE TEMP TABLE w (term VARCHAR, text INTEGER)")
    step = max(1, n_searched // a["index_parts"] + 1)
    for lo in range(0, n_searched, step):
        hi = min(last, lo + step - 1)
        con.execute(f"""INSERT INTO w SELECT DISTINCT CASE WHEN strlen(x) > {MAX_TERM} THEN '{LONG}' ELSE x END, text
            FROM (SELECT text, unnest(list_distinct(regexp_extract_all({FOLD_SQL}, '{WORD}'))) AS x FROM {src}
                  WHERE text BETWEEN {lo} AND {hi})""")
    con.execute("CREATE TEMP TABLE terms AS SELECT term, count(*)::INTEGER AS texts FROM w GROUP BY 1")
    post = con.execute("SELECT count(*) FROM w").fetchall()[0][0]
    con.execute("SET preserve_insertion_order = true")
    con.execute(f"""COPY (SELECT term, texts FROM terms ORDER BY term) TO '{tmp}/terms.parquet'
                    (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE {TERM_ROWS})""")
    con.execute(f"""COPY (SELECT term, text FROM w ORDER BY term, text) TO '{tmp}/postings.parquet'
                    (FORMAT parquet, COMPRESSION zstd, PARQUET_VERSION v2, ROW_GROUP_SIZE {POSTING_ROWS})""")
    con.execute("DROP TABLE w")
    long_words(tmp)

    # 5. the shard must hold exactly the rows it was given
    con.execute(f"CREATE TEMP TABLE m AS SELECT text, md5_number(t) AS h FROM {src}")
    joins = " ".join(f"LEFT JOIN m AS m{k} ON m{k}.text = s.{c}_id" for k, c in enumerate(TEXT_COLS))
    after = _digest(con, f"(SELECT s.*, {', '.join(f'm{k}.h AS t{k}' for k in range(len(TEXT_COLS)))} "
                         f"FROM read_parquet('{tmp}/steps.parquet') s {joins})", [f"t{k}" for k in range(len(TEXT_COLS))])  # fmt: skip
    if before != after:
        raise RuntimeError(f"shard {a['shard']} differs from its rows: {before} {after}")
    con.close()
    shutil.rmtree(tmp / "spill", ignore_errors=True)
    shutil.rmtree(out, ignore_errors=True)
    os.replace(tmp, out)
    size = {p.stem: p.stat().st_size for p in out.glob("*.parquet")}
    return {"shard": a["shard"], "rows": before[0], "texts": n_texts, "searched": n_searched,
            "raw": raw, "given": {k: v[1] for k, v in sizes.items()}, "postings": post, "bytes": size,
            "seconds": round(time.time() - t0, 1)}  # fmt: skip


def gram_hashes(data: bytes) -> Any:
    """A hash for every four bytes in a row."""
    import numpy as np

    b = np.frombuffer(data, np.uint8).astype(np.uint32)
    if len(b) < 4:
        return np.empty(0, np.uint64)
    x = b[:-3] | b[1:-2] << 8 | b[2:-1] << 16 | b[3:] << 24
    return (x * np.uint32(2654435761)).astype(np.uint64)


def long_words(shard: Path) -> int:
    """``long.parquet``: for every searchable text with words of more than ``MAX_TERM`` letters (mostly encoded
    images), a fingerprint of those words: one bit per hash of four letters in a row, half of the bits set. The
    ends of a word count as letters. A search skips the texts whose fingerprint lacks letters of the search word."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    post = pq.read_table(shard / "postings.parquet", columns=["text"], filters=[("term", "=", LONG)])
    ids = post.column("text").combine_chunks()
    pattern, out, done = re.compile(rf"[a-z0-9_]{{{MAX_TERM + 1},}}"), [], []
    f = pq.ParquetFile(shard / "texts.parquet")
    ends = np.cumsum([f.metadata.row_group(i).num_rows for i in range(f.metadata.num_row_groups)])
    groups = np.unique(np.searchsorted(ends, ids.to_numpy(), side="right")).tolist()
    for i in range(0, len(groups), 32):
        t = f.read_row_groups(groups[i : i + 32], use_threads=False)
        t = t.filter(pc.is_in(t.column("text"), ids))
        for n, x in zip(t.column("text").to_pylist(), t.column("t").to_pylist(), strict=True):
            h = np.unique(gram_hashes(("^" + "$^".join(pattern.findall(fold(x))) + "$").encode()))
            size = max(8, int(len(h) * 1.44 / 8) + 1)
            bits = np.zeros(size * 8, np.uint8)
            bits[(h * np.uint64(size * 8)) >> np.uint64(32)] = 1
            out.append(np.packbits(bits, bitorder="little").tobytes())
            done.append(n)
    if len(done) != len(ids):
        raise RuntimeError(f"{shard}: {len(ids)} texts with long words, found {len(done)}")
    t = pa.table({"text": pa.array(done, pa.int32()), "bits": pa.array(out, pa.large_binary())})
    tmp = shard / "long.parquet.tmp"
    pq.write_table(t, tmp, compression="none", use_dictionary=False, write_statistics=False)
    os.replace(tmp, shard / "long.parquet")
    return (shard / "long.parquet").stat().st_size


def _word_lists(a: dict[str, Any]) -> int:
    """One sorted list of the words of all shards, and one sorted by the words spelled backwards, so that words
    with a given end are found as fast as words with a given beginning."""
    root = Path(a["root"])
    src = f"""(SELECT term, parse_filename(parse_path(filename)[-2])::INTEGER AS shard, texts
               FROM read_parquet('{root}/shards/*/terms.parquet', filename = true))"""
    size = 0
    for name, word in (("terms", "term"), ("rterms", "reverse(term)")):
        to = root / f"{name}.parquet"
        if not to.exists():
            con = _con(a["mem"], a["threads"], root / "terms.spill")
            con.execute(f"""COPY (SELECT {word} AS term, shard, texts FROM {src} WHERE term <> '{LONG}' ORDER BY 1, 2)
                            TO '{to}.tmp' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 60000)""")
            con.close()
            os.replace(f"{to}.tmp", to)
        size += to.stat().st_size
    shutil.rmtree(root / "terms.spill", ignore_errors=True)
    return size


def _runs(a: dict[str, Any]) -> int:
    """``runs.parquet`` (sorted by trace id) and ``by_source.parquet`` (the same rows by source).

    One row per trace id, so a document with two trace ids has two rows with the same run number."""
    root = Path(a["root"])
    con = _con(a["mem"], 6, root / "runs.spill")
    chat, tool = "gen_ai_operation_name = 'chat'", "gen_ai_operation_name = 'execute_tool'"
    con.execute(f"""CREATE TABLE f AS
        SELECT trace_id, any_value(run) AS run, any_value(source) AS source, count(*) AS n_rows,
               min(start_time) AS first_time, max(end_time) AS last_time,
               count(*) FILTER (WHERE {chat}) AS calls, count(*) FILTER (WHERE {chat} AND status_code = 2) AS call_errors,
               count(*) FILTER (WHERE {tool}) AS tools, count(*) FILTER (WHERE {tool} AND status_code = 2) AS tool_errors,
               sum(gen_ai_usage_input_tokens) FILTER (WHERE {chat})::BIGINT AS input_tokens,
               count(*) FILTER (WHERE parent_span_id IS NULL) AS roots,
               any_value(epoch_ns(end_time) - epoch_ns(start_time)) FILTER (WHERE parent_span_id IS NULL) AS root_ns
        FROM read_parquet('{root}/shards/*/steps.parquet') GROUP BY 1""")
    con.execute(f"""CREATE TABLE r AS
        SELECT f.*, p.main, p.shard, t.day, t.canonical_bytes, t.n_spans, t.sha256, t.format, t.harness,
               q.task_id, q.outcome
        FROM f JOIN read_parquet('{root}/plan.parquet') p USING (trace_id)
        LEFT JOIN read_parquet('{a["traces"]}') t USING (trace_id)
        LEFT JOIN read_parquet('{a["prompts"]}/*.parquet') q USING (trace_id)""")
    n: int = con.execute("SELECT count(*) FROM r").fetchall()[0][0]
    for name, by in (("runs", "trace_id"), ("by_source", "source, run")):
        con.execute(f"""COPY (SELECT * FROM r ORDER BY {by}) TO '{root}/{name}.parquet.tmp'
                        (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 20000)""")
        os.replace(root / f"{name}.parquet.tmp", root / f"{name}.parquet")
    con.close()
    shutil.rmtree(root / "runs.spill", ignore_errors=True)
    return n


def run(root: Path | None = None, source: Path | None = None, sample: int = 0, seed: int = 1, max_gb: float = 14.0,
        min_free_gb: float = 8.0, keep_cut: bool = False, quiet: bool = False,
        shard_bytes: int = SHARD_BYTES) -> dict[str, Any]:  # fmt: skip
    """``sample``: use only this many random files of the old store (0: all of them). Resumes where it stopped."""
    import random

    source = source or parquet_pool.store_dir()
    home = store_dir() if not sample else store_dir().with_name(f"parquet_indexed-{sample}-{seed}")
    root = root or home / "batches" / "00000"
    (root / "shards").mkdir(parents=True, exist_ok=True)
    cut, prompts = root / "cut", root / "prompts"
    for d in (cut, prompts):
        d.mkdir(exist_ok=True)
    files = sorted(source.glob("date=*/*.parquet"))
    if sample:
        files = sorted(random.Random(seed).sample(files, sample))
    names = [f"{p.parent.name[5:]}_{int(p.stem.split('-')[1]):05d}" for p in files]
    ident = {"files": {n: f.stat().st_size for n, f in zip(names, files, strict=True)}, "shard_bytes": shard_bytes,
             "block_bytes": BLOCK_BYTES, "max_term": MAX_TERM}  # fmt: skip
    if (root / "ident.json").exists() and json.loads((root / "ident.json").read_text()) != ident:
        raise SystemExit(f"{root} was built from other files; move it away first")
    (root / "ident.json").write_text(json.dumps(ident))
    t0 = time.time()
    peaks = [0]

    def each(fn: Callable[[Any], Any], jobs: list[guarded.Job], what: str, workers: int) -> Iterator[Any]:
        # half the budget: shards are alike, so several may run at once
        lim = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=workers, large=0.5)
        for k, r in enumerate(guarded.run(fn, jobs, lim), 1):
            if r.status != "ok":
                raise RuntimeError(f"{what} {r.id} {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
            peaks.append(r.peak)
            if not quiet and (k % max(1, len(jobs) // 40) == 0 or k == len(jobs)):
                print(f"{datetime.now():%H:%M} {what} [{k}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min, "
                      f"largest job {max(peaks) / GB:.1f} GB", flush=True)  # fmt: skip
            yield r.value

    pairs = list(zip(names, files, strict=True))
    parts = [pairs[i : i + 8] for i in range(0, len(pairs), 8)]  # the same groups in every attempt
    jobs = [guarded.Job(p[0][0], {"files": [str(f) for _n, f in p], "mem": 3.0, "out": str(prompts / f"{p[0][0]}.parquet")},
                        int(1.8 * GB)) for p in parts if not (prompts / f"{p[0][0]}.parquet").exists()]  # fmt: skip
    if not (root / "plan.parquet").exists():
        list(each(_prompts, jobs, "prompts", 7))
        mixed = []
        log = source / "files.jsonl"
        for line in log.read_text().splitlines() if log.exists() else []:
            f = json.loads(line)
            if not sample or any(str(p).endswith(f["file"]) for p in files):
                mixed += [(o, m) for m, others in f.get("mixed_ids", {}).items() for o in others]
        picked = [f"{p.parent.name[5:]}/{int(p.stem.split('-')[1])}" for p in files] if sample else []
        job = guarded.Job("plan", {"out": str(root / "plan.parquet"), "prompts": str(prompts), "mixed": mixed, "mem": min(6.0, max_gb * 0.6),
                                   "traces": str(source / "traces.parquet"), "parts": picked, "shard_bytes": shard_bytes},
                          int(min(8.0, max_gb * 0.9) * GB))  # fmt: skip
        list(each(_plan, [job], "plan", 1))
    if not (root / "pieces.json").exists():
        jobs = [guarded.Job(n, {"file": str(f), "out": str(cut / f"{n}.arrow"), "plan": str(root / "plan.parquet")},
                            int(min(6.0, max_gb * 0.9, 0.5 + 14 * f.stat().st_size / GB + min(0.7, 70 * f.stat().st_size / GB)) * GB))
                for n, f in zip(names, files, strict=True) if not (cut / f"{n}.json").exists()]  # fmt: skip
        list(each(_scatter, jobs, "cut", 6))
        pieces: dict[int, list[Any]] = {}
        for n in names:
            for s, i, size in json.loads((cut / f"{n}.json").read_text()):
                pieces.setdefault(s, []).append((n, i, size))
        (root / "pieces.json").write_text(json.dumps(sorted(pieces.items())))
    log = root / "shards.jsonl"
    jobs = []
    for s, ps in json.loads((root / "pieces.json").read_text()):
        if (root / "shards" / f"{s:05d}").exists():
            continue
        size = sum(p[2] for p in ps)
        jobs.append(guarded.Job(f"{s:05d}", {"shard": s, "pieces": [p[:2] for p in ps], "cut": str(cut), "mem": 2.5,
                                             "threads": 3, "index_parts": max(1, size // (256 << 20)),
                                             "out": str(root / "shards" / f"{s:05d}")},
                                int(min(max_gb * 0.9, 0.5 + 2.2 * size / GB + min(0.6, 10 * size / GB)) * GB)))  # fmt: skip
    with log.open("a") as f:
        for v in each(_build, jobs, "shard", 5):
            f.write(json.dumps(v) + "\n")
            f.flush()
    job = guarded.Job("runs", {"root": str(root), "prompts": str(prompts), "traces": str(source / "traces.parquet"),
                               "mem": min(8.0, max_gb * 0.6)}, int(min(10.0, max_gb * 0.9) * GB))  # fmt: skip
    (n_runs,) = each(_runs, [job], "runs", 1)
    job = guarded.Job("words", {"root": str(root), "mem": min(8.0, max_gb * 0.6), "threads": 8},
                      int(min(11.0, max_gb * 0.9) * GB))  # fmt: skip
    (words_bytes,) = each(_word_lists, [job], "words", 1)
    if not keep_cut:
        shutil.rmtree(cut, ignore_errors=True)
        for f in (root / "shards").glob("*/terms.parquet"):
            f.unlink()
    by = {json.loads(x)["shard"]: json.loads(x) for x in log.read_text().splitlines()}
    size = {}
    for v in by.values():
        for k, b in v["bytes"].items():
            size[k] = size.get(k, 0) + b
    size["terms"] = words_bytes
    out = {"built": datetime.now(UTC).isoformat(timespec="seconds"), "runs": n_runs, "shards": len(by),
           "rows": sum(v["rows"] for v in by.values()), "texts": sum(v["texts"] for v in by.values()),
           "raw_text": sum(v["raw"] for v in by.values()), "given_text": sum(sum(v["given"].values()) for v in by.values()),
           "postings": sum(v["postings"] for v in by.values()), "bytes": size,
           "runs_bytes": sum((root / f"{x}.parquet").stat().st_size for x in ("runs", "by_source")),
           "old_store_bytes": sum(f.stat().st_size for f in files), "minutes_this_run": round((time.time() - t0) / 60, 1),
           "largest_job_bytes": max(peaks)}  # fmt: skip
    (root / "built.json").write_text(json.dumps(out, indent=1))
    return out
