"""Rebuild the corpus shards (canonical OTLP JSON lines, zstd) from the unnested Parquet store, byte for byte.

A corpus shard ``shards/<task>.jsonl.zst`` holds one line per trace (canonical OTLP JSON plus ``\\n``), in the order
of ``index/<task>.jsonl``. The store keeps every trace as span rows (``steps``) whose texts are numbers into
``records`` and ``strings`` (``trace_db.unnest``). A line is put together again as the pool's own check does it:
text columns restored, rows sorted, ``rows_to_doc``, ``canonical_bytes``, newline.

Commands (``python -m trace_db.bench.rebuild_corpus``):

- ``layout``  ``layout.parquet``: for every line of every shard its trace, the store shard and run it comes from,
  and the digest it must have. Made from the corpus index once; afterwards the index is not needed to rebuild.
- ``verify``  1. every run of every store shard is rebuilt once and its SHA-256 and length kept (and compared with
  the digest the pool recorded); 2. every corpus shard is read back once and each of its lines compared (SHA-256,
  length, position) with the rebuilt run; the shard's decompressed SHA-256, byte length and line count are recorded.
  A shard is identical when all its lines are, as SHA-256 of a line equals SHA-256 of the rebuilt line. No shard is
  written. ``--exact`` additionally streams the true rebuild of the shard (as ``export`` does, into a hash only).
- ``export``  writes ``<out>/<name>.jsonl.zst`` whose decompressed bytes are the original's, and ``manifest.jsonl``.

Trace content is data: nothing here prints it; results hold only counts, sizes, hashes and offsets.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths
from trace_db.bench.memory import GB

WORK = paths.RUNS / "rebuild"
CHUNK = 8 << 20
TEXT_COLS = (
    "record", "gen_ai_tool_call_result", "gen_ai_input_messages", "gen_ai_output_messages",
    "gen_ai_system_instructions", "gen_ai_tool_definitions", "gen_ai_tool_call_arguments",
)  # fmt: skip


# ------------------------------------------------------------------------------------------------ store


def batch_dir(store: Path) -> Path:
    cat = json.loads((store / "catalog.json").read_text())
    if len(cat["batches"]) != 1:
        raise ValueError("only a store of one batch is supported")
    return Path(store / cat["batches"][0]["dir"])


def _texts(shard: Path) -> tuple[Any, Any]:
    """(parts of every record, every string) of a store shard; both are numbered by position."""
    import numpy as np
    import pyarrow.parquet as pq

    r = pq.read_table(shard / "records.parquet")
    s = pq.read_table(shard / "strings.parquet", columns=["text", "t"])
    for t in (r, s):
        n = t.num_rows
        if n and not np.array_equal(t.column("text").to_numpy(), np.arange(n)):
            raise ValueError(f"{shard}: texts are not numbered by position")
    return r.column("parts").combine_chunks(), s.column("t").combine_chunks()


def iter_runs(shard: Path, wanted: set[int] | None = None) -> Iterator[tuple[int, int, bytes]]:
    """(run, spans, canonical bytes of the document) of every run of a store shard (or of the ``wanted`` runs)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from trace_db.bench.adapters import parquet_spans as b1
    from trace_db.bench.adapters.parquet_pool import COLS_POOL, _order
    from trace_db.otlp import canonical_bytes
    from trace_db.unnest import join

    parts, strings = _texts(shard)
    f = pq.ParquetFile(shard / "steps.parquet")
    run_at = next(i for i in range(f.metadata.num_columns) if f.metadata.schema.column(i).path == "run")
    drop = ["run", "source", *[f"{c}_id" for c in TEXT_COLS]]
    open_run: int | None = None
    open_rows: list[dict[str, Any]] = []

    def done(run: int, rows: list[dict[str, Any]]) -> tuple[int, int, bytes]:
        rows.sort(key=_order)
        return run, len(rows), canonical_bytes(b1.rows_to_doc(rows, COLS_POOL))

    for g in range(f.metadata.num_row_groups):
        if wanted is not None:
            st = f.metadata.row_group(g).column(run_at).statistics
            if st is not None and st.has_min_max and not any(st.min <= w <= st.max for w in wanted):
                continue
        t = f.read_row_group(g)
        runs = t.column("run").to_numpy()
        if wanted is not None:
            keep = pc.is_in(t.column("run"), pa.array(sorted(wanted), t.schema.field("run").type))
            t, runs = t.filter(keep), runs[keep.to_numpy(zero_copy_only=False)]
            if not len(runs):
                continue
        ids = pa.concat_arrays([c for x in TEXT_COLS for c in t.column(f"{x}_id").chunks]).drop_null().unique()
        ids = pa.concat_arrays([c for x in TEXT_COLS for c in t.column(f"{x}_id").chunks]).drop_null().unique()
        plist = parts.take(ids).to_pylist()
        need = pa.array(sorted({x for p in plist for x in p if x >= 0}), pa.int64())
        at = dict(zip(need.to_pylist(), strings.take(need).to_pylist(), strict=True))
        text = {}
        for i, p in zip(ids.to_pylist(), plist, strict=True):
            text[i] = at[p[1]] if p[0] < 0 else join(at[p[0]], [at[x] for x in p[1:]])
        cols = {c: [None if i is None else text[i] for i in t.column(f"{c}_id").to_pylist()] for c in TEXT_COLS}
        for name in ("start_time", "end_time"):
            i = t.schema.get_field_index(name)
            t = t.set_column(i, name, t.column(name).cast(pa.int64()))
        rows = t.drop_columns(drop).to_pylist()
        for k, r in enumerate(rows):
            for c in TEXT_COLS:
                r[c] = cols[c][k]
        del cols, text, at
        for run, r in zip(runs.tolist(), rows, strict=True):
            if run != open_run:
                if open_run is not None:
                    if run < open_run:
                        raise ValueError(f"{shard}: steps are not sorted by run")
                    yield done(open_run, open_rows)
                open_run, open_rows = run, []
            open_rows.append(r)
    if open_run is not None:
        yield done(open_run, open_rows)


# ------------------------------------------------------------------------------------------------ layout


def corpus_files(corpus: Path) -> list[str]:
    """The corpus's shard file names: from ``shards/``, or, once the shards were deleted (the store is then the source
    copy, see ``SOURCE.md``), from ``shards.sha256.jsonl``."""
    names = sorted(p.name for p in (corpus / "shards").glob("*.jsonl.zst"))
    listed = corpus / "shards.sha256.jsonl"
    if not names and listed.exists():
        names = sorted(json.loads(x)["file"] for x in listed.read_text().splitlines() if x.strip())
    return names


def make_layout(store: Path, corpus: Path, out: Path) -> dict[str, Any]:
    """``layout.parquet``: file, line, trace_id, shard, run, sha256, canonical_bytes (sorted by file, line)."""
    import duckdb

    root = batch_dir(store)
    con = duckdb.connect(config={"memory_limit": "6GB", "threads": 4})
    cols = "{'trace_id': 'VARCHAR', 'canonical_bytes': 'BIGINT', 'sha256': 'VARCHAR', 'file': 'VARCHAR', 'offset': 'BIGINT', 'length': 'BIGINT'}"  # noqa: E501
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    con.execute(f"""COPY (
        SELECT replace(i.file, 'shards/', '') AS file,
               (row_number() OVER (PARTITION BY i.file ORDER BY i.offset) - 1)::INTEGER AS line,
               i.trace_id, r.shard::INTEGER AS shard, r.run::INTEGER AS run, i.sha256, i.canonical_bytes,
               i.offset, i.length
        FROM read_json('{corpus}/index/*.jsonl', format = 'newline_delimited', columns = {cols},
                       maximum_object_size = 67108864) i
        LEFT JOIN read_parquet('{root}/runs.parquet') r USING (trace_id)
        ORDER BY file, line) TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 100000)""")
    os.replace(tmp, out)
    n, missing = con.execute(f"SELECT count(*), count(*) FILTER (WHERE shard IS NULL) FROM '{out}'").fetchall()[0]
    con.close()
    return {"lines": n, "not_in_store": missing}


def _file_layout(layout: Path, name: str) -> dict[str, Any]:
    import pyarrow.parquet as pq

    t = pq.read_table(layout, filters=[("file", "=", name)]).sort_by("line")
    return t.to_pydict()  # type: ignore[no-any-return]


# ------------------------------------------------------------------------------------------------ stage 1


def _store_job(a: dict[str, Any]) -> dict[str, Any]:
    """Rebuild every run of one store shard; keep (run, sha256, bytes, spans) and compare with the pool's digest."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.time()
    s, root, out = a["shard"], Path(a["root"]), Path(a["out"])
    exp = pq.read_table(root / "runs.parquet", columns=["run", "trace_id", "sha256", "canonical_bytes", "n_spans"],
                        filters=[("shard", "=", s)]).to_pydict()  # fmt: skip
    # a document recorded under two trace ids has two rows with one run; the pool digest is on the first id's row
    want = {r: (h, b, n, tid) for r, h, b, n, tid in zip(exp["run"], exp["sha256"], exp["canonical_bytes"],
                                                         exp["n_spans"], exp["trace_id"], strict=True)
            if h is not None}  # fmt: skip
    runs, shas, sizes, spans, ok = [], [], [], [], []
    bad: list[str] = []
    for run, n, data in iter_runs(root / "shards" / f"{s:05d}"):
        h = hashlib.sha256(data)
        e = want.get(run)
        good = e is not None and e[0] == h.hexdigest() and e[1] == len(data) and e[2] == n
        if not good and len(bad) < 20:
            bad.append(e[3] if e else f"run {run}")
        runs.append(run)
        shas.append(h.digest())
        sizes.append(len(data))
        spans.append(n)
        ok.append(good)
    t = pa.table({"run": pa.array(runs, pa.int32()), "sha": pa.array(shas, pa.binary(32)),
                  "bytes": pa.array(sizes, pa.int64()), "spans": pa.array(spans, pa.int64()),
                  "ok": pa.array(ok, pa.bool_())})  # fmt: skip
    pq.write_table(t, f"{out}.tmp", compression="zstd")
    os.replace(f"{out}.tmp", out)
    return {"shard": s, "runs": len(runs), "bytes": sum(sizes), "expected_runs": len(want),
            "missing_runs": len(set(want) - set(runs)), "bad_runs": ok.count(False), "bad_ids": bad,
            "seconds": round(time.time() - t0, 1)}  # fmt: skip


# ------------------------------------------------------------------------------------------------ stage 2


def _rebuilt(work: Path, lay: dict[str, Any]) -> dict[tuple[int, int], tuple[bytes, int]]:
    """(store shard, run) -> (SHA-256 digest, bytes) of the rebuilt runs the lines of a shard need."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    need: dict[int, set[int]] = {}
    for s, r in zip(lay["shard"], lay["run"], strict=True):
        if s is not None:
            need.setdefault(s, set()).add(r)
    out: dict[tuple[int, int], tuple[bytes, int]] = {}
    for s, runs in need.items():
        t = pq.read_table(work / "store" / f"{s:05d}.parquet", columns=["run", "sha", "bytes"])
        t = t.filter(pc.is_in(t.column("run"), pa.array(sorted(runs), pa.int32())))
        for r, h, n in zip(t.column("run").to_pylist(), t.column("sha").to_pylist(), t.column("bytes").to_pylist(),
                           strict=True):  # fmt: skip
            out[s, r] = (h, n)
    return out


def _first_diff(root: Path, shard: int, run: int, path: Path, line: int) -> int:
    """Offset inside the line of the first byte that differs from the rebuilt line (or the shorter length)."""
    import zstandard

    with path.open("rb") as fh, zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True) as r:
        buf = r.read(1 << 30)  # the first GB holds the line unless it is huge
        n = 0
        for _ in range(line):
            n = buf.index(b"\n", n) + 1
        end = buf.find(b"\n", n)
        old = buf[n : end if end >= 0 else len(buf)]
    new = next(d for r_, _n, d in iter_runs(root / "shards" / f"{shard:05d}", {run}) if r_ == run)
    k = next((i for i, (x, y) in enumerate(zip(old, new, strict=False)) if x != y), min(len(old), len(new)))
    return k


def _verify_job(a: dict[str, Any]) -> dict[str, Any]:
    t0 = time.time()
    name, corpus, work = a["name"], Path(a["corpus"]), Path(a["work"])
    root = Path(a["root"])
    path = corpus / "shards" / name
    lay = _file_layout(Path(a["layout"]), name)
    n = len(lay["line"])
    res: dict[str, Any] = {"file": name, "zst_bytes": path.stat().st_size, "index_lines": n}
    rb = _rebuilt(work, lay)
    bad: list[int] = []
    first: tuple[int, int] | None = None
    k = total = rebuilt_bytes = 0
    h = hashlib.sha256()
    with path.open("rb") as fh:
        import zstandard

        r = zstandard.ZstdDecompressor().stream_reader(fh, read_across_frames=True)
        # one pass: whole-shard digest, and each line against its rebuilt run
        cur = hashlib.sha256()
        size = pos = start = 0
        lines = 0
        while True:
            chunk = r.read(CHUNK)
            if not chunk:
                break
            h.update(chunk)
            total += len(chunk)
            at = 0
            while (nl := chunk.find(b"\n", at)) >= 0:
                cur.update(chunk[at:nl])
                size += nl - at
                lines += 1
                ok = False
                if k < n and lay["shard"][k] is not None:
                    s, run = lay["shard"][k], lay["run"][k]
                    got = rb.get((s, run))
                    ok = got is not None and got[0] == cur.digest() and got[1] == size
                if k >= n or not ok:
                    bad.append(k)
                    if first is None:
                        first = (k, start)
                k += 1
                pos += nl - at + 1
                start, size, cur = pos, 0, hashlib.sha256()
                at = nl + 1
            cur.update(chunk[at:])
            size += len(chunk) - at
            pos += len(chunk) - at
    for j in range(n):  # rebuilt side: bytes and lines the shard must have
        s = lay["shard"][j]
        if s is not None:
            rebuilt_bytes += rb[s, lay["run"][j]][1] + 1 if (s, lay["run"][j]) in rb else 0
    res |= {"orig_sha256": h.hexdigest(), "orig_bytes": total, "orig_lines": lines, "rebuilt_bytes": rebuilt_bytes,
            "rebuilt_lines": n, "lines_differ": len(bad) + max(0, n - lines)}  # fmt: skip
    trailing_ok = size == 0  # the stream ends with a newline
    same = not bad and lines == n and total == rebuilt_bytes and trailing_ok
    res["identical"] = same
    if not same:
        kind = []
        if lines != n:
            kind.append("line_count")
        if total != rebuilt_bytes:
            kind.append("byte_length")
        if not trailing_ok:
            kind.append("no_final_newline")
        if bad:
            kind.append("line_content")
        res["kind"] = kind
        if first is not None:
            res["first_line"], res["first_offset"] = first
            if first[0] < n and lay["shard"][first[0]] is not None and a.get("diff", True):
                with contextlib.suppress(Exception):
                    res["first_byte_in_line"] = _first_diff(root, lay["shard"][first[0]], lay["run"][first[0]],
                                                            path, first[0])  # fmt: skip
        res["bad_lines"] = bad[:50]
    if a.get("exact"):
        e = _export_one({**a, "out": None})
        res["exact_sha256"], res["exact_bytes"], res["exact_lines"] = e["sha256"], e["bytes"], e["lines"]
        res["exact_identical"] = e["sha256"] == res["orig_sha256"] and e["bytes"] == total
        res["identical"] = bool(res["identical"] and res["exact_identical"])
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ------------------------------------------------------------------------------------------------ export


def _export_one(a: dict[str, Any]) -> dict[str, Any]:
    """Rebuild a shard's lines in order. With ``out`` write ``out/<name>`` (zstd), else only hash the stream."""
    import tempfile

    import numpy as np
    import zstandard

    t0 = time.time()
    name, root = a["name"], batch_dir(Path(a["store"]))
    out = a.get("out")
    lay = _file_layout(Path(a["layout"]), name)
    n = len(lay["line"])
    if any(s is None for s in lay["shard"]):
        raise ValueError(f"{name}: lines whose trace is not in the store")
    by: dict[int, dict[int, int]] = {}
    for j in range(n):
        by.setdefault(lay["shard"][j], {})[lay["run"][j]] = j
    off, ln = np.zeros(n, np.int64), np.zeros(n, np.int64)
    mismatch = 0
    spill_dir = Path(a.get("spill") or tempfile.gettempdir())
    spill_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=spill_dir, prefix="spill-", suffix=".bin") as sp:
        at = 0
        for s in sorted(by):
            todo = by[s]
            seen = set()
            for run, _spans, data in iter_runs(root / "shards" / f"{s:05d}", set(todo)):
                j = todo[run]
                seen.add(run)
                if hashlib.sha256(data).hexdigest() != lay["sha256"][j]:
                    mismatch += 1
                sp.write(data + b"\n")
                off[j], ln[j] = at, len(data) + 1
                at += len(data) + 1
            if len(seen) != len(todo):
                raise ValueError(f"{name}: {len(todo) - len(seen)} runs of store shard {s} not found")
        sp.flush()
        h, total, frames_equal, at = hashlib.sha256(), 0, 0, 0
        cctx = zstandard.ZstdCompressor(level=int(a.get("level", 3)))
        with contextlib.ExitStack() as stack:
            dst = None
            if out is not None:
                Path(out).mkdir(parents=True, exist_ok=True)
                tmp = Path(out) / f"{name}.tmp"
                dst = stack.enter_context(tmp.open("wb"))
            for j in range(n):
                data = os.pread(sp.fileno(), int(ln[j]), int(off[j]))
                h.update(data)
                total += len(data)
                if dst is not None:  # one frame per line, as the pool writes them: the index offsets stay valid
                    frame = cctx.compress(data)
                    dst.write(frame)
                    frames_equal += int(lay["offset"][j] == at and lay["length"][j] == len(frame))
                    at += len(frame)
        if out is not None:
            os.replace(tmp, Path(out) / name)
    return {"file": name, "sha256": h.hexdigest(), "bytes": total, "lines": n, "line_digest_mismatches": mismatch,
            "frames_equal_index": frames_equal if out is not None else None,
            "zst_bytes": os.path.getsize(Path(out) / name) if out is not None else None,
            "seconds": round(time.time() - t0, 1)}  # fmt: skip


# ------------------------------------------------------------------------------------------------ commands


def _select(corpus: Path, only: list[str] | None) -> list[str]:
    names = corpus_files(corpus)
    return [n for n in names if not only or any(n.startswith(p) for p in only)]


MIN_FREE_GB = 8.0


def _jobs_limits(max_gb: float, workers: int) -> guarded.Limits:
    return guarded.Limits(budget=int(max_gb * GB), min_free=int(MIN_FREE_GB * GB), workers=workers, large=0.5)


def run_verify(store: Path, corpus: Path, work: Path, only: list[str] | None = None, *, max_gb: float = 20.0,
               workers: int = 4, exact: bool = False, layout: Path | None = None) -> dict[str, Any]:  # fmt: skip
    import pyarrow.parquet as pq

    t0 = time.time()
    root = batch_dir(store)
    work.mkdir(parents=True, exist_ok=True)
    (work / "store").mkdir(exist_ok=True)
    layout = layout or work / "layout.parquet"
    if not layout.exists():
        print("layout:", make_layout(store, corpus, layout), flush=True)
    names = _select(corpus, only)
    tbl = pq.read_table(layout, columns=["file", "shard"], filters=[("file", "in", names)]) if only else None
    need = sorted(set(tbl.column("shard").drop_null().to_pylist())) if tbl is not None else None
    raw = {}
    for line in (root / "shards.jsonl").read_text().splitlines():
        v = json.loads(line)
        raw[v["shard"]] = v["raw"]
    stores = need if need is not None else sorted(raw)
    peak = 0
    summary: dict[str, Any] = {"store_shards": len(stores), "corpus_shards": len(names)}
    lim = _jobs_limits(max_gb, workers)

    def each(fn: Any, jobs: list[guarded.Job], what: str) -> Iterator[Any]:
        nonlocal peak
        for k, r in enumerate(guarded.run(fn, jobs, lim), 1):
            if r.status != "ok":
                raise RuntimeError(f"{what} {r.id} {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
            peak = max(peak, r.peak)
            if k % max(1, len(jobs) // 40) == 0 or k == len(jobs):
                print(f"{datetime.now():%H:%M} {what} [{k}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min, "
                      f"largest job {peak / GB:.1f} GB", flush=True)  # fmt: skip
            yield r.value

    # 1. every run of the store, once (measured peaks: 2 GB for raw 1 GB with many runs, 9 GB for raw 1.2 GB)
    jobs = [guarded.Job(f"{s:05d}", {"shard": s, "root": str(root), "out": str(work / "store" / f"{s:05d}.parquet")},
                        int((1.5 + 2.5 * raw[s] / GB) * GB))
            for s in stores if not (work / "store" / f"{s:05d}.parquet").exists()]  # fmt: skip
    log1 = work / "store.jsonl"
    with log1.open("a") as f:
        for v in each(_store_job, jobs, "store"):
            f.write(json.dumps(v) + "\n")
            f.flush()
    # 2. every corpus shard, against the rebuilt runs
    done = work / "verify.jsonl"
    have = {json.loads(x)["file"]: json.loads(x) for x in done.read_text().splitlines()} if done.exists() else {}
    todo = [n for n in names if n not in have or (exact and "exact_identical" not in have[n])]
    jobs = [guarded.Job(n, {"name": n, "corpus": str(corpus), "work": str(work), "root": str(root),
                            "layout": str(layout), "store": str(store), "exact": exact,
                            "spill": str(work / "spill")}, int(1.2 * GB) + (3 * GB if exact else 0))
            for n in todo]  # fmt: skip
    with done.open("a") as f:
        for v in each(_verify_job, jobs, "verify"):
            f.write(json.dumps(v) + "\n")
            f.flush()
    summary |= {"seconds": round(time.time() - t0, 1), "largest_job_bytes": peak}
    return summary


def run_export(store: Path, corpus: Path, work: Path, out: Path, only: list[str] | None = None, *, max_gb: float = 20.0,
               workers: int = 4, layout: Path | None = None, level: int = 3) -> dict[str, Any]:  # fmt: skip
    t0 = time.time()
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    layout = layout or work / "layout.parquet"
    if not layout.exists():
        print("layout:", make_layout(store, corpus, layout), flush=True)
    manifest = out / "manifest.jsonl"
    have = {json.loads(x)["file"] for x in manifest.read_text().splitlines()} if manifest.exists() else set()
    todo = [n for n in _select(corpus, only) if n not in have]
    jobs = [guarded.Job(n, {"name": n, "store": str(store), "layout": str(layout), "out": str(out), "level": level,
                            "spill": str(out / ".spill")}, int(4 * GB)) for n in todo]  # fmt: skip
    peak = 0
    with manifest.open("a") as f:
        for r in guarded.run(_export_job, jobs, _jobs_limits(max_gb, workers)):
            if r.status != "ok":
                raise RuntimeError(f"export {r.id} {r.status}: {r.value}")
            peak = max(peak, r.peak)
            f.write(json.dumps(r.value) + "\n")
            f.flush()
    shutil.rmtree(out / ".spill", ignore_errors=True)
    return {"exported": len(todo), "seconds": round(time.time() - t0, 1), "largest_job_bytes": peak}


def _export_job(a: dict[str, Any]) -> dict[str, Any]:
    return _export_one(a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["layout", "verify", "export"])
    ap.add_argument("--store", type=Path, required=True, help="the parquet_unnested store (has catalog.json)")
    ap.add_argument("--corpus", type=Path, required=True, help="the corpus (has shards/ and, for the layout, index/)")
    ap.add_argument("--out", type=Path, help="export: directory for the rebuilt shards and manifest.jsonl")
    ap.add_argument("--work", type=Path, default=WORK, help="results (verify.jsonl, store/, layout.parquet)")
    ap.add_argument("--layout", type=Path, help="layout.parquet (default: <work>/layout.parquet, made if missing)")
    ap.add_argument("--shards", nargs="*", help="only shard files whose name starts with one of these")
    ap.add_argument("--exact", action="store_true", help="verify: also stream the true rebuild of each shard")
    ap.add_argument("--max-gb", type=float, default=20.0)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.command == "layout":
        print(json.dumps(make_layout(args.store, args.corpus, args.layout or args.work / "layout.parquet")))
    elif args.command == "verify":
        print(
            json.dumps(
                run_verify(
                    args.store,
                    args.corpus,
                    args.work,
                    args.shards,
                    max_gb=args.max_gb,
                    workers=args.workers,
                    exact=args.exact,
                    layout=args.layout,
                )
            ),
            flush=True,
        )
    else:
        if args.out is None:
            ap.error("export needs --out")
        print(
            json.dumps(
                run_export(
                    args.store,
                    args.corpus,
                    args.work,
                    args.out,
                    args.shards,
                    max_gb=args.max_gb,
                    workers=args.workers,
                    layout=args.layout,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
