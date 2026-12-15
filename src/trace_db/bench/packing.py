"""Packing (plan E9): raw steps against messages once, with equal blocks. Sizes, write time, peak memory.

A *block* is the unit that is compressed (one zstd frame, level 3, window as large as the block, long-distance
matching on) and read alone. Blocks hold 1, 4, 16 or 64 MB of payload and never cross a source (an owner). Every
layout stores the same step record: all step columns but the text ids, written by DuckDB's ``to_json`` and checked to
cast back to the original values, so the layouts differ only in where the texts go and in what order bytes lie:

- ``a`` raw steps, row by row in trace order: each step's record JSON followed by its texts inline.
- ``b`` raw steps grouped by kind and field: the same steps per block, rows sorted by kind (operation, then name),
  stored field by field (each column's values together: strings as they are, other types as JSON; then each text
  field), with each row's position kept.
- ``c`` messages once (today's store): each step's record JSON plus its text ids, row by row in trace order; and each
  distinct text of the source once, in id order, in blocks of the same size.
- ``cf`` control: messages once with the records grouped by kind and field as in ``b`` (each text id its own field),
  so that ``b`` against ``cf`` isolates where the texts go from how the records are arranged.

A payload is ``frame``\\d: a header with the byte length of every field of every row (so it decodes without a scan),
then the bytes, row-major or field-major. Every block is decompressed again and decoded, and the decoded fields are
compared with the originals. A step counts as restored only if that holds and its JSON casts back exactly.
"""

from __future__ import annotations

import contextlib
import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

TEXT_IDS = (
    "record_id",
    "gen_ai_tool_call_result_id",
    "gen_ai_input_messages_id",
    "gen_ai_output_messages_id",
    "gen_ai_system_instructions_id",
    "gen_ai_tool_definitions_id",
    "gen_ai_tool_call_arguments_id",
)
KIND = ("gen_ai_operation_name", "name")
LAYOUTS = ("a", "b", "c", "cf")
BLOCKS = (1 << 20, 4 << 20, 16 << 20, 64 << 20)
LEVEL = 3
NULL = 0xFFFFFFFF
HUGE = 128 << 20  # a block this large (one huge step) is built by one thread at a time: it is copied several times
_HUGE_LOCK = threading.Lock()


def block_name(size: int) -> str:
    return f"{size >> 20}MB"


# --------------------------------------------------------------------------- framing


def _binary(x: Any) -> Any:
    import pyarrow as pa

    return x.cast(pa.large_binary()) if isinstance(x, pa.Array) else pa.array(x, pa.large_binary())


def fixed(values: np.ndarray) -> Any:
    """Rows of a 2-D numeric array (or 1-D) as binary values of their little-endian bytes."""
    import pyarrow as pa

    v = np.ascontiguousarray(values.reshape(len(values), -1).astype(values.dtype.newbyteorder("<")))
    w = v.shape[1] * v.dtype.itemsize
    return pa.FixedSizeBinaryArray.from_buffers(pa.binary(w), len(v), [None, pa.py_buffer(v.tobytes())]).cast(
        pa.large_binary()
    )


def frame(fields: list[Any], row_major: bool = True) -> bytes:
    """Rows of k binary fields as one payload: u32 k, u32 n, u32 row_major, n*k u32 lengths (row-major; NULL for a
    null), then the bytes of all pieces, either row 0 field 0, row 0 field 1, ... or field 0 row 0, field 0 row 1..."""
    import pyarrow as pa
    import pyarrow.compute as pc

    cols = [_binary(f) for f in fields]
    k, n = len(cols), len(cols[0])
    lens = np.empty((n, k), np.uint32)
    for j, c in enumerate(cols):
        ln = pc.fill_null(pc.binary_length(c), 0).to_numpy(zero_copy_only=False).astype(np.int64)
        if (ln >= NULL).any():
            raise ValueError("field of 4 GB or more")
        lens[:, j] = np.where(c.is_null().to_numpy(zero_copy_only=False), NULL, ln)
    flat = pa.concat_arrays(cols)  # field-major
    if row_major:
        flat = flat.take(pa.array((np.arange(k)[None, :] * n + np.arange(n)[:, None]).ravel()))
    off = np.frombuffer(flat.buffers()[1], np.int64, len(flat) + 1, flat.offset * 8)
    data = flat.buffers()[2]
    body = data[int(off[0]) : int(off[-1])] if data is not None else b""
    return np.array([k, n, int(row_major)], np.uint32).tobytes() + lens.tobytes() + bytes(body)


def unframe(buf: bytes) -> list[Any]:
    """Inverse of ``frame``: k large_binary arrays."""
    import pyarrow as pa
    import pyarrow.compute as pc

    k, n, row_major = (int(x) for x in np.frombuffer(buf, np.uint32, 3))
    lens = np.frombuffer(buf, np.uint32, n * k, 12).reshape(n, k)
    null = lens == NULL
    stored = lens if row_major else lens.T  # the order the pieces lie in
    ln = np.where(stored == NULL, 0, stored).astype(np.int64).ravel()
    off = np.zeros(n * k + 1, np.int64)
    np.cumsum(ln, out=off[1:])
    data = pa.py_buffer(buf)[12 + 4 * n * k :]
    pieces = pa.LargeBinaryArray.from_buffers(pa.large_binary(), n * k, [None, pa.py_buffer(off), data])
    out = []
    for j in range(k):
        col = pieces.take(pa.array(np.arange(j, n * k, k) if row_major else np.arange(j * n, (j + 1) * n)))
        mask = null[:, j]
        out.append(pc.if_else(pa.array(mask), pa.scalar(None, pa.large_binary()), col) if mask.any() else col)
    return out


def cuts(sizes: np.ndarray, block: int) -> list[tuple[int, int]]:
    """Consecutive row ranges, each closed as soon as its bytes reach ``block`` (a huge row is a block alone)."""
    ends = np.cumsum(sizes, dtype=np.int64)
    out, at, n = [], 0, len(sizes)
    while at < n:
        base = int(ends[at - 1]) if at else 0
        to = min(n, int(np.searchsorted(ends, base + block, side="left")) + 1)
        out.append((at, to))
        at = to
    return out


# --------------------------------------------------------------------------- one shard


class Codec:
    def __init__(self, block: int) -> None:
        import zstandard as zstd

        w = max(20, int(block - 1).bit_length())
        p = zstd.ZstdCompressionParameters.from_level(LEVEL, window_log=w, enable_ldm=True)
        self.c = zstd.ZstdCompressor(compression_params=p)
        self.d = zstd.ZstdDecompressor(max_window_size=1 << 31)

    def pack(self, payload: bytes) -> tuple[bytes, bytes]:
        z = self.c.compress(payload)
        return z, self.d.decompress(z)


class Sink:
    """The blocks of one layout and block size: compresses, keeps (optionally), restores and checks each one."""

    def __init__(self, block: int, path: Path | None) -> None:
        self.codec = Codec(block)
        self.bytes = self.payload = self.blocks = 0
        self.build_s = self.comp_s = self.check_s = 0.0
        self.restored = True
        self.fh = None
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = path.open("wb")  # frames, each after its 8-byte length

    def put(self, want: list[Any], row_major: bool, t: float) -> None:
        """``want``: the fields of the block's rows; ``t``: when building them began."""
        buf = frame(want, row_major)
        t2 = time.perf_counter()
        self.build_s += t2 - t
        z, back = self.codec.pack(buf)
        t3 = time.perf_counter()
        self.comp_s += t3 - t2
        self.bytes, self.payload, self.blocks = self.bytes + len(z), self.payload + len(buf), self.blocks + 1
        if self.fh:
            self.fh.write(len(z).to_bytes(8, "little") + z)
        got = unframe(back)
        self.restored &= back == buf and all(g.equals(_binary(w)) for g, w in zip(got, want, strict=True))
        self.check_s += time.perf_counter() - t3

    def close(self) -> None:
        if self.fh:
            self.fh.close()


def step_json(steps_path: Path, tmp: Path, per_column: bool) -> tuple[Any, list[str], bool]:
    """Each step's record (all columns but the text ids) as one JSON object, or one value per column (strings as
    they are, others as JSON); and
    whether casting the JSON back gives every original value."""
    import duckdb

    con = duckdb.connect(config={"threads": 1, "memory_limit": "1500MB", "temp_directory": str(tmp)})
    f = str(steps_path).replace("'", "''")
    cols: list[str] = [
        r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{f}')").fetchall() if r[0] not in TEXT_IDS
    ]

    def q(c: str) -> str:
        return '"' + c.replace('"', '""') + '"'

    if per_column:
        types: dict[str, str] = {
            r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{f}')").fetchall()
        }
        raw = [c for c in cols if types[c] == "VARCHAR"]  # stored as they are; the rest as JSON
        js = ", ".join((q(c) if c in raw else f"to_json({q(c)})::VARCHAR") + f" AS {q('j:' + c)}" for c in cols)
        ok = " AND ".join(f"(CAST({q('j:' + c)}::JSON AS {types[c]}) IS NOT DISTINCT FROM {q(c)})"
                          for c in cols if c not in raw) or "true"  # fmt: skip
        sql = f"SELECT {js}, {ok} AS ok FROM read_parquet('{f}')"
        names = ["j:" + c for c in cols]
    else:
        sel = ", ".join(q(c) for c in cols)
        typ = con.execute(f"SELECT typeof(struct_pack({sel})) FROM read_parquet('{f}') LIMIT 1").fetchall()[0][0]
        sql = f"""SELECT j, CAST(j::JSON AS {typ}) IS NOT DISTINCT FROM o AS ok FROM
            (SELECT to_json(o)::VARCHAR j, o FROM (SELECT struct_pack({sel}) o FROM read_parquet('{f}')))"""
        names = ["j"]
    t = con.sql(sql).to_arrow_table()
    con.close()
    all_ok = bool(t.column("ok").null_count == 0 and t.column("ok").combine_chunks().false_count == 0)
    cols_out = []
    for n in names:  # one column at a time, so the copy never holds two of everything
        cols_out.append(t.column(n).combine_chunks())
        t = t.drop_columns([n])
    import pyarrow as pa

    return pa.table(cols_out, names=names), names, all_ok


@dataclass
class _Source:
    layout: str
    meta: list[Any]
    idcols: list[Any]
    texts: Any
    kind: Any
    rowsz: np.ndarray
    ids: np.ndarray | None
    texts_c: Any
    tsz: np.ndarray | None


def _pack_blocks(x: _Source, b: int, path: Path | None) -> tuple[dict[str, Any], bool]:
    """One source in one layout and block size: sizes, seconds (without the shared reading), restored."""
    import pyarrow.compute as pc

    k = Sink(b, path)

    def big(lo: int, hi: int) -> Any:
        return _HUGE_LOCK if int(x.rowsz[lo:hi].sum()) > HUGE else contextlib.nullcontext()

    if x.layout == "a":
        for lo, hi in cuts(x.rowsz, b):
            with big(lo, hi):
                t = time.perf_counter()
                fields = [m.slice(lo, hi - lo) for m in x.meta]
                k.put(fields + [x.texts.take(i.slice(lo, hi - lo)) for i in x.idcols], True, t)
    elif x.layout in ("b", "cf"):
        for lo, hi in cuts(x.rowsz, b):
            with big(lo, hi):
                t = time.perf_counter()
                order = pc.sort_indices(x.kind.slice(lo, hi - lo), sort_keys=[(c, "ascending") for c in KIND])
                o = order.to_numpy()
                pos = fixed(o.astype(np.int32))  # row i of the block was row pos[i]
                fields = [m.slice(lo, hi - lo).take(order) for m in x.meta]
                if x.layout == "b":
                    fields += [x.texts.take(i.slice(lo, hi - lo).take(order)) for i in x.idcols]
                else:
                    assert x.ids is not None
                    fields += [fixed(x.ids[lo:hi][o, j]) for j in range(x.ids.shape[1])]
                k.put([pos, *fields], False, t)
    else:
        assert x.ids is not None
        for lo, hi in cuts(x.rowsz, b):
            t = time.perf_counter()
            k.put([m.slice(lo, hi - lo) for m in x.meta] + [fixed(x.ids[lo:hi])], True, t)
    refs_bytes = k.bytes
    if x.layout in ("c", "cf"):
        assert x.tsz is not None
        for lo, hi in cuts(x.tsz, b):
            with _HUGE_LOCK if int(x.tsz[lo:hi].sum()) > HUGE else contextlib.nullcontext():
                k.put([x.texts_c.slice(lo, hi - lo)], True, time.perf_counter())
    k.close()
    info = {
        "bytes": k.bytes,
        "payload": k.payload,
        "blocks": k.blocks,
        "write_s": k.build_s + k.comp_s,
        "compress_s": round(k.comp_s, 3),
        "check_s": round(k.check_s, 3),
        **({"refs_bytes": refs_bytes, "texts_raw": int(x.tsz.sum())} if x.tsz is not None else {}),
    }
    return info, k.restored


def pack_shard(a: dict[str, Any]) -> dict[str, Any]:
    """One shard, one layout, every block size. Returns per source: bytes, payload bytes, blocks, seconds, restored."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    d, layout, out_dir = Path(a["dir"]), a["layout"], a.get("out")
    blocks = a.get("blocks", BLOCKS)
    t0 = time.perf_counter()
    # the JSON first: its peak inside DuckDB then does not add to the texts
    meta_all, _, json_ok = step_json(d / "steps.parquet", Path(a["tmp"]), per_column=layout in ("b", "cf"))
    steps = pq.read_table(d / "steps.parquet", columns=["source", *KIND, *TEXT_IDS])
    tx = pq.read_table(d / "texts.parquet")
    if not (tx.column("text").to_numpy() == np.arange(tx.num_rows)).all():
        raise ValueError("text ids are not positions")
    texts = tx.column("t").cast(pa.large_string()).combine_chunks()
    del tx
    tlen = pc.binary_length(texts).to_numpy(zero_copy_only=False).astype(np.int64)
    if meta_all.num_rows != steps.num_rows:
        raise ValueError("json rows")
    read_s = time.perf_counter() - t0
    src = steps.column("source").combine_chunks()
    res: dict[str, Any] = {}
    sources = pc.unique(src).to_pylist()
    for s in sources:
        t1 = time.perf_counter()
        if len(sources) == 1:  # no copy
            st, meta = steps, [c.chunk(0) if c.num_chunks == 1 else c.combine_chunks() for c in meta_all.columns]
        else:
            mask = pc.equal(src, s)
            st = steps.filter(mask)
            meta = [c.combine_chunks() for c in meta_all.filter(mask).columns]  # a copy per source
        idcols = [st.column(c).combine_chunks() for c in TEXT_IDS]
        idnp = [pc.fill_null(x, -1).to_numpy().astype(np.int64) for x in idcols]
        per = np.zeros(st.num_rows, np.int64)
        for v in idnp:
            per[v >= 0] += tlen[v[v >= 0]]
        given = int(per.sum())
        metasz = sum(pc.fill_null(pc.binary_length(m), 0).to_numpy().astype(np.int64) for m in meta)
        if layout in ("c", "cf"):
            used = np.unique(np.concatenate([v[v >= 0] for v in idnp]))
            texts_c = texts if len(used) == len(texts) else texts.take(pa.array(used))  # used ids are sorted
            ids = np.stack([np.where(v >= 0, np.searchsorted(used, v), -1) for v in idnp], 1).astype(np.int32)
            rowsz = metasz + ids.shape[1] * 4
            tsz = tlen[used]
        else:
            rowsz = metasz + per
        kind = st.select(list(KIND))
        prep_s = time.perf_counter() - t1
        row: dict[str, Any] = {"rows": st.num_rows, "given_raw": given, "json_ok": json_ok, "blocks": {}}
        restored = json_ok
        name = s.replace("/", "__") + ".zst"

        src_ = _Source(layout, meta, idcols, texts, kind, rowsz,
                       ids if layout in ("c", "cf") else None,
                       texts_c if layout in ("c", "cf") else None,
                       tsz if layout in ("c", "cf") else None)  # fmt: skip
        shared_s = read_s * st.num_rows / max(1, steps.num_rows) + prep_s
        paths = {b: Path(out_dir) / f"{layout}-{block_name(b)}" / d.name / name if out_dir else None for b in blocks}
        # the block sizes are independent: one thread each (zstd and Arrow release the GIL); bytes are the same
        with ThreadPoolExecutor(len(blocks)) as pool:
            done = list(pool.map(_pack_blocks, [src_] * len(blocks), blocks, [paths[b] for b in blocks]))
        for b, (info, ok) in zip(blocks, done, strict=True):
            restored &= ok
            row["blocks"][block_name(b)] = info | {"write_s": round(shared_s + info["write_s"], 3)}
        row["restored"] = bool(restored)
        res[s] = row
    return {"shard": d.name, "layout": layout, "sources": res}


# --------------------------------------------------------------------------- the whole store


def shard_jobs(batch: Path, layouts: tuple[str, ...] = LAYOUTS) -> list[tuple[str, dict[str, Any], int]]:
    """(id, payload, memory estimate) per shard and layout, from the store's shards.jsonl."""
    from trace_db.bench.memory import GB

    out = []
    for line in (batch / "shards.jsonl").read_text().splitlines():
        r = json.loads(line)
        d = batch / "shards" / f"{r['shard']:05d}"
        steps = (d / "steps.parquet").stat().st_size
        for lay in layouts:
            # measured: about 0.8 GB + 1.5 x texts + 28 x steps file; c/cf copy some texts when a shard mixes sources
            est = 0.8 * GB + (2.0 if lay in ("c", "cf") else 1.5) * r["raw"] + 28 * steps
            out.append((f"{lay}-{r['shard']:05d}", {"dir": str(d), "layout": lay}, int(est)))
    return out


def totals(results: Iterator[dict[str, Any]] | list[dict[str, Any]]) -> dict[str, Any]:
    """Sum shard results to source x layout x block (plus ALL)."""
    agg: dict[tuple[str, str, str], dict[str, Any]] = {}
    for r in results:
        for s, v in r["sources"].items():
            for key in (s, "ALL"):
                for b, x in v["blocks"].items():
                    k = (key, r["layout"], b)
                    g = agg.setdefault(k, {"bytes": 0, "payload": 0, "blocks": 0, "write_s": 0.0, "rows": 0,
                                           "given_raw": 0, "restored": True, "peak_gb": 0.0, "shards": 0})  # fmt: skip
                    for f in ("bytes", "payload", "blocks", "write_s"):
                        g[f] += x[f]
                    g["rows"] += v["rows"]
                    g["given_raw"] += v["given_raw"]
                    g["restored"] &= v["restored"]
                    g["peak_gb"] = max(g["peak_gb"], r.get("peak_gb", 0.0))
                    g["shards"] += 1
    return {"|".join(k): v for k, v in sorted(agg.items())}


def verdict(agg: dict[str, Any], margin: float = 0.25) -> list[dict[str, Any]]:
    """Per source and block size, the raw-step layouts (a, b) against messages once (c) and the control (cf):
    ratio = bytes / bytes of c; a win is a raw layout at most ``1 - margin`` of c (plan E9's rule)."""
    out = []
    keys = {(k.split("|")[0], k.split("|")[2]) for k in agg}
    for src, b in sorted(keys):
        g = {lay: agg.get(f"{src}|{lay}|{b}") for lay in LAYOUTS}
        if any(v is None for v in g.values()):
            continue
        c = g["c"]["bytes"] or 1  # type: ignore[index]
        r = {lay: g[lay]["bytes"] / c for lay in LAYOUTS}  # type: ignore[index]
        best = min(("a", "b"), key=lambda x: r[x])
        out.append({"source": src, "block": b, "given_raw": g["c"]["given_raw"],  # type: ignore[index]
                    "gb": {lay: g[lay]["bytes"] / 1e9 for lay in LAYOUTS},  # type: ignore[index]
                    "ratio": r, "best_raw": best, "win": r[best] <= 1 - margin,
                    "win_vs_cf": g[best]["bytes"] <= (1 - margin) * g["cf"]["bytes"],  # type: ignore[index]
                    "write_s": {lay: g[lay]["write_s"] for lay in LAYOUTS},  # type: ignore[index]
                    "peak_gb": {lay: g[lay]["peak_gb"] for lay in LAYOUTS},  # type: ignore[index]
                    "restored": all(g[lay]["restored"] for lay in LAYOUTS)})  # type: ignore[index]  # fmt: skip
    return out


# --------------------------------------------------------------------------- experiment driver (X0006)

SAMPLE_SHARDS = (300, 1010, 815, 1115, 1230, 880)  # the pilot's shard per kind of source: packed files are kept


def _row(src: str, v: dict[str, Any]) -> dict[str, Any]:
    """A ledger row: one source in one arm (layout and block size)."""
    keep = ("bytes", "payload", "blocks", "given_raw", "rows", "peak_gb")
    return {"qid": src, "class": "size", "s": round(v["write_s"], 2), "right": v["restored"]} | {k: v[k] for k in keep}


def _queue_progress(eid: str, done: int, total: int, started: str) -> None:
    from trace_db.bench import ledger

    q = ledger.queue()  # read-modify-write of this entry only
    for e in q:
        if e["id"] == eid:
            e["progress"] = {"done": done, "total": total}
            e.setdefault("started", started)
    ledger.save_queue(q)


def main(argv: list[str] | None = None) -> None:
    import argparse
    import sys
    from datetime import UTC, datetime

    from trace_db.bench import guarded, ledger, paths
    from trace_db.bench.memory import GB

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=Path, default=paths.MAIN / "data/stores/v3-full/parquet_indexed/batches/00000")
    ap.add_argument("--out", type=Path, default=paths.MAIN / "data/stores/v3-full/packing-x0006")
    ap.add_argument("--runs", type=Path, default=paths.RUNS / "v3-full/packing-x0006")
    ap.add_argument("--exp", default="X0006")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--budget-gb", type=float, default=8.0)
    ap.add_argument("--shards", type=int, nargs="*", help="only these shards (a trial; no ledger)")
    a = ap.parse_args(argv)
    a.runs.mkdir(parents=True, exist_ok=True)
    tmp = a.runs / "tmp"
    tmp.mkdir(exist_ok=True)
    res_file = a.runs / ("trial.jsonl" if a.shards else "shards.jsonl")
    jobs_all = shard_jobs(a.batch)
    if a.shards:
        keep = {f"{s:05d}" for s in a.shards}
        jobs_all = [j for j in jobs_all if j[0].split("-")[1] in keep]
    done_ids = set()
    results: list[dict[str, Any]] = []
    if res_file.exists():
        for line in res_file.read_text().splitlines():
            r = json.loads(line)
            done_ids.add(f"{r['layout']}-{r['shard']}")
            results.append(r)
    # source -> the jobs it needs, so a source is recorded as soon as its last job is in
    import pyarrow.parquet as pq

    runs = (
        pq.read_table(a.batch / "runs.parquet", columns=["source", "shard"]).group_by(["source", "shard"]).aggregate([])
    )
    need: dict[str, set[str]] = {}
    for s, sh in zip(runs.column("source").to_pylist(), runs.column("shard").to_pylist(), strict=True):
        if a.shards is None or sh in a.shards:
            need.setdefault(s, set()).update(f"{lay}-{sh:05d}" for lay in LAYOUTS)
    exp = None
    arms = {f"{lay}-{block_name(b)}": {"layout": lay, "block": b, "zstd_level": LEVEL, "window": "block", "ldm": True}
            for lay in LAYOUTS for b in BLOCKS}  # fmt: skip
    if not a.shards:
        d = ledger.ROOT / a.exp
        if (d / "experiment.json").exists():
            exp = ledger.load(a.exp)
        else:
            exp = ledger.start(
                "Packing at full size: raw steps against messages once, equal blocks",
                "With equal blocks of 1, 4, 16 and 64 MB (zstd window = block), are raw steps (a: records in trace "
                "order; b: grouped by kind and field) at least 25% smaller than messages once (c, today's store) on "
                "any source? Sizes, write time, peak memory; every step restored exactly.",
                arms,
                baseline="c-64MB",
                parent="X0001",
                stores=[a.batch.parent.parent],
                command=[sys.executable, "-m", "trace_db.bench.packing", *(argv if argv is not None else sys.argv[1:])],
                exp_id=a.exp,
                total=(len(need) + 1) * len(arms),
            )
    started = datetime.now(UTC).isoformat(timespec="seconds")
    recorded = {json.loads(x)["qid"] for x in (exp.arm("c-64MB").dir / "queries.jsonl").read_text().splitlines()} \
        if exp and (exp.arm("c-64MB").dir / "queries.jsonl").exists() else set()  # fmt: skip

    def record(keys: list[str]) -> None:
        if exp is None:
            return
        agg = totals([r for r in results if any(s in r["sources"] for s in keys)])
        for k, v in agg.items():
            src, lay, b = k.split("|")
            if src not in keys or src in recorded:
                continue
            exp.arm(f"{lay}-{b}").query(_row(src, v))
        recorded.update(keys)

    record([s for s, js in need.items() if js <= done_ids])

    def out_of(i: str) -> dict[str, str]:  # packed files are kept for the sample shards only (disk)
        return {"out": str(a.out)} if int(i.split("-")[1]) in SAMPLE_SHARDS else {}

    todo = [guarded.Job(i, p | {"tmp": str(tmp)} | out_of(i), e) for i, p, e in jobs_all if i not in done_ids]
    if exp:
        exp.arm("c-64MB").event("run", jobs=len(todo), done=len(done_ids), workers=a.workers, budget_gb=a.budget_gb)
    lim = guarded.Limits(budget=int(a.budget_gb * GB), min_free=8 * GB, workers=a.workers, large=0.5)
    total = len(jobs_all)
    with guarded.exclusive(a.runs / "lock"), (a.runs / "run.log").open("a") as log:
        for k, r in enumerate(guarded.run(pack_shard, todo, lim), 1):
            print(f"{k}/{len(todo)} {r.id} {r.status} {r.peak / GB:.2f} GB {r.seconds:.0f} s"
                  + ("" if r.status == "ok" else f" {r.value}"), file=log, flush=True)  # fmt: skip
            if r.status != "ok":
                if exp:
                    exp.arm("c-64MB").event("job_failed", job=r.id, status=r.status, value=str(r.value)[:300])
                continue
            v = r.value | {"peak_gb": round(r.peak / GB, 3), "seconds": round(r.seconds, 1)}
            with res_file.open("a") as f:
                f.write(json.dumps(v) + "\n")
            results.append(v)
            done_ids.add(r.id)
            record([s for s in v["sources"] if need.get(s, set()) <= done_ids])
            if exp and (k % 10 == 0 or k == len(todo)):
                _queue_progress(a.exp, len(done_ids), total, started)
    agg = totals(results)
    (a.runs / ("trial-totals.json" if a.shards else "totals.json")).write_text(json.dumps(agg, indent=1))
    if exp and len(done_ids) >= total:
        for key, v in agg.items():
            src, lay, b = key.split("|")
            if src == "ALL":
                exp.arm(f"{lay}-{b}").query(_row("ALL", v))


if __name__ == "__main__":
    main()
