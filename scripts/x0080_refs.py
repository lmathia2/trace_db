"""STEP A of X0080: the bytes of the per-call input reference lists (input manifests) in the unnested store.

The store already writes each model call's input list as a delta against an earlier call of the same trace
(``trace_db.manifests``: base call, entries kept, entries appended). For a seeded sample of shards this measures, by
rewriting the steps files' two attribute maps (zstd 3, 60k-row groups, dictionary encoding, as the store does):

- ``orig``: the maps as stored (checks the rewrite against the file's own column sizes);
- ``without``: the maps without any ``trace_db.input.manifest.*`` entry (the marginal cost of the lists);
- ``full``: every call's full list written out instead of the delta (what prefix encoding already saves).

It also reports the chains of bases a call's list is resolved through: their depth, and whether a base is always in
the same shard file and run (one byte range). Prints aggregates only, no trace content.

Usage: ``python scripts/x0080_refs.py --store data/stores/v3-full/parquet_unnested --shards 16 --seed 80 --out f``
(runs its shards under ``trace_db.bench.guarded``).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
from pathlib import Path
from typing import Any

PREFIX = "trace_db.input.manifest."
BASE, KEEP, ADD, LENGTH = (PREFIX + k for k in ("base", "keep", "add", "length"))
ROWS = 60_000


def _size(table: Any) -> int:
    import pyarrow.parquet as pq

    buf = io.BytesIO()
    pq.write_table(table, buf, compression="zstd", compression_level=3, row_group_size=ROWS, use_dictionary=True)
    return len(buf.getvalue())


def _col_bytes(path: str, prefix: str) -> int:
    import pyarrow.parquet as pq

    m = pq.ParquetFile(path).metadata
    return sum(
        m.row_group(g).column(c).total_compressed_size
        for g in range(m.num_row_groups)
        for c in range(m.num_columns)
        if m.row_group(g).column(c).path_in_schema.startswith(prefix + ".")
    )


def _rebuild(col: Any, keep: Any, values: Any | None = None) -> Any:
    """A map column with only the entries where ``keep`` (and the given replacement values)."""
    import numpy as np
    import pyarrow as pa

    arr = col
    offs = arr.offsets.to_numpy()
    n = len(arr)
    row = np.repeat(np.arange(n), np.diff(offs))
    counts = np.bincount(row[keep], minlength=n)
    new = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
    items = arr.items if values is None else values
    mask = pa.array(keep)
    return pa.MapArray.from_arrays(pa.array(new), arr.keys.filter(mask), items.filter(mask))


def shard(a: dict[str, Any]) -> dict[str, Any]:
    import numpy as np
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    path = a["path"]
    pf = pq.ParquetFile(path)
    out: dict[str, Any] = {"shard": a["shard"], "file_bytes": os.path.getsize(path), "rows": pf.metadata.num_rows}
    for name in ("attributes", "attributes_typed"):
        out[f"{name}_file_bytes"] = _col_bytes(path, name)
    # pass 1: the deltas of all calls (base, keep, add), by row number; only the manifest entries are kept
    base_at: dict[int, str] = {}
    add_vals: dict[int, list[str]] = {}
    keep_at: dict[int, int] = {}
    tid: list[str] = []
    sid: list[str] = []
    run: list[int] = []
    raw_delta = 0
    at = 0
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=["trace_id", "span_id", "run", "attributes", "attributes_typed"])
        tid += t.column("trace_id").to_pylist()
        sid += t.column("span_id").to_pylist()
        run += t.column("run").to_pylist()
        for name in ("attributes", "attributes_typed"):
            m = t.column(name).combine_chunks()
            ks = m.keys
            sel = pc.starts_with(ks, PREFIX)
            idx = np.nonzero(sel.to_numpy(zero_copy_only=False))[0]
            rows = np.searchsorted(m.offsets.to_numpy(), idx, side="right") - 1 + at
            keys = ks.take(pa.array(idx)).to_pylist()
            vals = m.items.take(pa.array(idx)).to_pylist()
            for r, k, v in zip(rows.tolist(), keys, vals, strict=True):
                raw_delta += len(k) + len(v or "")
                if name == "attributes" and k == BASE:
                    base_at[r] = v or ""
                elif name == "attributes" and k == ADD:
                    add_vals[r] = json.loads(v)
                elif name == "attributes_typed" and k == KEEP:
                    keep_at[r] = int(json.loads(v)["intValue"])
        at += t.num_rows
    calls = {(tid[r], sid[r]): r for r in add_vals}
    # the full lists are never all held at once (they grow with the square of a run's calls): per call its length,
    # its JSON size and its chain depth; a list is expanded only when it is written
    nfull: dict[int, int | None] = {}
    chars: dict[int, int] = {}
    depth: dict[int, int] = {}
    stats = {"calls": len(add_vals), "base_missing": 0, "base_other_run": 0, "with_base": 0, "full_refs": 0,
             "add_refs": 0, "mutated": 0, "max_depth": 0}  # fmt: skip
    dhist: dict[int, int] = {}

    def parent(x: int) -> int | None:
        b = base_at.get(x) or ""
        return calls.get((tid[x], b)) if b else None

    def expand(x: int) -> list[str]:
        parts: list[list[str]] = []
        need: int | None = None
        c: int | None = x
        while c is not None:
            k, add = keep_at.get(c, 0), add_vals[c]
            parts.append(add if need is None else add[: max(0, need - k)])
            need = k if need is None else min(need, k)
            c = parent(c) if need else None
        return [y for q in reversed(parts) for y in q]

    def resolve(r: int) -> None:
        chain = []
        c: int | None = r
        while c is not None and c not in nfull:
            chain.append(c)
            b = base_at.get(c) or ""
            if not b:
                break
            nb = calls.get((tid[c], b))
            if nb is None:
                stats["base_missing"] += 1
                nfull[c] = None
                chain.pop()
                break
            c = nb
        for x in reversed(chain):
            addc = sum(len(y) + 4 for y in add_vals[x])
            p = parent(x)
            if p is None:
                nfull[x], chars[x], depth[x] = len(add_vals[x]), addc, 0
                continue
            pn = nfull.get(p)
            if pn is None:
                nfull[x] = None
                continue
            k = keep_at.get(x, 0)
            if k < pn:
                stats["mutated"] += 1
                pc_ = sum(len(y) + 4 for y in expand(p)[:k])
            else:
                pc_ = chars[p]
            nfull[x], chars[x], depth[x] = k + len(add_vals[x]), pc_ + addc, depth[p] + 1

    for r in add_vals:
        resolve(r)
        p = parent(r)
        if base_at.get(r):
            stats["with_base"] += 1
            if p is not None and run[p] != run[r]:
                stats["base_other_run"] += 1
        stats["add_refs"] += len(add_vals[r])
        n_ = nfull.get(r)
        if n_ is not None:
            stats["full_refs"] += n_
            d = depth.get(r, 0)
            dhist[d] = dhist.get(d, 0) + 1
            stats["max_depth"] = max(stats["max_depth"], d)
    out |= stats
    out["depth_hist"] = dhist
    out["raw_delta_bytes"] = raw_delta
    resolved = {r for r in add_vals if nfull.get(r) is not None}
    out["raw_full_bytes"] = sum(len(ADD) + chars[r] for r in resolved)
    out["resolved"] = len(resolved)
    if out["raw_full_bytes"] > a.get("full_cap", 800_000_000):
        out["full_skipped"] = True
    # pass 2, per row group (the store's own row groups of 60k rows): the two maps as stored, without the manifest,
    # and with full lists instead of deltas
    out["orig"] = out["without"] = out["full"] = 0
    at = 0
    for g in range(pf.metadata.num_row_groups):
        t = pf.read_row_group(g, columns=["attributes", "attributes_typed"])
        am = t.column("attributes").combine_chunks()
        tm = t.column("attributes_typed").combine_chunks()
        n = t.num_rows
        arow = np.repeat(np.arange(n), np.diff(am.offsets.to_numpy())) + at
        trow = np.repeat(np.arange(n), np.diff(tm.offsets.to_numpy())) + at
        ak = am.keys.to_numpy(zero_copy_only=False)
        tk = tm.keys.to_numpy(zero_copy_only=False)
        amk = np.char.startswith(ak.astype(str), PREFIX)
        tmk = np.char.startswith(tk.astype(str), PREFIX)
        out["orig"] += _size(pa.table({"attributes": am, "attributes_typed": tm}))
        out["without"] += _size(pa.table({"attributes": _rebuild(am, ~amk), "attributes_typed": _rebuild(tm, ~tmk)}))
        if out.get("full_skipped"):
            out["full"] = None
            at += n
            continue
        res = np.fromiter((r in resolved for r in arow.tolist()), bool, len(arow))
        tres = np.fromiter((r in resolved for r in trow.tolist()), bool, len(trow))
        repl: list[str | None] = [None] * len(ak)
        for i in np.nonzero((ak == ADD) & res)[0].tolist():
            repl[i] = json.dumps(expand(int(arow[i])))
        items = pc.coalesce(pa.array(repl, pa.string()), am.items)
        fa = _rebuild(am, ~((ak == BASE) & res), items)
        ft = _rebuild(tm, ~((tk == KEEP) & tres))
        out["full"] += _size(pa.table({"attributes": fa, "attributes_typed": ft}))
        del repl, items, fa, ft
        at += n
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--seed", type=int, default=80)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from trace_db.bench import guarded
    from trace_db.bench.memory import GB

    root = Path(a.store)
    files = sorted(root.glob("batches/*/shards/*/steps.parquet"))
    pick = sorted(random.Random(a.seed).sample(range(len(files)), a.shards))
    jobs = [guarded.Job(str(i), {"path": str(files[i]), "shard": i}, 2 * GB) for i in pick]
    lim = guarded.Limits(budget=6 * GB, workers=a.workers)
    res = []
    for r in guarded.run(shard, jobs, lim):
        if r.status != "ok":
            raise RuntimeError(f"shard {r.id}: {r.status} {r.value}")
        res.append(r.value)
        print(f"shard {r.id} done, peak {r.peak / GB:.2f} GB", flush=True)
    total_steps = sum(f.stat().st_size for f in files)
    Path(a.out).write_text(json.dumps({"sample": pick, "seed": a.seed, "steps_files": len(files),
                                       "total_steps_bytes": total_steps, "shards": res}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
