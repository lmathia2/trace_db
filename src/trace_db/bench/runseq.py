"""Run tool-sequence table (X0080): one row per run with its ordered tool steps, answered with one scan.

The order, failure and parent queries on tool calls (Q10 sequences, Q12 ``child_errors`` / ``siblings``, Q13
``errors_and_tool``) only need, per run, the ordered list of its tool calls with their name, status and start, and
which model call each one was made by. ``tool_edges`` keeps one row per tool span (9.1M rows, sorted by tool);
here each run is one row of lists, in step order (start time, then span id, as the queries order them):

- ``trace_id``;
- ``tool``: list<int16>, codes into the batch's tool names (``runseq.json``); -1 = no name;
- ``status``: list<int8>, the span status code (-1 = none);
- ``start``: list<int64>, start time in ns since the epoch (-1 = none);
- ``parent``: list<int32>, index into ``chats`` of the model call that made the step (-1 = its parent is not a
  model call);
- ``chats``: list<string>, span ids of the model calls that made steps, in order of first use;
- ``chat_errors``: int32, failed model calls of the run (status 2), from ``runs.parquet``.

A query reads only the columns it needs of ``runseq.parquet`` (one file per batch, one scan) and answers in numpy,
vectorized over all steps. ``error_above`` (it walks ancestors that are not tool calls) and the text queries are not
answered here.

Build (from ``tools.parquet`` and ``runs.parquet`` of the store; no base file is changed):
``python -m trace_db.bench.runseq build --root <store> --out <dir>``; upload (additive) with
``... upload --out <dir> --to s3://bucket/store``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FILE = "runseq.parquet"
MANIFEST = "runseq.json"
VARIANTS = frozenset({"fail_streak", "directly", "recovery", "unverified", "bounds", "child_errors", "siblings",
                      "errors_and_tool"})  # fmt: skip
# the variants the reader takes from this table: those a scan of the whole table answers faster than the tool-span
# tables, whose rows are sorted by tool name so that a query on one tool reads only its row groups (measured on the
# real store: recovery, child_errors, siblings and errors_and_tool are faster there)
ROUTED = frozenset({"fail_streak", "directly", "unverified", "bounds"})
# the columns each variant reads
COLUMNS = {
    "fail_streak": ("trace_id", "status"),
    "directly": ("trace_id", "tool"),
    "recovery": ("trace_id", "tool", "status", "start"),
    "unverified": ("trace_id", "tool"),
    "bounds": ("trace_id", "tool"),
    "child_errors": ("trace_id", "status", "parent", "chats"),
    "siblings": ("trace_id", "tool", "parent", "chats"),
    "errors_and_tool": ("trace_id", "tool", "status", "chat_errors"),
}


# ----------------------------------------------------------------------------------------------- answers


class Ids:
    """Run ids of a scan, kept as Arrow; only those of answer rows become Python strings."""

    def __init__(self, arr: Any) -> None:
        self.arr = arr

    def __len__(self) -> int:
        return len(self.arr)

    def __getitem__(self, i: Any) -> str:
        v: str = self.arr[int(i)].as_py()
        return v

    def __iter__(self) -> Any:
        return iter(self.arr.to_pylist())


@dataclass
class Seq:
    """The columns of a scan, flattened: ``off[r]:off[r+1]`` are the steps of run ``r``. Tool codes are global
    (``names``); a column that was not read is None."""

    trace: Any  # list[str] or Ids
    off: Any  # int64, len(trace) + 1
    names: list[str]
    tool: Any = None
    status: Any = None
    start: Any = None
    parent: Any = None
    chats: list[list[str]] | None = None
    chat_errors: Any = None

    def run_of(self) -> Any:
        import numpy as np

        return np.repeat(np.arange(len(self.trace)), np.diff(self.off))

    def code(self, name: str) -> int:
        """The code of a tool name; -2 (matches nothing) if no step has it."""
        try:
            return self.names.index(name)
        except ValueError:
            return -2


def answer(s: Seq, variant: str, p: dict[str, Any]) -> list[list[Any]]:
    """The rows of ``pool_search.SQL[variant]`` (as ``tool_edges`` gives them), in no particular order."""
    import numpy as np

    n = len(s.trace)
    run = s.run_of()
    if variant == "fail_streak":
        err = s.status == 2
        first = np.ones(len(err), bool)
        first[1:] = run[1:] != run[:-1]
        begin = err & (first | ~np.roll(err, 1))
        seg = np.cumsum(begin) - 1
        lens = np.bincount(seg[err], minlength=int(begin.sum()))
        best = np.zeros(n, np.int64)
        np.maximum.at(best, run[begin], lens)
        return [[s.trace[r], int(best[r])] for r in np.nonzero(best >= p["min"])[0]]
    if variant == "directly":
        a, b = s.code(p["a"]), s.code(p["b"])
        hit = (s.tool[:-1] == a) & (s.tool[1:] == b) & (run[:-1] == run[1:])
        cnt = np.bincount(run[:-1][hit], minlength=n)
        return [[s.trace[r], int(cnt[r])] for r in np.nonzero(cnt)[0]]
    if variant == "recovery":
        x = s.tool == s.code(p["tool"])
        big = np.iinfo(np.int64).max
        failed = np.full(n, big, np.int64)
        f = x & (s.status == 2)
        np.minimum.at(failed, run[f], s.start[f])
        ok = x & (s.status >= 0) & (s.status != 2) & (s.start > failed[run])
        rec = np.full(n, big, np.int64)
        np.minimum.at(rec, run[ok], s.start[ok])
        return [[s.trace[r], int(failed[r]), int(rec[r])] for r in np.nonzero(rec < big)[0]]
    if variant == "unverified":
        i = np.arange(len(run)) - s.off[run] + 1
        edit = np.isin(s.tool, [s.code(t) for t in p["edits"]])
        test = np.isin(s.tool, [s.code(t) for t in p["runs"]])
        le = np.zeros(n, np.int64)
        np.maximum.at(le, run[edit], i[edit])
        lr = np.zeros(n, np.int64)
        np.maximum.at(lr, run[test], i[test])
        return [[s.trace[r]] for r in np.nonzero((le > 0) & (le > lr))[0]]
    if variant == "bounds":
        named = np.nonzero(s.tool >= 0)[0]  # arg_min / arg_max skip steps without a name
        if not len(named):
            return []
        i = np.searchsorted(named, s.off[:-1])  # first named step at or after each run's start
        j = np.searchsorted(named, s.off[1:]) - 1  # last named step before each run's end
        has = (i < len(named)) & (j >= i)
        lo, hi = named[np.minimum(i, len(named) - 1)], named[np.maximum(j, 0)]
        keep = has & (s.tool[lo] == s.code(p["first"])) & (s.tool[hi] == s.code(p["last"]))
        return [[s.trace[r]] for r in np.nonzero(keep)[0]]
    if variant in ("child_errors", "siblings"):
        assert s.chats is not None
        made = s.parent >= 0
        if variant == "child_errors":
            m = made & (s.status == 2)
            keys, cnt = np.unique(np.stack([run[m], s.parent[m]]), axis=1, return_counts=True)
            return [[s.trace[r], s.chats[r][c], int(k)] for (r, c), k in zip(keys.T.tolist(), cnt.tolist(), strict=True)
                    if k >= p["min"]]  # fmt: skip
        a, b = s.code(p["a"]), s.code(p["b"])
        if a == b:
            return []
        out = []
        for code in (a, b):
            m = made & (s.tool == code)
            out.append({(int(r), int(c)) for r, c in zip(run[m], s.parent[m], strict=True)})
        return [[s.trace[r], s.chats[r][c]] for r, c in out[0] & out[1]]
    if variant == "errors_and_tool":
        has = np.zeros(n, bool)
        has[run[s.tool == s.code(p["tool"])]] = True
        t = np.bincount(run[s.status == 2], minlength=n)
        ok = has & (t > 0) & (s.chat_errors > 0)
        return [[s.trace[r], int(s.chat_errors[r]), int(t[r])] for r in np.nonzero(ok)[0]]
    raise ValueError(variant)


def from_arrow(table: Any, names: list[str]) -> Seq:
    """A scan (``pyarrow.Table`` of some of the columns) as a ``Seq``; ``names`` are the batch's tool names."""
    import numpy as np
    import pyarrow as pa

    def flat(col: str, dtype: Any) -> Any:
        arr = table.column(col).combine_chunks()
        return np.asarray(arr.values.to_numpy(zero_copy_only=False), dtype=dtype), arr.offsets.to_numpy()

    trace = Ids(table.column("trace_id").combine_chunks())
    off = None
    got: dict[str, Any] = {}
    for col, dt in (("tool", np.int16), ("status", np.int8), ("start", np.int64), ("parent", np.int32)):
        if col in table.column_names:
            got[col], off = flat(col, dt)
    if off is None:
        raise ValueError("a scan needs one list column")
    chats = table.column("chats").to_pylist() if "chats" in table.column_names else None
    ce = table.column("chat_errors").to_numpy() if "chat_errors" in table.column_names else None
    del pa
    return Seq(trace, np.asarray(off, np.int64), names, chats=chats, chat_errors=ce, **got)


def merge(parts: list[Seq]) -> Seq:
    """Scans of several batches as one, with one set of tool codes."""
    import numpy as np

    if len(parts) == 1:
        return parts[0]
    names: list[str] = []
    for p in parts:
        names += [x for x in p.names if x not in names]
    out = Seq([t for p in parts for t in p.trace], np.zeros(1, np.int64), names)
    offs = [out.off]
    base = 0
    for p in parts:
        offs.append(p.off[1:] + base)
        base += int(p.off[-1])
    out.off = np.concatenate(offs)
    for col in ("status", "start", "parent", "chat_errors"):
        vals = [getattr(p, col) for p in parts]
        setattr(out, col, None if vals[0] is None else np.concatenate(vals))
    if parts[0].tool is not None:
        remap = []
        for p in parts:
            table = np.array([names.index(x) for x in p.names] + [-1], np.int16)  # code -1 stays -1
            remap.append(table[p.tool])
        out.tool = np.concatenate(remap)
    if parts[0].chats is not None:
        out.chats = [c for p in parts for c in (p.chats or [])]
    return out


# ----------------------------------------------------------------------------------------------- reader


class Reader:
    """The tables of every batch of a store (``place``: ``s3local.Place``), scanned with the connection's DuckDB so
    its HTTP and file caches apply."""

    def __init__(self, con: Any, place: Any, batches: list[dict[str, Any]]) -> None:
        self.con = con
        self.files: list[tuple[str, list[str]]] = []
        for b in batches:
            raw, _ = place.get(f"{b['dir']}/{MANIFEST}")
            if raw is None:
                self.files = []
                return
            self.files.append((f"{place.root}/{b['dir']}/{FILE}", json.loads(raw)["tools"]))

    @property
    def ok(self) -> bool:
        return bool(self.files)

    def scan(self, columns: tuple[str, ...]) -> Seq:
        parts = []
        for path, names in self.files:
            t = self.con.sql(f"SELECT {', '.join(columns)} FROM read_parquet('{path}')").to_arrow_table()
            parts.append(from_arrow(t, names))
        return merge(parts)

    def run(self, q: dict[str, Any]) -> list[list[Any]]:
        p = {k: v for k, v in q["params"].items() if k != "variant"}
        v = q["params"]["variant"]
        return answer(self.scan(COLUMNS[v]), v, p)


# ----------------------------------------------------------------------------------------------- build


def _build_batch(a: dict[str, Any]) -> dict[str, Any]:
    """runseq.parquet and runseq.json of one batch, from its tools.parquet and runs.parquet."""
    import duckdb
    import pyarrow as pa
    import pyarrow.compute
    import pyarrow.parquet as pq

    src, out = Path(a["src"]), Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"memory_limit": f"{a['mem_gb']}GB", "threads": a["threads"]})
    con.execute("SET enable_progress_bar = false")
    con.execute(f"SET temp_directory = '{out / '.tmp'}'")
    tools = str(src / "tools.parquet")
    names = [r[0] for r in con.execute(f"""SELECT DISTINCT gen_ai_tool_name FROM read_parquet('{tools}')
        WHERE gen_ai_tool_name IS NOT NULL ORDER BY 1""").fetchall()]  # fmt: skip
    if len(names) >= 2**15:
        raise ValueError("too many tool names for int16 codes")
    con.execute("CREATE TEMP TABLE names (name VARCHAR, code SMALLINT)")
    con.execute("INSERT INTO names SELECT unnest($1), unnest(range($2))::SMALLINT", [names, len(names)])
    # steps in order; the model call that made a step, numbered within its run by first use
    con.execute(f"""CREATE TEMP TABLE s AS
        SELECT t.trace_id, coalesce(n.code, -1)::SMALLINT AS tool, coalesce(t.status_code, -1)::TINYINT AS status,
               coalesce(epoch_ns(t.start_time), -1) AS start, t.start_time, t.span_id,
               CASE WHEN t.parent_is_chat THEN t.parent_span_id END AS chat
        FROM read_parquet('{tools}') t LEFT JOIN names n ON n.name = t.gen_ai_tool_name""")
    con.execute("""CREATE TEMP TABLE c AS
        SELECT trace_id, chat, (row_number() OVER (PARTITION BY trace_id ORDER BY chat) - 1)::INT AS idx
        FROM (SELECT DISTINCT trace_id, chat FROM s WHERE chat IS NOT NULL)""")
    con.execute(f"""CREATE TEMP TABLE e AS SELECT trace_id, sum(call_errors)::INT AS chat_errors
        FROM read_parquet('{src / "runs.parquet"}') WHERE trace_id IN (SELECT DISTINCT trace_id FROM s) GROUP BY 1""")
    tmp = out / (FILE + ".tmp")
    t = con.sql("""
        WITH o AS (SELECT s.*, coalesce(c.idx, -1) AS parent FROM s LEFT JOIN c USING (trace_id, chat)),
          seq AS (SELECT trace_id,
                         list(tool ORDER BY start_time NULLS LAST, span_id) AS tool,
                         list(status ORDER BY start_time NULLS LAST, span_id) AS status,
                         list(start ORDER BY start_time NULLS LAST, span_id) AS start,
                         list(parent ORDER BY start_time NULLS LAST, span_id) AS parent
                  FROM o GROUP BY 1),
          ch AS (SELECT trace_id, list(chat ORDER BY idx) AS chats FROM c GROUP BY 1)
        SELECT seq.*, coalesce(ch.chats, []::VARCHAR[]) AS chats, coalesce(e.chat_errors, 0)::INT AS chat_errors
        FROM seq LEFT JOIN ch USING (trace_id) LEFT JOIN e USING (trace_id) ORDER BY trace_id""").to_arrow_table()
    schema = pa.schema([("trace_id", pa.string()), ("tool", pa.list_(pa.int16())), ("status", pa.list_(pa.int8())),
                        ("start", pa.list_(pa.int64())), ("parent", pa.list_(pa.int32())),
                        ("chats", pa.list_(pa.string())), ("chat_errors", pa.int32())])  # fmt: skip
    t = t.cast(schema)
    pq.write_table(t, tmp, compression="zstd", compression_level=9, row_group_size=len(t) or 1,
                   use_dictionary=["tool", "status"],
                   column_encoding={"start": "DELTA_BINARY_PACKED", "parent": "DELTA_BINARY_PACKED"})  # fmt: skip
    os.replace(tmp, out / FILE)
    con.close()
    h = hashlib.sha256((out / FILE).read_bytes()).hexdigest()
    steps = int(pa.compute.sum(pa.compute.list_value_length(t.column("tool"))).as_py() or 0)
    man = {"built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tools": names,
           "file": {"name": FILE, "bytes": (out / FILE).stat().st_size, "rows": len(t), "steps": steps,
                    "sha256": h}}  # fmt: skip
    (out / MANIFEST).write_text(json.dumps(man, indent=1))
    return man


def build(root: Path, out: Path, max_gb: float = 4.0, threads: int = 2) -> dict[str, Any]:
    """Every batch of the store ``root``, each in a guarded process; batches already written are skipped."""
    from trace_db.bench import guarded
    from trace_db.bench.memory import GB

    cat = json.loads((root / "catalog.json").read_text())
    jobs = []
    for b in cat["batches"]:
        dest = out / b["dir"]
        if (dest / MANIFEST).exists():
            continue
        jobs.append(guarded.Job(b["dir"], {"src": str(root / b["dir"]), "out": str(dest), "threads": threads,
                                           "mem_gb": round(max_gb * 0.6, 2)}, int(max_gb * GB)))  # fmt: skip
    lim = guarded.Limits(budget=int(max_gb * 1.5 * GB), workers=1, large=0.9)
    res = {}
    for r in guarded.run(_build_batch, jobs, lim):
        if r.status != "ok":
            raise RuntimeError(f"{r.id}: {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
        res[r.id] = {"peak_gb": round(r.peak / GB, 2), "seconds": round(r.seconds, 1)}
    return res


def upload(out: Path, to: str) -> int:
    """Add the tables of every batch under ``out`` to the store ``to`` (S3 or a directory). Additive: a file already
    there is an error, never replaced; the manifest goes last, so a reader never sees the table early."""
    import shutil

    from trace_db.bench import s3local

    place = s3local.Place(to)
    paths = sorted(p for name in (FILE, MANIFEST) for p in out.glob(f"batches/*/{name}"))
    paths.sort(key=lambda p: p.name == MANIFEST)
    total = 0
    for p in paths:
        rel = str(p.relative_to(out))
        if place.s3:
            if place.exists(rel):
                raise RuntimeError(f"{rel} exists in {to}; files are never replaced")
            total += place.upload(out, "", [p], resume=False)
        else:
            dest = Path(to) / rel
            if dest.exists():
                raise RuntimeError(f"{rel} exists in {to}; files are never replaced")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, dest)
            total += p.stat().st_size
    return total


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--max-gb", type=float, default=4.0)
    b.add_argument("--threads", type=int, default=2)
    u = sub.add_parser("upload")
    u.add_argument("--out", type=Path, required=True)
    u.add_argument("--to", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        print(json.dumps(build(args.root, args.out, args.max_gb, args.threads), indent=1))
    else:
        print(f"uploaded {upload(args.out, args.to)} bytes")


if __name__ == "__main__":
    main()
