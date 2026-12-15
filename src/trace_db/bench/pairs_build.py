"""Word order for the unnested store (``unnested_build``), so that a phrase is checked against fewer strings.

The word index says which strings hold every word of a phrase, not whether the words stand side by side. Two ways
to know that, both built from the store's own strings as an addition next to it (every file of the store is linked,
nothing of it is changed):

- ``pairs``      every two adjacent words of a string, ``"a b"``, are a term of a second index with the layout of
  ``index/``: ``pairs/NNN.parquet`` with a row per (pair, shard) and its strings, sorted by pair, and ``pairs.parquet``
  listing their row groups. Words are folded and cut as for the word index; a word longer than ``MAX_TERM`` is
  ``LONG``. A phrase of words ``w1 w2 w3`` can only be in strings that hold the pairs ``w1 w2`` and ``w2 w3``.
- ``positions``  (pilot only) for every word and string the places of the word in the string, per shard.

Options of ``pairs`` (the pilot compares them):

- ``sep``     the term also holds the characters between the two words: ``a SEP b`` with ``SEP`` = ``\\x1f``, the
  characters as folded, every run of characters outside printable ASCII (and tab, line feed, carriage return) as one
  ``\\x01``, and ``\\x02`` for more than ``SEP_MAX`` characters (``separator``).
- ``common``  only pairs of two common words (``n`` at least ``min_n`` in the store's vocabulary, and ``LONG``), listed
  in ``common.parquet``. A rarer word is found by its own strings.
- ``blocks``  a pair lists the blocks of ``strings.parquet`` (row groups of about 1 MB) that hold it, not the strings.

Positions and pairs do not prove a phrase (case is folded), so the strings left are still checked.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths
from trace_db.bench.indexed_build import FOLD_SQL, LONG, MAX_TERM, WORD, _con
from trace_db.bench.memory import GB
from trace_db.bench.unnested_build import PARTS, _bounds, _merge

KINDS = ("pairs", "positions")
SEP, SEP_MAX = "\x1f", 8
TOKENS = (f"list_transform(regexp_extract_all(f, '{WORD}'), "
          f"lambda x: CASE WHEN strlen(x) > {MAX_TERM} THEN '{LONG}' ELSE x END)")  # fmt: skip


def separator(text: str) -> str:
    """The characters between two words as a pair term holds them (the text already folded)."""
    x = re.sub(r"[^\x20-\x7e\t\n\r]+", "\x01", text)
    return "\x02" if len(x) > SEP_MAX else x


SEPS = ("list_transform(string_split_regex(f, '[a-z0-9_]+'), lambda y: CASE WHEN length(regexp_replace(y, "
        "'[^\\x{20}-\\x{7e}\\t\\n\\r]+', chr(1), 'g')) > " + str(SEP_MAX) + " THEN chr(2) ELSE regexp_replace(y, "
        "'[^\\x{20}-\\x{7e}\\t\\n\\r]+', chr(1), 'g') END)")  # fmt: skip


def pair(first: str, sep: str | None, second: str) -> str:
    return f"{first}{SEP}{sep}{SEP}{second}" if sep is not None else f"{first} {second}"


def store_dir() -> Path:
    return paths.SHARED / "stores" / "v3-full" / "parquet_unnested_pairs"


def link(src: Path, root: Path) -> int:
    """Hard links in ``root`` to every file of the store ``src`` (missing ones only)."""
    n = 0
    for d, _dirs, files in os.walk(src):
        to = root / Path(d).relative_to(src)
        to.mkdir(parents=True, exist_ok=True)
        for f in files:
            if not (to / f).exists():
                os.link(Path(d) / f, to / f)
                n += 1
    return n


def _shard(a: dict[str, Any]) -> dict[str, Any]:
    """``pairs.parquet`` (or ``positions.parquet``) of one shard, from its searched strings."""
    import pyarrow.parquet as pq

    t0 = time.time()
    d, kind = Path(a["dir"]), a["kind"]
    tmp = d / f"{kind}.tmp"
    f = pq.ParquetFile(d / "strings.parquet")
    cuts, ends, size = [0], [0], 0
    for i in range(f.metadata.num_row_groups):
        ends.append(ends[-1] + f.metadata.row_group(i).num_rows)
        size += f.metadata.row_group(i).total_byte_size
        if size > 192 << 20:
            cuts.append(ends[-1])
            size = 0
    con = _con(a["mem"], a["threads"], d / f"{kind}.spill")
    opt = a.get("opt", {})
    if kind == "pairs":
        con.execute("CREATE TEMP TABLE w (term VARCHAR, text INTEGER)")
        if opt.get("common"):
            con.execute(f"CREATE TEMP TABLE cw AS SELECT term FROM read_parquet('{opt['common']}')")
        key = (f"l[i] || chr({ord(SEP)}) || p[i + 1] || chr({ord(SEP)}) || l[i + 1]" if opt.get("sep")
               else "l[i] || ' ' || l[i + 1]")  # fmt: skip
        cut, last = (f"chr({ord(SEP)})", 3) if opt.get("sep") else ("' '", 2)
        parts = (f"split_part(term, {cut}, 1)", f"split_part(term, {cut}, {last})")
    else:
        con.execute("CREATE TEMP TABLE w (term VARCHAR, text INTEGER, pos INTEGER[])")
    tokens = 0
    for lo, hi in zip(cuts, [*cuts[1:], ends[-1]], strict=True):
        hi = min(hi, a["searched"])
        if lo >= hi:
            continue
        folded = (f"(SELECT text, {FOLD_SQL} AS f FROM read_parquet('{d}/strings.parquet') "
                  f"WHERE text >= {lo} AND text < {hi})")  # fmt: skip
        seps = f", {SEPS} AS p" if kind == "pairs" and opt.get("sep") else ""
        some = f"(SELECT text, {TOKENS} AS l{seps} FROM {folded})"
        con.execute(f"CREATE OR REPLACE TEMP TABLE s AS {some}")
        some = "s"
        tokens += con.execute(f"SELECT coalesce(sum(len(l)), 0) FROM {some}").fetchall()[0][0]
        if kind == "pairs":
            con.execute(f"""INSERT INTO w SELECT x, text FROM (SELECT text, unnest(list_distinct(
                                list_transform(range(1, len(l)), lambda i: {key}))) AS x FROM {some})""")
        else:
            con.execute(f"""INSERT INTO w SELECT term, text, list(p ORDER BY p) FROM (
                                SELECT text, unnest(l) AS term, unnest(range(len(l)))::INTEGER AS p FROM {some})
                            GROUP BY term, text""")
    con.execute("DROP TABLE IF EXISTS s")
    if kind == "pairs" and opt.get("common"):  # pairs of two common words only
        con.execute(f"""CREATE TEMP TABLE keep AS SELECT term FROM (SELECT DISTINCT term FROM w)
                        WHERE {parts[0]} IN (SELECT term FROM cw) AND {parts[1]} IN (SELECT term FROM cw)""")
        con.execute("CREATE TEMP TABLE w2 AS SELECT w.* FROM w SEMI JOIN keep USING (term)")
        con.execute("DROP TABLE w")
        con.execute("ALTER TABLE w2 RENAME TO w")
    if kind == "pairs" and opt.get("blocks"):  # strings -> their blocks
        import pyarrow as pa

        con.register(
            "blk", pa.table({"lo": pa.array(ends[:-1], pa.int32()), "b": pa.array(range(len(ends) - 1), pa.int32())})
        )
        con.execute("CREATE TEMP TABLE w2 AS SELECT DISTINCT term, b AS text FROM w ASOF JOIN blk ON w.text >= blk.lo")
        con.execute("DROP TABLE w")
        con.execute("ALTER TABLE w2 RENAME TO w")
    posts = con.execute("SELECT count(*) FROM w").fetchall()[0][0]
    con.execute("SET preserve_insertion_order = true")
    pos = ", list(pos ORDER BY text) AS pos" if kind == "positions" else ""
    con.execute(f"""COPY (SELECT term, {a["shard"]}::INTEGER AS shard, count(*)::INTEGER AS n,
                          list(text ORDER BY text) AS ids{pos}
                          FROM w GROUP BY 1 ORDER BY 1)
                    TO '{tmp}' (FORMAT parquet, COMPRESSION zstd, PARQUET_VERSION v2, ROW_GROUP_SIZE 20000)""")
    con.close()
    shutil.rmtree(d / f"{kind}.spill", ignore_errors=True)
    os.replace(tmp, d / f"{kind}.parquet")
    return {"shard": a["shard"], "kind": kind, "opt": opt, "tokens": tokens, "postings": posts,
            "bytes": (d / f"{kind}.parquet").stat().st_size, "seconds": round(time.time() - t0, 1)}  # fmt: skip


def common_words(vocab: Path, out: Path, min_n: int) -> int:
    """``common.parquet``: the words held by at least ``min_n`` strings, and ``LONG``, sorted."""
    import duckdb

    con = duckdb.connect(config={"memory_limit": "4GB", "threads": 4})
    con.execute(f"""COPY (SELECT DISTINCT term FROM (SELECT reverse(term) AS term FROM read_parquet('{vocab}')
                          WHERE n >= {min_n} UNION ALL SELECT '{LONG}') ORDER BY 1) TO '{out}' (FORMAT parquet)""")
    n: int = con.execute(f"SELECT count(*) FROM read_parquet('{out}')").fetchall()[0][0]
    con.close()
    return n


def run(src: Path, root: Path, kind: str = "pairs", only: list[int] | None = None, max_gb: float = 12.0,
        workers: int = 4, parts: int = PARTS, merge: bool = True, opt: dict[str, Any] | None = None) -> dict[str, Any]:  # fmt: skip  # noqa: E501
    """Link the store ``src`` into ``root`` and add ``kind`` to every batch (``merge``: one index per batch).

    ``opt`` (pairs): ``sep``, ``blocks`` (bool), ``min_n`` (common words only), ``vocab`` (the vocabulary that says
    which words are common; default the batch's own)."""
    assert kind in KINDS, kind
    opt = dict(opt or {})
    t0 = time.time()
    linked = link(src, root)
    peak = 0

    def each(
        fn: Any, jobs: list[guarded.Job], what: str, n: int, again: list[guarded.Job] | None = None
    ) -> Iterator[Any]:
        """Results of the jobs; with ``again``, a job that ran out of its engine's memory is put there instead."""
        nonlocal peak
        lim = guarded.Limits(budget=int(max_gb * GB), min_free=8 * GB, workers=n, large=0.5)
        by = {j.id: j for j in jobs}
        for k, r in enumerate(guarded.run(fn, jobs, lim), 1):
            if again is not None and r.status == "error" and "Out of Memory" in str(r.value):
                again.append(by[r.id])
                continue
            if r.status != "ok":
                raise RuntimeError(f"{what} {r.id} {r.status}, peak {r.peak / GB:.1f} GB: {r.value}")
            peak = max(peak, r.peak)
            if k % max(1, len(jobs) // 50) == 0 or k == len(jobs):
                print(f"{datetime.now():%H:%M} {what} [{k}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min, "
                      f"largest job {peak / GB:.1f} GB", flush=True)  # fmt: skip
            yield r.value

    out: dict[str, Any] = {"kind": kind, "opt": opt, "linked": linked, "batches": []}
    for b in json.loads((root / "catalog.json").read_text())["batches"]:
        bd = root / b["dir"]
        sopt = {k: opt[k] for k in ("sep", "blocks") if opt.get(k)}
        if opt.get("min_n"):
            if not (bd / "common.parquet").exists():
                common_words(Path(opt.get("vocab") or bd / "vocab.parquet"), bd / "common.parquet", opt["min_n"])
            sopt["common"] = str(bd / "common.parquet")
        (bd / f"{kind}.json").write_text(
            json.dumps({k: opt.get(k) for k in ("sep", "blocks", "min_n")} | {"sep_max": SEP_MAX})
        )
        by = {v["shard"]: v for v in map(json.loads, (bd / "shards.jsonl").read_text().splitlines())}
        log = bd / f"{kind}-shards.jsonl"
        jobs = []
        for s, v in sorted(by.items()):
            sd = bd / "shards" / f"{s:05d}"
            if (only and s not in only) or (sd / f"{kind}.parquet").exists():
                continue
            a = {"shard": s, "dir": str(sd), "kind": kind, "searched": v["searched"], "mem": 3.0, "threads": 2,
                 "opt": sopt}  # fmt: skip
            jobs.append(guarded.Job(f"{s:05d}", a, int((3.4 + v["raw"] / GB) * GB)))
        again: list[guarded.Job] = []
        with log.open("a") as f:
            for r in each(_shard, jobs, kind, workers, again):
                f.write(json.dumps(r) + "\n")
                f.flush()
            # out of memory: alone, with more memory and one thread
            big = [guarded.Job(j.id, {**j.payload, "mem": 7.0, "threads": 1}, int(9 * GB)) for j in again]
            for r in each(_shard, big, kind, 1):
                f.write(json.dumps(r) + "\n")
                f.flush()
        done = {v["shard"]: v for v in map(json.loads, log.read_text().splitlines())}
        stats: dict[str, Any] = {"dir": b["dir"], "shards": len(done),
                                 **{k: sum(v[k] for v in done.values()) for k in ("tokens", "postings", "bytes")},
                                 "shard_seconds": round(sum(v["seconds"] for v in done.values()), 1)}  # fmt: skip
        if merge and kind == "pairs":
            (bd / "pairs").mkdir(exist_ok=True)
            ready = bd / "pairs" / "parts.json"
            if not ready.exists():
                bounds = _bounds(bd, parts, "pairs")
                mj = [guarded.Job(f"{i:03d}", {"part": i, "lo": lo, "hi": hi, "root": str(bd), "name": "pairs",
                                               "vocab": False, "out": str(bd / "pairs" / f"{i:03d}.parquet"),
                                               "mem": 3.5, "threads": 2}, int(4.6 * GB))
                      for i, (lo, hi) in enumerate(zip(bounds, [*bounds[1:], ""], strict=True))]  # fmt: skip
                got = sorted(each(_merge, mj, "merge", 2), key=lambda p: p["part"])
                ready.write_text(json.dumps(got))
            got = json.loads(ready.read_text())
            if sum(p["postings"] for p in got) != stats["postings"]:
                raise RuntimeError(f"{b['dir']}: the merged pairs do not hold the postings of the shards")
            import pyarrow as pa
            import pyarrow.parquet as pq

            groups = [(p["part"], g, *x) for p in got for g, x in enumerate(p["groups"])]
            names = ("part", "grp", "lo", "hi", "rows", "postings")
            t = pa.table({k: [g[i] for g in groups] for i, k in enumerate(names)})
            n = t.num_rows  # how the pairs were made, for the reader
            t = (
                t.append_column("sep", pa.array([bool(opt.get("sep"))] * n))
                .append_column("blocks", pa.array([bool(opt.get("blocks"))] * n))
                .append_column("min_n", pa.array([int(opt.get("min_n") or 0)] * n))
            )
            pq.write_table(t, bd / "pairs.parquet", compression="zstd")
            stats |= {"index_bytes": sum(p["bytes"] for p in got), "rows": sum(p["rows"] for p in got),
                      "groups": len(groups)}  # fmt: skip
        out["batches"].append(stats)
    out |= {"built": datetime.now(UTC).isoformat(timespec="seconds"), "minutes": round((time.time() - t0) / 60, 1),
            "largest_job_bytes": peak}  # fmt: skip
    (root / f"built-{kind}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=paths.SHARED / "stores" / "v3-full" / "parquet_unnested")
    ap.add_argument("--out", type=Path, default=store_dir())
    ap.add_argument("--kind", default="pairs", choices=KINDS)
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-gb", type=float, default=12.0)
    ap.add_argument("--parts", type=int, default=PARTS)
    ap.add_argument("--no-merge", action="store_true")
    ap.add_argument("--sep", action="store_true")
    ap.add_argument("--blocks", action="store_true")
    ap.add_argument("--min-n", type=int, default=0)
    ap.add_argument("--vocab", default="")
    args = ap.parse_args()
    only = [int(x) for x in args.only.split(",") if x]
    o = {"sep": args.sep, "blocks": args.blocks, "min_n": args.min_n, "vocab": args.vocab}
    print(json.dumps(run(args.src, args.out, args.kind, only, args.max_gb, args.workers, args.parts,
                         not args.no_merge, o)), flush=True)  # fmt: skip
