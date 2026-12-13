"""LanceDB candidate: Lance tables with Lance's indexes; DuckDB reads them through its Lance extension for counts and
joins. The query logic is that of ``parquet_indexed``; only where rows and texts come from differs."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from trace_db.bench import paths, s3local
from trace_db.bench.adapters import parquet_pool, pool_search
from trace_db.bench.adapters.base import Mode
from trace_db.bench.adapters.parquet_indexed import IndexedConn

LOW = (1 << 32) - 1
BATCH = 256
INDEX_CACHE, META_CACHE = 2 << 30, 1 << 30  # Lance keeps 6 GB of indexes by default


def quote(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def ranges(numbers: list[int], most: int = 1 << 30) -> list[tuple[int, int]]:
    """Runs of neighbouring numbers, as (first, last); the closest ones are joined until there are at most ``most``."""
    out: list[tuple[int, int]] = []
    for n in sorted(numbers):
        if out and out[-1][1] == n - 1:
            out[-1] = (out[-1][0], n)
        else:
            out.append((n, n))
    if len(out) > most:
        gaps = sorted(range(1, len(out)), key=lambda i: out[i - 1][1] - out[i][0])[: most - 1]  # the widest
        cuts = [0, *sorted(gaps), len(out)]
        out = [(out[i][0], out[j - 1][1]) for i, j in zip(cuts, cuts[1:], strict=False)]
    return out


class LanceConn(IndexedConn):
    def __init__(self, root: Path | str, mode: Mode, threads: int, memory_gb: float, port: int | None = None) -> None:
        import duckdb
        import lance

        place = s3local.Place(root, port)
        root = place.root
        self.mode, self.threads, self.answer, self.fs = mode, threads, None, None
        self.counted = place.s3 and place.port == s3local.PROXY
        if self.counted and mode == "accounting":
            s3local.counts(reset=True)
        options = s3local.lance_options(place.port) if place.s3 else None
        self.con = duckdb.connect(config={"threads": threads, "memory_limit": f"{memory_gb}GB", **s3local.DUCK})
        self.con.execute(f"LOAD '{paths.MAIN / 'bundle' / 'duckdb' / 'lance.duckdb_extension'}'")
        self.con.execute("SET preserve_insertion_order = false")
        self.con.execute("SET enable_progress_bar = false")
        self.con.execute(f"SET temp_directory = '{Path(tempfile.gettempdir()) / f'trace_db.{os.getpid()}.tmp'}'")
        if options:
            pairs = ", ".join(f"'{k}': '{v}'" for k, v in options.items())
            self.con.execute(f"CREATE SECRET lance_s3 (TYPE lance, SCOPE '{root}', STORAGE_OPTIONS MAP {{{pairs}}})")
        built = json.loads(place.get("built.json")[0] or b"{}")
        self.table = {t: f"'{root}/{t}.lance'" for t in ("runs", "by_source", "steps", "texts")}
        self.shards = [str(i) for i in range(built["shards"])]
        # one session: the limits hold for both tables together
        session = lance.Session(index_cache_size_bytes=INDEX_CACHE, metadata_cache_size_bytes=META_CACHE)  # type: ignore[attr-defined]
        self.steps_of = lance.dataset(f"{root}/steps.lance", session=session, storage_options=options)
        self.text_of = lance.dataset(f"{root}/texts.lance", session=session, storage_options=options)
        self.con.execute(f"CREATE VIEW runs AS SELECT *, source AS repo FROM {self.table['runs']}")
        self.con.execute(f"CREATE VIEW traces AS SELECT *, source AS repo FROM {self.table['by_source']}")
        self.con.execute(f"CREATE VIEW spans AS SELECT * EXCLUDE (shard, rk) FROM {self.table['steps']}")

    def cursor(self) -> LanceConn:
        c = object.__new__(LanceConn)
        c.__dict__.update(self.__dict__)
        c.con, c.answer = self.con.cursor(), None
        # the extension is loaded for the whole database, so the cursor has it too
        return c

    def close(self) -> None:
        self.con.close()

    def _some(self, shards: list[int] | None) -> str:
        # a flat list: Lance walks through nested conditions recursively and runs out of stack on hundreds of them
        if shards is None or len(shards) == len(self.shards):
            return "true"
        return f"shard IN ({', '.join(map(str, shards)) or 'NULL'})"

    def files(self, name: str, shards: list[int] | None = None, options: str = "") -> str:
        assert name == "steps" and not options
        return f"(SELECT * EXCLUDE (shard, rk) FROM {self.table['steps']} WHERE {self._some(shards)})"

    def _numbered(self) -> str:
        return self.table["steps"]

    def _steps(self, shards: list[int] | None = None, name: str = "") -> str:
        if name:
            shards = self._shards_of(name)
        if not shards and shards is not None:
            return f"(SELECT * FROM {self.table['steps']} LIMIT 0)"
        return f"(SELECT * FROM {self.table['steps']} WHERE {self._some(shards)})"

    def _run_steps(self, shard: int, run: int) -> pa.Table:
        # with the SDK: the extension of DuckDB compares the key of every row instead of asking the index
        return self.steps_of.scanner(filter=f"rk = {shard << 32 | run}").to_table().drop_columns(["rk"])

    def _read_texts(self, shard: int, ids: pa.Array) -> pa.Table:
        keys = ", ".join(str(shard << 32 | i) for i in ids.to_pylist())
        t = self.text_of.scanner(columns=["tk", "t"], filter=f"tk IN ({keys})").to_table()
        return pa.table({"text": pc.bit_wise_and(t["tk"], LOW).cast(pa.int32()), "t": t["t"].cast(pa.large_string())})

    def run(self, q: dict[str, Any]) -> Any:
        if q["params"].get("variant") != "top_calls":
            return super().run(q)
        # from the largest values down: "IS NOT NULL" would make the index list nearly every row
        p = {k: v for k, v in q["params"].items() if k != "variant"}
        have = "gen_ai_usage_input_tokens IS NOT NULL"
        for least in (1 << 20, 1 << 18, 1 << 16, 1 << 14):
            sql = pool_search.SQL["top_calls"].replace(have, f"gen_ai_usage_input_tokens >= {least}")
            got = self.con.execute(sql, p).fetchall()
            if len(got) == p["k"]:
                return [list(r) for r in got]
        sql = pool_search.SQL["top_calls"].replace(have, "coalesce(gen_ai_usage_input_tokens, -1) >= 0")
        return [list(r) for r in self.con.execute(sql, p).fetchall()]

    def hits(self, name: str, phrase: str | None, *, regex: str | None = None, ignore_case: bool = False,
             shards: list[int] | None = None) -> None:  # fmt: skip
        if phrase is not None:
            where = f"contains(t, {quote(phrase)})"
        else:
            where = f"regexp_like(t, {quote(('(?i)' if ignore_case else '') + (regex or ''))})"
        if shards is not None and not shards:
            where = "false"
        elif shards is not None and len(shards) < len(self.shards):
            some = ranges(shards, 16)
            where += " AND (" + " OR ".join(f"tk BETWEEN {a << 32} AND {b << 32 | LOW}" for a, b in some) + ")"
        # small batches: some texts have megabytes, and Lance reads a batch on every thread
        got = self.text_of.scanner(columns=["tk"], filter=where, batch_size=BATCH).to_table()["tk"]
        found = pa.table(
            {"shard": pc.shift_right(got, 32).cast(pa.int32()), "text": pc.bit_wise_and(got, LOW).cast(pa.int32())}
        )
        if shards is not None:  # the ranges may take in others
            found = found.filter(pc.is_in(found["shard"], pa.array(shards, pa.int32())))
        self.con.register("found", found)
        self.con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS SELECT shard, text FROM found")
        self.con.unregister("found")


class LanceIndexed(parquet_pool.ParquetPool):
    name = "lance_indexed"
    description = "Lance tables with Lance's lookup and n-gram indexes; DuckDB for counts and joins"

    def store(self, tier: str) -> Path:
        return self.root or parquet_pool.store_dir().parent / "lance_indexed"

    def _built(self, tier: str) -> dict[str, Any]:
        return json.loads((self.store(tier) / "built.json").read_text())  # type: ignore[no-any-return]

    def footprint(self, tier: str) -> dict[str, Any]:
        parts: dict[str, int] = {}
        for t, x in self._built(tier)["tables"].items():
            parts[t] = x["data_bytes"]
            parts |= {f"{t}.{c} {i['kind']}": i["bytes"] for c, i in x["index"].items()}
        return {"total_bytes": sum(parts.values()), "by_column": parts}

    def settings(self) -> dict[str, Any]:
        import duckdb
        import lance

        env = {k: v for k, v in os.environ.items() if re.match("LANCE_", k)}
        return {
            "duckdb": duckdb.__version__,
            "lance": lance.__version__,
            "pyarrow": pa.__version__,
            "batch": BATCH,
            "index_cache": INDEX_CACHE,
            "metadata_cache": META_CACHE,
            "env": env,
        }

    def connect(self, tier: str, mode: Mode, threads: int = parquet_pool.THREADS,
                memory_gb: float = parquet_pool.MEMORY_GB) -> LanceConn:  # fmt: skip
        return LanceConn(self.store(tier).resolve(), mode, threads, memory_gb)


__all__ = ["LanceConn", "LanceIndexed"]
