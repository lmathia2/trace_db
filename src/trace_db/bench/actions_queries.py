"""The four questions of X0005 in SQL (DuckDB) over the action table, and the same on today's span table.

Arms: ``exact`` compares actions by tool and exact arguments (``args_fp``), ``normalized`` by the normal form
(``args_nfp``). The verdicts are read from ``data/labels`` when the connection opens and joined at query time;
the action table holds none.

Q1 first action at which two attempts differ; Q2 actions common in failed attempts of a task and rare in passed ones;
Q3 the same action repeated; Q4 the last failed action and what followed. ``signals`` computes per-run signals for
every run at once, for the separation measurements.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path
from typing import Any

_FIRST_WORD = r'"(?:command|cmd|script)":"(?:cd <PATH> ?(?:&&|;) ?)?([^ "\\]+)'
KEYS = {
    "exact": "args_fp",
    "normalized": "args_nfp",
    # probes, batch only: the tool alone; the tool and the first word of a shell command
    "tool": "hash(tool)",
    "coarse": "hash(tool, regexp_extract(args_norm, '" + _FIRST_WORD + "', 1))",
}
COMMON, RARE, MIN_FAILED, TOP = 0.2, 0.05, 3, 10  # Q2: in >= 20% of failed attempts, <= 5% of passed, >= 3 failed


class Actions:
    def __init__(self, root: Path, labels: Path, *, mem_gb: float = 3.0, threads: int = 4) -> None:
        import duckdb

        self.root = Path(root)
        self.con = duckdb.connect(config={"memory_limit": f"{mem_gb}GB", "threads": threads})
        self.con.execute(f"CREATE VIEW actions AS SELECT * FROM read_parquet('{self.root}/actions.parquet')")
        self.con.execute(f"CREATE VIEW runs AS SELECT * FROM read_parquet('{self.root}/runs.parquet')")
        self.con.execute(f"""CREATE TEMP TABLE verdicts AS SELECT trace_id, verdict
            FROM read_json('{labels}/outcomes-leaderboard.jsonl', columns={{'trace_id': 'VARCHAR', 'verdict': 'VARCHAR'}})""")  # noqa: E501
        self.task_range = {(b, t): (lo, hi) for b, t, lo, hi in self.con.execute(
            "SELECT benchmark, task, min(run_no), max(run_no) FROM runs GROUP BY ALL").fetchall()}  # fmt: skip

    def close(self) -> None:
        self.con.close()

    # ------------------------------------------------------------------ Q1
    def first_divergence(self, a: int, b: int, arm: str) -> dict[str, Any]:
        k = KEYS[arm]
        row = self.con.execute(f"""
            WITH x AS (SELECT pos, tool, {k} AS k FROM actions WHERE run_no = $a),
                 y AS (SELECT pos, tool, {k} AS k FROM actions WHERE run_no = $b),
                 d AS (SELECT min(pos) AS pos FROM x FULL JOIN y USING (pos)
                       WHERE x.k IS DISTINCT FROM y.k OR x.tool IS DISTINCT FROM y.tool)
            SELECT d.pos, (SELECT count(*) FROM x), (SELECT count(*) FROM y),
                   (SELECT tool FROM x WHERE x.pos = d.pos), (SELECT tool FROM y WHERE y.pos = d.pos) FROM d""",
            {"a": a, "b": b}).fetchone()  # fmt: skip
        assert row is not None
        return {"pos": row[0], "len_a": row[1], "len_b": row[2], "tool_a": row[3], "tool_b": row[4]}

    # ------------------------------------------------------------------ Q2
    def failed_only(self, benchmark: str, task: str, arm: str) -> list[list[Any]]:
        k = KEYS[arm]
        lo, hi = self.task_range[benchmark, task]
        rows = self.con.execute(f"""
            WITH r AS (SELECT run_no, v.verdict FROM runs JOIN verdicts v USING (trace_id)
                       WHERE run_no BETWEEN $lo AND $hi),
                 d AS (SELECT DISTINCT a.run_no, r.verdict, {k} AS k FROM actions a JOIN r USING (run_no)
                       WHERE a.run_no BETWEEN $lo AND $hi),
                 n AS (SELECT count(*) FILTER (WHERE verdict = 'fail') AS nf,
                              count(*) FILTER (WHERE verdict = 'pass') AS np FROM r)
            SELECT k, count(*) FILTER (WHERE verdict = 'fail') AS f, count(*) FILTER (WHERE verdict = 'pass') AS p,
                   any_value(nf), any_value(np)
            FROM d, n GROUP BY k
            HAVING f >= {MIN_FAILED} AND f >= {COMMON} * any_value(nf) AND p <= {RARE} * greatest(any_value(np), 1)
            ORDER BY f / any_value(nf) - p / greatest(any_value(np), 1) DESC, k LIMIT {TOP}""",
            {"lo": lo, "hi": hi}).fetchall()  # fmt: skip
        return [[r[0], r[1], r[2]] for r in rows]

    # ------------------------------------------------------------------ Q3
    def loops(self, run: int, arm: str) -> dict[str, Any]:
        k = KEYS[arm]
        row = self.con.execute(f"""
            WITH a AS (SELECT pos, tool, {k} AS k, row_number() OVER (PARTITION BY tool, {k} ORDER BY pos) AS nth
                       FROM actions WHERE run_no = $r),
                 s AS (SELECT tool, k, count(*) AS n, min(pos) AS start FROM a GROUP BY tool, k, pos - nth)
            SELECT (SELECT count(*) FROM a WHERE nth > 1), (SELECT min(pos) FROM a WHERE nth > 1),
                   (SELECT max(n) FROM s), (SELECT min(start) FROM s WHERE n = (SELECT max(n) FROM s))""",
            {"r": run}).fetchone()  # fmt: skip
        assert row is not None
        return {"repeats": row[0], "first_repeat": row[1], "longest": row[2], "longest_at": row[3]}

    # ------------------------------------------------------------------ Q4
    def last_failure(self, run: int, arm: str) -> dict[str, Any]:
        k = KEYS[arm]
        row = self.con.execute(f"""
            WITH a AS (SELECT pos, tool, {k} AS k, failed FROM actions WHERE run_no = $r),
                 l AS (SELECT max(pos) AS p FROM a WHERE failed)
            SELECT l.p, (SELECT count(*) FROM a WHERE pos > l.p), (SELECT count(*) FROM a WHERE failed),
                   (SELECT list(a.tool ORDER BY a.pos) FROM a WHERE a.pos > l.p AND a.pos <= l.p + 3),
                   (SELECT list(a.failed ORDER BY a.pos) FROM a WHERE a.pos > l.p AND a.pos <= l.p + 3),
                   (SELECT count(*) FROM a, a AS f WHERE f.pos = l.p AND a.pos > l.p AND a.k = f.k AND a.tool = f.tool)
            FROM l""", {"r": run}).fetchone()  # fmt: skip
        assert row is not None
        return {"last_failed": row[0], "after": row[1] if row[0] is not None else None, "failed": row[2],
                "next_tools": row[3] or [], "next_failed": row[4] or [], "retried": row[5] if row[0] is not None else None}  # fmt: skip  # noqa: E501

    # ------------------------------------------------------------------ all runs at once
    def signals(self, arm: str) -> list[dict[str, Any]]:
        """Per run of a setup that both passed and failed: the signals, the setup and the verdict (joined here)."""
        k = KEYS[arm]
        q = f"""
        WITH rv AS (SELECT r.*, v.verdict, md5(r.harness || r.model || r.effort)[1] < '8' AS fold
                    FROM runs r JOIN verdicts v USING (trace_id)),
             mixed AS (SELECT benchmark, task, harness, model, effort FROM rv GROUP BY ALL
                       HAVING count(DISTINCT verdict) = 2),
             a AS (SELECT run_no, pos, tool, {k} AS k, failed,
                          row_number() OVER (PARTITION BY run_no, tool, {k} ORDER BY pos) AS nth FROM actions),
             streak AS (SELECT run_no, max(n) AS longest FROM
                          (SELECT run_no, count(*) AS n FROM a GROUP BY run_no, tool, k, pos - nth) GROUP BY run_no),
             per AS (SELECT run_no, count(*) AS n, count(*) FILTER (WHERE failed) AS nf,
                            count(failed) AS known, count(*) FILTER (WHERE nth > 1) AS repeats,
                            max(pos) FILTER (WHERE failed) AS last_failed, max(pos) AS last
                     FROM a GROUP BY run_no),
             tail AS (SELECT a.run_no, count(*) FILTER (WHERE a.failed) AS tail_failed FROM a JOIN per USING (run_no)
                      WHERE a.pos > per.last - 5 GROUP BY a.run_no),
             d AS (SELECT DISTINCT a.run_no, a.k, rv.benchmark, rv.task, rv.verdict, rv.fold
                   FROM a JOIN rv USING (run_no)),
             cnt AS (SELECT benchmark, task, fold, count(*) FILTER (WHERE verdict = 'fail') AS nf,
                            count(*) FILTER (WHERE verdict = 'pass') AS np FROM rv GROUP BY ALL),
             mk AS (SELECT d.benchmark, d.task, d.fold, d.k FROM d JOIN cnt USING (benchmark, task, fold)
                    GROUP BY ALL HAVING count(*) FILTER (WHERE verdict = 'fail') >= {MIN_FAILED}
                       AND count(*) FILTER (WHERE verdict = 'fail') >= {COMMON} * any_value(cnt.nf)
                       AND count(*) FILTER (WHERE verdict = 'pass') <= {RARE} * greatest(any_value(cnt.np), 1)),
             hits AS (SELECT d.run_no, count(*) AS markers FROM d JOIN mk
                      ON mk.benchmark = d.benchmark AND mk.task = d.task AND mk.fold <> d.fold AND mk.k = d.k
                      GROUP BY d.run_no)
        SELECT rv.run_no, rv.benchmark, rv.task, rv.harness, rv.model, rv.effort, rv.verdict,
               coalesce(per.n, 0) AS n, coalesce(per.nf, 0) AS nf, coalesce(per.known, 0) AS known,
               coalesce(per.repeats, 0) AS repeats, coalesce(streak.longest, 0) AS longest,
               per.last_failed, per.last, coalesce(tail.tail_failed, 0) AS tail_failed,
               coalesce(hits.markers, 0) AS markers
        FROM rv JOIN mixed USING (benchmark, task, harness, model, effort)
             LEFT JOIN per USING (run_no) LEFT JOIN streak USING (run_no) LEFT JOIN tail USING (run_no)
             LEFT JOIN hits USING (run_no)
        ORDER BY rv.run_no"""
        cols = [d[0] for d in self.con.execute(q).description]
        return [dict(zip(cols, r, strict=True)) for r in self.con.fetchall()]

    def failed_only_counts(self, arm: str, by_harness: bool) -> dict[str, int]:
        """Q2 for every task (or task and harness) at once: how many groups have at least one failed-only action."""
        k = KEYS[arm]
        g = "benchmark, task, harness" if by_harness else "benchmark, task"
        row = self.con.execute(f"""
            WITH rv AS (SELECT r.run_no, r.benchmark, r.task, r.harness, v.verdict FROM runs r JOIN verdicts v USING (trace_id)),
                 d AS (SELECT DISTINCT a.run_no, rv.benchmark, rv.task, rv.harness, rv.verdict, {k} AS k
                       FROM actions a JOIN rv USING (run_no)),
                 n AS (SELECT {g}, count(*) FILTER (WHERE verdict = 'fail') AS nf,
                              count(*) FILTER (WHERE verdict = 'pass') AS np FROM rv GROUP BY ALL),
                 m AS (SELECT {g}, k, count(*) FILTER (WHERE verdict = 'fail') AS f,
                              count(*) FILTER (WHERE verdict = 'pass') AS p FROM d GROUP BY ALL),
                 hit AS (SELECT {g}, count(*) AS markers FROM m JOIN n USING ({g})
                         WHERE f >= {MIN_FAILED} AND f >= {COMMON} * nf AND p <= {RARE} * greatest(np, 1) GROUP BY ALL)
            SELECT (SELECT count(*) FROM n WHERE nf > 0 AND np > 0), (SELECT count(*) FROM hit),
                   (SELECT coalesce(sum(markers), 0) FROM hit)""").fetchone()  # noqa: E501
        assert row is not None
        return {"groups_with_both": row[0], "groups_with_failed_only": row[1], "failed_only_actions": int(row[2])}

    def divergences(self, arm: str) -> list[tuple[int, int, str, str, int | None, int, int]]:
        """First divergence of every pair of attempts in a mixed setup.

        Rows: (a, b, verdict a, verdict b, pos, len a, len b)."""
        k = KEYS[arm]
        return self.con.execute(f"""
            WITH rv AS (SELECT r.run_no, r.benchmark, r.task, r.harness, r.model, r.effort, v.verdict
                        FROM runs r JOIN verdicts v USING (trace_id)),
                 mixed AS (SELECT benchmark, task, harness, model, effort FROM rv GROUP BY ALL HAVING count(DISTINCT verdict) = 2),
                 m AS (SELECT rv.* FROM rv JOIN mixed USING (benchmark, task, harness, model, effort)),
                 p AS (SELECT x.run_no AS a, y.run_no AS b, x.verdict AS va, y.verdict AS vb FROM m x JOIN m y
                       USING (benchmark, task, harness, model, effort) WHERE x.run_no < y.run_no),
                 n AS (SELECT run_no, count(*) AS n FROM actions GROUP BY run_no),
                 s AS (SELECT run_no, pos, tool, {k} AS k FROM actions),
                 xa AS (SELECT p.a, p.b, s.pos, s.tool, s.k FROM p JOIN s ON s.run_no = p.a),
                 yb AS (SELECT p.a, p.b, s.pos, s.tool, s.k FROM p JOIN s ON s.run_no = p.b),
                 d AS (SELECT a, b, min(pos) AS pos FROM xa FULL JOIN yb USING (a, b, pos)
                       WHERE xa.k IS DISTINCT FROM yb.k OR xa.tool IS DISTINCT FROM yb.tool GROUP BY a, b)
            SELECT p.a, p.b, p.va, p.vb, d.pos, coalesce(na.n, 0), coalesce(nb.n, 0) FROM p
            LEFT JOIN d USING (a, b) LEFT JOIN n na ON na.run_no = p.a LEFT JOIN n nb ON nb.run_no = p.b
            ORDER BY p.a, p.b""").fetchall()  # noqa: E501


# ---------------------------------------------------------------------- today's span table (baseline arm)


class Spans:
    """Q1 and Q3 (exact) on the leaderboard span store as it is: tool calls taken out of the step JSON at query time."""

    def __init__(self, store: Path, *, mem_gb: float = 3.0, threads: int = 4) -> None:
        import duckdb

        self.store = Path(store)
        self.con = duckdb.connect(config={"memory_limit": f"{mem_gb}GB", "threads": threads})
        self.where = {t: f"{self.store}/date={d}/part-{p:05d}.parquet" for t, d, p in self.con.execute(
            f"SELECT trace_id, day, part FROM read_parquet('{self.store}/traces.parquet')").fetchall()}  # fmt: skip

    def close(self) -> None:
        self.con.close()

    def _calls(self, traces: list[str]) -> str:
        files = sorted({self.where[t] for t in traces})
        ids = ", ".join(f"'{t}'" for t in traces)
        return f"""(SELECT trace_id, row_number() OVER (PARTITION BY trace_id ORDER BY step, i) - 1 AS pos,
                   c ->> 'function_name' AS tool, (c -> 'arguments')::VARCHAR AS k
            FROM (SELECT trace_id, step, generate_subscripts(arr, 1) AS i, unnest(arr) AS c
                  FROM (SELECT trace_id, step, from_json(json_extract(record, '$.tool_calls'), '["JSON"]') AS arr
                        FROM read_parquet({files}) WHERE trace_id IN ({ids}) AND name = 'message agent'
                        AND json_array_length(json_extract(record, '$.tool_calls')) > 0)))"""

    def first_divergence(self, a: str, b: str) -> dict[str, Any]:
        row = self.con.execute(f"""
            WITH c AS {self._calls([a, b])}, x AS (SELECT * FROM c WHERE trace_id = $a),
                 y AS (SELECT * FROM c WHERE trace_id = $b)
            SELECT (SELECT min(pos) FROM x FULL JOIN y USING (pos)
                    WHERE x.k IS DISTINCT FROM y.k OR x.tool IS DISTINCT FROM y.tool),
                   (SELECT count(*) FROM x), (SELECT count(*) FROM y)""", {"a": a, "b": b}).fetchone()  # fmt: skip
        assert row is not None
        return {"pos": row[0], "len_a": row[1], "len_b": row[2]}

    def loops(self, t: str) -> dict[str, Any]:
        row = self.con.execute(f"""
            WITH c AS {self._calls([t])},
                 a AS (SELECT pos, tool, k, row_number() OVER (PARTITION BY tool, k ORDER BY pos) AS nth FROM c)
            SELECT count(*) FILTER (WHERE nth > 1), min(pos) FILTER (WHERE nth > 1) FROM a""").fetchone()
        assert row is not None
        return {"repeats": row[0], "first_repeat": row[1]}

    def divergences_all(self, labels: Path, tmp: Path) -> list[tuple[str, str, int | None]]:
        """Q1 (exact) for every pair of attempts in a setup that both passed and failed, from the span files alone:
        setups from the root spans, verdicts joined from ``labels``, tool calls taken out of every step's JSON."""
        files = f"{self.store}/date=*/*.parquet"
        self.con.execute(f"SET temp_directory = '{tmp}'")
        a = "map_extract(attributes, 'trace_db.setup.{}')[1]"
        return self.con.execute(f"""
            WITH tr AS (SELECT trace_id, {a.format("harness")} AS h, {a.format("model")} AS m,
                               {a.format("effort")} AS e,
                               {a.format("benchmark")} AS b, map_extract(attributes, 'trace_db.task_id')[1] AS t
                        FROM read_parquet('{files}') WHERE name = 'trajectory'),
                 v AS (SELECT trace_id, verdict FROM read_json('{labels}/outcomes-leaderboard.jsonl',
                                                    columns={{'trace_id': 'VARCHAR', 'verdict': 'VARCHAR'}})),
                 rv AS (SELECT * FROM tr JOIN v USING (trace_id)),
                 mixed AS (SELECT b, t, h, m, e FROM rv GROUP BY ALL HAVING count(DISTINCT verdict) = 2),
                 mm AS (SELECT rv.* FROM rv JOIN mixed USING (b, t, h, m, e)),
                 p AS (SELECT x.trace_id AS a, y.trace_id AS b FROM mm x JOIN mm y USING (b, t, h, m, e)
                       WHERE x.trace_id < y.trace_id),
                 c AS (SELECT trace_id, row_number() OVER (PARTITION BY trace_id ORDER BY step, i) - 1 AS pos,
                              c ->> 'function_name' AS tool, hash((c -> 'arguments')::VARCHAR) AS k
                       FROM (SELECT trace_id, step, generate_subscripts(arr, 1) AS i, unnest(arr) AS c
                             FROM (SELECT trace_id, step,
                                          from_json(json_extract(record, '$.tool_calls'), '["JSON"]') AS arr
                                   FROM read_parquet('{files}') WHERE name = 'message agent'
                                   AND trace_id IN (SELECT trace_id FROM mm)
                                   AND json_array_length(json_extract(record, '$.tool_calls')) > 0))),
                 xa AS (SELECT p.a, p.b, c.pos, c.tool, c.k FROM p JOIN c ON c.trace_id = p.a),
                 yb AS (SELECT p.a, p.b, c.pos, c.tool, c.k FROM p JOIN c ON c.trace_id = p.b),
                 d AS (SELECT a, b, min(pos) AS pos FROM xa FULL JOIN yb USING (a, b, pos)
                       WHERE xa.k IS DISTINCT FROM yb.k OR xa.tool IS DISTINCT FROM yb.tool GROUP BY a, b)
            SELECT p.a, p.b, d.pos FROM p LEFT JOIN d USING (a, b) ORDER BY p.a, p.b""").fetchall()


@cache
def _meta(path: str) -> Any:
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).metadata


def bytes_for(path: Path | str, key: str, values: list[Any], cols: tuple[str, ...], *, span: bool = False) -> int:
    """Compressed bytes of ``cols`` in the row groups whose min/max of ``key`` can hold one of ``values``:
    what a reader that prunes by statistics has to fetch. With ``span``, ``values`` is a range [lo, hi]."""
    md = _meta(str(path))
    names = [md.schema.column(i).path for i in range(md.num_columns)]
    ki = names.index(key)
    total = 0
    for g in range(md.num_row_groups):
        rg = md.row_group(g)
        st = rg.column(ki).statistics
        if st is not None and st.has_min_max:
            if span and (st.max < values[0] or st.min > values[-1]):
                continue
            if not span and not any(st.min <= v <= st.max for v in values):
                continue
        total += sum(rg.column(i).total_compressed_size for i, n in enumerate(names) if n.split(".")[0] in cols)
    return total
