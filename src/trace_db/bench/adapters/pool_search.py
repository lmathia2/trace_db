"""SQL for the search classes Q8-Q17 on the span-per-row store (views ``spans`` and ``traces``).

The definitions are those of ``workload_search``. Where a trace property decides eligibility (its
source), the query semi-joins the trace list.
"""

from __future__ import annotations

import json
from typing import Any

_IN_SOURCE = "trace_id IN (SELECT trace_id FROM traces WHERE repo = $source)"
_MONTH = "start_time >= make_timestamp_ns($t0) AND start_time < make_timestamp_ns($t1)"
_TOOLS = """t AS (SELECT trace_id, span_id, parent_span_id, start_time, status_code = 2 AS err, gen_ai_tool_name AS tool
                  FROM spans WHERE gen_ai_operation_name = 'execute_tool')"""
_STEP = "coalesce(step, (attributes_typed['trace_db.line']::JSON ->> '$.intValue')::BIGINT, -1)"

SQL = {
    "tool_call_id": """
        SELECT trace_id, span_id, gen_ai_tool_name, status_code FROM spans
        WHERE gen_ai_tool_call_id = $id AND gen_ai_operation_name = 'execute_tool'""",
    "needle": "SELECT trace_id, span_id FROM spans WHERE contains(record, $text)",
    "tokens": f"""
        SELECT trace_id, span_id FROM spans
        WHERE gen_ai_operation_name = 'chat' AND {_MONTH} AND gen_ai_usage_input_tokens BETWEEN $lo AND $hi""",
    "duration": """
        SELECT trace_id, span_id FROM spans
        WHERE gen_ai_operation_name = 'execute_tool' AND gen_ai_tool_name = $tool
          AND epoch_ns(end_time) - epoch_ns(start_time) >= $min_ns""",
    "trace_calls": "SELECT trace_id, calls FROM traces WHERE repo = $source AND calls BETWEEN $lo AND $hi",
    "top_calls": f"""
        SELECT gen_ai_usage_input_tokens, trace_id, span_id FROM spans
        WHERE gen_ai_operation_name = 'chat' AND {_MONTH} AND gen_ai_usage_input_tokens IS NOT NULL
        ORDER BY 1 DESC, 2, 3 LIMIT $k""",
    "top_traces": "SELECT n_spans, trace_id FROM traces ORDER BY 1 DESC, 2 LIMIT $k",
    "fail_streak": f"""
        WITH {_TOOLS},
          s AS (SELECT trace_id, err, sum((NOT err)::INT) OVER (PARTITION BY trace_id ORDER BY start_time, span_id
                                                               ROWS UNBOUNDED PRECEDING) AS grp
                FROM t WHERE trace_id IN (SELECT trace_id FROM t WHERE err GROUP BY 1 HAVING count(*) >= $min)),
          g AS (SELECT trace_id, count(*) AS n FROM s WHERE err GROUP BY trace_id, grp)
        SELECT trace_id, max(n) FROM g GROUP BY 1 HAVING max(n) >= $min""",
    "directly": f"""
        WITH {_TOOLS},
          s AS (SELECT trace_id, tool, lead(tool) OVER (PARTITION BY trace_id ORDER BY start_time, span_id) AS nxt
                FROM t WHERE trace_id IN (SELECT trace_id FROM t WHERE tool = $a))
        SELECT trace_id, count(*) FROM s WHERE tool = $a AND nxt = $b GROUP BY 1""",
    "recovery": f"""
        WITH {_TOOLS},
          f AS (SELECT trace_id, min(start_time) AS failed FROM t WHERE tool = $tool AND err GROUP BY 1)
        SELECT trace_id, epoch_ns(failed), epoch_ns(min(start_time)) FROM t JOIN f USING (trace_id)
        WHERE tool = $tool AND NOT err AND start_time > failed GROUP BY trace_id, failed""",
    "unverified": f"""
        WITH {_TOOLS},
          s AS (SELECT trace_id, tool, row_number() OVER (PARTITION BY trace_id ORDER BY start_time, span_id) AS i
                FROM t WHERE trace_id IN (SELECT trace_id FROM t WHERE list_contains($edits, tool)))
        SELECT trace_id FROM s GROUP BY 1
        HAVING max(i) FILTER (WHERE list_contains($edits, tool))
             > coalesce(max(i) FILTER (WHERE list_contains($runs, tool)), 0)""",
    "bounds": f"""
        WITH {_TOOLS}
        SELECT trace_id FROM t GROUP BY 1
        HAVING arg_min(tool, (start_time, span_id)) = $first AND arg_max(tool, (start_time, span_id)) = $last""",
    "text_then": f"""
        WITH m AS MATERIALIZED (
          SELECT trace_id, step, contains(record, $a) AS a, contains(record, $b) AS b FROM spans
          WHERE step IS NOT NULL AND {_IN_SOURCE} AND (contains(record, $a) OR contains(record, $b))),
          f AS (SELECT trace_id, min(step) AS first FROM m WHERE a GROUP BY 1)
        SELECT trace_id, first, min(step) FROM m JOIN f USING (trace_id)
        WHERE b AND step > first GROUP BY trace_id, first""",
    "child_errors": f"""
        WITH {_TOOLS},
          n AS (SELECT trace_id, parent_span_id AS span_id, count(*) AS n FROM t WHERE err
                GROUP BY 1, 2 HAVING count(*) >= $min)
        SELECT trace_id, span_id, n FROM n JOIN spans s USING (trace_id, span_id)
        WHERE s.gen_ai_operation_name = 'chat'""",
    "siblings": f"""
        WITH {_TOOLS},
          p AS (SELECT trace_id, parent_span_id AS span_id FROM t WHERE tool IN ($a, $b)
                GROUP BY 1, 2 HAVING count(DISTINCT tool) = 2)
        SELECT trace_id, span_id FROM p JOIN spans s USING (trace_id, span_id)
        WHERE s.gen_ai_operation_name = 'chat'""",
    "error_above": """
        WITH RECURSIVE
          bad AS MATERIALIZED (SELECT DISTINCT trace_id FROM spans
                               WHERE status_code = 2 AND gen_ai_operation_name IS DISTINCT FROM 'chat'),
          c AS MATERIALIZED (SELECT trace_id, span_id, parent_span_id FROM spans
                             WHERE gen_ai_operation_name = 'chat' AND status_code = 2
                               AND trace_id IN (SELECT trace_id FROM bad)),
          e AS MATERIALIZED (SELECT trace_id, span_id, parent_span_id, status_code,
                                    gen_ai_operation_name IS NOT DISTINCT FROM 'chat' AS chat FROM spans
                             WHERE trace_id IN (SELECT trace_id FROM c)),
          up AS (SELECT trace_id, span_id AS origin, parent_span_id AS above FROM c
                 UNION
                 SELECT up.trace_id, up.origin, e.parent_span_id FROM up
                 JOIN e ON e.trace_id = up.trace_id AND e.span_id = up.above)
        SELECT up.trace_id, above, count(*) FROM up JOIN e ON e.trace_id = up.trace_id AND e.span_id = above
        WHERE e.status_code = 2 AND NOT e.chat AND above <> origin GROUP BY 1, 2""",
    "failed_run": f"""
        WITH f AS MATERIALIZED (SELECT trace_id FROM spans WHERE parent_span_id IS NULL AND {_IN_SOURCE}
                                  AND attributes['trace_db.outcome'] = 'failure')
        SELECT trace_id, count(*) FILTER (WHERE gen_ai_operation_name = 'chat' AND status_code = 2) AS errs,
               count(*) FILTER (WHERE contains(record, $phrase)) AS hits
        FROM spans WHERE trace_id IN (SELECT trace_id FROM f) GROUP BY 1 HAVING errs > 0 AND hits > 0""",
    "errors_and_tool": """
        WITH e AS (SELECT trace_id, count(*) FILTER (WHERE gen_ai_operation_name = 'chat') AS c,
                          count(*) FILTER (WHERE gen_ai_operation_name = 'execute_tool') AS t
                   FROM spans WHERE status_code = 2 AND gen_ai_operation_name IN ('chat', 'execute_tool') GROUP BY 1)
        SELECT trace_id, c, t FROM e WHERE c > 0 AND t > 0 AND trace_id IN (
          SELECT trace_id FROM spans WHERE gen_ai_operation_name = 'execute_tool' AND gen_ai_tool_name = $tool)""",
    "text_without": f"""
        SELECT trace_id FROM spans WHERE {_IN_SOURCE} AND record IS NOT NULL GROUP BY 1
        HAVING bool_or(contains(record, $a)) AND bool_or(contains(record, $b))
           AND NOT bool_or(contains(record, $without))""",
    "regex": """
        WITH h AS MATERIALIZED (SELECT trace_id, count(*) AS n FROM spans
                                WHERE regexp_matches(record, $pattern, $flags) GROUP BY 1)
        SELECT coalesce(t.repo, 'Exgentic/traces-v2'), sum(n)::BIGINT, count(*)
        FROM h LEFT JOIN traces t USING (trace_id) GROUP BY 1""",
    "trend": f"""
        SELECT epoch_ns(date_trunc('day', start_time)) // 86400000000000 AS day, count(*),
               count(*) FILTER (WHERE status_code = 2)
        FROM spans WHERE gen_ai_operation_name = $op AND {_MONTH} GROUP BY 1""",
    "around": f"""
        WITH r AS (SELECT span_id, message_role, record,
                          row_number() OVER (ORDER BY start_time, {_STEP}, span_id) AS i
                   FROM spans WHERE trace_id = $trace_id AND record IS NOT NULL),
          h AS (SELECT i AS pos FROM r WHERE span_id = $span_id)
        SELECT span_id, message_role, md5(record) FROM r, h WHERE i BETWEEN pos - $k AND pos + $k ORDER BY i""",
    "last_success": """
        WITH t AS (SELECT * FROM spans WHERE trace_id = $trace_id AND gen_ai_operation_name = 'execute_tool'),
          me AS (SELECT gen_ai_tool_name AS tool, start_time AS t0 FROM t WHERE span_id = $span_id)
        SELECT span_id, epoch_ns(start_time) FROM t, me
        WHERE gen_ai_tool_name = tool AND status_code <> 2 AND start_time < t0
        ORDER BY start_time DESC, span_id DESC LIMIT 1""",
    "links": """
        SELECT attributes['trace_db.tool.call_record'], attributes['trace_db.tool.result_record']
        FROM spans WHERE trace_id = $trace_id AND span_id = $span_id""",
    "hashes": "SELECT span_id, md5(record) FROM spans WHERE trace_id = $trace_id AND list_contains($ids, span_id)",
    "task": """
        WITH r AS (SELECT trace_id, attributes['trace_db.outcome'] AS outcome,
                          epoch_ns(end_time) - epoch_ns(start_time) AS ns
                   FROM spans WHERE parent_span_id IS NULL AND attributes['trace_db.task_id'] = $task_id),
          c AS (SELECT trace_id, count(*) AS n, count(*) FILTER (WHERE status_code = 2) AS errs,
                       sum(gen_ai_usage_input_tokens)::BIGINT AS toks
                FROM spans WHERE gen_ai_operation_name = 'chat' AND trace_id IN (SELECT trace_id FROM r) GROUP BY 1)
        SELECT trace_id, outcome, coalesce(n, 0), coalesce(errs, 0), toks, ns FROM r LEFT JOIN c USING (trace_id)""",
}


def run(conn: Any, q: dict[str, Any]) -> list[list[Any]]:
    """Answer one search query on a ``PoolConn``."""
    p = {k: v for k, v in q["params"].items() if k != "variant"}
    variant = q["params"]["variant"]
    if variant == "tool_result":
        return _chain(conn, p)
    if variant == "regex":
        p = {"pattern": p["pattern"], "flags": "i" if p["ignore_case"] else "c"}
    sql = SQL["trend" if q["class"] == "Q17_trend" else variant]
    return [list(r) for r in conn.con.execute(sql, p).fetchall()]


def _chain(conn: Any, p: dict[str, Any]) -> list[list[Any]]:
    from trace_db.manifests import calls_containing

    ((call, result),) = conn.con.execute(SQL["links"], p).fetchall()
    tid = {"trace_id": p["trace_id"]}
    ids = [x for x in (call, result) if x]
    md5 = dict(conn.con.execute(SQL["hashes"], {**tid, "ids": ids}).fetchall())
    users: list[tuple[int, str]] = []
    if result:
        calls = conn.calls(tid)
        deltas = {r[0]: (r[4], r[5], json.loads(r[6])) for r in calls if r[6] is not None}
        seen = calls_containing(deltas, result)
        users = sorted((r[2], r[0]) for r in calls if r[0] in seen)
    return [[md5.get(call), md5.get(result), len(users), users[0][1] if users else None]]
