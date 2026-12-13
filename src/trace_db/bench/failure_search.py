"""Find the step a person marked as a failure, from that person's description of it.

Every distinct human description in ``data/labels/failures.jsonl`` is one question. The gold answers are
the steps marked with it. Two scopes: the whole pool ("has this happened anywhere?") and the run that is
known to have failed ("where did it go wrong?"). The descriptions are not in the store.

The ranker is the lexical baseline: BM25 over the text of each step, with the question's ``TERMS`` rarest
words, matched as substrings without case. It is defined so that SQL gives the same scores (``SQL_TOP``).
Ranking 770M steps once per question in SQL would take days, so one pass scores every step for every
question and counts the steps that score above each gold step. That gives its exact rank at any depth.

Only a few hundred runs (TRAIL, Who&When, AgentRx) are labelled, so a higher-ranked step of another run can
be a true match that nobody marked. Whole-pool recall is therefore a lower bound.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths
from trace_db.bench.memory import GB

SCHEMA = "trace-bench/failure-search/v1"
TERMS = 8
MIN_WORD = 4  # shorter words are found inside too many others
K1, B = 1.2, 0.75
DEPTHS = (10, 20)
SAMPLE_EVERY = 50  # files used for document frequencies
QUOTE_WORDS = 6  # a description sharing this many words in a row with its step quotes it
VAGUE_WORDS = 8  # a description this short says little about the run it came from
TOP = 20
BATCH = 8  # files per scan job
_STOP = (
    "about above after again against also although because been before being below between both cannot could "
    "does doing down during each either else even every from further have having hence here however instead into "
    "itself just like many more most much must need only other over same shall should since some still such than "
    "that their them then there therefore these they this those through thus under until upon using very were what "
    "when where whether which while whom whose will with within without would your"
)
STOP = frozenset(_STOP.split())
COLUMNS = ("record", "gen_ai_tool_call_result", "status_message")

# Each step is scored where it is read: joining steps to words would copy the text once per word.
SQL_TOP = """
WITH d AS (SELECT trace_id, span_id, concat_ws(chr(10), record, gen_ai_tool_call_result, status_message) AS t
           FROM read_parquet($files) {where}),
h AS (SELECT trace_id, span_id, {k1} * (1 - {b} + {b} * strlen(t) / $avg_len) AS norm, lower(t) AS t FROM d),
s AS (SELECT trace_id, span_id, norm, {counts} FROM h WHERE {any})
SELECT trace_id, span_id, {score} AS score FROM s ORDER BY score DESC, trace_id, span_id LIMIT {top}"""

Question = dict[str, Any]
Gold = dict[str, Any]


def words(text: str) -> list[str]:
    """The distinct content words of a description, in order."""
    found = re.findall(r"[a-z][a-z0-9_]+", text.lower())
    return list(dict.fromkeys(w for w in found if len(w) >= MIN_WORD and w not in STOP))


def questions(labels: Iterable[dict[str, Any]]) -> list[Question]:
    """One question per distinct description and source; marks that cannot be scored are left out."""
    groups: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for m in labels:
        if not m["problem"] and (m["reason"] or "").strip():
            groups[(m["source"], m["reason"].strip())].add((m["trace_id"], m["span_id"]))
    return [
        {"qid": f"F-{i:04d}", "source": s, "text": t, "gold": [list(g) for g in sorted(gold)]}
        for i, ((s, t), gold) in enumerate(sorted(groups.items()))
    ]


def kind(text: str, steps: list[str]) -> str:
    """``quote`` if the description repeats its step word for word, ``vague`` if it is very short."""
    q = re.findall(r"\w+", text.lower())
    grams = [" ".join(q[i : i + QUOTE_WORDS]) for i in range(len(q) - QUOTE_WORDS + 1)]
    for s in steps:
        flat = " " + " ".join(re.findall(r"\w+", s.lower())) + " "
        if any(f" {g} " in flat for g in grams):
            return "quote"
    return "vague" if len(q) <= VAGUE_WORDS else "described"


def idf(n: int, df: float) -> float:
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def _texts(path: str, traces: list[str] | None = None) -> Iterator[Any]:
    """Frames of trace_id, span_id, text, len for the steps that have text; one per row group."""
    import polars as pl
    import pyarrow.parquet as pq

    f = pq.ParquetFile(path)
    text = pl.concat_str([pl.col(c) for c in COLUMNS], separator="\n", ignore_nulls=True)
    for g in range(f.num_row_groups):
        t: Any = pl.from_arrow(f.read_row_group(g, columns=["trace_id", "span_id", *COLUMNS]))
        if traces is not None:
            t = t.filter(pl.col("trace_id").is_in(traces))
        t = t.select("trace_id", "span_id", text.alias("text"))
        t = t.with_columns(pl.col("text").str.len_bytes().alias("len"))
        yield t.filter(pl.col("len") > 0)


def _count(t: Any, terms: list[str]) -> Any:
    """Occurrences of each term in each row of ``t``: doc, term, tf."""
    import polars as pl

    found = pl.col("text").str.to_lowercase().str.extract_many(terms, overlapping=True)
    t = t.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("doc"), found.alias("term"))
    return t.explode("term").drop_nulls("term").group_by("doc", "term").len("tf")


def _score(t: Any, model: dict[str, Any]) -> Any:
    """doc, qid, score of every step and question that share a term. Contributions are added in sorted
    order, so equal texts get exactly equal scores."""
    import polars as pl

    use = pl.DataFrame(model["use"], schema=["qid", "term", "idf"], orient="row")
    sizes = t.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("doc"), "len")
    c = _count(t, sorted(set(use["term"]))).join(sizes, on="doc")
    norm = K1 * (1 - B + B * pl.col("len") / model["avg_len"])
    c = c.with_columns((pl.col("tf") * (K1 + 1) / (pl.col("tf") + norm)).alias("w"))
    part = (pl.col("w") * pl.col("idf")).sort().sum().round(9)
    return c.join(use, on="term").group_by("doc", "qid").agg(part.alias("score"))


def _df_job(a: dict[str, Any]) -> dict[str, Any]:
    df: Counter[str] = Counter()
    n = size = 0
    for t in _texts(a["file"]):
        n, size = n + len(t), size + int(t["len"].sum() or 0)
        df.update(dict(_count(t, a["terms"]).group_by("term").len().iter_rows()))
    return {"n": n, "bytes": size, "df": dict(df)}


def _scan_job(a: dict[str, Any]) -> dict[str, Any]:
    """How many steps of some files score above, or the same as, each gold step; and the best steps."""
    import polars as pl

    gold = pl.DataFrame(a["gold"], schema=["gold", "qid", "limit"], orient="row")
    above: Counter[int] = Counter()
    equal: Counter[int] = Counter()
    best: Any = None
    order = ["qid", "score", "trace_id", "span_id"]
    n = 0
    for path in a["files"]:
        for t in _texts(path):
            n += len(t)
            s = _score(t, a["model"])
            hit = s.join(gold, on="qid").filter(pl.col("score") >= pl.col("limit"))
            hit = hit.group_by("gold").agg(
                (pl.col("score") > pl.col("limit")).sum().alias("above"),
                (pl.col("score") == pl.col("limit")).sum().alias("equal"),
            )
            for g, hi, eq in hit.iter_rows():
                above[g] += hi
                equal[g] += eq
            ids = t.select(pl.int_range(pl.len(), dtype=pl.UInt32).alias("doc"), "trace_id", "span_id")
            # ties at the cut are kept here and broken by id below
            top = s.filter(pl.col("score").rank("min", descending=True).over("qid") <= TOP)
            top = top.join(ids, on="doc").select(order)
            best = top if best is None else pl.concat([best, top])
            best = best.sort(order, descending=[False, True, False, False])
            best = best.group_by("qid", maintain_order=True).head(TOP)
    return {"steps": n, "above": dict(above), "equal": dict(equal), "top": best.select(order).rows()}


def _runs_job(a: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Text of every step of the labelled runs."""
    return [r for path in a["files"] for t in _texts(path, a["traces"]) for r in t.drop("len").iter_rows()]


def within(qs: list[Question], steps: list[tuple[str, str, str]], model: dict[str, Any]) -> list[Gold]:
    """One row per gold step: its score, and its place among the steps of its own run."""
    import polars as pl

    t: Any = pl.DataFrame(sorted(set(steps)), schema=["trace_id", "span_id", "text"], orient="row")
    t = t.with_columns(pl.col("text").str.len_bytes().alias("len"))
    keys = t.select("trace_id", "span_id").rows()
    size = Counter(k[0] for k in keys)
    score: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for doc, qid, s in _score(t, model).iter_rows():
        trace, span = keys[doc]
        score[(qid, trace)][span] = s
    out = []
    for q in qs:
        for trace, span in q["gold"]:
            run = score[(q["qid"], trace)]
            own = run.get(span, 0.0)
            same = sum(x == own for x in run.values()) if own else size[trace] - len(run)
            out.append({"qid": q["qid"], "trace_id": trace, "span_id": span, "score": own,
                        "run_steps": size[trace], "run_above": sum(x > own for x in run.values()),
                        "run_equal": same})  # fmt: skip
    return out


def found(above: int, equal: int, depth: int) -> float:
    """Chance that a step is in the first ``depth`` when steps with equal scores come in random order."""
    return min(1.0, max(0.0, (depth - above) / max(equal, 1)))


def _ci(v: list[float], draws: int = 2000) -> dict[str, float]:
    """95% bootstrap interval of the mean over questions, fixed seed."""
    rng = random.Random(0)
    means = sorted(sum(rng.choices(v, k=len(v))) / len(v) for _ in range(draws))
    return {"lo": round(means[int(0.025 * draws)], 4), "hi": round(means[int(0.975 * draws) - 1], 4)}


def metrics(qs: list[Question], golds: list[Gold], scope: str) -> dict[str, Any]:
    """Means over questions. Recall: share of a question's marked steps found. MRR: 1 / best expected rank.

    In the pool a step that shares no word with the question is never found. Inside a run all steps are
    ranked, those without a shared word last, in random order."""
    n = len(qs)
    if not n:
        return {"questions": 0}
    by: dict[str, list[Gold]] = defaultdict(list)
    for g in golds:
        by[g["qid"]].append(g)
    recall: dict[int, list[float]] = {k: [] for k in DEPTHS}
    chance = []
    ranks = []
    for q in qs:
        gs = by[q["qid"]]
        ok = [(g[f"{scope}_above"], g[f"{scope}_equal"]) for g in gs if scope == "run" or g["score"] > 0]
        for k in DEPTHS:
            recall[k].append(sum(found(a, e, k) for a, e in ok) / len(gs))
        ranks.append(min((a + (max(e, 1) + 1) / 2 for a, e in ok), default=math.inf))
        chance.append(sum(min(1.0, DEPTHS[0] / g["run_steps"]) for g in gs) / len(gs))
    mid = sorted(ranks)[n // 2]
    out: dict[str, Any] = {"questions": n, "mrr": round(sum(1 / r for r in ranks) / n, 4),
                           "median_rank": None if math.isinf(mid) else mid}  # fmt: skip
    for k, v in recall.items():
        out[f"recall@{k}"] = {"mean": round(sum(v) / n, 4), **_ci(v)}
    if scope == "run":
        out[f"chance@{DEPTHS[0]}"] = round(sum(chance) / n, 4)
    return out


def top_sql(model: dict[str, Any], qid: str, where: str = "") -> tuple[str, dict[str, Any]]:
    """The same ranking for one question as a DuckDB query, with its parameters except ``files``."""
    use = [(t, w) for q, t, w in model["use"] if q == qid]  # terms are [a-z0-9_]+
    some = " OR ".join(f"contains(t, '{t}')" for t, _ in use)
    counts = ", ".join(
        f"(length(t) - length(replace(t, '{t}', ''))) / {len(t)} AS n{i}" for i, (t, _) in enumerate(use)
    )
    score = " + ".join(f"{w} * n{i} * {K1 + 1} / (n{i} + norm)" for i, (_, w) in enumerate(use))
    sql = SQL_TOP.format(where=where, any=some, counts=counts, score=score, k1=K1, b=B, top=TOP)
    return sql, {"avg_len": model["avg_len"]}


def _files_of(files: list[str], traces: list[str]) -> list[str]:
    import duckdb

    con = duckdb.connect(config={"memory_limit": "2GB", "threads": 4})
    sql = "SELECT DISTINCT filename FROM read_parquet($f, filename = true) WHERE trace_id IN (SELECT unnest($t))"
    out = sorted(str(r[0]) for r in con.execute(sql, {"f": files, "t": traces}).fetchall())
    con.close()
    return out


def run(store: Path | None = None, labels: Path | None = None, out_root: Path | None = None, workers: int = 8,
        max_gb: float = 16.0, min_free_gb: float = 8.0, sample_every: int = SAMPLE_EVERY) -> Path:  # fmt: skip
    from trace_db.bench import runner, workload_pool
    from trace_db.bench.adapters import parquet_pool

    store = store or parquet_pool.store_dir()
    labels = labels or paths.SHARED / "labels" / "failures.jsonl"
    files = sorted(str(p) for p in store.glob("date=*/*.parquet"))
    limits = guarded.Limits(budget=int(max_gb * GB), min_free=int(min_free_gb * GB), workers=workers)
    peaks = [0]

    def each(fn: Callable[[Any], Any], jobs: list[guarded.Job]) -> Iterator[Any]:
        for r in guarded.run(fn, jobs, limits):
            if r.status != "ok":
                raise RuntimeError(f"{r.id} {r.status}: {r.value}")
            peaks.append(r.peak)
            yield r.value

    qs = questions(json.loads(line) for line in labels.read_text().splitlines())
    vocab = sorted({w for q in qs for w in words(q["text"])})
    n = size = 0
    df: Counter[str] = Counter()
    some = files[::sample_every]
    jobs = [guarded.Job(f"df-{i:04d}", {"file": f, "terms": vocab}, int(1.5 * GB)) for i, f in enumerate(some)]
    for v in each(_df_job, jobs):
        n, size = n + v["n"], size + v["bytes"]
        df.update(v["df"])
    use = []
    for q in qs:
        rare = sorted(words(q["text"]), key=lambda w: (df[w], w))[:TERMS]
        use += [[q["qid"], w, round(idf(n, df[w]), 9)] for w in rare]
    model = {"use": use, "avg_len": size / n}
    print(f"{len(qs)} questions, {len({u[1] for u in use})} terms, frequencies from {n:,} steps", flush=True)

    traces = sorted({g[0] for q in qs for g in q["gold"]})
    own = {"files": _files_of(files, traces), "traces": traces}
    (steps,) = each(_runs_job, [guarded.Job("runs", own, 3 * GB)])
    golds = within(qs, steps, model)
    text = {(t, s): x for t, s, x in steps}
    for q in qs:
        q["kind"] = kind(q["text"], [text.get((t, s), "") for t, s in q["gold"]])

    limit = [[i, g["qid"], g["score"]] for i, g in enumerate(golds) if g["score"] > 0]
    parts = [files[i : i + BATCH] for i in range(0, len(files), BATCH)]
    jobs = [guarded.Job(f"scan-{i:04d}", {"files": f, "model": model, "gold": limit}, int(1.5 * GB))
            for i, f in enumerate(parts)]  # fmt: skip
    above: Counter[int] = Counter()
    equal: Counter[int] = Counter()
    top: dict[str, list[tuple[float, str, str]]] = defaultdict(list)
    total = 0
    for i, v in enumerate(each(_scan_job, jobs), 1):
        total += v["steps"]
        above.update(v["above"])
        equal.update(v["equal"])
        for qid, s, t, sp in v["top"]:
            top[qid].append((s, t, sp))
        if i % 20 == 0:
            print(f"{i}/{len(jobs)} batches, largest job {max(peaks) / GB:.1f} GB", flush=True)
    for i, g in enumerate(golds):
        g["pool_above"], g["pool_equal"] = above[i], equal[i]
        if g["score"] > 0 and not equal[i]:
            raise RuntimeError(f"the scan did not meet gold step {g['span_id']}")  # it must at least meet itself

    report: dict[str, Any] = {}
    for scope in ("pool", "run"):
        report[scope] = {"all": metrics(qs, golds, scope)}
        for s in sorted({q["source"] for q in qs}):
            for k in ("all", "described", "quote", "vague"):
                part = [q for q in qs if q["source"] == s and k in ("all", q["kind"])]
                report[scope][f"{s} · {k}"] = metrics(part, golds, scope)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = (out_root or paths.RUNS / workload_pool.TIER / "failure_search") / f"{stamp}_{paths.EXPERIMENT}"
    out.mkdir(parents=True)
    best = {q: sorted(v, key=lambda x: (-x[0], x[1], x[2]))[:TOP] for q, v in top.items()}
    for name, data in (("model", model), ("questions", qs), ("golds", golds), ("top", best)):
        (out / f"{name}.json").write_text(json.dumps(data))
    ranker = {"k1": K1, "b": B, "terms": TERMS, "min_word": MIN_WORD, "df_steps": n, "sample_every": sample_every}
    sc = {"schema": SCHEMA, "run_id": out.name, "steps_ranked": total, "files": len(files),
          "largest_job_bytes": max(peaks), "ranker": ranker, "results": report, "git": runner._git(),
          "hardware": runner._hardware()}  # fmt: skip
    (out / "scorecard.json").write_text(json.dumps(sc, indent=1))
    (out / "summary.md").write_text(render(sc))
    print(render(sc))
    return out


def render(sc: dict[str, Any]) -> str:
    lines = [f"# Failure search · {sc['run_id']}", "", f"{sc['steps_ranked']:,} steps with text ranked.", ""]
    for scope, title in (("pool", "Whole pool (lower bound)"), ("run", "Inside the failed run")):
        lines += [f"## {title}", "",
                  "| questions | n | recall@10 (95% CI) | recall@20 | MRR | median rank | chance@10 |",
                  "|---|---|---|---|---|---|---|"]  # fmt: skip
        for k, m in sc["results"][scope].items():
            if not m["questions"]:
                continue
            r = m["recall@10"]
            lines.append(
                f"| {k} | {m['questions']} | {r['mean']:.3f} ({r['lo']:.3f}–{r['hi']:.3f}) "
                f"| {m['recall@20']['mean']:.3f} | {m['mrr']:.3f} | {m['median_rank'] or 'not found'} "
                f"| {m.get('chance@10', '–')} |"
            )
        lines.append("")
    return "\n".join(lines)
