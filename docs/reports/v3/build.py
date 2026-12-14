"""Build the v3 report page from the result files.

Missing results become marked placeholders, so the page can be rebuilt whenever an experiment ends:
python build.py OUT.html
"""

from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import Counter
from pathlib import Path
from typing import Any

MAIN = Path("/Users/mathiasl/src/trace_db")
RUNS = MAIN / "runs" / "v3-full"
Q = RUNS / "parquet_indexed" / "20261213_strong-baseline"
TARGET = 5.0
Rows = dict[str, tuple[bool, float]]  # query id -> (right, seconds of the second run)


def load(p: Path) -> Any:
    return json.loads(p.read_text())


def lines(p: Path) -> list[Any]:
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


FINAL = RUNS / "final" / "20261214_tuned"  # every system with the settings chosen by tuning
TUNED = (FINAL / "plaintext-3.json").exists()


def final(name: str) -> Rows:
    """One or more result files of the final runs, as one."""
    out: Rows = {}
    for f in sorted(FINAL.glob(name)):
        out |= {x[0]: (x[3], x[4][-1] / 1e3) for x in load(f)}
    return out


def newest(kind: str) -> Any:
    return load(sorted((RUNS / kind).glob("*/scorecard.json"))[-1])


def seconds(name: str) -> Rows:
    return {x[0]: (x[3], x[4][-1] / 1e3) for x in load(Q / name)}


def s3log(name: str) -> dict[str, tuple[bool, float, int, float]]:
    """Query id -> (right, seconds, requests, GB read), from logs of queries on the simulated S3."""
    out = {}
    for f in sorted([*Q.glob(name), *FINAL.glob(name)]):
        for line in f.read_text().splitlines():
            m = re.match(r"(Q\d+-\d+) .*? ok=(\w+) s=\[([\d.]+)(?:, ([\d.]+))?\].*?req=\((\d+), ([\d.]+)", line)
            if m:
                out[m[1]] = (m[2] == "True", float(m[4] or m[3]), int(m[5]), float(m[6]))
    return out


def todo(what: str) -> str:
    return f'<span class="todo">{what}</span>'


def gb(n: float) -> str:
    return f"{n / 1e9:,.0f} GB"


def sec(x: float) -> str:
    return f"{x:.3f} s" if x < 0.1 else f"{x:.2f} s" if x < 1 else f"{x:.1f} s" if x < 100 else f"{x:.0f} s"


def pct(v: dict[str, float]) -> str:
    return f"{100 * v['value']:.1f}% ({100 * v['lo']:.1f}–{100 * v['hi']:.1f})"


def num(v: dict[str, float]) -> str:
    return f"{v['value']:,.0f} ({v['lo']:,.0f}–{v['hi']:,.0f})"


def times(v: dict[str, float]) -> str:
    return f"{v['value']:.2f} times ({v['lo']:.2f}–{v['hi']:.2f})"


def spread(v: list[float], d: int = 0) -> str:
    return f"{st.median(v):.{d}f} s ({min(v):.{d}f}–{max(v):.{d}f})"


def stats(q: Rows) -> dict[str, Any]:
    t = [x[1] for x in q.values()]
    return {
        "right": f"{sum(x[0] for x in q.values())} of {len(t)}",
        "over": sum(x > TARGET for x in t),
        "median": sec(st.median(t)),
        "max": sec(max(t)),
        "total": f"{sum(t) / 60:.1f} min",
    }


ctx, sto, fail = newest("context"), newest("storage"), newest("failure_search")
built, lance = load(Q / "built.json"), load(MAIN / "data/stores/v3-full/lance_indexed/built.json")
work = load(MAIN / "data/workload/v3-full/queries.json")["queries"]

# ---- query speed
plain = seconds("q587-plain.json")
plain |= {k: v for k, v in seconds("q587-plain-6threads-text.json").items() if not plain[k][0]}
FIRST = {"plain": plain, "indexed": seconds("q587-disk.json"), "lance": seconds("q587-lance.json")}


def repeat(s: str, n: int) -> Rows | None:
    """Run ``n`` of a system, if it is finished."""
    names = [f"rep-{s}-{n}.json"] + ([f"rep-plaintext-{n}.json"] if s == "plain" else [])
    if not all((Q / x).exists() for x in names):
        return None
    out: Rows = {}
    for x in names:
        out |= seconds(x)
    return out if len(out) == len(work) else None


RUN = {s: [x for x in (FIRST[s], repeat(s, 2), repeat(s, 3)) if x] for s in FIRST}
if TUNED:
    RUN = {s: [final(f"{s}*-{n}.json") for n in (1, 2, 3)] for s in FIRST}
    assert all(len(x) == len(work) for v in RUN.values() for x in v)
THREE = all(len(v) == 3 for v in RUN.values())
if not THREE:  # never mix one, two and three runs in one table
    RUN = {s: v[:1] for s, v in RUN.items()}
# one time per query: the median over the finished runs; right only if right in all of them
E2: dict[str, Rows] = {
    s: {k: (all(x[k][0] for x in v), st.median(x[k][1] for x in v)) for k in v[0]} for s, v in RUN.items()
}


def over_runs(s: str, f: Any, show: Any) -> str:
    """A figure for each run: the middle one, and the lowest and highest."""
    v = sorted(f([x[1] for x in q.values()]) for q in RUN[s])
    if len(v) < 3:
        return str(show(st.median(v)))
    lo, hi = (show(x).removesuffix(" s").removesuffix(" min") for x in (v[0], v[-1]))
    return f"{show(st.median(v))} ({lo}–{hi})"


LABEL = {x[0]: x[2] for x in load(Q / "q587-disk.json")}
LOOKUPS = {"Q1", "Q2", "Q5", "Q7", "Q11", "Q14", "Q15"}


def kind(qid: str) -> str:
    c, name = qid.split("-")[0], LABEL[qid]
    if c in ("Q4", "Q16") or name in ("needle", "text_then", "failed_run", "text_without"):
        return "text"
    return "lookup" if c in LOOKUPS or c == "Q8" else "count"


KINDS = {"lookup": "Look-ups", "count": "Filters and counts", "text": "Text searches"}
CLASSES = {
    "Q1": ("Open a run", "every step of a run, in order"),
    "Q2": ("One call's full input", "the messages a model call received"),
    "Q3": ("Filter steps", "steps by model, status, tool, source and time"),
    "Q4": ("Phrase search", "matches of a phrase in all text, by source"),
    "Q5": ("Retries of a run", "repeated attempts and what they repeated"),
    "Q6": ("Count by group", "runs, calls and errors by source, model, tool or outcome"),
    "Q7": ("Rebuild a run", "the original document, byte for byte"),
    "Q8": ("Exact string or id", "the steps that hold a given string or tool-call id"),
    "Q9": ("Numeric range", "steps or runs by duration, tokens or calls; the largest ones"),
    "Q10": ("Order of events", "recoveries, streaks of failures, A before B"),
    "Q11": ("Steps around a step", "the neighbours of a step, or the last success before it"),
    "Q12": ("Parent and sibling links", "failed children; errors under errors"),
    "Q13": ("Combined conditions", "for example, failed runs that mention a phrase"),
    "Q14": ("Follow a tool result", "the later calls that received a tool's result"),
    "Q15": ("All runs of a task", "the outcome of every attempt at one task"),
    "Q16": ("Pattern search", "matches of a regular expression, by source"),
    "Q17": ("Trend over time", "calls, errors and tokens by month"),
}
count = Counter(q["class"].split("_")[0] for q in work)
classes: list[dict[str, Any]] = []
for c, (name, _) in CLASSES.items():
    row: dict[str, Any] = {"id": c, "name": name, "n": count[c]}
    for s, qs in E2.items():
        t = [v[1] for k, v in qs.items() if k.split("-")[0] == c]
        row[s] = [st.median(t), max(t), sum(x > TARGET for x in t)]
    classes.append(row)

# ---- data and context
GROUPS = {
    "swe_zero": "SWE-ZERO",
    "training_rows": "Training rows",
    "trajectory": "Trajectory sets",
    "session": "Coding sessions",
    "hal": "HAL",
    "exgentic": "Exgentic",
    "tracelab": "TraceLab",
    "openinference": "TRAIL",
}
cen = ctx["census"]
every = cen["all"]
groups = [
    {
        "name": n,
        "sources": cen["by"][k]["sources"],
        "runs": cen["by"][k]["runs"] / every["runs"],
        "bytes": cen["by"][k]["bytes"] / every["bytes"],
        "count": cen["by"][k]["runs"],
        "steps": cen["by"][k]["spans_q"][2],
        "stored": ctx["tokens"][k]["stored"]["value"],
        "logged": ctx["tokens"][k]["logged"]["value"],
        "fit_stored": ctx["fit"][k]["stored"]["128k"]["value"],
        "fit_logged": ctx["fit"][k]["logged"]["128k"]["value"],
    }
    for k, n in GROUPS.items()
]

# ---- storage: text, text index, steps and the rest
b, lt = built["bytes"], lance["tables"]
text_index = b["terms"] + b["postings"] + b["rterms"]
parts = {
    "plain": {"all": sto["manifest"]["store_bytes"]},
    "indexed": {"text": b["texts"] + b["long"], "index": text_index, "rest": b["steps"] + built["runs_bytes"]},
    "lance": {"text": lt["texts"]["data_bytes"], "index": lt["texts"]["index"]["t"]["bytes"]},
}
whole = sum(x["data_bytes"] + sum(i["bytes"] for i in x["index"].values()) for x in lt.values())
parts["lance"]["rest"] = whole - sum(parts["lance"].values())
total = {k: sum(v.values()) for k, v in parts.items()}

# ---- simulated S3
PHRASES = {q["qid"]: q["params"]["phrase"] for q in work if q["class"] == "Q4_text_search"}
far, direct, local = s3log("q587-lance-s3.log"), s3log("q587-s3-direct.log"), seconds("q587-s3-all.json")
near = s3log("q587-s3-index.log")
direct |= s3log("q587-s3-direct-text.log")
remote = {k: v for k, v in seconds("q587-s3-direct-all.json").items() if v[0]} | {k: v[:2] for k, v in direct.items()}
if (FINAL / "s3b-near.json").exists():
    # s3b: repeated with the starting settings, because 256 reading threads went over the memory limit (TUNING.md)
    far, direct, near = s3log("s3-lance-*.log"), s3log("s3b-indexed-*.log"), s3log("s3b-near.log")
    local, remote = final("s3b-copy.json"), {k: v[:2] for k, v in direct.items()}
# the classes in which a query ran out of memory were repeated with fewer threads
phrase_disk = [x for n in (1, 2, 3) for k, (_, x) in final(f"plaintext-{n}.json").items() if k in PHRASES]
pfar = s3log("s3-plain*.log") | s3log("s3b-plain-Q13.log") | s3log("s3b-plaintext.log")
whole_remote = len(remote) == len(work)
whole_far = len(far) == len(work)
s3fig = [
    {
        "name": p,
        "copy": local[k][1],
        "index": near[k][1],
        "direct": direct[k][1],
        "lance": far[k][1] if k in far else None,
    }
    for k, p in PHRASES.items()
]
far_t = [v[1] for v in far.values()]

# ---- updates, several users, failure search
daily, la = lines(Q / "daily.jsonl"), lines(Q / "lance-appended.jsonl")
serve = [x for x in lines(FINAL / "serve.jsonl") or lines(Q / "serve.jsonl") if "qps" in x]
pool = fail["results"]["pool"]["all"]
inside = next(v for k, v in fail["results"].items() if k != "pool")["all"]


def t_classes() -> str:
    return "".join(
        f'<tr><td>{c}</td><td class="l">{a}</td><td class="l">{b}</td><td>{count[c]}</td></tr>'
        for c, (a, b) in CLASSES.items()
    )


def share(x: float) -> str:
    return f"{100 * x:.1f}%" if x >= 0.0005 else "under 0.1%"


def t_groups() -> str:
    return "".join(
        f"<tr><td>{g['name']}</td><td>{g['sources']}</td><td>{g['count']:,}</td><td>{share(g['runs'])}</td>"
        f"<td>{share(g['bytes'])}</td><td>{g['steps']:,}</td></tr>"
        for g in groups
    )


def t_context() -> str:
    return "".join(
        f"<tr><td>{g['name']}</td><td>{g['logged']:,.0f}</td><td>{g['stored']:,.0f}</td>"
        f"<td>{100 * g['fit_logged']:.0f}%</td><td>{100 * g['fit_stored']:.0f}%</td></tr>"
        for g in groups
    )


def t_misses() -> str:
    return "".join(
        f"<tr><td>{c['name']} ({c['id']})</td><td>{c['n']}</td>"
        + "".join(f"<td>{c[s][2] or '–'}</td>" for s in E2)
        + "</tr>"
        for c in classes
        if any(c[s][2] for s in E2)
    )


def served_key(x: dict[str, Any]) -> tuple[str, str, int]:
    return x["engine"], x["mix"], x["workers"]


# cases that went over the memory limit with the chosen settings, shown as run on the engine's defaults instead
OUT_OF_MEMORY = {served_key(x) for x in lines(FINAL / "serve.jsonl") if x.get("status") == "too_big"}
serve_default = [x for x in lines(Q / "serve.jsonl") if "qps" in x]


def served(e: str, mix: str, w: int, f: Any) -> float:
    """The middle of three repetitions of a figure of the several-users test."""
    key = (e, mix, w)
    return st.median(f(x) for x in (serve_default if key in OUT_OF_MEMORY else serve) if served_key(x) == key)


SYSTEMS = {"plain": "Plain Parquet", "indexed": "Indexed Parquet", "lance": "LanceDB"}


def t_serve() -> str:
    out = ""
    for e, n in SYSTEMS.items():
        for i, w in enumerate((1, 4, 8)):
            rate, mid, p95 = (served(e, "lookups", w, lambda x, k=k: x[k]) for k in ("qps", "p50", "p95"))
            out += f"<tr><td>{'' if i else n}</td><td>{w}</td><td>{rate:.0f}</td>"
            out += f"<td>{mid:,.0f} ms</td><td>{p95:,.0f} ms</td>"
            if e == "plain":
                out += "<td>–</td><td>–</td></tr>"
                continue
            opened, text = (
                served(e, "with_scans", w, lambda x, c=c: x["by"][c][0]) for c in ("Q1_trace_open", "Q4_text_search")
            )
            star = "*" if (e, "with_scans", w) in OUT_OF_MEMORY else ""
            out += f"<td>{opened:,.0f} ms{star}</td><td>{text / 1e3:.0f} s{star}</td></tr>"
    return out


def t_kinds() -> str:
    out = ""
    for k, name in KINDS.items():
        ids = [q for q in LABEL if kind(q) == k]
        for i, (e, label) in enumerate(
            (("plain", "Plain Parquet"), ("indexed", "Indexed Parquet"), ("lance", "LanceDB"))
        ):
            t = [E2[e][q][1] for q in ids]
            part = sum(t) / sum(x[1] for x in E2[e].values())
            out += (
                f'<tr><td>{name + " (" + str(len(ids)) + ")" if not i else ""}</td><td class="l">{label}</td>'
                f"<td>{sec(st.median(t))}</td><td>{sec(max(t))}</td><td>{sum(x > TARGET for x in t) or '–'}</td>"
                f"<td>{100 * part:.0f}%</td></tr>"
            )
    return out


def t_requests() -> str:
    out = ""
    for q, p in PHRASES.items():
        a, b = direct[q], far.get(q)
        out += f"<tr><td>{p}</td><td>{a[2]:,}</td><td>{a[3]:.0f} GB</td><td>{a[1]:.0f} s</td>"
        out += f"<td>{b[2]:,}</td><td>{b[3]:.0f} GB</td><td>{b[1]:.0f} s</td></tr>" if b else "<td></td>" * 3
    return out


VIEWS = {
    "stored_head": "Start of the run",
    "stored_tail": "End of the run",
    "last_tail": "End of the last model call",
    "outline_head": "Outline of the steps",
}


def t_cover() -> str:
    out = ""
    for g in ("exgentic", "hal", "trajectory"):
        for i, (v, name) in enumerate(VIEWS.items()):
            m = ctx["coverage"][g][v]["32k"]
            out += f'<tr><td>{"" if i else GROUPS[g]}</td><td class="l">{name}</td>'
            for q in ("outcome", "failed_calls", "tool_errors", "final_answer"):
                out += f"<td>{100 * m[q]['runs_complete']['value']:.0f}%</td>" if m.get(q) else "<td>–</td>"
            out += "</tr>"
    return out


def best_tool(g: str) -> str:
    return f"{100 * max(ctx['coverage'][g][v]['32k']['tool_errors']['runs_complete']['value'] for v in VIEWS):.0f}%"


WHERE = next((p / "where.json" for p in (FINAL, Q) if (p / "where.json").exists()), Q / "where.json")


def t_where() -> str:
    """Time of each text search on the indexed store, split into index, reading and the rest."""
    if not WHERE.exists():
        return f'<tr><td colspan="8">{todo("to come")}</td></tr>'
    out = ""
    for x in sorted(load(WHERE), key=lambda x: -x["total_s"]):
        index, search = x.get("index_s", 0.0), x.get("search_s", 0.0)
        p = next(q["params"] for q in work if q["qid"] == x["qid"])
        text = p.get("phrase") or p.get("pattern") or f"{p.get('a')}, then {p.get('b')}"
        if x["qid"].startswith("Q8"):  # do not print text taken from a trace
            text = "a string from a trace"
        if p.get("variant") == "text_without":
            text = f"{p['a']} and {p['b']}, without {p['without']}"
        out += f'<tr><td>{x["qid"]}</td><td class="l">{text}</td><td>{x.get("candidates", 0):,}</td>'
        out += f"<td>{x.get('matches', 0):,}</td>"
        parts = (index, search - index, x["total_s"] - search, x["total_s"])
        out += "".join(f"<td>{v:.1f} s</td>" for v in parts) + "</tr>"
    return out


MEANING = sorted((RUNS / "meaning_search").glob("*/scorecard.json"))
RANKERS = {"words": "Words", "gemma2": "Meaning", "words+gemma2": "Both"}


def t_meaning() -> str:
    if not MEANING:
        return f'<tr><td colspan="6">{todo("to come")}</td></tr>'
    res, out = load(MEANING[-1])["results"], ""

    def change(g: dict[str, float]) -> str:
        return f"{100 * g['mean']:+.1f} ({100 * g['lo']:+.1f} to {100 * g['hi']:+.1f})"

    for name, label in RANKERS.items():
        for i, (v, text) in enumerate((("full", "the full step"), ("new", "only what the step adds"))):
            m = res[f"{name} · {v}"]["all"]
            out += f'<tr><td>{"" if i else label}</td><td class="l">{text}</td>'
            for s in ("run", "sample"):
                base = name == "words" and v == "full"
                out += f"<td>{found(m[s])}</td><td>{'–' if base else change(m[f'{s}_gain'])}</td>"
            out += "</tr>"
    return out


SOURCE = {"Kevin355/Who_and_When": "Who&amp;When", "PatronusAI/TRAIL": "TRAIL", "microsoft/AgentRx": "AgentRx"}
WORDING = {"quote": "quotes the step", "described": "describes the mistake", "vague": "names no detail"}


def t_meaning_kinds() -> str:
    if not MEANING:
        return f'<tr><td colspan="9">{todo("to come")}</td></tr>'
    res, out = load(MEANING[-1])["results"], ""
    for source, name in SOURCE.items():
        for k, text in WORDING.items():
            ms = [res[f"{n} · full"].get(f"{source} · {k}") for n in RANKERS]
            if not ms[0] or ms[0]["run"]["questions"] < 5:
                continue
            out += f'<tr><td>{name}</td><td class="l">{text}</td><td>{ms[0]["run"]["questions"]}</td>'
            for s in ("run", "sample"):
                out += "".join(f"<td>{100 * m[s]['recall@10']['mean']:.0f}%</td>" for m in ms)
            out += "</tr>"
    return out


def t_failures() -> str:
    everywhere, in_run = fail["results"]["pool"], fail["results"]["run"]
    out = ""
    for source, name in SOURCE.items():
        rows = [(k, WORDING[k]) for k in WORDING if everywhere.get(f"{source} · {k}", {}).get("questions", 0) >= 5]
        for k, text in rows:
            a, b = everywhere[f"{source} · {k}"], in_run[f"{source} · {k}"]
            out += f'<tr><td>{name}</td><td class="l">{text}</td><td>{a["questions"]}</td>'
            out += f"<td>{found(a)}</td><td>{found(b)}</td></tr>"
        if not rows:
            out += (
                f'<tr><td>{name}</td><td class="l">{todo("to come")}</td>' + f"<td>{todo('to come')}</td>" * 3 + "</tr>"
            )
    return out


def found(x: dict[str, Any]) -> str:
    v = x["recall@10"]
    return pct({"value": v.get("mean", v.get("value")), "lo": v["lo"], "hi": v["hi"]})


def where_key() -> dict[str, str]:
    """Numbers the text about Table 7 quotes."""
    names = ["wh_read", "wh_index", "wh_rest", "wh_rare_c", "wh_idx_t", "wh_idx_i", "wh_idx_s"]
    names += ["wh_whole_q", "wh_whole"]
    if not WHERE.exists():
        return {n: todo("to come") for n in names}
    rows = load(WHERE)
    total, index, search = (sum(x[k] for x in rows) for k in ("total_s", "index_s", "search_s"))
    rare = max((x for x in rows if x["matches"] < 10), key=lambda x: x["candidates"])
    slow = max((x for x in rows if x["total_s"] > 5), key=lambda x: x["index_s"] / x["total_s"])
    whole_ = [x for x in rows if x["whole_shards"]]
    text = next(q["params"]["phrase"] for q in work if q["qid"] == slow["qid"])
    values = [f"{100 * v / total:.0f}%" for v in (search - index, index, total - search)]
    values += [f"{rare['candidates']:,}", text, f"{slow['index_s']:.1f}", f"{slow['total_s']:.1f}"]
    values += [" and ".join(x["qid"] for x in whole_), str(sum(x["whole_shards"] for x in whole_))]
    return dict(zip(names, values, strict=True))


def pfar_key() -> dict[str, Any]:
    if len(pfar) != len(work):
        return {f"pfar_{k}": todo("to come") for k in ("right", "over", "median", "max")}
    return {f"pfar_{k}": v for k, v in stats({k: v[:2] for k, v in pfar.items()}).items()}


TUNING = RUNS / "tuning"
TRIED = {x["name"]: x for x in lines(TUNING / "tune.jsonl")}
# name in tune.jsonl -> what the reader sees; the first of a group is the starting point
SETTINGS = {
    "Plain Parquet, disk": {
        "plain": "starting point (6 threads)",
        "plain threads 8": "8 threads",
        "plain threads 12, 12 GB": "12 threads, 12 GB for DuckDB",
        "plain metadata cache": "keep file summaries in memory",
        "plain metadata cache, no checks": "the same, and do not check files for changes",
        "plain async 16": "16 threads for reading",
        "plain threads 12": "12 threads, no text searches",
        "plain threads 12, metadata cache": "12 threads, file summaries in memory, no text searches",
    },
    "Plain Parquet, S3": {
        "plain s3": "starting point (6 threads)",
        "plain s3 threads 32": "32 threads",
        "plain s3 async 128": "128 threads for reading",
        "plain s3 async 256": "256 threads for reading",
        "plain s3 read ahead 64": "read further ahead",
        "plain s3 spill cache": "let the file cache use the disk",
        "plain s3 threads 32, metadata cache": "32 threads, file summaries in memory, no text searches",
        "plain s3 threads 32, read ahead 64, metadata cache": "the same, and read further ahead",
    },
    "Indexed Parquet, disk": {
        "indexed": "starting point (12 threads)",
        "indexed threads 8": "8 threads",
        "indexed threads 16": "16 threads (over the limit, for information)",
        "indexed duckdb 8 GB": "8 GB for DuckDB instead of 5 GB",
        "indexed metadata cache": "keep file summaries in memory",
        "indexed no checks of files": "the same, and do not check files for changes",
    },
    "Indexed Parquet, S3": {
        "indexed s3": "starting point (64 requests at once)",
        "indexed s3 128 requests": "128 requests at once",
        "indexed s3 async 256": "256 threads for reading",
        "indexed s3 async 256, metadata cache": "the same, and keep file summaries in memory",
    },
    "LanceDB, disk": {
        "ngram": "starting point (8 threads for reading)",
        "ngram io 16": "16 threads for reading",
        "ngram io 32": "32 threads for reading",
        "ngram io 32, again": "32 threads for reading, repeated",
        "ngram io 64": "64 threads for reading",
        "ngram io 128": "128 threads for reading",
        "ngram io 32, batch 128": "32 threads for reading, batches of 128 rows instead of 256",
        "ngram io 32, batch 512": "32 threads for reading, batches of 512 rows",
        "ngram batch 1024": "batches of 1,024 rows",
        "ngram batch 8192": "batches of 8,192 rows (the default)",
        "ngram cpu 12": "12 threads for computing in LanceDB",
        "ngram buffer 1 GiB": "1 GB read buffer",
        "ngram io 32, buffer 1 GiB": "32 threads for reading, 1 GB read buffer",
        "ngram index cache 5 GB": "5 GB of index kept in memory",
        "ngram duckdb 8 GB": "8 GB for DuckDB instead of 5 GB",
        "words": "word index (six variants, all alike)",
    },
    "LanceDB, S3": {
        "lance s3": "starting point (64 threads for reading)",
        "lance s3 io 128": "128 threads for reading",
        "lance s3 io 256": "256 threads for reading",
        "lance s3 batch 1024": "batches of 1,024 rows",
        "lance s3 io 128, batch 128": "128 threads for reading, batches of 128 rows",
    },
}


def tried(name: str) -> tuple[float | None, float | None]:
    """Seconds for the text searches and for the other queries; None if they failed or were left out."""
    q = TRIED[name]["q"]
    text = [x[0][-1] for k, x in q.items() if k[0] == "T"]
    other = [x[0][-1] for k, x in q.items() if k[0] != "T"]
    return tuple(sum(v) if v and None not in v else None for v in (text, other))  # type: ignore[return-value]


def t_tuning() -> str:
    out = ""
    for group, names in SETTINGS.items():
        for i, (name, label) in enumerate(names.items()):
            text, other = tried(name)
            skipped = "no text searches" in label or "the same, and read" in label
            out += f'<tr><td>{"" if i else group}</td><td class="l">{label}</td>'
            out += f"<td>{f'{text:.0f} s' if text else 'left out' if skipped else 'out of memory'}</td>"
            out += f"<td>{f'{other:.1f} s' if other else '–'}</td><td>{TRIED[name]['peak_gb']:.1f} GB</td></tr>"
    return out


def t_chosen() -> str:
    """The chosen settings; text searches and other queries may come from different tests."""
    rows = [
        ("Plain Parquet", "disk", "file summaries kept in memory; 12 threads, 6 for text searches",
         ("plain", "plain metadata cache"), ("plain threads 12", "plain threads 12, metadata cache")),
        ("", "S3", "the same, with 32 threads, 4 for text searches and 6 for Q13",
         ("plain s3", "plain s3"), ("plain s3", "plain s3 threads 32, metadata cache")),
        ("Indexed Parquet", "disk", "file summaries kept in memory",
         ("indexed", "indexed metadata cache"), ("indexed", "indexed metadata cache")),
        ("", "S3", "starting point kept", ("indexed s3", "indexed s3"), ("indexed s3", "indexed s3")),
        ("LanceDB", "disk", "32 threads for reading", ("ngram", "ngram io 32"), ("ngram", "ngram io 32")),
        ("", "S3", "starting point kept", ("lance s3", "lance s3"), ("lance s3", "lance s3")),
    ]  # fmt: skip

    def change(pair: tuple[str, str], k: int) -> str:
        a, b = (tried(n)[k] for n in pair)
        assert a and b
        n = round(100 * (b / a - 1))
        return "–" if pair[0] == pair[1] else f"{'−' if n < 0 else '+' if n else ''}{abs(n)}%"

    return "".join(
        f'<tr><td>{a}</td><td class="l">{b}</td><td class="l">{c}</td><td>{change(t, 0)}</td>'
        f"<td>{change(o, 1)}</td></tr>"
        for a, b, c, t, o in rows
    )


def whole(x: Any) -> str:
    return f"{100 * (x if isinstance(x, float) else x['recall@10'].get('mean', x['recall@10'].get('value'))):.0f}%"


def meaning_key() -> dict[str, str]:
    """Numbers the text of section 4.6 quotes."""
    everywhere = fail["results"]["pool"]
    out = {
        "fw_quote": whole(everywhere["Kevin355/Who_and_When · quote"]),
        "fw_desc": whole(everywhere["Kevin355/Who_and_When · described"]),
        "ft_quote": whole(everywhere["PatronusAI/TRAIL · quote"]),
    }
    names = ["m_sample", "m_w_run", "m_b_run", "m_w_sam", "m_b_sam", "m_wn_sam", "mw_vague_m", "mw_vague_w"]
    names += ["mt_quote_w", "mt_quote_wn", "mt_quote_m", "m_w_above", "m_b_above"]
    if not MEANING:
        return out | {n: todo("to come") for n in names}
    card = load(MEANING[-1])
    res = card["results"]
    words, both, new = (res[k] for k in ("words · full", "words+gemma2 · full", "words · new"))
    vague, quote = "Kevin355/Who_and_When · vague", "PatronusAI/TRAIL · quote"
    values = [f"{card['candidates']['sample']:,}", whole(words["all"]["run"]), whole(both["all"]["run"])]
    values += [whole(words["all"]["sample"]), whole(both["all"]["sample"]), whole(new["all"]["sample"])]
    values += [whole(r[vague]["sample"]) for r in (res["gemma2 · full"], words)]
    values += [whole(r[quote]["sample"]) for r in (words, new, res["gemma2 · full"])]
    values += [f"{round(r['all']['median_pool_above'], -3):,.0f}" for r in (words, both)]
    return out | dict(zip(names, values, strict=True))


def attempts_key() -> dict[str, Any]:
    """Numbers of section 4.7."""
    a, load_p = load(RUNS / "final" / "attempts.json"), RUNS / "final" / "leaderboard-load.json"
    d, calls = a["disagree"], a["failed_to_passed"]["calls"]
    out = {f"a_{k}": a[k] for k in ("tasks", "harnesses", "models")}
    out |= {"a_n": f"{a['attempts']:,}", "a_setups": f"{a['setups']:,}", "a_mixed": f"{a['mixed']:,}"}
    for k, name in (("same", "same_setup"), ("harness", "other_harness"), ("model", "other_model")):
        out |= {f"a_{k}": pct(d[name]), f"a_{k}_v": f"{100 * d[name]['value']:.0f}%"}
    out |= {"a_calls": f"{100 * calls['value']:.0f}%", "a_more": f"{100 * calls['failed_larger']:.0f}%"}
    if not load_p.exists():
        return out | {k: todo("to come") for k in ("a_add", "a_gb", "a_check", "a_traces")}
    x = load(load_p)
    return out | {
        "a_add": f"{x['minutes']:.0f} minutes",
        "a_gb": gb(x["bytes"]),
        "a_check": x["check"],
        "a_traces": f"{x['traces']:,}",
    }


new = {k: st.mean(x["new"] for x in daily if x["step"] == k) for k in ("day", "hour")}
took = {k: st.mean(x["seconds"] for x in daily if x["step"] == k) for k in ("day", "hour")}
per_run = (took["day"] - took["hour"]) / (new["day"] - new["hour"])
share_text = {
    e: 100 * sum(v[1] for q, v in E2[e].items() if kind(q) == "text") / sum(v[1] for v in E2[e].values()) for e in E2
}
raw_text = built["raw_text"]
dup, ratio = sto["duplicates"]["all"], sto["floors"]["ratios"]
KEY: dict[str, Any] = {
    "runs": f"{every['runs']:,}",
    "n_q": len(work),
    "runs_m": f"{every['runs'] / 1e6:.1f} million",
    "sources": every["sources"],
    "steps_m": f"{every['spans'] / 1e6:.0f} million",
    "calls_m": f"{every['calls'] / 1e6:.0f} million",
    "tb": f"{every['bytes'] / 1e12:.2f} TB",
    "swe_runs": f"{100 * groups[0]['runs']:.0f}%",
    "swe_bytes": f"{100 * groups[0]['bytes']:.0f}%",
    "stored": num(ctx["tokens"]["all"]["stored"]),
    "logged": num(ctx["tokens"]["all"]["logged"]),
    "stored_mid": f"{ctx['tokens']['all']['stored']['value']:,.0f}",
    "logged_mid": f"{ctx['tokens']['all']['logged']['value']:,.0f}",
    "fit_s": pct(ctx["fit"]["all"]["stored"]["128k"]),
    "fit_l": pct(ctx["fit"]["all"]["logged"]["128k"]),
    "fit32_s": pct(ctx["fit"]["all"]["stored"]["32k"]),
    "resent": pct(ctx["resent"]["all"]["share_of_input_bytes"]),
    "resent_mid": f"{100 * ctx['resent']['all']['share_of_input_bytes']['value']:.0f}%",
    "given": gb(dup["bytes"]),
    "once": gb(dup["one_per_source"]),
    "save": f"{100 * (1 - dup['one_per_source'] / dup['bytes']):.0f}%",
    "save_run": f"{100 * (1 - dup['one_per_run'] / dup['bytes']):.0f}%",
    "vs_stream": times(ratio["b1_vs_stream_zstd9_long"]),
    "vs_each": times(ratio["b1_vs_per_run_zstd3"]),
    "index_gb": gb(parts["indexed"]["index"]),
    "indexed_text": gb(parts["indexed"]["text"]),
    "lance_text": gb(parts["lance"]["text"]),
    "lance_index": gb(parts["lance"]["index"]),
    "lance_x": f"{total['lance'] / total['indexed']:.2f}",
    "indexed_x": f"{100 * (total['indexed'] / total['plain'] - 1):.0f}%",
    "day": spread([x["seconds"] for x in daily if x["step"] == "day"]),
    "hour": spread([x["seconds"] for x in daily if x["step"] == "hour"], 1),
    "new_gb": f"{sum(x['bytes'] for x in daily if x['step'] in ('day', 'hour')) / 1e9:.1f} GB",
    "lday": spread([x["seconds"] for x in la[:14]]),
    "lhour": spread([x["seconds"] for x in la[14:]], 1),
    "lnew_gb": f"{sum(x['mb'] for x in la) / 1e3:.1f} GB",
    "direct_lo": f"{min(x['direct'] for x in s3fig):.0f}",
    "direct_hi": f"{max(x['direct'] for x in s3fig):.0f}",
    "req_lo": f"{min(direct[k][2] for k in PHRASES) // 1000},000",
    "req_hi": f"{round(max(direct[k][2] for k in PHRASES) / 1000)},000",
    "remote_right": f"{sum(v[0] for v in remote.values())} of {len(work)}" if whole_remote else todo("to come"),
    "remote_over": sum(v[1] > TARGET for v in remote.values()) if whole_remote else todo("to come"),
    "remote_median": sec(st.median(v[1] for v in remote.values())) if whole_remote else todo("to come"),
    "remote_max": sec(max(v[1] for v in remote.values())) if whole_remote else todo("to come"),
    "near_right": f"{sum(v[0] for v in near.values())} of {len(near)}",
    "near_over": sum(v[1] > TARGET for v in near.values()),
    "near_median": sec(st.median(v[1] for v in near.values())),
    "near_max": sec(max(v[1] for v in near.values())),
    "far_n": len(far),
    "far_right": f"{sum(v[0] for v in far.values())} of {len(work)}" if whole_far else todo("to come"),
    "far_over": sum(t > TARGET for t in far_t) if whole_far else todo("to come"),
    "far_median": sec(st.median(far_t)) if whole_far else todo("to come"),
    "far_max": sec(max(far_t)) if whole_far else todo("to come"),
    "far_max_so_far": sec(max(far_t)) if far else todo("to come"),
    "far_lo": f"{min((x['lance'] for x in s3fig if x['lance']), default=0):.0f}",
    **pfar_key(),
    "t_chosen": t_chosen(),
    "t_tuning": t_tuning(),
    "n_words": f"{load(TUNING / 'vocab.json')['words'] / 1e6:.0f} million",
    "f_n": pool["questions"],
    "f_steps": f"{fail['steps_ranked'] / 1e6:.0f} million",
    "f_pool": found(pool),
    "f_in": found(inside),
    "f_chance": whole(inside["chance@10"]),
    **meaning_key(),
    **where_key(),
    **attempts_key(),
    "t_classes": t_classes(),
    "t_groups": t_groups(),
    "t_context": t_context(),
    "t_misses": t_misses(),
    "t_serve": t_serve(),
    "t_kinds": t_kinds(),
    "t_requests": t_requests(),
    "t_failures": t_failures(),
    "t_where": t_where(),
    "t_meaning": t_meaning(),
    "t_meaning_kinds": t_meaning_kinds(),
    "t_cover": t_cover(),
    "best_tool_x": best_tool("exgentic"),
    "best_tool_t": best_tool("trajectory"),
    "n_lookup": sum(kind(q) == "lookup" for q in LABEL),
    "n_count": sum(kind(q) == "count" for q in LABEL),
    "others": every["sources"] - 6,
    "n_text": sum(kind(q) == "text" for q in LABEL),
    "indexed_text_share": f"{share_text['indexed']:.0f}%",
    "lance_text_share": f"{share_text['lance']:.0f}%",
    "plain_text_share": f"{share_text['plain']:.0f}%",
    "lance_wins": sum(E2["lance"][q][1] < E2["indexed"][q][1] for q in LABEL),
    "raw_text": gb(raw_text),
    "indexed_ratio": f"{raw_text / parts['indexed']['text']:.1f}",
    "lance_ratio": f"{raw_text / parts['lance']['text']:.1f}",
    "index_share": f"{100 * parts['indexed']['index'] / total['indexed']:.0f}%",
    "day_runs": f"{new['day']:,.0f}",
    "hour_runs": f"{new['hour']:,.0f}",
    "per_run_ms": f"{1000 * per_run:.1f}",
    "fixed_s": f"{took['hour'] - per_run * new['hour']:.0f}",
    "pq_gb": f"{st.median(pfar[k][3] for k in PHRASES):.0f} GB",
    "pq_req": f"{round(st.median(pfar[k][2] for k in PHRASES), -3):,.0f}",
    "pq_lo": f"{min(pfar[k][1] for k in PHRASES):.0f}",
    "pq_hi": f"{max(pfar[k][1] for k in PHRASES):.0f}",
    "pd_lo": f"{min(phrase_disk):.0f}",
    "pd_hi": f"{max(phrase_disk):.0f}",
    "parallel": f"{st.median(direct[q][2] * 0.03 / direct[q][1] for q in PHRASES):.0f}",
    "runs_note": "The middle of three runs; brackets give the lowest and highest."
    if THREE
    else todo("From one run; the middle of three runs, with the lowest and highest, will replace it."),
}
for s in E2:
    KEY |= {f"{s}_gb": gb(total[s])} | {f"{s}_{k}": v for k, v in stats(E2[s]).items()}
    KEY[f"{s}_over_r"] = over_runs(s, lambda t: sum(x > TARGET for x in t), lambda v: f"{v:.0f}")
    KEY[f"{s}_median_r"] = over_runs(s, st.median, sec)
    KEY[f"{s}_max_r"] = over_runs(s, max, sec)
    KEY[f"{s}_total_r"] = over_runs(s, sum, lambda v: f"{v / 60:.1f} min")
for s, name in (("upd", "39"), ("merged", "merged"), ("lupd", "lance39")):
    KEY |= {f"{s}_{k}": v for k, v in stats(seconds(f"q587-{name}.json")).items()}
KEY |= {f"copy_{k}": v for k, v in stats(local).items()}
EXAMPLE = ctx["example"]["steps"]
DATA = {
    "classes": classes,
    "groups": groups,
    "size": parts,
    "cdf": {k: [x["tokens"] for x in ctx["cdf"][k]] for k in ("stored", "logged")},
    "steps": [{k: x.get(k) for k in ("kind", "failed", "input", "repeated", "output")} for x in EXAMPLE],
    "s3": s3fig,
}

if __name__ == "__main__":
    page = (Path(__file__).parent / "page.html").read_text()
    page = re.sub(r"\{\{todo:(.*?)\}\}", lambda m: todo(m[1]), page)
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: str(KEY[m[1]]), page)
    page = page.replace("/*DATA*/null", json.dumps(DATA).replace("<", "\\u003c"))
    Path(sys.argv[1]).write_text(page)
    print(len(page), "characters;", page.count('class="todo"'), "placeholders")
    print({k: v for k, v in KEY.items() if not k.startswith("t_")})
