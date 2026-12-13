"""Where every run of the combined dataset came from: ``docs/data_sources.json`` and ``docs/DATA_SOURCES.md``.

Both files are generated. Pins (address, revision, license) come from the source catalog; counts come from
the loaded store and the pool's coverage files, so the record describes what is there, not what was planned.
Only metadata is written: no trace text. A source that is loaded but not pinned, or was fetched at another
revision than its pin, stops the command.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, paths
from trace_db.bench.memory import GB

SCHEMA = "trace-bench/data-sources/v1"
SKIPS = {
    "no_steps": "files hold no agent steps",
    "no_calls": "runs hold no model call",
}
NOTES = {
    "microsoft/AgentRx": "Gated. 58 of its 87 runs are copies of Who&When runs, so only the other 29 were loaded.",
    "PatronusAI/TRAIL": "Gated. Terms forbid resharing outside a gated or private repository on the HF hub.",
    "agent-evals/hal_traces": "Published encrypted (public key) to keep benchmark answers out of training data.",
}

Row = dict[str, Any]


def pins() -> list[Row]:
    """Every pinned source: where it is, which version, and under which license."""
    from trace_db.bench.corpus import SOURCE_REPO, SOURCE_REVISION
    from trace_db.bench.sources import catalog, labelled

    def hub(repo: str, revision: str, license: str | None, group: str) -> Row:
        return {"source": repo, "url": f"https://huggingface.co/datasets/{repo}", "revision": revision,
                "license": license, "group": group, "note": NOTES.get(repo)}  # fmt: skip

    rows = [hub(SOURCE_REPO, SOURCE_REVISION, "cdla-permissive-2.0", "main")]
    chosen = {s.repo for s in catalog.SOURCES}
    for s in catalog.all_sources():
        if s.repo != SOURCE_REPO:
            rows.append(hub(s.repo, s.revision, s.license, "main" if s.repo in chosen else "tag crawl"))
    for u in catalog.URL_SOURCES:
        rows.append({"source": u.name, "url": u.url, "revision": f"sha256:{u.sha256}", "license": u.license,
                     "group": "main", "note": "Sizes and timings only, no message text."})  # fmt: skip
    rows += [hub(x.repo, x.revision, x.license, "human-labelled failures") for x in labelled.SOURCES]
    return rows


def fetched(raw: Path) -> dict[str, str]:
    """repo -> the revision that was really downloaded."""
    out = {}
    for p in sorted([*raw.glob("hf/*/.fetched.json"), *raw.glob("labelled/*/.fetched.json")]):
        d = json.loads(p.read_text())
        out[d["repo"]] = d["revision"]
    return out


def coverage(pool: Path) -> dict[str, Counter[str]]:
    """repo -> totals over its source files: bytes, units found, converted, skipped and why."""
    out: dict[str, Counter[str]] = defaultdict(Counter)
    for p in sorted((pool / "coverage").glob("*.jsonl")):
        with p.open() as f:
            for line in f:
                d = json.loads(line)
                c = out[d["repo"]]
                # parts of one large file repeat its size; count it once
                if not d.get("start"):
                    c["files"] += 1
                    c["bytes"] += d["bytes"]
                for k in ("units", "converted", *SKIPS):
                    c[k] += d.get(k, 0)
    return out


def loaded(traces: str) -> dict[str, Row]:
    import duckdb

    con = duckdb.connect(config={"memory_limit": "2GB", "threads": 4})
    rows = con.execute(
        "SELECT repo, list_sort(list(DISTINCT format)), count(*), sum(n_spans)::BIGINT, "
        "sum(canonical_bytes)::BIGINT FROM read_parquet($f) GROUP BY repo",
        {"f": traces},
    ).fetchall()
    con.close()
    return {r[0]: {"formats": r[1], "runs": r[2], "steps": r[3], "trace_bytes": r[4]} for r in rows}


def build(rows: list[Row], have: dict[str, Row], got: dict[str, str], cov: dict[str, Counter[str]]) -> list[Row]:
    """Pins joined with what is loaded, largest first."""
    names = [r["source"] for r in rows]
    if twice := sorted(n for n, c in Counter(names).items() if c > 1):
        raise ValueError(f"pinned twice: {twice}")
    if unknown := sorted(set(have) - set(names)):
        raise ValueError(f"loaded but not pinned: {unknown}")
    if wrong := sorted(r["source"] for r in rows if got.get(r["source"], r["revision"]) != r["revision"]):
        raise ValueError(f"downloaded at another revision than the pin: {wrong}")
    out = []
    for r in rows:
        c = cov.get(r["source"], Counter())
        h = have.get(r["source"], {"formats": [], "runs": 0, "steps": 0, "trace_bytes": 0})
        why = None
        if not h["runs"]:
            why = " and ".join(t for k, t in SKIPS.items() if c[k]) or "no readable run files"
        out.append({**r, "files_read": c["files"], "source_bytes": c["bytes"],
                    "revision_checked": r["source"] in got, **h, "why_empty": why})  # fmt: skip
    return sorted(out, key=lambda r: (-r["runs"], r["source"].lower()))


def _table(rows: list[Row]) -> list[str]:
    out = ["| Source | Revision | License | Runs | Steps |", "|---|---|---|---:|---:|"]
    for r in rows:
        rev = r["revision"].removeprefix("sha256:")[:12]
        out.append(f"| [{r['source']}]({r['url']}) | `{rev}` | {r['license'] or 'not stated'} "
                   f"| {r['runs']:,} | {r['steps']:,} |")  # fmt: skip
    return out


def render(rows: list[Row]) -> str:
    used = [r for r in rows if r["runs"]]
    groups = {g: [r for r in used if r["group"] == g] for g in ("main", "human-labelled failures", "tag crawl")}
    lic: dict[str, list[Row]] = defaultdict(list)
    for r in used:
        lic[r["license"] or "not stated"].append(r)
    lines = [
        "# Data sources", "",
        "Generated by `trace-bench sources`; do not edit. Full revisions and byte counts are in "
        "[data_sources.json](data_sources.json).", "",
        f"The combined dataset holds **{sum(r['runs'] for r in used):,} runs** "
        f"({sum(r['steps'] for r in used):,} steps) from **{len(used)} sources**. Every source is pinned to one "
        "version. The trace data itself is never committed.", "",
        "Licenses are copied from each source's page and were not reviewed. \"Not stated\" means the page gives "
        "none, which is not permission to share.", "",
        "## Licenses", "", "| License | Sources | Runs |", "|---|---:|---:|",
    ]  # fmt: skip
    for name, v in sorted(lic.items(), key=lambda x: (-sum(r["runs"] for r in x[1]), x[0])):
        lines.append(f"| {name} | {len(v)} | {sum(r['runs'] for r in v):,} |")
    if notes := [r for r in rows if r["note"]]:
        lines += ["", "## Restrictions and notes", ""]
        lines += [f"- **{r['source']}**: {r['note']}" for r in notes]
    titles = (("main", "Main sources", "Chosen one by one."),
              ("human-labelled failures", "Human-labelled failures",
               "The runs are in the dataset. The labels are kept apart, in `data/labels/failures.jsonl`."),
              ("tag crawl", "Tag crawl", "Hugging Face datasets tagged `format:agent-traces`."))  # fmt: skip
    for g, title, about in titles:
        lines += ["", f"## {title} ({len(groups[g])})", "", about, "", *_table(groups[g])]
    if empty := [r for r in rows if not r["runs"]]:
        lines += ["", f"## Downloaded, but no runs loaded ({len(empty)})", "", "| Source | Reason |", "|---|---|"]
        lines += [f"| [{r['source']}]({r['url']}) | {r['why_empty']} |" for r in empty]
    return "\n".join(lines) + "\n"


def write(out: Path | None = None) -> dict[str, int]:
    from trace_db.bench.adapters import parquet_pool

    out = out or paths.ROOT / "docs"
    job = guarded.Job("runs", str(parquet_pool.store_dir() / "traces.parquet"), 3 * GB)
    (res,) = guarded.run(loaded, [job], guarded.Limits(budget=4 * GB))
    if res.status != "ok":
        raise RuntimeError(f"{res.status}: {res.value}")
    rows = build(pins(), res.value, fetched(paths.SHARED / "raw"), coverage(paths.SHARED / "corpus" / "v3-pool"))
    doc = {"schema": SCHEMA, "sources": rows}
    (out / "data_sources.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    (out / "DATA_SOURCES.md").write_text(render(rows))
    return {"sources": len(rows), "loaded": sum(bool(r["runs"]) for r in rows), "runs": sum(r["runs"] for r in rows),
            "revision_not_checked": sum(not r["revision_checked"] for r in rows)}  # fmt: skip
