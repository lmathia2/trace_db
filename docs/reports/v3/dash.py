"""The report as documents for its published page, which keeps numbers in datasets and draws them in marked elements.

python3 dash.py OUTDIR writes index.html, page.css, page.js, one JSON file per dataset, datasets.json with
their titles, and preview.html, which runs the same files with a small stand-in for the host page.
It also updates paper.md.
"""

from __future__ import annotations

import html
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from build import DATA, KEY

HERE = Path(__file__).parent
SYSTEMS = ("plain", "indexed", "lance")
FIGURES = {
    "f1a": ("groups", "Runs and bytes by source group", "Share of runs and of bytes for each group of sources."),
    "f1b": ("run_tokens", "Tokens per run", "Run size at every second percentile, each message once or every call."),
    "f2": ("example_run", "Example run, step by step", "Tokens in each step of one run. Sizes only, no text."),
    "f4": ("store_size", "Store size by part", "Bytes each system uses for text, text index and the rest."),
    "f5": ("query_classes", "Query time by class", "Median and slowest seconds per query class and system."),
    "f6": ("phrase_s3", "Phrase searches on simulated S3", "Seconds per phrase search and arrangement of files."),
}
TITLES = {
    "t_groups": "Dataset by source group",
    "t_classes": "The query classes",
    "t_chosen": "Chosen settings",
    "t_kinds": "Query times by kind",
    "t_where": "Time inside text searches",
    "t_requests": "Requests per phrase search",
    "t_serve": "Several users at once",
    "t_context": "Run size and context limit",
    "t_cover": "Evidence kept at 32,000 tokens",
    "t_failures": "Word search for failures",
    "t_meaning": "Word search and search by meaning",
    "t_meaning_kinds": "Search by kind of description",
    "t_tuning": "All settings tried",
}


class Table(HTMLParser):
    """The rows of a table body: cell texts, which cells are left-aligned, and the class of the row."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.rows: list[dict[str, Any]] = []
        self.cell = False
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if tag == "tr":
            self.rows.append({"cells": [], "left": [], "span": [], "row": a.get("class") or ""})
        elif tag == "td":
            self.cell = True
            row = self.rows[-1]
            row["cells"].append("")
            row["left"].append("l" in (a.get("class") or "").split())
            row["span"].append(int(a.get("colspan") or 1))
            assert set(a) <= {"class", "colspan"}, a
        else:
            raise ValueError(f"unexpected <{tag}> in a table")

    def handle_endtag(self, tag: str) -> None:
        self.cell = self.cell and tag != "td"

    def handle_data(self, data: str) -> None:
        if self.cell:
            self.rows[-1]["cells"][-1] += data


def table_rows(text: str) -> list[dict[str, Any]]:
    """Flat rows: one column per cell, and how the cells are laid out."""
    out = []
    for r in Table(text).rows:
        layout = {"left": [i for i, x in enumerate(r["left"]) if x], "row": r["row"], "span": max(r["span"])}
        out.append({f"c{i + 1}": c for i, c in enumerate(r["cells"])} | {"layout": layout})
    return out


def datasets() -> dict[str, Any]:
    d: dict[str, Any] = {
        "groups": DATA["groups"],
        "run_tokens": [
            {"share": round((i + 1) * 0.02, 2), "stored": a, "logged": b}
            for i, (a, b) in enumerate(zip(DATA["cdf"]["stored"], DATA["cdf"]["logged"], strict=True))
        ],
        "example_run": [{"step": i + 1} | s for i, s in enumerate(DATA["steps"])],
        "store_size": [{"system": s, "part": p, "bytes": v} for s in SYSTEMS for p, v in DATA["size"][s].items() if v],
        "query_classes": [
            {"name": c["name"], "n": c["n"]}
            | {f"{s}_{k}": v for s in SYSTEMS for k, v in zip(("median", "slowest", "over_5s"), c[s], strict=True)}
            for c in DATA["classes"]
        ],
        "phrase_s3": DATA["s3"],
        "headline": [{k: str(v) for k, v in KEY.items() if not k.startswith("t_")}],
    }
    return d | {t: table_rows(KEY[t]) for t in TITLES}


def page() -> str:
    """The words of the paper, with an empty marked element for everything the data decides."""
    src = (HERE / "page.html").read_text()
    body = src[src.index("<article>") + len("<article>") : src.index("</article>")]
    body = re.sub(
        r"<tbody>\{\{(t_\w+)\}\}</tbody>", r'<tbody data-draw="rows" data-source="\1"></tbody>', body
    )  # tables that come from data
    used = set()

    def number(m: re.Match[str]) -> str:
        used.add(m[1])
        assert "<" not in str(KEY[m[1]]), m[1]
        return f'<span data-draw="num" data-source="headline" data-field="{m[1]}" data-row="0">—</span>'

    body = re.sub(r"\{\{(\w+)\}\}", number, body)
    body = re.sub(
        r'<svg id="(\w+)" role="img" aria-label="([^"]*)"></svg>',
        lambda m: (
            f'<div class="fig" data-draw="{m[1]}" data-source="{FIGURES[m[1]][0]}" role="img" '
            f'aria-label="{m[2]}"></div>'
        ),
        body,
    )
    count = iter(range(1, 99))
    body = re.sub(r"<figure>", lambda m: f'<figure id="figure-{next(count)}" data-embeddable>', body)
    body = re.sub(r"<table([^>]*)><caption>Table (\d+)", r'<table id="table-\2"\1><caption>Table \2', body)
    assert "{{" not in body and "<svg" not in body
    for i in re.findall(r' id="([^"]+)"', body):
        assert body.count(f' id="{i}"') == 1, i
    return (
        '<meta name="dash-one-writer">\n<meta name="dash-form" content="freeform">\n'
        '<link rel="stylesheet" href="page.css">\n'
        f'<article class="ppr" id="paper">{body}</article>\n<script src="page.js"></script>\n'
    )


def markdown() -> str:
    """The paper as Markdown, for reading in the repository; figures are represented by their captions."""
    src = (HERE / "page.html").read_text()
    s = src[src.index("<article>") : src.index("</article>")]
    s = re.sub(r"\{\{(\w+)\}\}", lambda m: str(KEY[m[1]]), s)
    s = re.sub(r'(?s)<div class="(?:key|sub)">.*?</div>|<svg.*?</svg>', "", s)

    def table(m: re.Match[str]) -> str:
        caption = re.search(r"(?s)<caption>(.*?)</caption>", m[0])
        rows = []
        for tr in re.findall(r"(?s)<tr.*?</tr>", m[0]):
            cells: list[str] = []
            for attrs, cell in re.findall(r"(?s)<t[dh]([^>]*)>(.*?)</t[dh]>", tr):
                span = re.search(r'colspan="(\d+)"', attrs)
                cells += [cell.replace("|", "\\|"), *[""] * (int(span[1]) - 1 if span else 0)]
            rows.append(cells)
        if 'rowspan="2"' in m[0]:  # two header rows become one
            top, sub = rows[0], iter(rows.pop(1))
            group = ""
            for i, c in enumerate(top[1:], 1):
                group = c or group
                top[i] = f"{group}: {next(sub)}"
        rows.insert(1, ["---"] * len(rows[0]))
        assert caption and all(len(r) == len(rows[0]) for r in rows), caption
        return f"\n\n{caption[1].strip()}\n\n" + "\n".join(f"| {' | '.join(r)} |" for r in rows) + "\n\n"

    s = re.sub(r"(?s)<table.*?</table>", table, s)
    s = re.sub(r"(?s)<ol.*?</ol>", lambda m: re.sub(r"<li>", "\n1. ", m[0]) + "\n\n", s)
    for n in (1, 2, 3):
        s = re.sub(rf"<h{n}>(.*?)</h{n}>", rf"\n\n{'#' * n} \1\n\n", s)
    s = re.sub(r"</?em>", "*", s)
    s = re.sub(r"</?b>", "**", s)
    s = re.sub(r"<br>", ": ", s)
    s = re.sub(r"</(p|figcaption|div)>", "\n\n", s)
    s = html.unescape(re.sub(r"<[^>]+>", "", s))
    return re.sub(r"\n{3,}", "\n\n", s).strip() + "\n"


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    data = datasets()
    names = {i: (t, d) for i, t, d in FIGURES.values()} | {
        "headline": ("Figures in the text", "Every measured figure quoted in a sentence of the report, as printed.")
    }
    index = page()
    number = dict(re.findall(r'<table id="table-(\d+)"(?:(?!</table>).)*?data-source="(t_\w+)"', index, re.S))
    by_table = {t: n for n, t in number.items()}
    names |= {t: (title, f"The rows of Table {by_table.get(t, '?')}.") for t, title in TITLES.items()}
    for i, rows in data.items():
        (out / f"{i}.json").write_text(json.dumps(rows, ensure_ascii=False))
    (HERE / "paper.md").write_text(markdown())
    (out / "datasets.json").write_text(json.dumps(names, indent=1))
    (out / "index.html").write_text(index)
    css, js = (HERE / "dash.css").read_text(), (HERE / "dash.js").read_text()
    (out / "page.css").write_text(css)
    (out / "page.js").write_text(js)
    inline = index.replace('<link rel="stylesheet" href="page.css">', f"<style>{css}</style>")
    stand_in = (HERE / "preview.js").read_text().replace("/*DATA*/null", json.dumps(data).replace("<", "\\u003c"))
    inline = inline.replace('<script src="page.js"></script>', f"<script>{stand_in}\n{{{js}}}\nrun()</script>")
    (out / "preview.html").write_text(f'<!DOCTYPE html><html lang="en"><meta charset="utf-8"><body>{inline}')
    print({k: len(v) for k, v in {"index": index, "css": css, "js": js}.items()}, html.escape(str(sorted(data))))


if __name__ == "__main__":
    main()
