"""Dashboard data: one row per queued experiment arm, with status and progress towards completion.

Aggregates only (ids, titles, counts, times, scorecard headlines); never trace text. Progress comes from, in order:
the experiment folder (query rows written against ``total`` in experiment.json), a ``progress_file`` named in the
queue entry (a JSON list of finished arms, as older scripts write), or ``progress`` set by hand in the queue entry.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from trace_db.bench import ledger


def _progress(e: dict[str, Any]) -> tuple[int | None, int | None]:
    d = ledger.ROOT / e["id"]
    if (d / "experiment.json").exists():
        m = json.loads((d / "experiment.json").read_text())
        if m.get("status") == "done":
            n = sum(len(ledger.Arm(ledger.Experiment(d), a).rows()) for a in ledger.Experiment(d).arms())
            return n, n
        if m.get("total"):
            n = sum(len(ledger.Arm(ledger.Experiment(d), a).rows()) for a in ledger.Experiment(d).arms())
            return n, int(m["total"])
    if (pf := e.get("progress_file")) and Path(pf).exists():
        try:
            return len(json.loads(Path(pf).read_text())), int(e["progress_total"])
        except (ValueError, KeyError):
            pass
    p = e.get("progress") or {}
    return p.get("done"), p.get("total")


def rows() -> list[dict[str, Any]]:
    out = []
    for e in ledger.queue():
        d = ledger.ROOT / e["id"]
        meta = json.loads((d / "experiment.json").read_text()) if (d / "experiment.json").exists() else {}
        card = json.loads((d / "scorecard.json").read_text()) if (d / "scorecard.json").exists() else {}
        done, total = _progress(e)
        status = e.get("status", "planned")
        if meta.get("status") == "done":
            status = "done"
        pct = (
            100.0
            if status == "done"
            else (min(99.9, round(100 * done / total, 1)) if done is not None and total else None)
        )
        head = "; ".join(
            f"{a}: {h.get('right')}/{h.get('queries')} right, median {h.get('median_s')} s, max {h.get('max_s')} s"
            for a, h in card.get("headline", {}).items()
        )
        out.append(
            {
                "id": e["id"],
                "plan": e.get("plan", ""),
                "title": e["title"],
                "status": status,
                "priority": e.get("priority"),
                "memory_gb": e.get("memory_gb"),
                "depends_on": ", ".join(e.get("depends_on", [])),
                "done": done,
                "total": total,
                "pct": pct,
                "started": meta.get("started") or e.get("started"),
                "finished": meta.get("finished") or e.get("finished"),
                "headline": head or e.get("headline", ""),
                "verdict": meta.get("verdict") or e.get("verdict", ""),
                "why": e.get("why", ""),
                "question": e.get("question", ""),
                "folder": f"runs/experiments/{e['id']}" if d.exists() else "",
            }
        )
    return out


CARD = ("right", "wrong", "errors", "over5_median", "over5_min", "over5_max", "lookup_median_s", "median_s", "p95_s",
        "max_s", "requests_total", "gb_read_total", "store_gb", "index_gb", "peak_gb", "reps")  # fmt: skip


def _ci(v: dict[str, Any], k: str) -> str:
    x = v.get("metrics", {}).get(k) if v else None
    if not x:
        return ""
    mark = {"better": " +", "worse": " -"}.get(x["verdict"], "")
    return f"{x['value']} [{x['lo']}, {x['hi']}]{mark}"


def cards() -> list[dict[str, Any]]:
    """One row per experiment arm: its v4 scorecard, and how it compares with its parent experiment."""
    out = []
    for d in sorted(ledger.ROOT.iterdir()) if ledger.ROOT.exists() else []:
        if not (d / "scorecard.json").exists():
            continue
        m = json.loads((d / "experiment.json").read_text())
        card = json.loads((d / "scorecard.json").read_text())
        for arm, c in card["arms"].items():
            v = card.get("vs_parent", {}).get(arm, {})
            out.append(
                {
                    "key": f"{m['id']}/{arm}",
                    "id": m["id"],
                    "title": m["title"],
                    "arm": arm,
                    "parent": m.get("parent") or "",
                    **{k: c.get(k) for k in CARD},
                    **{f"vs_{k}": _ci(v, k) for k in ledger.HEADLINE},
                    "better_n": len(v["better"]) if v else None,
                    "worse_n": len(v["worse"]) if v else None,
                    "worse": ", ".join(v.get("worse", [])),
                    "decision": m.get("decision", ""),
                    "best": "yes" if ledger.best() == m["id"] else "",
                    "slowest": ", ".join(f"{w['qid']} {w['s']} s" for w in c.get("slowest", [])[:3]),
                }
            )
    return out


def nexts() -> list[dict[str, Any]]:
    out = []
    for d in sorted(ledger.ROOT.iterdir()) if ledger.ROOT.exists() else []:
        if (d / "next.json").exists():
            for i, n in enumerate(json.loads((d / "next.json").read_text())):
                out.append({"key": f"{d.name}/{i}", "id": d.name, "arm": n["arm"], "why": n["why"]})
    return out


def write(path: Path | None = None) -> Path:
    path = path or ledger.ROOT / "dashboard.json"
    at = datetime.now(UTC).isoformat(timespec="seconds")
    path.write_text(json.dumps({"generated": at, "rows": rows()}, indent=1))
    (path.parent / "scorecards.json").write_text(json.dumps({"generated": at, "rows": cards()}, indent=1))
    (path.parent / "next_arms.json").write_text(json.dumps({"generated": at, "rows": nexts()}, indent=1))
    p = ledger.ROOT / "decisions.jsonl"
    dec = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    loop = {"generated": at, "rows": [{"key": f"{d['id']}/{i}", **d} for i, d in enumerate(dec)]}
    (path.parent / "decisions.json").write_text(json.dumps(loop, indent=1))
    front = [{"class": c, **v} for c, v in sorted(ledger.pareto().items())]
    (path.parent / "pareto.json").write_text(json.dumps({"generated": at, "rows": front}, indent=1))
    return path
