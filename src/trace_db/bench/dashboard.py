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
        pct = 100.0 if status == "done" else (min(99.9, round(100 * done / total, 1)) if done is not None and total else None)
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


def write(path: Path | None = None) -> Path:
    path = path or ledger.ROOT / "dashboard.json"
    data = {"generated": datetime.now(UTC).isoformat(timespec="seconds"), "rows": rows()}
    path.write_text(json.dumps(data, indent=1))
    return path
