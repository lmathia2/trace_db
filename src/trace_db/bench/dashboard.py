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


BASELINE = "X0001"  # the indexed-store baseline every configuration is ranked against
OBJECTIVES = ("total_s", "store_gb", "peak_gb")  # Pareto front: time per pass, space, memory (all lower is better)
TIES = {"total_s": 0.05, "store_gb": 0.01, "peak_gb": 0.10}  # within the keep rule's tolerances counts as a tie


def _beats(o: dict[str, Any], r: dict[str, Any]) -> bool:
    """``o`` is no worse than ``r`` on every objective (ties within TIES) and clearly better on one."""
    return all(o[k] <= r[k] * (1 + TIES[k]) for k in OBJECTIVES) and any(
        o[k] < r[k] * (1 - TIES[k]) for k in OBJECTIVES
    )


def _medians(eid: str) -> dict[str, tuple[str, float]]:
    """Per query: its class and its median time over repetitions (the scorecard's own rows)."""
    exp = ledger.load(eid)
    by: dict[str, list[float]] = {}
    cls: dict[str, str] = {}
    for r in ledger.effective_rows(exp, exp.primary()):
        if (t := ledger.secs(r)) is not None:
            by.setdefault(r["qid"], []).append(t)
            cls[r["qid"]] = r["class"]
    return {q: (cls[q], ledger._med(xs) or 0.0) for q, xs in by.items()}


def leaders() -> dict[str, list[dict[str, Any]]]:
    """The 3 best configurations and the Pareto front, among experiments that pass the gates.

    Top 3: among configurations the keep rule accepted (KEEP), ranked by the geometric-mean time ratio vs the
    baseline (paired per query) times the store ratio to the power SPACE_TIME, the keep rule's exchange rate.
    Pareto: every passing run, kept or not, that no other run beats on time per pass, store and peak memory
    together (differences within TIES count as ties). Point estimates; intervals are in the scorecards."""
    import math

    if not (ledger.ROOT / BASELINE / "scorecard.json").exists():
        return {"top": [], "pareto": [], "all": []}
    base = _medians(BASELINE)
    bcard = next(iter(json.loads((ledger.ROOT / BASELINE / "scorecard.json").read_text())["arms"].values()))
    decided = {d["id"]: d for d in ledger._jsonl(ledger.ROOT / "decisions.jsonl")}
    rows = []
    for d in sorted(ledger.ROOT.iterdir()):
        if not (d / "scorecard.json").exists():
            continue
        c = next(iter(json.loads((d / "scorecard.json").read_text())["arms"].values()))
        if not ledger.passes(c):
            continue
        m = json.loads((d / "experiment.json").read_text())
        med = _medians(d.name)
        qs = [q for q in med if q in base and med[q][1] > 0 and base[q][1] > 0]
        if not qs:
            continue

        def gm(sel: list[str], med: dict[str, tuple[str, float]] = med) -> float:
            return math.exp(sum(math.log(med[q][1] / base[q][1]) for q in sel) / len(sel)) if sel else 1.0

        look = [q for q in qs if med[q][0] in ledger.LOOKUPS]
        scan = [q for q in qs if med[q][0] not in ledger.LOOKUPS]
        store = (c.get("store_gb") or 0) / (bcard.get("store_gb") or 1)
        t = gm(qs)
        rows.append({
            "key": d.name, "id": d.name, "title": m["title"], "parent": m.get("parent") or "",
            "decision": (decided.get(d.name) or {}).get("status", m.get("decision", "")),
            "best": "yes" if ledger.best() == d.name else "",
            "score": round(t * store**ledger.SPACE_TIME, 3), "time_all": round(t, 3), "speedup": round(1 / t, 1),
            "time_lookup": round(gm(look), 3), "time_scan": round(gm(scan), 3), "store": round(store, 3),
            "total_s": round(sum(med[q][1] for q in qs), 1), "over5": c.get("over5_median"),
            "median_s": c.get("median_s"), "p95_s": c.get("p95_s"), "peak_gb": c.get("peak_gb"),
            "store_gb": c.get("store_gb"), "index_gb": c.get("index_gb"),
            "requests": c.get("requests_total"), "gb_read": c.get("gb_read_total"),
        })  # fmt: skip
    b = next((r for r in rows if r["id"] == BASELINE), None)
    queue = {e["id"]: e for e in ledger.queue()}
    for r in rows:
        r["why"] = _why(r, b)
        _explain(r, b, queue)
    top = sorted((r for r in rows if r["decision"] == "KEEP" and r["id"] != BASELINE), key=lambda r: r["score"])[:3]
    for i, r in enumerate(top, 1):
        r["rank"] = i
    front = [r for r in rows if not any(_beats(o, r) for o in rows if o is not r)]
    names = {"total_s": "time", "store_gb": "store", "peak_gb": "peak memory"}
    for r in front:
        lows = [names[k] for k in OBJECTIVES if r[k] <= min(x[k] for x in rows) * (1 + TIES[k])]
        r["pareto_why"] = (
            "lowest (or tied) " + ", ".join(lows) if lows else "a trade-off no other run beats on all three"
        ) + ("" if r["decision"] == "KEEP" else f" ({r['decision'] or 'not decided'})")
    for r in rows:
        r["on_front"] = "yes" if r in front else ""
    return {"top": top, "pareto": sorted(front, key=lambda r: r["total_s"]), "all": rows}


SYSTEM_LABELS = {"storage": "Storage", "indexes": "Indexes", "query_engine": "Query engine", "s3_access": "S3 access",
                 "compute": "Compute", "new_vs_parent": "New compared with its parent"}  # fmt: skip
RATIOS = (("time_all", "All queries (time)"), ("time_scan", "Scan queries (time)"), ("time_lookup", "Look-ups (time)"),
          ("p95_s", "p95 time"), ("requests", "S3 requests"), ("gb_read", "GB read"), ("peak_gb", "Peak memory"),
          ("store_gb", "Store size"), ("index_gb", "Index size"))  # fmt: skip


def _explain(r: dict[str, Any], b: dict[str, Any] | None, queue: dict[str, dict[str, Any]]) -> None:
    """What the configuration is (its chain of changes from the baseline, its reader settings) and its ratios."""
    chain: list[dict[str, Any]] = []
    eid = r["id"]
    while eid and len(chain) < 20:
        p = ledger.ROOT / eid / "experiment.json"
        m = json.loads(p.read_text()) if p.exists() else {}
        chain.append({"id": eid, "adds": queue.get(eid, {}).get("adds") or m.get("title", ""),
                      "decision": m.get("decision", "")})  # fmt: skip
        eid = m.get("parent") or ""
    r["lineage"] = json.dumps(chain[::-1])
    m = json.loads((ledger.ROOT / r["id"] / "experiment.json").read_text())
    arm: dict[str, Any] = next(iter(m.get("arms", {}).values()), {})
    st = arm.get("settings") or {}
    r["config"] = ", ".join([arm.get("reader", "")] + [k if v is True else f"{k} {v}" for k, v in st.items()])
    e = queue.get(r["id"], {})
    r["adds"] = e.get("adds", "")
    r["adds_by"] = e.get("adds_by", "recorded") if r["adds"] else ""  # "inferred": written by the tracker LLM
    r["summary"] = e.get("summary", "")  # self-contained, written by the tracker LLM (EXPERIMENT_LOOP.md step 0)
    sysd = e.get("system") or {}
    r["system"] = json.dumps(
        [{"k": k, "label": SYSTEM_LABELS[k], "text": sysd[k]} for k in SYSTEM_LABELS if sysd.get(k)]
    )
    r["decision_why"] = m.get("decision_why", "")
    r["cfg_base"] = json.dumps(_cfg_diff(BASELINE, r["id"]))
    r["cfg_parent"] = json.dumps(_cfg_diff(m.get("parent") or "", r["id"]))
    r["notes_base"] = json.dumps(e.get("notes_base") or [])  # LLM-written by the tracker (EXPERIMENT_LOOP.md step 0)
    r["notes_parent"] = json.dumps(e.get("notes_parent") or [])
    card = json.loads((ledger.ROOT / r["id"] / "scorecard.json").read_text())
    vp: dict[str, Any] = next(iter(card.get("vs_parent", {}).values()), {}) or {}
    labels = dict(RATIOS) | {"over5": "Queries over 5 s (change)", "requests": "S3 requests", "gb_read": "GB read",
                             "p95_time": "p95 time", "peak_gb": "Peak memory"}  # fmt: skip
    r["vs_parent"] = json.dumps([{"k": k, "label": labels.get(k, k), **x} for k, x in vp.get("metrics", {}).items()])
    ratios = []
    for k, label in RATIOS:
        x = r.get(k) if k.startswith("time_") else (r.get(k) / b[k] if b and r.get(k) and b.get(k) else None)
        if x is not None:
            ratios.append({"k": k, "label": label, "ratio": round(x, 3)})
    r["ratios"] = json.dumps(ratios)


def _arm(eid: str) -> dict[str, Any]:
    p = ledger.ROOT / eid / "experiment.json"
    m = json.loads(p.read_text()) if p.exists() else {}
    a: dict[str, Any] = next(iter(m.get("arms", {}).values()), {})
    return {"reader": a.get("reader"), "root": a.get("root"), **(a.get("settings") or {})}


def _cfg_diff(old: str, new: str) -> list[dict[str, Any]]:
    """Settings that differ between two experiments' suite specs (reader, store root and reader settings)."""
    if not old or old == new:
        return []
    a, b = _arm(old), _arm(new)
    return [{"k": k, "old": a.get(k), "new": b.get(k)} for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)]


def _why(r: dict[str, Any], b: dict[str, Any] | None) -> str:
    """Plain-language reason, against the baseline."""
    if b is None or r["id"] == BASELINE:
        return "the baseline (indexed store)"
    bits = [
        f"{1 / r['time_all']:.1f}x faster overall (scan {1 / r['time_scan']:.1f}x, look-up {1 / r['time_lookup']:.1f}x)"
    ]
    if r["store"] < 0.99:
        bits.append(f"{1 - r['store']:.0%} smaller store")
    if r["over5"] is not None and b["over5"] is not None and r["over5"] < b["over5"]:
        bits.append(f"{b['over5']:.0f} -> {r['over5']:.0f} queries over 5 s")
    if r["p95_s"] and b["p95_s"]:
        bits.append(f"p95 {b['p95_s']:.2f} -> {r['p95_s']:.2f} s")
    if r["requests"] and b["requests"]:
        bits.append(f"{r['requests'] / b['requests']:.2f}x the S3 requests")
    if r["peak_gb"] and b["peak_gb"] and r["peak_gb"] < b["peak_gb"]:
        bits.append(f"peak {b['peak_gb']:.1f} -> {r['peak_gb']:.1f} GB")
    return "; ".join(bits)


def patterns() -> list[dict[str, Any]]:
    """One row per experiment tagged with the lever it pulled (queue ``lever``/``finding``): its outcome and its
    paired ratios against its parent (time, scans, look-ups, requests, GB read) from its scorecard, if it has one."""
    out = []
    for e in ledger.queue():
        if not e.get("lever"):
            continue
        p = ledger.ROOT / e["id"] / "scorecard.json"
        vp: dict[str, Any] = {}
        st = None
        if p.exists():
            card = json.loads(p.read_text())
            first: dict[str, Any] = next(iter(card.get("vs_parent", {}).values()), {}) or {}
            vp = first.get("metrics", {})
            m = json.loads((ledger.ROOT / e["id"] / "experiment.json").read_text())
            outcome = m.get("decision") or e.get("decision") or ""
            st = next(iter(card["arms"].values())).get("store_gb")
        else:
            outcome = "pilot no-go" if e.get("status") == "dropped" else e.get("status", "")
        row = {"key": e["id"], "id": e["id"], "title": e.get("title", ""), "lever": e["lever"],
               "finding": e.get("finding", ""), "outcome": outcome, "parent": e.get("parent") or "",
               "store_gb": st}  # fmt: skip
        for k in ("time_all", "time_scan", "time_lookup", "requests", "gb_read"):
            row[k] = (vp.get(k) or {}).get("value")
        out.append(row)
    return out


def _geo_ratio(a: str, b: str) -> float | None:
    """Geometric mean over shared queries of b's median time / a's (first-run timing, ``ledger.secs``)."""
    import math

    pa, pb = (ledger.per_query(ledger.effective_rows(ledger.load(x), ledger.load(x).primary())) for x in (a, b))
    rs = [pb[q]["s"] / pa[q]["s"] for q in pa if q in pb and 0 < pa[q]["s"] < math.inf and 0 < pb[q]["s"] < math.inf]
    return round(math.exp(sum(map(math.log, rs)) / len(rs)), 3) if rs else None


BASELINES = {"s3-v4": "X0001", "s3-v5": "X0033", "s3-v6": "X0038"}  # the indexed-store baseline on each instrument


def overview(root: Path) -> dict[str, list[dict[str, Any]]]:
    """The steering page: goal (baseline / best / target), what worked (levers), directions, decisions for the user
    (curated in overview_notes.json from the evidence) and one scorecard row per scored experiment."""
    notes = json.loads((root / "overview_notes.json").read_text())
    replay = {r["id"]: r for r in json.loads((root / "replay_first_run.json").read_text())}
    q = {e["id"]: e for e in ledger.queue()}
    cards: dict[str, dict[str, Any]] = {}
    for d in sorted(root.iterdir()):
        if d.name.startswith("X") and (d / "scorecard.json").exists():
            c = json.loads((d / "scorecard.json").read_text())
            cards[d.name] = next(iter(c["arms"].values())) | {"instrument": c.get("instrument", "s3-v4")}
    rows = []
    for eid, c in cards.items():
        e, inst = q.get(eid, {}), c["instrument"]
        base = BASELINES.get(inst)
        done = bool(base and base in cards and cards[base]["right"] == cards[base]["queries"])
        rows.append({"key": eid, "id": eid, "instrument": inst,
                     "decision": replay.get(eid, {}).get("decision") or e.get("decision") or "",
                     "what": e.get("summary") or e.get("title", ""), "arch": e.get("lever", ""),
                     "time_vs_base": (_geo_ratio(base, eid) if base and done and base != eid
                                      else 1.0 if base == eid else None),
                     "over5": c.get("over5_median"), "lookup_s": c.get("lookup_median_s"),
                     "startup_s": c.get("startup_s"), "warmup_s": c.get("warmup_s"),
                     "median_s": c.get("median_s"), "p95_s": c.get("p95_s"), "gb_read": c.get("gb_read_total"),
                     "requests": c.get("requests_total"), "store_gb": c.get("store_gb"), "peak_gb": c.get("peak_gb"),
                     "right": f"{c['right']}/{c['queries']}"})  # fmt: skip
    best = ledger.best() or [r["id"] for r in replay.values() if r["decision"] == "KEEP"][-1]
    base = BASELINES.get(cards[best]["instrument"], "X0001")
    b, x = cards[base], cards[best]

    def g(k: str, label: str, target: str) -> dict[str, Any]:
        return {"key": k, "metric": label, "baseline": b.get(k), "best": x.get(k), "target": target}

    goal = [{"key": "time", "metric": "Per-query time vs baseline (geometric mean)", "baseline": 1.0,
             "best": _geo_ratio(base, best), "target": "lower"},
            g("over5_median", "Queries over 5 s (of 587)", "0"), g("p95_s", "p95 query time (s)", "under 5"),
            g("lookup_median_s", "Look-up median (s)", "lower"), g("startup_s", "Process start (s)", "under 1"),
            g("warmup_s", "Warm-up per process (s, untimed; s3-v6)", "n/a"),
            g("store_gb", "Store (GB)", "lower"), g("peak_gb", "Peak memory (GB, of 32)", "under 32")]  # fmt: skip
    for r in goal:
        r |= {"best_id": best, "baseline_id": base, "instrument": cards[best]["instrument"]}
    for i, r in enumerate(notes["levers"]):
        r["key"] = f"l{i}"
    for i, r in enumerate(notes["directions"]):
        r["key"] = f"d{i}"
    for i, r in enumerate(notes["decide"]):
        r["key"] = f"q{i}"
    return {
        "goal": goal,
        "levers": notes["levers"],
        "directions": notes["directions"],
        "decide": notes["decide"],
        "scorecard": rows,
    }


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
    lead = leaders()
    rows_l = [{**r, "key": f"top/{r['id']}", "list": "top"} for r in lead["top"]] + [
        {**r, "key": f"pareto/{r['id']}", "list": "pareto"} for r in lead["pareto"]] + [
        {**r, "key": f"all/{r['id']}", "list": "all"} for r in lead["all"]]  # fmt: skip
    (path.parent / "leaders.json").write_text(json.dumps({"generated": at, "rows": rows_l}, indent=1))
    (path.parent / "patterns.json").write_text(json.dumps({"generated": at, "rows": patterns()}, indent=1))
    if (path.parent / "overview_notes.json").exists() and (path.parent / "replay_first_run.json").exists():
        for k, v in overview(path.parent).items():
            (path.parent / f"ov_{k}.json").write_text(json.dumps({"generated": at, "rows": v}, indent=1))
    return path
