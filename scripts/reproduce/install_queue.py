"""Put the paper's experiments into the experiment queue (``runs/experiments/queue.json``) so that
``python -m trace_db.bench.suite <ID>`` can run them.

``scripts/reproduce/queue.json`` holds one entry per experiment as it was queued: its store and reader (``spec``),
store size, repetitions, query file, S3 model, and the commit and code-patch digest from its ``setup.json``.
By default each entry is installed standalone: the parent is cleared and the run is marked as a re-measure, so a
suite is scored but never waits for, or is decided against, experiments you did not run. Evaluation runs keep their
reference (``evaluate_against``), so run the reference first (``run_chain.sh`` does). ``--keep-parents`` installs the
entries as recorded, to replay the search in its order.

    python3 scripts/reproduce/install_queue.py [--keep-parents] [--if-missing] [ID ...]    (no IDs: all of them)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def installed(e: dict[str, Any], keep_parents: bool) -> dict[str, Any]:
    out = dict(e)
    if out.get("queries") and not Path(out["queries"]).is_absolute():
        out["queries"] = str(ROOT / out["queries"])
    if not keep_parents and "evaluate_against" not in out:
        out["parent"] = None
        out["remeasure_of"] = out.get("remeasure_of") or out["id"]
    out["status"] = "next"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--keep-parents", action="store_true")
    ap.add_argument("--if-missing", action="store_true", help="leave entries already in the queue as they are")
    a = ap.parse_args()
    entries: list[dict[str, Any]] = json.loads((HERE / "queue.json").read_text())
    known = {e["id"] for e in entries}
    if unknown := set(a.ids) - known:
        raise SystemExit(f"not in scripts/reproduce/queue.json: {sorted(unknown)}")
    chosen = [installed(e, a.keep_parents) for e in entries if not a.ids or e["id"] in a.ids]
    runs = Path(os.environ.get("TRACE_DB_RUNS", ROOT / "runs")) / "experiments"
    runs.mkdir(parents=True, exist_ok=True)
    path = runs / "queue.json"
    queue: list[dict[str, Any]] = json.loads(path.read_text()) if path.exists() else []
    if a.if_missing:
        have = {e["id"] for e in queue}
        chosen = [e for e in chosen if e["id"] not in have]
    ids = {e["id"] for e in chosen}
    busy = [e["id"] for e in queue if e["id"] in ids and e.get("status") == "running"]
    if busy:
        raise SystemExit(f"running, not replaced: {busy}")
    queue = [e for e in queue if e["id"] not in ids] + chosen
    path.write_text(json.dumps(sorted(queue, key=lambda e: e["id"]), indent=1))
    print(f"{len(chosen)} entries in {path}")


if __name__ == "__main__":
    main()
