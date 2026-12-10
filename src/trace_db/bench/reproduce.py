"""One command from pinned source shards to scorecards: ``trace-bench reproduce --tier T``.

Stages (each checked against ``bench.lock.json``; a mismatch stops the pipeline unless --relock):

1. shards     sha256 of every source shard equals the lock
2. corpus     rebuilt from the shards; corpus digest equals the lock; source fidelity must pass
3. workload   regenerated (seeded); queries/expected digests equal the lock
4. analyze    store-independent analysis (deterministic)
5. sensitivity  B1 layout sweep; picks B1' by the rule in ``sensitivity``
6. run        every requested adapter with N repetitions (fresh ingest each), on a clean commit
7. report     report datasets generated from the scorecards (``trace-bench report``)

The pipeline writes ``runs/<tier>/reproduce/<stamp>_<experiment>/reproduce.json`` listing every
stage, its checks and the run directories it produced.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

from trace_db.bench import analysis, corpus, lock, paths, report, runner, sensitivity, workload


def _stage(log: list[dict[str, Any]], name: str, **info: Any) -> None:
    log.append({"stage": name, "at": datetime.now(UTC).isoformat(), **info})
    print(f"[reproduce] {name}: {json.dumps(info, default=str)[:300]}")


def run(tier: str, *, adapters: list[str], repeats: int | None = None, relock: bool = False,
        require_clean: bool = True) -> None:  # fmt: skip
    if require_clean and runner._git().get("dirty_src", True):
        raise SystemExit("refusing to reproduce with uncommitted src/ changes (use --allow-dirty for a dry run)")
    log: list[dict[str, Any]] = []
    had_lock = tier in lock.load()["tiers"]

    lock.check_shards()
    _stage(log, "shards", status="pass" if lock.load()["shards"] else "unlocked")

    corpus.build(tier)
    sf = corpus.load_manifest(tier)["source_fidelity"]
    if sf["status"] not in ("pass", "not_applicable"):
        raise SystemExit(f"source fidelity failed: {sf}")
    workload.build(tier)
    chk = lock.check(tier)
    _stage(log, "corpus+workload", lock=chk, source_fidelity={k: sf[k] for k in ("status", "rows_exact")
                                                               if k in sf})  # fmt: skip
    if chk["status"] == "fail" and not relock:
        raise SystemExit(f"inputs differ from {lock.LOCK_FILE.name}: {chk['mismatched']} (use --relock to accept)")
    if relock or not had_lock:
        lock.write(tier)
        _stage(log, "lock", written=True)

    analysis.analyze(tier)
    _stage(log, "analyze", schema=analysis.SCHEMA)

    names = list(adapters)
    if "tuned" in names:
        sdir = sensitivity.run(tier)
        chosen = json.loads((sdir / "sensitivity.json").read_text())["chosen"]
        names = [chosen if a == "tuned" else a for a in names]
        _stage(log, "sensitivity", dir=str(sdir), chosen=chosen)

    run_dirs = {}
    for a in dict.fromkeys(names):
        out = runner.run(a, tier, repeats=repeats or runner.REPEATS, require_clean=require_clean)
        sc = json.loads((out / "scorecard.json").read_text())
        run_dirs[a] = str(out)
        _stage(log, "run", adapter=a, dir=str(out), valid=sc["valid"])

    rdir = report.build([run_dirs[a] for a in run_dirs], tier=tier)
    _stage(log, "report", dir=str(rdir))

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_dir = paths.RUNS / tier / "reproduce" / f"{stamp}_{paths.EXPERIMENT}"
    out_dir.mkdir(parents=True)
    (out_dir / "reproduce.json").write_text(json.dumps({"tier": tier, "stages": log, "runs": run_dirs}, indent=1))
    print(f"[reproduce] wrote {out_dir}")
