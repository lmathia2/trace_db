"""Copy the shareable part of every experiment into results/experiments/.

For each runs/experiments/X????/ that has a scorecard, this keeps the experiment
description, the setup manifest (command, commit, versions, hardware), the code
patch on top of that commit, the scorecard, every comparison, and the per-query
rows and job events (process starts, memory) of each arm, zstd-compressed.
Rows hold query ids, timings, request and byte counts and an answer digest,
never query strings or trace text. Request logs stay local. Absolute local paths are rewritten relative to the repo.

    python scripts/export_results.py
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import zstandard

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "experiments"
DST = ROOT / "results" / "experiments"
KEEP = ("experiment.json", "setup.json", "code.patch", "scorecard.json", "scorecard.md")
PATH = re.compile(r"/Users/[^/\"\s]+/src/trace_db(-worktrees/[^/\"\s]+)?")


def _relative(text: str) -> str:
    return PATH.sub(lambda m: "<worktree>" if m.group(1) else "<repo>", text)


def export_one(src: Path) -> bool:
    if not (src / "scorecard.json").exists():
        return False
    dst = DST / src.name
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    names = [n for n in KEEP if (src / n).exists()]
    names += sorted(p.name for p in src.glob("vs_*.json"))
    for name in names:
        text = (src / name).read_text(errors="replace")
        (dst / name).write_text(_relative(text) if name.endswith((".json", ".md")) else text)
    for kind, suffix in (("queries", ""), ("trace", ".trace")):
        for f in sorted(src.glob(f"arms/*/{kind}.jsonl")):
            out = dst / "rows" / f"{f.parent.name}{suffix}.jsonl.zst"
            out.parent.mkdir(exist_ok=True)
            out.write_bytes(zstandard.ZstdCompressor(level=19).compress(f.read_bytes()))
    return True


def main() -> None:
    done = [p.name for p in sorted(SRC.glob("X[0-9]*")) if p.is_dir() and export_one(p)]
    index = []
    for name in done:
        exp = json.loads((DST / name / "experiment.json").read_text())
        setup = json.loads((DST / name / "setup.json").read_text())
        index.append(
            {
                "id": name,
                "title": exp.get("title"),
                "parent": exp.get("parent"),
                "verdict": exp.get("verdict") or exp.get("decision"),
                "commit": setup.get("commit"),
                "tag": name,
            }
        )
    (DST / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    print(f"exported {len(done)} experiments to {DST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
