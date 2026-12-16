"""Download the four human-labelled sources (TRAIL, Who&When, CodeTraceBench, AgentRx) at their pinned revisions.

They live in ``data/raw/labelled/<owner>__<name>/``, not in ``data/raw/hf/``, so that ``trace-bench pool`` numbers
the ordinary sources the same way with or without them (see ``trace_db.bench.sources.labelled``). Each folder gets a
``.fetched.json`` once every file is verified against the pinned commit's tree; ``trace-bench pool`` only converts
folders that have it.

TRAIL and AgentRx are gated on Hugging Face: accept their terms with your account first and log in
(``hf auth login``) so that ``huggingface_hub.get_token()`` finds a token. TRAIL's terms forbid resharing it outside a
gated or private repository, so keep what this downloads on your machine.

    PYTHONPATH=src .venv/bin/python scripts/reproduce/fetch_labelled.py [--workers 8]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    from trace_db.bench import paths
    from trace_db.bench.sources import labelled
    from trace_db.bench.sources.fetch import fetch_repo

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    root: Path = paths.SHARED / "raw" / "labelled"
    for s in labelled.SOURCES:
        dest = root / s.repo.replace("/", "__")
        done = dest / ".fetched.json"
        if done.exists() and json.loads(done.read_text()).get("revision") == s.revision:
            print("have", s.repo, flush=True)
            continue
        dest.mkdir(parents=True, exist_ok=True)
        print("fetch", s.repo, s.revision, flush=True)
        print("ok", s.repo, fetch_repo(s.repo, s.revision, dest, a.workers), flush=True)


if __name__ == "__main__":
    main()
