"""Filesystem layout for benchmark data (all under gitignored ``data/`` and ``runs/``).

Experiments run in parallel git worktrees. Expensive, immutable inputs (raw shards,
corpora) are **shared** from the main checkout. Things an experiment may change
(workloads, stores) are **local** to the worktree. All results go to the main
checkout's ``runs/``, tagged with the experiment name, so every scorecard is in one place.

Overrides: ``TRACE_DB_ROOT`` (this checkout), ``TRACE_DB_SHARED_DATA``, ``TRACE_DB_RUNS``,
``TRACE_DB_EXPERIMENT``.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("TRACE_DB_ROOT", Path(__file__).resolve().parents[3]))


def _main_checkout() -> Path:
    try:
        common = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return Path(common).parent
    except (OSError, subprocess.CalledProcessError):
        return ROOT


def _experiment() -> str:
    if name := os.environ.get("TRACE_DB_EXPERIMENT"):
        return name
    try:
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        return branch.removeprefix("exp/").replace("/", "-") or "main"
    except (OSError, subprocess.CalledProcessError):
        return "main"


MAIN = _main_checkout()
EXPERIMENT = _experiment()
SHARED = Path(os.environ.get("TRACE_DB_SHARED_DATA", MAIN / "data"))
DATA = ROOT / "data"  # local to this checkout
RAW_EXGENTIC = SHARED / "raw" / "exgentic-traces-v2" / "data" / "train"
RUNS = Path(os.environ.get("TRACE_DB_RUNS", MAIN / "runs"))


def corpus_dir(tier: str) -> Path:
    return SHARED / "corpus" / tier


def workload_dir(tier: str) -> Path:
    return DATA / "workload" / tier


def store_dir(tier: str, adapter: str) -> Path:
    return DATA / "stores" / tier / adapter
