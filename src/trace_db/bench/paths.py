"""Filesystem layout for benchmark data (all under gitignored ``data/`` and ``runs/``)."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("TRACE_DB_ROOT", Path(__file__).resolve().parents[3]))
DATA = ROOT / "data"
RAW_EXGENTIC = DATA / "raw" / "exgentic-traces-v2" / "data" / "train"
RUNS = ROOT / "runs"


def corpus_dir(tier: str) -> Path:
    return DATA / "corpus" / tier


def workload_dir(tier: str) -> Path:
    return DATA / "workload" / tier


def store_dir(tier: str, adapter: str) -> Path:
    return DATA / "stores" / tier / adapter
