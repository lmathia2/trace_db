import subprocess
import sys

import pytest

import trace_db


def test_version() -> None:
    assert trace_db.__version__


def test_core_has_no_engine_imports() -> None:
    """Importing the core must not pull in engine dependencies (checked in a fresh interpreter)."""
    code = (
        "import sys, trace_db, trace_db.otlp, trace_db.manifests\n"
        "print([m for m in ('lance', 'lancedb', 'duckdb', 'pyarrow') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


@pytest.mark.engines
def test_engines_importable() -> None:
    pytest.importorskip("lancedb")
    pytest.importorskip("duckdb")
