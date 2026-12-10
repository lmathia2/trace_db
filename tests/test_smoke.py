import importlib
import sys

import pytest

import trace_db


def test_version() -> None:
    assert trace_db.__version__


def test_core_has_no_engine_imports() -> None:
    """Importing the core must not pull in engine dependencies."""
    for mod in ("lance", "lancedb", "duckdb", "pyarrow"):
        sys.modules.pop(mod, None)
    importlib.reload(trace_db)
    importlib.import_module("trace_db.otlp")
    for mod in ("lance", "lancedb", "duckdb", "pyarrow"):
        assert mod not in sys.modules, f"core import pulled in {mod}"


@pytest.mark.engines
def test_engines_importable() -> None:
    pytest.importorskip("lancedb")
    pytest.importorskip("duckdb")
