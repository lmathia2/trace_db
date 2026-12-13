"""Small, engine-backed checks of the Lance candidate's own parts; answers are compared in the parity runs."""

from __future__ import annotations

from pathlib import Path

import pytest

lance = pytest.importorskip("lance")
pa = pytest.importorskip("pyarrow")

from trace_db.bench.adapters.lance_indexed import quote, ranges  # noqa: E402
from trace_db.bench.lance_build import VERSION, zstd  # noqa: E402

pytestmark = pytest.mark.engines


def test_ranges() -> None:
    assert ranges([5, 1, 2, 3, 9]) == [(1, 3), (5, 5), (9, 9)]
    assert ranges([]) == []
    assert ranges([1, 2, 4, 20, 22, 90], 3) == [(1, 4), (20, 22), (90, 90)]
    assert ranges([7, 9], 1) == [(7, 9)]


def test_ngram_index_is_exact(tmp_path: Path) -> None:
    """Short, quoted, accented and punctuated phrases find the same texts with the index as without."""
    texts = ["it's a Trace", "İstanbul exit code 1", "a\\b % _ x", "", "line\nbreak", "ab", "Permission denied", None]
    t = pa.table({"tk": pa.array(range(len(texts)), pa.int64()), "t": pa.array(texts, pa.large_string())})
    schema = pa.schema([zstd(f) for f in t.schema])
    ds = lance.write_dataset(t.cast(schema), str(tmp_path / "t.lance"), data_storage_version=VERSION)
    ds.create_scalar_index("t", "NGRAM")
    for phrase in ("'s a", "b", "İst", "\\b %", "_", "e\nb", "denied", "permission", "nowhere"):
        got = ds.scanner(columns=["tk"], filter=f"contains(t, {quote(phrase)})").to_table()["tk"].to_pylist()
        assert sorted(got) == [i for i, x in enumerate(texts) if x is not None and phrase in x], phrase
