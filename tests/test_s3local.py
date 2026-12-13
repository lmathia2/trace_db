"""Publishing on S3 needs conditional writes; partial reads must fail rather than return wrong bytes."""

from __future__ import annotations

import io
import os

import pytest

pytest.importorskip("pyarrow")

import pyarrow as pa
import pyarrow.parquet as pq

from trace_db.bench import s3local as s3


def test_a_file_of_which_only_some_ranges_were_fetched() -> None:
    buf = io.BytesIO()
    pq.write_table(pa.table({"x": range(1000)}), buf, row_group_size=100)
    data = buf.getvalue()
    md = pq.read_metadata(io.BytesIO(data))
    col = md.row_group(4).column(0)
    lo = min(x for x in (col.dictionary_page_offset, col.data_page_offset) if x)
    part = s3.Ranges([(lo, data[lo : lo + col.total_compressed_size])])
    f = pq.ParquetFile(pa.PythonFile(part, "r"), metadata=md)
    assert f.read_row_groups([4])["x"].to_pylist() == list(range(400, 500))
    with pytest.raises(OSError, match="not fetched"):
        f.read_row_groups([7])


@pytest.mark.s3
def test_only_one_writer_wins() -> None:
    try:
        s3.request("PUT", f"/{s3.BUCKET}")
    except OSError:
        pytest.skip("the local S3 server is not running")
    place = s3.Place(f"s3://{s3.BUCKET}/test-{os.getpid()}")
    assert place.get("pointer") == (None, "")
    assert place.swap("pointer", b"one", "")
    assert not place.swap("pointer", b"two", "")
    data, tag = place.get("pointer")
    assert data == b"one"
    assert place.swap("pointer", b"two", tag) and not place.swap("pointer", b"three", tag)
    assert place.get("pointer")[0] == b"two"
    assert place.fetch(f"{place.root}/pointer", "1-2") == b"wo"
    s3.request("DELETE", f"{place.root[4:]}/pointer")
