from pathlib import Path

import pytest

pq = pytest.importorskip("pyarrow.parquet")
import pyarrow as pa  # noqa: E402

from trace_db.bench import recompress  # noqa: E402


def _store(root: Path) -> None:
    d = root / "batches/00000/shards/00000"
    d.mkdir(parents=True)
    (root / "catalog.json").write_text('{"batches": [{"dir": "batches/00000", "shards": [0]}]}')
    schema = pa.schema([("text", pa.int32()), ("t", pa.large_string())])
    with pq.ParquetWriter(d / "strings.parquet", schema, compression="zstd", use_dictionary=False) as w:
        for g in range(3):
            w.write_table(pa.table({"text": list(range(g * 50, g * 50 + 50)),
                                    "t": [f"row {i} " * 20 for i in range(50)]}, schema=schema))  # fmt: skip


@pytest.mark.engines
def test_recompress_keeps_row_groups(tmp_path: Path) -> None:
    src, out = tmp_path / "s", tmp_path / "o"
    _store(src)
    rows = recompress.build(src, out, 15, decode=True, workers=1, link_rest=True)
    assert len(rows) == 1 and rows[0]["row_groups"] == 3 and rows[0]["rows"] == 150
    f = pq.ParquetFile(out / "batches/00000/shards/00000/strings.parquet")
    assert [f.metadata.row_group(i).num_rows for i in range(3)] == [50, 50, 50]
    assert recompress.build(src, out, 15, workers=1)[0]["sha256"] == rows[0]["sha256"]  # resumed, not redone
    assert (out / "catalog.json").exists()
