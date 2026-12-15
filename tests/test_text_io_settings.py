import contextlib
from pathlib import Path
from typing import Any

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from trace_db.bench import suite  # noqa: E402
from trace_db.bench.adapters import parquet_indexed as pi  # noqa: E402
from trace_db.bench.adapters import parquet_unnested as pu  # noqa: E402


class _Con:
    def execute(self, *_a: Any) -> None:
        return None


def test_suite_passes_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, int] = {}

    def init(self: Any, *_a: Any) -> None:
        seen.update(pool=self.POOL, req=self.REQUESTS, memo=self.LONG_MEMO_BYTES)
        self.con = _Con()

    monkeypatch.setattr(pu.UnnestedConn, "__init__", init)
    spec = {"reader": "unnested", "root": "x", "settings": {"pool": 32, "s3_requests": 128, "long_memo_gb": 1}}
    suite._connect(spec, 1)
    assert seen == {"pool": 32, "req": 128, "memo": 1 << 30}
    suite._connect({"reader": "unnested", "root": "x"}, 1)
    assert seen == {"pool": 16, "req": 64, "memo": 0}
    for k, v in (("POOL", 16), ("REQUESTS", 64), ("LONG_MEMO_BYTES", 0)):
        setattr(pi.IndexedConn, k, v)


def test_long_table_read_once_per_call(tmp_path: Path) -> None:
    f = tmp_path / "long.parquet"
    pq.write_table(pa.table({"text": pa.array([1, 2], pa.int32()), "bits": pa.array([b"ab", b"cd"])}), f)
    reads: list[str] = []

    class Place:
        def open(self, p: str) -> Any:
            reads.append(p)
            return contextlib.closing(open(p, "rb"))  # noqa: SIM115

    c = object.__new__(pi.IndexedConn)
    c.place = Place()  # type: ignore[assignment]
    c.path = lambda _n, _s: str(f)  # type: ignore[method-assign]
    c.LONG_MEMO_BYTES = 1 << 20  # type: ignore[misc]
    c.long_memo(True)
    a, b = c._long_table(0), c._long_table(0)
    assert a is b and len(reads) == 1
    c.long_memo(False)
    c._long_table(0)
    assert len(reads) == 2
    c.LONG_MEMO_BYTES = 0  # type: ignore[misc]
    c.long_memo(True)
    c._long_table(0)
    c._long_table(0)
    assert len(reads) == 4
