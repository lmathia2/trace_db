"""The text I/O pipeline (``textio``), the footer sidecar (``footers``) and the blocked candidates: spans, byte
budget, and the same answers as the oracle on a small built store."""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from trace_db.bench import footers, kernel, textio  # noqa: E402
from trace_db.bench.adapters.parquet_unnested import member  # noqa: E402


def _file(path: Path, groups: int = 6, rows: int = 50) -> Any:
    t = pa.table({"text": pa.array(range(groups * rows), pa.int32()),
                  "t": pa.array([f"row {i} " + "x" * 400 for i in range(groups * rows)])})  # fmt: skip
    pq.write_table(t, path, row_group_size=rows, compression="zstd")
    return pq.read_metadata(path)


def test_spans_merge_neighbours_within_the_gap_and_cap(tmp_path: Path) -> None:
    md = _file(tmp_path / "a.parquet", groups=8)
    one = textio.spans_of(md, [0, 1, 2, 3, 4, 5, 6, 7])
    assert len(one) == 1 and one[0][2] == list(range(8))
    assert len(textio.spans_of(md, list(range(8)), cap=1)) == 8  # a span holds at least one group
    apart = textio.spans_of(md, [0, 7], gap=1)
    assert [s[2] for s in apart] == [[0], [7]]
    lo, hi, _ = one[0]
    assert lo < hi <= (tmp_path / "a.parquet").stat().st_size


def test_budget_blocks_until_given_and_lets_a_large_request_through() -> None:
    b = textio.Budget(10)
    b.take(8)
    got: list[int] = []

    def later() -> None:
        b.take(5)
        got.append(1)

    th = threading.Thread(target=later)
    th.start()
    th.join(0.2)
    assert th.is_alive() and not got
    b.give(8)
    th.join(2)
    assert got == [1]
    b.give(5)
    b.take(100)  # alone, bigger than the whole budget
    assert b.used == 100


@pytest.mark.parametrize("unit", [1, 8])
def test_scan_reads_wanted_groups_only_and_matches_a_plain_read(tmp_path: Path, unit: int) -> None:
    files = {i: tmp_path / f"{i}.parquet" for i in range(5)}
    mds = {i: _file(f, groups=7) for i, f in files.items()}
    want = {0: [0, 1, 2], 1: [3], 2: [0, 6], 3: list(range(7)), 4: []}
    fetched: list[tuple[int, int]] = []
    inner = textio.fetcher(None)  # type: ignore[arg-type]  # local files need no place

    def fetch(path: str, lo: int, hi: int) -> bytes:
        fetched.append((lo, hi))
        return inner(path, lo, hi)

    with ThreadPoolExecutor(8) as io, ThreadPoolExecutor(4) as cpu:
        got = textio.scan(
            list(files), lambda i: str(files[i]), lambda i: textio.Plan(mds[i], want[i]),
            lambda i, t: (i, t.column("text").to_pylist()), fetch, io, cpu, budget=1 << 12, unit=unit, gap=0,
        )  # fmt: skip
    by: dict[int, list[int]] = {}
    for i, ids in got:
        by.setdefault(i, []).extend(ids)
    for i, groups in want.items():
        expect = sorted(x for g in groups for x in range(g * 50, g * 50 + 50))
        assert sorted(by.get(i, [])) == expect
    assert all(hi > lo for lo, hi in fetched)


def test_scan_reports_a_failed_fetch(tmp_path: Path) -> None:
    md = _file(tmp_path / "a.parquet")

    def fetch(_p: str, _lo: int, _hi: int) -> bytes:
        raise OSError("Timeout was reached")

    with ThreadPoolExecutor(2) as io, ThreadPoolExecutor(2) as cpu, pytest.raises(textio.Failed, match="Timeout"):
        textio.scan([0], lambda _i: str(tmp_path / "a.parquet"), lambda _i: textio.Plan(md, [0, 1]),
                    lambda _i, t: t.num_rows, fetch, io, cpu)  # fmt: skip


def test_member_is_isin_for_a_sorted_list() -> None:
    b = np.array([2, 5, 9], np.int64)
    a = np.array([1, 2, 5, 6, 9, 10], np.int64)
    assert member(a, b).tolist() == [False, True, True, False, True, False]
    assert member(a, np.empty(0, np.int64)).tolist() == [False] * 6


def test_footer_sidecar_roundtrip(tmp_path: Path) -> None:
    store = tmp_path / "store"
    batch = store / "batches/00000"
    for s in (0, 3):
        d = batch / "shards" / f"{s:05d}"
        d.mkdir(parents=True)
        for k in footers.KINDS:
            _file(d / f"{k}.parquet", groups=3)
    (store / "catalog.json").write_text(json.dumps({"batches": [{"dir": "batches/00000", "shards": [0, 3]}]}))
    out = tmp_path / "out"
    man = footers.build(store, out, max_gb=1)["batches"]["batches/00000"]
    assert man["files"][footers.TABLE]["rows"] == 6
    assert footers.upload(out, str(store)) > 0
    assert (batch / footers.MANIFEST).exists()
    with pytest.raises(RuntimeError):
        footers.upload(out, str(store))  # never replaced
    from trace_db.bench import s3local

    got = footers.load(s3local.Place(store), [{"dir": "batches/00000"}])
    assert got is not None and len(got) == 6
    path = f"{store}/batches/00000/shards/00003/strings.parquet"
    size, tail = got[path]
    assert size == Path(path).stat().st_size
    md = pq.read_metadata(pa.BufferReader(tail))
    assert md.num_row_groups == 3 and md.num_rows == 150
    assert footers.load(s3local.Place(tmp_path / "none"), [{"dir": "batches/00000"}]) is None


# ------------------------------------------------------------------ whole store: the same answers

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")
from tests.test_skip_zones import world  # noqa: E402,F401
from trace_db.bench import errtext  # noqa: E402
from trace_db.bench import workload_pool as wp  # noqa: E402
from trace_db.bench.adapters.parquet_indexed import IndexedConn  # noqa: E402
from trace_db.bench.adapters.parquet_unnested import UnnestedConn  # noqa: E402
from trace_db.bench.workload import digest  # noqa: E402


def _answers(home: Path, qs: list[dict[str, Any]], **flags: Any) -> list[str]:
    old = (UnnestedConn.BLOCKED, UnnestedConn.PIPELINE, IndexedConn.ERRTEXT, UnnestedConn.KERNEL,
           UnnestedConn.OVERLAP, UnnestedConn.LONG_SPLIT)  # fmt: skip
    UnnestedConn.BLOCKED = flags.get("blocked", False)
    UnnestedConn.PIPELINE = flags.get("pipeline", False)
    IndexedConn.ERRTEXT = flags.get("errtext", False)
    UnnestedConn.KERNEL = flags.get("kernel", "arrow")
    UnnestedConn.OVERLAP = flags.get("overlap", False)
    UnnestedConn.LONG_SPLIT = flags.get("split", 0)
    try:
        conn = UnnestedConn(home, "warm", 2, 1.0)
        try:
            return [digest(wp.normalize(q["class"], conn.run(q))) for q in qs]
        finally:
            conn.close()
    finally:
        (UnnestedConn.BLOCKED, UnnestedConn.PIPELINE, IndexedConn.ERRTEXT, UnnestedConn.KERNEL,
         UnnestedConn.OVERLAP, UnnestedConn.LONG_SPLIT) = old  # fmt: skip


@pytest.mark.engines
def test_pipeline_blocked_and_errtext_give_the_oracle_answers(world: dict[str, Any]) -> None:  # noqa: F811
    home, tmp, qs = world["home"], world["tmp"], world["queries"]
    errtext.build(home, tmp / "err", max_gb=2, threads=2, min_free_gb=0)
    footers.build(home, tmp / "foot", max_gb=2)
    for out in ("err", "foot"):  # additive files of the store
        for f in (tmp / out / "batches/00000").iterdir():
            (home / "batches/00000" / f.name).write_bytes(f.read_bytes())
    text = [q for q in qs if q["class"].startswith(("Q4", "Q8", "Q10", "Q13", "Q16"))]
    assert any(q["class"] == "Q4_text_search" for q in text)
    want = [q["expected"]["digest"] for q in text]
    assert _answers(home, text) == want
    assert _answers(home, text, blocked=True) == want
    assert _answers(home, text, errtext=True) == want
    assert _answers(home, text, blocked=True, pipeline=True, errtext=True) == want
    assert _answers(home, text, pipeline=True, errtext=True, kernel="polars", overlap=True, split=4096) == want
    conn = UnnestedConn(home, "warm", 2, 1.0)
    assert conn.has_errtext and conn.texts.use_sidecar(conn.batches)
    conn.close()


def test_scan_finish_runs_once_per_item_with_its_results(tmp_path: Path) -> None:
    files = {i: tmp_path / f"{i}.parquet" for i in range(4)}
    mds = {i: _file(f, groups=5) for i, f in files.items()}
    want = {0: [0, 1, 2, 3, 4], 1: [2], 2: [], 3: [0, 4]}
    seen: list[int] = []

    def finish(i: int, parts: list[Any]) -> Any:
        seen.append(i)
        return (i, sorted(x for _i, ids in parts for x in ids)) if parts else None

    with ThreadPoolExecutor(8) as io, ThreadPoolExecutor(4) as cpu:
        got = textio.scan(
            list(files), lambda i: str(files[i]), lambda i: textio.Plan(mds[i], want[i]),
            lambda i, t: (i, t.column("text").to_pylist()), textio.fetcher(None),  # type: ignore[arg-type]
            io, cpu, finish=finish, unit=2, gap=0,
        )  # fmt: skip
    assert sorted(seen) == [0, 1, 2, 3]
    by = dict(got)
    assert by[0] == list(range(250)) and by[1] == list(range(100, 150)) and 2 not in by
    assert by[3] == [*range(50), *range(200, 250)]


def test_polars_kernel_gives_arrow_masks() -> None:
    pytest.importorskip("polars")
    rows = ["alpha beta 12", "Gamma_delta", None, "caf\u00e9 \u0663 x", "a1 b2", "", "ABC abc", "tab\there"]
    for kind in (pa.string(), pa.large_string()):
        col = pa.chunked_array([pa.array(rows[:4], kind), pa.array(rows[4:], kind)])
        for phrase in ("beta", "a", "\u00e9", "zzz", "."):
            a = kernel.mask(col, phrase, None, False, "arrow")
            b = kernel.mask(col, phrase, None, False, "polars")
            assert a.to_pylist() == b.to_pylist()
        for rx in (r"\d+", r"\w+_\w+", r"\bb\d", r"[\d]a", r"\s", r"\D\d", r"\Ba", r"(a|b)\d", r"[a-c]{2}", "(?i)abc"):
            for ic in (False, True):
                a = kernel.mask(col, None, rx, ic, "arrow")
                b = kernel.mask(col, None, rx, ic, "polars")
                assert [bool(x) for x in a.to_pylist()] == [bool(x) for x in b.to_pylist()], (rx, ic)


def test_rust_pattern_rewrites_classes_and_declines_the_rest() -> None:
    assert kernel.rust_pattern(r"\d+x") == "[0-9]+x"
    assert kernel.rust_pattern(r"[\w.]") == "[0-9A-Za-z_.]"
    assert kernel.rust_pattern(r"\bx") == r"(?-u:\b)x"
    assert kernel.rust_pattern(r"\D") == "[^0-9]"
    assert kernel.rust_pattern(r"[\D]") is None and kernel.rust_pattern(r"\pL") is None
    assert kernel.rust_pattern("(?i)x") is None and kernel.rust_pattern("[[:alpha:]]") is None
    assert kernel.rust_pattern("a\\") is None  # a lone backslash
    assert kernel.rust_pattern(r"a\.b") == r"a\.b"
