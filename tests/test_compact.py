"""The compact store's pieces: front-coded vocabulary, gap-coded id lists, strings put together from chunks."""

from __future__ import annotations

import bisect
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from trace_db.bench import compact, compact_build  # noqa: E402

pytestmark = pytest.mark.engines


def _vocab(tmp: Path, terms: list[str], part: int = 3) -> compact.FwdVocab:
    path = tmp / "vocab_fwd" / f"{part:03d}.fc"
    path.parent.mkdir(parents=True)
    b = compact_build.Blocks(path, part)
    b.add(terms, part << compact_build.LOCAL_BITS)
    b.flush()
    b.fh.close()
    rows = b.rows
    d = pa.table(
        {k: [r[i] for r in rows] for i, k in enumerate(("part", "off", "clen", "rawlen", "start", "count", "first"))}
    )

    def fetch(p: str, lo: int, hi: int) -> bytes:
        with open(p, "rb") as fh:
            fh.seek(lo)
            return fh.read(hi - lo)

    return compact.FwdVocab(d, str(tmp), fetch, keep=2)


def test_vocabulary_ranks(tmp_path: Path) -> None:
    terms = sorted({f"{a}{b}{c}" for a in "abz09_" for b in "abcdq" for c in ("", "x", "yy", "0")} | {"~long"})
    # more than one block of 1,024 terms
    terms = sorted(set(terms) | {f"w{i:05d}" for i in range(3000)})
    v = _vocab(tmp_path, terms)
    base = 3 << compact_build.LOCAL_BITS
    for w in ["", "a", "ab", "abx", "w00010", "w0001", "w03000", "zzz", "~long", "~", "00", "_"]:
        if not w:
            continue
        i = bisect.bisect_left(terms, w)
        assert v.rank(w) == (base + i if i < len(terms) else compact.NONE)
        lo, hi = v.exact(w)
        assert (hi - lo) == (1 if w in terms else 0)
        a, b = v.prefix(w)
        want = [t for t in terms if t.startswith(w)]
        b = base + len(terms) if b == compact.NONE else b  # no term after the range: open end
        assert b - a == len(want)
        assert a == base + terms.index(want[0]) if want else a == b


def test_gaps_roundtrip() -> None:
    lists = [[5], [0, 1, 2, 9], [], [7, 100000, 2_000_000], [3], [0]]
    off = np.cumsum([0, *map(len, lists)])
    flat = np.array([x for ls in lists for x in ls], np.int32)
    g = compact.gaps_of(off, flat)
    assert g.dtype == np.int32
    assert (compact.ids_of(off, g) == flat).all()
    assert len(compact.ids_of(np.array([0]), np.empty(0, np.int32))) == 0


def test_strings_from_chunks(tmp_path: Path) -> None:
    shared = [b"A" * 700, "é".encode() * 400]  # the second one is cut inside a character by the chunk below
    pool_rows = [shared[0], shared[1][:301], shared[1][301:]]
    cp = tmp_path / "chunks.parquet"
    pq.write_table(pa.table({"b": pa.array(pool_rows, pa.binary())}), cp, row_group_size=compact.CHUNKS_PER_GROUP)
    lit = b"tail"
    t = pa.table(
        {
            "text": pa.array([0, 1, 2], pa.int32()),
            "t": pa.array(["plain", None, None], pa.large_string()),
            "c": pa.array([None, [0, -4], [1, 2]], pa.list_(pa.int32())),
            "lit": pa.array([None, lit, b""], pa.large_binary()),
        }
    )
    pool = compact.Pool(lambda p, g: pq.ParquetFile(p).read_row_groups(g))
    out = compact.expand(t, str(cp), pool)
    assert out.column("text").to_pylist() == [0, 1, 2]
    assert out.column("t").to_pylist() == ["plain", "A" * 700 + "tail", ("é".encode() * 400).decode()]
    plain = pa.table({"text": pa.array([1], pa.int32()), "t": pa.array(["x"], pa.large_string())})
    assert compact.expand(plain, str(cp), pool) is plain


def test_chunks_cover_strings() -> None:
    rng = np.random.RandomState(1)
    data = rng.randint(0, 256, 60_000, dtype=np.uint8)
    off = np.array([0, 500, 30_000, 60_000])
    cs, ce, ci = compact_build._chunks(off, data)
    assert set(ci.tolist()) == {1, 2}  # the string of 500 bytes is not cut
    for i in (1, 2):
        a, b = cs[ci == i], ce[ci == i]
        assert a[0] == off[i] and b[-1] == off[i + 1] and (a[1:] == b[:-1]).all()
        assert ((b - a)[:-1] >= compact_build.CHUNK_MIN).all() and ((b - a) <= compact_build.CHUNK_MAX).all()
