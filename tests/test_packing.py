"""Packing layouts (plan E9): framing round trip, block cuts, and a tiny shard packed in every layout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

from trace_db.bench import packing  # noqa: E402

pytestmark = pytest.mark.engines


@pytest.mark.parametrize("row_major", [True, False])
def test_frame_round_trip(row_major: bool) -> None:
    a = pa.array(["x", None, "", 'é\n"q"'], pa.large_string())
    b = pa.array([b"\x00\x01", b"", None, b"zz"], pa.large_binary())
    c = packing.fixed(np.array([1, -1, 7, 2**31 - 1], np.int32))
    got = packing.unframe(packing.frame([a, b, c], row_major))
    assert got[0].equals(a.cast(pa.large_binary()))
    assert got[1].equals(b)
    assert got[2].equals(c)
    assert np.frombuffer(b"".join(got[2].to_pylist()), "<i4").tolist() == [1, -1, 7, 2**31 - 1]


def test_cuts() -> None:
    sizes = np.array([3, 3, 3, 10, 1, 1])
    assert packing.cuts(sizes, 5) == [(0, 2), (2, 4), (4, 6)]
    assert packing.cuts(sizes, 100) == [(0, 6)]
    assert packing.cuts(np.array([], np.int64), 5) == []


def _shard(d: Path) -> None:
    d.mkdir(parents=True)
    texts = ["sys prompt " * 50, '{"role": "user", "content": "hi"}', "tool says ok", "other source text"]
    pq.write_table(pa.table({"text": pa.array(range(len(texts)), pa.int32()), "t": pa.array(texts, pa.large_string())}),
                   d / "texts.parquet")  # fmt: skip
    n = 6
    ids = {c: pa.array([None] * n, pa.int32()) for c in packing.TEXT_IDS}
    ids["gen_ai_system_instructions_id"] = pa.array([0, 0, None, 0, None, None], pa.int32())
    ids["gen_ai_input_messages_id"] = pa.array([1, 1, None, 1, None, None], pa.int32())
    ids["gen_ai_tool_call_result_id"] = pa.array([None, None, 2, None, 2, 3], pa.int32())
    t = pa.table({
        "trace_id": ["t1", "t1", "t1", "t2", "t2", "u1"],
        "name": ["chat", "chat", "tool", "chat", "tool", "tool"],
        "gen_ai_operation_name": ["chat", "chat", "execute_tool", "chat", "execute_tool", None],
        "start_time": pa.array([1, 2, 3, 4, 5, 6], pa.timestamp("ns")),
        "attributes": pa.array([[("k", "v")], [], None, [("a", "1"), ("b", None)], [], []], pa.map_(pa.string(), pa.string())),
        "step": pa.array([0, 1, 2, 0, 1, 0], pa.int64()),
        "source": ["s1", "s1", "s1", "s1", "s1", "s/2"],
        **ids,
    })  # fmt: skip
    pq.write_table(t, d / "steps.parquet")


def test_pack_shard_every_layout(tmp_path: Path) -> None:
    _shard(tmp_path / "00001")
    out = {}
    for lay in packing.LAYOUTS:
        r = packing.pack_shard({"dir": str(tmp_path / "00001"), "layout": lay, "tmp": str(tmp_path),
                                "out": str(tmp_path / "packs"), "blocks": (1 << 20,)})  # fmt: skip
        assert set(r["sources"]) == {"s1", "s/2"}
        for v in r["sources"].values():
            assert v["restored"] and v["json_ok"]
        out[lay] = r
    # every layout carries the same texts; messages once stores the repeated prompt once
    s1 = {lay: out[lay]["sources"]["s1"] for lay in packing.LAYOUTS}
    assert s1["a"]["given_raw"] == s1["c"]["given_raw"] == 3 * len("sys prompt " * 50) + 3 * 33 + 2 * 12
    assert s1["c"]["blocks"]["1MB"]["texts_raw"] == len("sys prompt " * 50) + 33 + 12
    assert s1["c"]["blocks"]["1MB"]["payload"] < s1["a"]["blocks"]["1MB"]["payload"]
    assert (tmp_path / "packs" / "a-1MB" / "00001" / "s__2.zst").exists()
    agg = packing.totals([out["a"]])
    assert agg["ALL|a|1MB"]["rows"] == 6
