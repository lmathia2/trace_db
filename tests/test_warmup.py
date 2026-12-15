"""Instrument s3-v6 (service mode): a deterministic warm-up set, disjoint from the scored queries, run untimed first."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyarrow")

import pyarrow as pa
import pyarrow.parquet as pq

from trace_db.bench import ledger, s3local, suite, warmup


def _workload(d: Path) -> Path:
    (d / "parts").mkdir(parents=True)
    for k in range(3):
        n = 80
        pq.write_table(pa.table({
            "start": [1_775_000_000 * 10**9 + i for i in range(n)],
            "trace_id": [f"t{k}{i % 9}" for i in range(n)], "span_id": [f"s{k}-{i}" for i in range(n)],
            "op": ["chat" if i % 2 else "execute_tool" for i in range(n)], "model": ["m"] * n,
            "tool": ["Bash"] * n, "status": [2 if i % 4 == 0 else 1 for i in range(n)],
            "source": [f"src{i % 3}" for i in range(n)]}), d / "parts" / f"{k}.parquet")  # fmt: skip
    scored = [{"qid": "Q1-000", "class": "Q1_trace_open", "params": {"trace_id": "t00"}},
              {"qid": "Q4-000", "class": "Q4_text_search", "params": {"phrase": "KeyError"}},
              {"qid": "Q6-000", "class": "Q6_cohort", "params": {"variant": "by_source"}},
              {"qid": "Q3-000", "class": "Q3_filter", "params": {"model": "m", "status": 2, "tool": None, "source": None,
                                                                 "t0": 10**18, "t1": 10**18 + 86_400 * 10**9, "op": "chat"}},
              {"qid": "Q3-001", "class": "Q3_filter", "params": {"model": "m", "status": None, "tool": None,
                                                                 "source": "a", "t0": None, "t1": None, "op": "chat"}},
              {"qid": "Q3-002", "class": "Q3_filter", "params": {"model": "n", "status": None, "tool": None,
                                                                 "source": "b", "t0": None, "t1": None, "op": "chat"}}]  # fmt: skip
    (d / "queries.json").write_text(json.dumps({"queries": scored}))
    return d / "queries.json"


def test_warmup_is_deterministic_and_disjoint(tmp_path: Path) -> None:
    scored_path = _workload(tmp_path)
    scored = json.loads(scored_path.read_text())["queries"]
    a = warmup.build(tmp_path / "a.json", scored_path)
    b = warmup.build(tmp_path / "b.json", scored_path)
    assert warmup.sha256(a) == warmup.sha256(b)
    qs = warmup.load(a)
    keys = {warmup._key(q) for q in scored}
    assert qs and all(warmup._key(q) not in keys for q in qs)
    assert len({q["qid"] for q in qs}) == len(qs) and not {q["qid"] for q in qs} & {q["qid"] for q in scored}
    assert not any(q["class"] == "Q6_cohort" for q in qs)  # no parameters to vary
    per: dict[Any, int] = {}
    for q in qs:
        k = (q["class"], q["params"].get("variant"))
        per[k] = per.get(k, 0) + 1
    assert max(per.values()) <= warmup.PER_CLASS and {"Q1_trace_open", "Q3_filter", "Q14_chain"} <= {c for c, _ in per}
    assert all("expected" not in q for q in qs)


def test_pick_skips_scored_and_spreads_strata() -> None:
    cands = [{"class": "Q1_trace_open", "params": {"trace_id": t}, "stratum": s}
             for t, s in (("a", "x"), ("b", "x"), ("c", "y"), ("d", "z"))]  # fmt: skip
    got = warmup.pick(cands, [{"class": "Q1_trace_open", "params": {"trace_id": "c"}}], per=2)
    assert [q["params"]["trace_id"] for q in got] == ["a", "d"]


class _Arm:
    def __init__(self) -> None:
        self.log: list[tuple[str, dict[str, Any]]] = []

    def event(self, kind: str, **info: Any) -> None:
        self.log.append((kind, info))


def test_warm_runs_the_whole_set_before_timed_queries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "w.json"
    qs = [{"qid": f"W1-{i:03d}", "class": "Q1_trace_open", "params": {"trace_id": str(i)}} for i in range(3)]
    f.write_text(json.dumps({"queries": qs}))
    monkeypatch.setattr(warmup, "PATH", f)
    monkeypatch.setattr(warmup, "load", lambda path=f: list(json.loads(path.read_text())["queries"]))
    order: list[str] = []
    resets: list[bool] = []

    class Conn:
        def run(self, q: dict[str, Any]) -> None:
            order.append(q["qid"])
            if q["qid"] == "W1-001":
                raise RuntimeError("an error in warm-up is not a result")

    def counts(reset: bool = False, port: int = 0, **kw: Any) -> dict[str, Any]:
        resets.append(reset)
        order.append("reset")
        return {}

    monkeypatch.setattr(s3local, "counts", counts)
    arm = _Arm()
    suite._warm(Conn(), arm, 8400, 1, "Q1-000")  # type: ignore[arg-type]
    assert order == ["W1-000", "W1-001", "W1-002", "reset"] and resets == [True]
    ((kind, info),) = arm.log
    assert kind == "warmup" and info["queries"] == 3 and info["errors"] == 1 and info["warmup_s"] >= 0


def test_scorecard_reports_median_warmup_s() -> None:
    ev = [{"kind": "warmup", "warmup_s": s} for s in (10.0, 30.0, 20.0)] + [{"kind": "job", "peak_gb": 1.0}]
    row = {"qid": "Q1-0", "class": "Q1_trace_open", "rep": 0, "s": 1.0, "s_first": 1.0, "right": True,
           "error": None, "requests": 1, "mb": 1.0}  # fmt: skip
    assert ledger._arm_card([row], ev)["warmup_s"] == 20.0
    assert ledger._arm_card([row], [])["warmup_s"] is None


def test_instruments() -> None:
    assert s3local.INSTRUMENT == "s3-v5" and warmup.INSTRUMENTS == ("s3-v6",)  # s3-v6 is opt-in (TRACE_DB_INSTRUMENT)
