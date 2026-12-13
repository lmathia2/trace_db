"""Answers computed by streaming the pool must match the Parquet store, for every class."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

from trace_db.bench import pool, pool_bench
from trace_db.bench import workload_pool as wp
from trace_db.bench.adapters import parquet_pool as pp
from trace_db.bench.workload import digest
from trace_db.manifests import Delta, expand_call, input_ids

CUT = "cut \ud835"


def _traj(i: int) -> dict[str, Any]:
    turns = [{"role": "user", "content": f"task {i} {CUT}"}]
    for k in range(4):
        turns += [{"role": "assistant", "content": f"try {k}"},
                  {"role": "tool", "content": "Permission denied" if (i + k) % 3 == 0 else "ok"}]  # fmt: skip
    return {"model": "m1", "messages": [*turns, {"role": "assistant", "content": "done"}]}


def _session(i: int) -> str:
    """A Claude Code log where the first call is answered twice from the same parent (a retry)."""
    sid, t = f"s{i}", "2026-05-0{}T10:00:0{}.000Z"
    u = {"type": "user", "uuid": "u0", "parentUuid": None, "sessionId": sid, "timestamp": t.format(1 + i, 0),
         "message": {"role": "user", "content": "go"}}  # fmt: skip

    def a(n: int, parent: str, block: dict[str, Any], **kw: Any) -> dict[str, Any]:
        return {"type": "assistant", "uuid": f"a{n}", "parentUuid": parent, "sessionId": sid,
                "timestamp": t.format(1 + i, n), "requestId": f"r{n}", **kw,
                "message": {"id": f"m{n}", "role": "assistant", "model": "claude-x", "content": [block],
                            "usage": {"input_tokens": 5 + n, "output_tokens": 2}}}  # fmt: skip

    text = {"type": "text", "text": "hm"}
    res = {"type": "user", "uuid": "u1", "parentUuid": "a2", "sessionId": sid, "timestamp": t.format(1 + i, 3),
           "message": {"role": "user", "content": [
               {"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": "Permission denied"}]}}  # fmt: skip
    use = {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}
    lines = [u, a(1, "u0", text, isApiErrorMessage=True, error="RateLimitError"), a(2, "u0", use), res,
             a(4, "u1", text)]  # fmt: skip
    return "\n".join(json.dumps(x) for x in lines)


@pytest.fixture
def built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "t.jsonl").write_text("\n".join(json.dumps(_traj(i)) for i in range(8)))
    for i in range(3):
        (repo / f"s{i}.jsonl").write_text(_session(i))
    tasks = [{"repo": f"org/{n}", "revision": "r", "dir": str(repo), "id": n,
              "files": [(f, f, (repo / f).stat().st_size) for f in fs]}
             for n, fs in (("traj", ["t.jsonl"]), ("sess", [f"s{i}.jsonl" for i in range(3)]))]  # fmt: skip
    monkeypatch.setattr(pool, "plan", lambda _pool, _only=None: tasks)
    src, store, wdir = tmp_path / "pool", tmp_path / "store", tmp_path / "w"
    assert pool.build(workers=2, pool=src, min_free_gb=0)["converted"] == 11
    assert pp.load(src, store, workers=2, min_free_gb=0, part_bytes=30_000)["failed"] == 0
    wp.build(src, wdir, n=4, workers=2, min_free_gb=0)
    return src, store, wdir


def test_store_matches_the_oracle_on_every_class(built: tuple[Path, Path, Path]) -> None:
    _src, store, wdir = built
    qs = json.loads((wdir / "queries.json").read_text())["queries"]
    assert {q["class"].split("_")[0] for q in qs} >= {f"Q{i}" for i in range(1, 8)}
    by = {q["params"].get("phrase") or q["params"].get("variant"): q["expected"]["size"] for q in qs}
    assert by["Permission denied"] == 2 and by["xyzzy-no-such-phrase"] == 0 and by["by_source"] == 2
    assert any(q["class"] == "Q5_retry_chain" and q["expected"]["size"] for q in qs)  # the retry is found
    for mode in ("warm", "accounting"):
        conn = pp.ParquetPool(store).connect("x", mode, 2, 1.0)  # type: ignore[arg-type]
        bad = [q for q in qs if digest(wp.normalize(q["class"], conn.run(q))) != q["expected"]["digest"]]
        conn.close()
        assert not bad, bad[:3]


def test_benchmark_run_reports_wrong_answers(built: tuple[Path, Path, Path], tmp_path: Path) -> None:
    _src, store, wdir = built

    def bench(name: str) -> dict[str, Any]:
        out = pool_bench.run(store=store, queries=wdir / "queries.json", out_root=tmp_path / name, repeats=2,
                             trials=1, min_free_gb=0, threads=2, memory_gb=1.0)  # fmt: skip
        sc: dict[str, Any] = json.loads((out / "scorecard.json").read_text())
        return sc

    sc = bench("good")
    assert sc["valid"] and sc["gates"]["io_determinism"]["status"] == "pass"
    assert sc["queries"]["Q1_trace_open"]["by"]["session"]["bytes_read"]["p50"] > 0
    for c in ("Q1_trace_open", "Q2_call_input", "Q7_reconstruct"):
        assert sc["queries"][c]["all"]["read_per_answer"]["p50"] > 1 and sc["queries"][c]["all"]["prefetch"]
    (run,) = (tmp_path / "good").iterdir()
    pool_bench.rescore(run, wdir / "queries.json")
    assert json.loads((run / "scorecard.json").read_text())["queries"] == sc["queries"]
    d = json.loads((wdir / "queries.json").read_text())
    d["queries"][0]["expected"]["digest"] = "0" * 64
    (wdir / "queries.json").write_text(json.dumps(d))
    sc = bench("bad")
    assert not sc["valid"] and sc["gates"]["parity"]["wrong"] == 2 * 3 + 1  # every mode, one of them once


def test_layout_sweep_predicts_the_real_store_when_every_file_is_sampled(
    built: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    from trace_db.bench import pool_layout

    _src, store, wdir = built
    grid = [pool_layout.BASE, (1, 0, 1)]
    out = pool_layout.sweep(store, wdir / "queries.json", tmp_path / "out", n_files=99, per=2, grid=grid, workers=1,
                            min_free_gb=0, full_file=20_000, trials=1)  # fmt: skip
    sc = json.loads((out / "scorecard.json").read_text())
    base, other = sc["layouts"]
    assert not base["wrong"] and not other["wrong"] and not sc["check"]["wrong"] and not sc["routed"]["wrong"]
    assert 0.95 < base["footprint_ratio"] < 1.05
    assert sc["check"]["largest_error_bytes"] < 0.02
    for c, v in sc["check"]["measured"].items():
        assert base["p50"][c]["read_calls"] == pytest.approx(v["read_calls"], rel=0.1)
    assert sc["routed"]["p50"]["Q1_trace_open"]["files_opened"] <= 6  # two files, each opened up to three times
    assert sc["chosen"] in {x["layout"] for x in sc["layouts"]}
    full = pool_layout.build((1, 0, 1), store, workers=1, min_free_gb=0)
    assert pool_bench._fidelity(full)["status"] == "pass"
    assert pool_layout.build((1, 0, 1), store, workers=1, min_free_gb=0) == full  # nothing left to do


def test_layout_rule_respects_its_guardrails() -> None:
    from trace_db.bench import pool_layout as pl

    def row(layout: str, size: float, nbytes: int, calls: int, wrong: list[str]) -> dict[str, Any]:
        return {"layout": layout, "footprint_ratio": size, "bytes_geomean": nbytes, "calls_geomean": calls,
                "wrong": wrong}  # fmt: skip

    base = row(pl.name(pl.BASE), 1.0, 100, 100, [])
    rows = [base, row("a", 1.3, 1, 100, []), row("b", 1.0, 2, 111, []), row("c", 1.0, 3, 100, ["q"]),
            row("d", 1.2, 90, 110, [])]  # fmt: skip
    best = pl.choose(rows)
    assert best and best["layout"] == "d"


def test_serving_checks_answers_and_leaves_the_store_alone(built: tuple[Path, Path, Path], tmp_path: Path) -> None:
    from trace_db.bench import pool_serving

    src, store, wdir = built
    before = {p: p.stat().st_size for p in store.rglob("*") if p.is_file()}
    out = pool_serving.run(store, src, wdir / "queries.json", tmp_path / "out", ops=20, scan_ops=20, levels=(1, 2),
                           min_free_gb=0, memory_gb=1.0, threads=(2,), lead_s=0.2)  # fmt: skip
    sc = json.loads((out / "scorecard.json").read_text())
    levels = [*sc["lookups"][0]["levels"], *sc["with_scans"]["levels"]]
    assert [x["workers"] for x in levels] == [1, 2, 1] and not any(x["wrong"] for x in levels)
    assert {k: v["n"] for k, v in levels[2]["by_class"].items()} == {
        "Q1_trace_open": 14, "Q3_filter": 3, "Q4_text_search": 2, "Q6_cohort": 1}  # fmt: skip
    ap = sc["append"]
    assert ap["runs"] == 11 and len(ap["batches"]) == 2 and ap["not_visible"] == 0
    assert not ap["appended_wrong"] and not ap["point_queries"]["wrong"]
    assert ap["files_after"] == ap["files_before"] + sum(b["files"] for b in ap["batches"])
    assert ap["open_after"]["files_opened"] > ap["open_before"]["files_opened"]
    assert {p: p.stat().st_size for p in store.rglob("*") if p.is_file()} == before


def test_summary_uses_the_middle_of_unlike_queries_and_reports_io_spread() -> None:
    def q(i: int) -> dict[str, Any]:
        return {"qid": f"q{i}", "class": "Q8_exact", "params": {"variant": "v"}, "stratum": None,
                "expected": {"result_bytes": 1, "size": 1}}  # fmt: skip

    def rep(n: int) -> dict[str, Any]:
        io = {"mode": "accounting", "read_calls": 1, "files_opened": 1}
        return {"samples": [{"qid": f"q{i}", "mode": "warm", "ms": ms} for i, ms in enumerate((10.0, 100.0))]
                + [{"qid": f"q{i}", "bytes_read": n, **io} for i in range(2)]}  # fmt: skip

    report, varying = pool_bench.summarize([q(0), q(1)], [rep(100), rep(110)])
    s = report["Q8_exact"]["all"]
    assert s["warm_ms"]["rep_min"] <= s["warm_ms"]["p50"] == 55.0 <= s["warm_ms"]["rep_max"]
    assert s["bytes_read"]["p50"] == 105 and s["io_spread"]["max"] == 0.1 and varying == ["q0", "q1"]


def test_build_resumes_and_is_deterministic(built: tuple[Path, Path, Path]) -> None:
    src, _store, wdir = built
    before = (wdir / "queries.json").read_bytes()
    part = wdir / "parts" / "traj.json"
    part.unlink()
    wp.build(src, wdir, n=4, workers=2, min_free_gb=0)
    assert part.exists() and (wdir / "queries.json").read_bytes() == before


def test_manifest_helpers_agree_with_plain_expansion() -> None:
    rng = random.Random(0)
    for _ in range(200):
        deltas: dict[str, Delta] = {}
        full: dict[str, list[str]] = {"": []}
        for c in range(12):
            base = rng.choice(list(full))
            keep = rng.randint(0, len(full[base]))
            add = [rng.choice("xy") for _ in range(rng.randint(0, 3))]
            deltas[f"c{c}"] = (base, keep, add)
            full[f"c{c}"] = full[base][:keep] + add
        ids = input_ids(deltas)
        for a in deltas:
            assert expand_call(deltas, a) == full[a]
            assert (ids[a] == 0) == (not full[a])
            assert all((ids[a] == ids[b]) == (full[a] == full[b]) for b in deltas)
