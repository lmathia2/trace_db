"""Baseline B1 (parquet_spans): lossless round trip and oracle parity on synthetic traces."""

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("duckdb")
pytest.importorskip("zstandard")

from trace_db.bench import analysis, loadtest, paths, runner, workload  # noqa: E402
from trace_db.bench.adapters.parquet_spans import rows_to_doc, span_rows  # noqa: E402
from trace_db.bench.corpus import write_docs  # noqa: E402
from trace_db.bench.sources.exgentic import row_to_otlp  # noqa: E402
from trace_db.bench.synthetic import make_corpus, make_trace  # noqa: E402
from trace_db.otlp import attrs_index, iter_spans, trace_digest  # noqa: E402

pytestmark = pytest.mark.engines


def test_span_rows_roundtrip_is_lossless() -> None:
    for i in range(6):
        doc = make_trace(i)
        assert trace_digest(rows_to_doc(span_rows(doc))) == trace_digest(doc, already_canonical=True)


def test_unexpected_type_on_promoted_key_is_kept_typed() -> None:
    rows = span_rows(make_trace(0))
    odd = next(r for r in rows if r["name"] == "chat odd")
    assert odd.get("gen_ai_request_model") is None
    assert dict(odd["attributes_typed"])["gen_ai.request.model"] == '{"intValue":"42"}'


def test_exgentic_row_conversion() -> None:
    row = {
        "run_id": "r", "session_id": "s", "benchmark": "appworld", "harness": "h", "success": True, "score": 0.5,
        "models": ["m"], "steps": 3,
        "spans": [{
            "span_id": "a" * 16, "trace_id": "b" * 32, "parent_span_id": None, "name": "invoke_agent",
            "kind": "SPAN_KIND_INTERNAL", "start_time": "2026-04-12T08:27:34.511870+00:00",
            "end_time": "2026-04-12T08:27:35+00:00", "status": {"code": 1, "message": ""},
            "attributes": {"gen_ai.usage.input_tokens": 12, "gen_ai.request.temperature": 0.2, "x": None,
                           "gen_ai.response.finish_reasons": ["stop"]},
            "resource_attributes": {"service.name": "svc", "service.version": None},
            "events": json.dumps([{"name": "gen_ai.evaluation.result", "timestamp": "2026-04-12T08:27:35+00:00",
                                   "attributes": {"gen_ai.evaluation.name": "score", "gen_ai.evaluation.score.value": 1.0}}]),
        }],
    }  # fmt: skip
    doc = row_to_otlp(row)
    ((rattrs, _scope, span),) = list(iter_spans(doc))
    a, r = attrs_index(span["attributes"]), attrs_index(rattrs)
    assert a["gen_ai.usage.input_tokens"] == {"intValue": "12"}
    assert a["gen_ai.response.finish_reasons"] == {"arrayValue": {"values": [{"stringValue": "stop"}]}}
    assert "x" not in a and "service.version" not in r
    assert r["exgentic.row.success"] == {"boolValue": True} and r["service.name"] == {"stringValue": "svc"}
    assert span["startTimeUnixNano"] == "1775982454511870000" and span["kind"] == 1
    assert span["events"][0]["timeUnixNano"] == "1775982455000000000"


def test_end_to_end_scorecard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "DATA", tmp_path / "data")
    monkeypatch.setattr(paths, "SHARED", tmp_path / "shared")
    monkeypatch.setattr(paths, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(loadtest, "LEVELS", (1, 4))
    monkeypatch.setattr(loadtest, "OPS_PER_LEVEL", 40)
    write_docs("t", make_corpus(20), source={"synthetic": True})
    workload.build("t", n=8)
    analysis.analyze("t")
    runner.ingest("parquet_spans", "t")
    out = runner.run("parquet_spans", "t", repeats=2, trials=1, threads=2)
    sc = json.loads((out / "scorecard.json").read_text())
    assert sc["valid"], sc["gates"]
    assert sc["gates"]["determinism"]["status"] == "pass", sc["gates"]["determinism"]
    assert sc["repeats"]["n"] == 2 and (out / "rep-02" / "scorecard.json").exists()
    assert sc["corpus"]["overall"]["runs"] == 20 and sc["token_calibration"]["input"]["calls_total"] > 0
    assert sc["gates"]["fidelity"]["traces"] == 20
    for g in ("parity_under_concurrency", "parity_after_append", "visibility"):
        assert sc["gates"][g]["status"] == "pass", (g, sc["gates"][g])
    assert sc["append"]["files_after"] > sc["append"]["files_before"]
    assert sc["mixed"]["levels"]["4"]["qps"] > 0
    assert all(sc["queries"][c]["read_amplification"]["n"] > 0 for c in ("Q1_trace_open", "Q2_call_input"))
    shape = sc["shape"]["call_input_classes"]
    assert shape["identical"] > 0 and shape["extends"] > 0  # synthetic retries + growing history
    assert sc["dedup"]["message_dedup_global_bytes"] < sc["dedup"]["exact_value_dedup_bytes"]
    expected = json.loads((paths.workload_dir("t") / "expected.json").read_text())
    q5 = [v for k, v in expected.items() if k.startswith("Q5")]
    assert any(v["size"] > 0 for v in q5), "synthetic retry groups should be found"
    assert all(sc["queries"][c]["io"]["bytes_read"]["n"] > 0 for c in sc["queries"])


def test_counting_fs_is_correct_under_threads(tmp_path: Path) -> None:
    """DuckDB shares fsspec handles across threads; counted reads must stay correct."""
    import duckdb
    import pyarrow as pa
    import pyarrow.parquet as pq

    from trace_db.bench.iocount import CountingFS

    f = tmp_path / "x.parquet"
    n = 200_000
    t = pa.table({"i": pa.array(range(n), pa.int64()), "s": pa.array([f"v{i % 977}" * 20 for i in range(n)])})
    pq.write_table(t, f, row_group_size=10_000, compression="zstd")
    sql = "SELECT count(*), sum(i), sum(length(s)) FROM read_parquet('{}')"
    want = duckdb.connect().sql(sql.format(f)).fetchall()
    snaps = []
    for threads in (1, 8, 8):
        fs = CountingFS()
        con = duckdb.connect(config={"threads": threads})
        con.register_filesystem(fs)
        assert con.sql(sql.format(f"counted://{f}")).fetchall() == want
        snaps.append(fs.snapshot()["bytes_read"])
    assert snaps[0] > 0 and len(set(snaps)) == 1


def test_aggregate_medians_and_determinism_gate() -> None:
    def sc(ms: float, bytes_read: int) -> dict[str, Any]:
        return {
            "valid": True,
            "run_id": "r",
            "gates": {"parity": {"status": "pass"}},
            "queries": {"Q1": {"warm_ms": {"p50": ms}, "io": {"bytes_read": {"p50": bytes_read}}}},
        }

    ok = runner.aggregate([sc(1.0, 10), sc(3.0, 10), sc(2.0, 10)])
    assert ok["queries"]["Q1"]["warm_ms"]["p50"] == 2.0
    assert ok["repeats"]["spread"]["queries.Q1.warm_ms.p50"]["min"] == 1.0
    assert ok["gates"]["determinism"]["status"] == "pass" and ok["valid"]
    bad = runner.aggregate([sc(1.0, 10), sc(1.0, 11)])
    assert bad["gates"]["determinism"]["status"] == "fail" and not bad["valid"]
    assert bad["gates"]["determinism"]["varying_deterministic_metrics"] == ["queries.Q1.io.bytes_read.p50"]


def test_accounting_connections_do_not_leak_file_descriptors(tmp_path: Path) -> None:
    import os

    import pyarrow as pa
    import pyarrow.parquet as pq

    from trace_db.bench.adapters.parquet_spans import DuckConn

    f = tmp_path / "x.parquet"
    pq.write_table(pa.table({"trace_id": ["a", "b"]}), f)
    fd_dir = "/dev/fd" if os.path.isdir("/dev/fd") else f"/proc/{os.getpid()}/fd"
    before = len(os.listdir(fd_dir))
    for _ in range(50):
        c = DuckConn([str(f)], "accounting", 1)
        c.con.execute("SELECT count(*) FROM spans").fetchall()
        c.close()
    assert len(os.listdir(fd_dir)) - before < 5
