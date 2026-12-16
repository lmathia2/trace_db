import http.client
import http.server
import threading
import time
from pathlib import Path

import pytest

from trace_db.bench import ledger, s3local


def test_token_bucket_is_deterministic() -> None:
    c = s3local._Clock()
    waits = [c.take(0.5) for _ in range(3)]
    assert waits[0] == pytest.approx(0.5, abs=0.05)
    assert waits[2] > waits[1] > waits[0]  # bookings queue behind each other


def test_proxy_limits_counts_and_logs(tmp_path: Path) -> None:
    body = b"x" * 400_000

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a: object) -> None:
            pass

    back = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=back.serve_forever, daemon=True).start()
    port = 18950 + back.server_address[1] % 40 * 2
    model = s3local.MODEL | {"first_byte_ms": 10.0, "conn_mb_s": 4.0}  # 400 kB at 4 MB/s: 0.1 s
    t = threading.Thread(target=s3local.serve_proxy, args=(port, model, 2, back.server_address[1]), daemon=True)
    t.start()
    for _ in range(100):
        try:
            s3local.counts(port=port)
            break
        except OSError:
            time.sleep(0.1)
    s3local.counts(reset=True, port=port)
    t0 = time.perf_counter()
    for _ in range(3):
        c = http.client.HTTPConnection("127.0.0.1", port)
        c.request("GET", "/traces/a/strings-0001.parquet")
        assert len(c.getresponse().read()) == len(body)
    took = time.perf_counter() - t0
    n = s3local.counts(port=port, log=True)
    assert took >= 3 * 0.1  # the per-connection limit binds
    assert n["gets"] == 3 and n["bytes_out"] >= 3 * len(body) and n["kinds"]["strings"][0] == 3
    assert n["instrument"] == s3local.INSTRUMENT
    assert len(n["log"]) == 3 and all(r[3] == "strings" and r[2] >= len(body) and r[1] - r[0] >= 90 for r in n["log"])
    back.shutdown()


def test_requests_log_is_appended_as_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import json

    import zstandard

    monkeypatch.setattr(ledger, "ROOT", tmp_path)
    arm = ledger.start("t", "q", {"main": {}}, exp_id="X0009").arm("main")
    arm.requests("Q1", 0, [[0, 40, 100, "strings"]])
    arm.requests("Q2", 0, [[1, 50, 200, "words"]])
    raw = (arm.dir / "requests.jsonl.zst").read_bytes()
    lines = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw), read_across_frames=True).read().splitlines()
    assert [json.loads(x)["qid"] for x in lines] == ["Q1", "Q2"]


def test_tail_delays_are_seeded_lognormal_and_default_is_fixed() -> None:
    head = b"GET /traces/a/strings-0001.parquet HTTP/1.1\r\nHost: x\r\nRange: bytes=0-99\r\n\r\n"
    assert s3local.first_byte_s(s3local.MODEL, head) == 0.030  # no tail: the fixed wait, as before
    m = s3local.override_model({"first_byte_ms": 30, "tail_p99_ms": 250, "tail_seed": 3})
    heads = [f"GET /traces/a/f-{i}.parquet HTTP/1.1\r\nRange: bytes=0-{i}\r\nX-Amz-Date: {i}\r\n\r\n".encode()
             for i in range(20000)]  # fmt: skip
    ds = sorted(s3local.first_byte_s(m, h) for h in heads)
    assert ds == sorted(s3local.first_byte_s(m, h) for h in heads)  # same seed, same delays
    assert ds[len(ds) // 2] == pytest.approx(0.030, rel=0.05)
    assert ds[int(0.99 * len(ds))] == pytest.approx(0.250, rel=0.15)
    other = s3local.override_model({"first_byte_ms": 30, "tail_p99_ms": 250, "tail_seed": 4})
    assert s3local.first_byte_s(other, heads[0]) != s3local.first_byte_s(m, heads[0])


def test_override_tag_and_validation() -> None:
    assert s3local.override_tag({"label": "lat10", "first_byte_ms": 10}) == f"{s3local.INSTRUMENT}/lat10"
    assert s3local.override_tag({"total_mb_s": 1000}) == f"{s3local.INSTRUMENT}/total_mb_s=1000"
    assert s3local.override_model(None) == s3local.MODEL
    with pytest.raises(ValueError):
        s3local.override_model({"bogus": 1})
