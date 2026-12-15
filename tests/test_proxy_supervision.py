"""The simulated-S3 proxy outlives the death of its workers: they are restarted and the counts stay exact."""

from __future__ import annotations

import contextlib
import http.client
import http.server
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator

import pytest

from trace_db.bench import ports, s3local

OWNER = "test-proxy-supervision"


class _H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self.send_response(200)
        self.send_header("Content-Length", "1000")
        self.end_headers()
        self.wfile.write(b"x" * 1000)

    do_HEAD = do_GET

    def log_message(self, *a: object) -> None:
        pass


@pytest.fixture()
def backend() -> Iterator[int]:
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield int(srv.server_address[1])
    srv.shutdown()


@pytest.fixture()
def port() -> Iterator[int]:
    p, _ = ports.acquire(OWNER, 9060)
    yield p
    ports.release(p, OWNER)


def _get(port: int, n: int) -> None:
    for _ in range(n):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/b/a/strings-0001.parquet")
        assert len(c.getresponse().read()) == 1000
        c.close()


def _counts_up(port: int) -> bool:  # without a data request (the health check's requests are counted)
    try:
        s3local.counts(port=port)
        return True
    except OSError:
        return False


def _wait(pred: object, secs: float = 30.0) -> None:
    end = time.time() + secs
    while time.time() < end:
        if pred():  # type: ignore[operator]
            return
        time.sleep(0.1)
    raise AssertionError("timed out")


def test_workers_killed_are_restarted_and_counts_stay_exact(backend: int, port: int) -> None:
    foreign = {p.pid for p in mp.active_children()}  # other tests' in-process proxies may have left workers

    def mine() -> list[mp.process.BaseProcess]:
        return [p for p in mp.active_children() if p.pid not in foreign]

    model = s3local.MODEL | {"first_byte_ms": 1.0}
    threading.Thread(target=s3local.serve_proxy, args=(port, model, 3, backend), daemon=True).start()
    _wait(lambda: _counts_up(port))
    s3local.counts(reset=True, port=port)
    _get(port, 12)
    time.sleep(s3local.CHECKPOINT_S * 3)  # the workers' checkpoints are current
    before = s3local.counts(port=port)
    assert before["requests"] == 12 and before["bytes_out"] >= 12_000
    olds = mine()
    assert len(olds) == 3
    for p in olds:
        assert p.pid is not None
        os.kill(p.pid, signal.SIGKILL)
    _wait(lambda: _counts_up(port))  # all workers dead: the supervisor brings them back
    _wait(lambda: len({p.pid for p in mine()} - {p.pid for p in olds}) == 3)
    _get(port, 5)
    after = s3local.counts(port=port, log=True)
    assert after["requests"] == 17  # dead workers' 12 are banked, plus 5
    assert after["gets"] == 17 and after["kinds"]["strings"][0] == 17
    assert len(after["log"]) == 17
    assert s3local.counts(reset=True, port=port)["requests"] == 17
    assert s3local.counts(port=port)["requests"] == 0  # a reset also clears the bank
    _get(port, 2)
    time.sleep(s3local.CHECKPOINT_S * 3)
    for p in mine():  # a death after the reset must not bring the old counts back
        assert p.pid is not None
        os.kill(p.pid, signal.SIGKILL)
    _wait(lambda: _counts_up(port))
    assert s3local.counts(port=port)["requests"] == 2


def test_workers_leave_the_group_and_ignore_hangup(backend: int, port: int) -> None:
    old = {p.pid for p in mp.active_children()}  # left by other tests' in-process proxies
    threading.Thread(target=s3local.serve_proxy, args=(port, None, 1, backend), daemon=True).start()
    _wait(lambda: _counts_up(port))
    (w,) = [p for p in mp.active_children() if p.pid not in old]
    assert w.pid is not None
    _wait(lambda: os.getsid(w.pid) == w.pid)  # its own session: no group kill of the launching shell reaches it
    os.kill(w.pid, signal.SIGHUP)
    time.sleep(0.5)
    assert w.is_alive()


def test_parent_exits_nonzero_when_workers_keep_dying(backend: int, port: int) -> None:
    env = os.environ | {"TRACE_DB_PROXY_MAX_RESTARTS": "2", "TRACE_DB_PROXY_WORKERS": "1"}
    proc = subprocess.Popen([sys.executable, "-m", "trace_db.bench.s3local", "proxy", "--port", str(port)],
                            env=env, stderr=subprocess.PIPE, text=True)  # fmt: skip
    try:
        _wait(lambda: s3local.healthy(port, tries=1))
        end = time.time() + 60
        while proc.poll() is None and time.time() < end:
            kids = subprocess.run(["pgrep", "-P", str(proc.pid)], capture_output=True, text=True).stdout.split()
            for k in kids:
                with contextlib.suppress(OSError):
                    os.kill(int(k), signal.SIGKILL)
            time.sleep(0.3)
        assert proc.poll() == 1  # gave up: the port is free again
        assert proc.stderr is not None
        err = proc.stderr.read()
        assert "SIGKILL" in err and "restarting" in err
        assert not s3local.healthy(port, tries=1)
    finally:
        if proc.poll() is None:
            proc.kill()


def test_suite_restarts_a_dead_proxy_and_logs_it(backend: int, port: int, tmp_path: object) -> None:
    from trace_db.bench import suite

    events: list[tuple[str, dict[str, object]]] = []

    class Log:
        def event(self, kind: str, **info: object) -> None:
            events.append((kind, info))

    env = os.environ | {"TRACE_DB_PROXY_WORKERS": "2"}
    p = subprocess.Popen([sys.executable, "-m", "trace_db.bench.s3local", "proxy", "--port", str(port)], env=env,
                         start_new_session=True)  # fmt: skip
    try:
        _wait(lambda: s3local.healthy(port))
        same, restarted = suite.ensure_proxy(p, port, OWNER, Log())  # type: ignore[arg-type]
        assert same is p and not restarted and not events
        # the parent lives and holds the port, but nothing answers: stopped workers stand in for dead ones
        for k in subprocess.run(["pgrep", "-P", str(p.pid)], capture_output=True, text=True).stdout.split():
            os.kill(int(k), signal.SIGSTOP)
        new, restarted = suite.ensure_proxy(p, port, OWNER, Log())  # type: ignore[arg-type]
        assert restarted and new is not p and s3local.healthy(port)
        assert events[0][0] == "proxy_restart" and events[0][1]["ok"] is True
        suite._stop_proxy(new, port)
    finally:
        p.kill()
