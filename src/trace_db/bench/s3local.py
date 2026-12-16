"""S3 without the internet: a SeaweedFS server on this machine, and a proxy that delays and counts requests.

The server runs in a macOS sandbox that only allows loopback connections, with credentials that exist only here;
the host's cloud credentials are never looked up. The proxy stands between a reader and the server, waits a fixed
time before it passes a request on, limits bandwidth and request rate by an explicit model (``MODEL``, instrument
``s3-v5``), and counts requests and bytes. The model is an assumption, not a measurement of S3; results are
reported together with it.

    python -m trace_db.bench.s3local serve DIR [--delay-ms 30]
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime
import hashlib
import hmac
import http.client
import json
import math
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from trace_db.bench import paths

HOST, PORT, PROXY = "127.0.0.1", 8333, 8334
KEY, SECRET, REGION, BUCKET = "local-bench", "local-bench-secret", "us-east-1", "traces"
BUNDLE = paths.MAIN / "bundle"
SANDBOX = """(version 1)
(allow default)
(deny network-outbound)
(allow network-outbound (remote ip "localhost:*"))
(allow network-outbound (remote unix-socket))
"""


def request(method: str, path: str, body: bytes = b"", headers: dict[str, str] | None = None,
            port: int = PORT, con: http.client.HTTPConnection | None = None,
            ) -> tuple[int, bytes, dict[str, str]]:  # fmt: skip
    """One signed S3 request (AWS signature version 4); (status, body, headers in lower case).

    ``con``: an open connection to use, which is left open."""
    now = datetime.datetime.now(datetime.UTC)
    day, stamp = f"{now:%Y%m%d}", f"{now:%Y%m%dT%H%M%SZ}"
    url, _, query = path.partition("?")
    url = urllib.parse.quote(url)
    digest = hashlib.sha256(body).hexdigest()
    signed = {"host": f"{HOST}:{port}", "x-amz-content-sha256": digest, "x-amz-date": stamp}
    names = ";".join(signed)
    canonical = "\n".join([method, url, query, *(f"{k}:{v}" for k, v in signed.items()), "", names, digest])
    scope = f"{day}/{REGION}/s3/aws4_request"
    text = "\n".join(["AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    key = f"AWS4{SECRET}".encode()
    for part in (day, REGION, "s3", "aws4_request"):
        key = hmac.new(key, part.encode(), hashlib.sha256).digest()
    sig = hmac.new(key, text.encode(), hashlib.sha256).hexdigest()
    auth = f"AWS4-HMAC-SHA256 Credential={KEY}/{scope}, SignedHeaders={names}, Signature={sig}"
    mine = con or http.client.HTTPConnection(HOST, port, timeout=60)
    try:
        mine.request(method, url + (f"?{query}" if query else ""), body or None,
                    {**signed, "Authorization": auth, "Content-Length": str(len(body)), **(headers or {})})  # fmt: skip
        r = mine.getresponse()
        return r.status, r.read(), {k.lower(): v for k, v in r.getheaders()}
    finally:
        if con is None:
            mine.close()


def filesystem(port: int = PORT) -> Any:
    from pyarrow import fs

    return fs.S3FileSystem(
        access_key=KEY,
        secret_key=SECRET,
        endpoint_override=f"{HOST}:{port}",
        scheme="http",
        region=REGION,
        background_writes=False,  # else a copy queues data in memory
    )


def prepare(con: Any, port: int = PORT) -> None:
    """Let a DuckDB connection (opened with ``DUCK``) read ``s3://``. Files never change, so what was read once
    need not be checked again."""
    con.execute(f"LOAD '{BUNDLE / 'duckdb' / 'httpfs.duckdb_extension'}'")
    con.execute(f"""CREATE OR REPLACE SECRET local_s3 (TYPE s3, KEY_ID '{KEY}', SECRET '{SECRET}', REGION '{REGION}',
                    ENDPOINT '{HOST}:{port}', URL_STYLE 'path', USE_SSL false)""")
    con.execute("SET enable_http_metadata_cache = true")
    con.execute("SET parquet_metadata_cache = true")
    con.execute("SET validate_external_file_cache = 'NO_VALIDATION'")


def lance_options(port: int = PORT) -> dict[str, str]:
    """What Lance needs to use the local server, and only that: no credentials of this machine are looked up."""
    return {"aws_access_key_id": KEY, "aws_secret_access_key": SECRET, "aws_region": REGION, "allow_http": "true",
            "aws_endpoint": f"http://{HOST}:{port}", "aws_virtual_hosted_style_request": "false"}  # fmt: skip


DUCK = {"autoinstall_known_extensions": "false", "autoload_known_extensions": "false"}


# ------------------------------------------------------------------------ proxy


# Version of the simulated S3 (the model below); experiments are only comparable within one. s3-v6 (opt-in,
# TRACE_DB_INSTRUMENT=s3-v6) adds an untimed warm-up per process (warmup.py); it was abandoned as the default because
# the warm-up's text searches cost minutes per process on the baseline. Warm-up is instead set aside in scoring:
# the first query of each class in a process is timed on its repeat run (ledger.mark_firsts), for every experiment.
INSTRUMENT = os.environ.get("TRACE_DB_INSTRUMENT", "s3-v5")
# The bandwidth model of the simulated S3, in one place (sources and reasoning: docs/BENCHMARK.md, "Simulated S3").
MODEL: dict[str, float] = {
    "first_byte_ms": 30.0,  # wait before each request is passed on (S3 first-byte latency, assumed)
    "conn_mb_s": 90.0,  # one connection: ~85-100 MB/s per S3 GET (AWS performance guidance)
    "total_mb_s": 2000.0,  # all connections: what this machine sustains; a 100 Gbit/s NIC would be 10000
    "gets_per_s": 5500.0,  # GET/HEAD requests per second per prefix (AWS documented)
}
WORKERS = int(os.environ.get("TRACE_DB_PROXY_WORKERS", "6"))

# Sensitivity studies: an experiment may carry its own model (``override``), a dict of MODEL keys plus the optional
# latency tail. With ``tail_p99_ms`` the first-byte wait of each request is lognormal with median ``first_byte_ms`` and
# 99th percentile ``tail_p99_ms``; ``tail_seed`` picks the draw (default 0). Without it the wait is fixed, as before.
OVERRIDE_KEYS = (*MODEL, "tail_p99_ms", "tail_seed")
_Z99 = statistics.NormalDist().inv_cdf(0.99)


def first_byte_s(model: dict[str, float], head: bytes) -> float:
    """Seconds to wait before a request is passed on. With a tail, the draw is a pure function of the seed and of the
    request (request line and Range header, not the signature or date), so the same seed gives the same delays for
    the same requests whatever the order, worker or connection they arrive on."""
    median = model["first_byte_ms"] / 1000
    p99 = model.get("tail_p99_ms")
    if not p99 or p99 <= model["first_byte_ms"]:
        return median
    key = head.split(b"\r\n", 1)[0]
    for line in head.split(b"\r\n")[1:]:
        if line.lower().startswith(b"range:"):
            key += b"|" + line.strip().lower()
    h = hashlib.sha256(f"{int(model.get('tail_seed', 0))}|".encode() + key).digest()
    u = (int.from_bytes(h[:8], "big") + 0.5) / 2**64  # uniform in (0, 1)
    sigma = math.log(p99 / model["first_byte_ms"]) / _Z99
    return median * math.exp(sigma * statistics.NormalDist().inv_cdf(u))


def override_tag(override: dict[str, Any]) -> str:
    """The instrument of an experiment with its own model: ``s3-v5/<label>`` (the label, or the changed values)."""
    label = override.get("label") or "-".join(
        f"{k}={override[k]:g}" for k in OVERRIDE_KEYS if k in override and override[k] != MODEL.get(k)
    )
    return f"{INSTRUMENT}/{label}"


def override_model(override: dict[str, Any] | None) -> dict[str, float]:
    """MODEL with the override applied (unknown keys are refused); a plain copy of MODEL without one."""
    extra = {k: float(v) for k, v in (override or {}).items() if k != "label"}
    bad = sorted(set(extra) - set(OVERRIDE_KEYS))
    if bad:
        raise ValueError(f"unknown model keys {bad}; allowed: {list(OVERRIDE_KEYS)}")
    return dict(MODEL) | extra


class Proxy:
    """One worker of the proxy. Bytes go through three token buckets, each a "free at" time that the next reservation
    starts from, so the result is deterministic: per connection (local), and for all connections and the GET rate
    (``total`` and ``rate``, shared by every worker process, as ``multiprocessing.Value`` of a monotonic time)."""

    def __init__(self, target: int, model: dict[str, float] | None = None, total: Any = None, rate: Any = None) -> None:
        self.target, self.model = target, dict(MODEL if model is None else model)
        self.total, self.rate = total or _Clock(), rate or _Clock()
        self.n = {"requests": 0, "gets": 0, "heads": 0, "puts": 0, "bytes_out": 0, "bytes_in": 0}
        self.kinds: dict[str, list[int]] = {}  # file kind (name without digits and suffix): [requests, bytes out]
        self.log: list[list[Any]] = []  # per request since the last reset: [start ms, end ms, bytes out, file kind]
        self.t0 = time.monotonic()

    @staticmethod
    def kind(head: bytes) -> str:
        """``GET /bucket/a/b/strings-0001.parquet?x HTTP/1.1`` -> ``strings``: the file name without digits."""
        target = head.split(b" ", 2)[1].decode(errors="replace")
        path, _, query = target.partition("?")
        if "list-type" in query or path.endswith("/"):
            return "list"
        parts = path.rsplit("/", 2)
        name = "".join(c for c in parts[-1].split(".", 1)[0] if not c.isdigit()).strip("-_")
        return name or (parts[-2] if len(parts) > 1 else "other")

    async def _up(self, r: asyncio.StreamReader, w: asyncio.StreamWriter, cur: list[Any] | None = None) -> None:
        """Client to server, one request at a time: headers, then the body they announce."""
        while head := await r.readuntil(b"\r\n\r\n"):
            verb = head.split(b" ", 1)[0].decode()
            fk = self.kind(head)
            self.kinds.setdefault(fk, [0, 0])[0] += 1
            now = time.monotonic()
            rec: list[Any] = [round((now - self.t0) * 1000), round((now - self.t0) * 1000), 0, fk]
            self.log.append(rec)
            if cur is not None:
                cur[0] = fk
                cur[1:] = [rec]
            size, chunked = 0, False
            for line in head.split(b"\r\n")[1:]:
                k, _, v = line.partition(b":")
                if k.lower() == b"content-length":
                    size = int(v)
                chunked |= k.lower() == b"transfer-encoding" and b"chunked" in v.lower()
            self.n["requests"] += 1
            kind = {"GET": "gets", "HEAD": "heads", "PUT": "puts"}.get(verb)
            if kind:
                self.n[kind] += 1
            wait = first_byte_s(self.model, head)
            if verb in ("GET", "HEAD"):  # the request rate of the prefix: each request takes the next free slot
                wait = max(wait, self.rate.take(1 / self.model["gets_per_s"]) - 1 / self.model["gets_per_s"])
            await asyncio.sleep(wait)
            w.write(head)
            while chunked:  # every chunk: its size in hex, the bytes; the last is empty, then trailers
                line = await r.readuntil(b"\r\n")
                n = int(line.split(b";")[0], 16)
                w.write(line)
                if n:
                    w.write(await r.readexactly(n + 2))
                    self.n["bytes_in"] += n
                    await w.drain()
                    continue
                while (line := await r.readuntil(b"\r\n")) != b"\r\n":
                    w.write(line)
                w.write(line)
                break
            while size:
                data = await r.read(min(size, 1 << 20))
                if not data:
                    return
                size -= len(data)
                self.n["bytes_in"] += len(data)
                w.write(data)
                await w.drain()
            await w.drain()

    async def _down(self, r: asyncio.StreamReader, w: asyncio.StreamWriter, cur: list[Any] | None = None) -> None:
        conn = _Clock()  # this connection's own bucket
        while data := await r.read(1 << 20):
            self.n["bytes_out"] += len(data)
            if cur is not None:  # one request at a time on a connection: the bytes belong to its last request
                self.kinds.setdefault(cur[0], [0, 0])[1] += len(data)
                if len(cur) > 1:
                    cur[1][2] += len(data)
            m = self.model
            wait = max(
                conn.take(len(data) / (m["conn_mb_s"] * 1e6)), self.total.take(len(data) / (m["total_mb_s"] * 1e6))
            )
            if wait > 0.001:  # shorter debts are carried by the buckets, not slept
                await asyncio.sleep(wait)
            w.write(data)
            await w.drain()
            if cur is not None and len(cur) > 1:
                cur[1][1] = round((time.monotonic() - self.t0) * 1000)

    async def handle(self, r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        try:
            ur, uw = await asyncio.open_connection(HOST, self.target, limit=1 << 22)
        except OSError:
            w.close()
            return
        cur: list[Any] = ["other"]
        tasks = [asyncio.create_task(self._up(r, uw, cur)), asyncio.create_task(self._down(ur, w, cur))]
        _done, rest = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in rest:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for x in (w, uw):
            x.close()

    def command(self, reset: bool, model: dict[str, float] | None, log: bool = False) -> dict[str, Any]:
        out = {**self.n, "kinds": self.kinds, "log": self.log if log else []}
        if reset:
            self.n = dict.fromkeys(self.n, 0)
            self.kinds = {}
            self.log = []
            self.t0 = time.monotonic()
        if model:
            self.model |= model
        return out


class _Clock:
    """A token bucket as a time: ``take(cost)`` books ``cost`` seconds of the resource and returns how long until the
    booking is done. Local to a process unless ``value`` is a shared ``multiprocessing.Value``."""

    def __init__(self, value: Any = None) -> None:
        self.v = value
        self.local = 0.0

    def take(self, cost: float) -> float:
        now = time.monotonic()  # one clock for all processes of the machine
        if self.v is None:
            start, self.local = max(now, self.local), max(now, self.local) + cost
            return start + cost - now
        with self.v.get_lock():
            start = max(now, self.v.value)
            self.v.value = start + cost
        return float(start + cost - now)


def _combine(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum the counts of several workers (or of dead workers' checkpoints)."""
    out: dict[str, Any] = {k: sum(r[k] for r in parts) for k in parts[0] if k not in ("kinds", "log")}
    kinds: dict[str, list[int]] = {}
    for r in parts:
        for k, v in r["kinds"].items():
            t = kinds.setdefault(k, [0, 0])
            t[0] += v[0]
            t[1] += v[1]
    return out | {"kinds": kinds, "log": sorted(x for r in parts for x in r["log"])}


ZERO: dict[str, Any] = {"requests": 0, "gets": 0, "heads": 0, "puts": 0, "bytes_out": 0, "bytes_in": 0,
                        "kinds": {}, "log": []}  # fmt: skip
CHECKPOINT_S = 0.25  # a worker writes its counts to disk this often (when they changed), so a dead worker's are kept


def _checkpoint(p: Proxy, path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump({"n": p.n, "kinds": p.kinds, "log": p.log}, f)
    os.replace(tmp, path)


def _worker(sock: socket.socket, target: int, model: dict[str, float], total: Any, rate: Any, pipe: Any,
            parent: int, ckpt: str = "") -> None:  # fmt: skip
    """One proxy process: accepts on the shared listening socket and answers the parent's commands on ``pipe``."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)  # a hangup of the launching terminal/shell is not ours
    with contextlib.suppress(OSError):
        os.setsid()  # and the process group of that shell is not ours either

    async def main() -> None:
        p = Proxy(target, model, _Clock(total), _Clock(rate))
        loop = asyncio.get_running_loop()
        if ckpt:
            _checkpoint(p, ckpt)

        def cmd() -> None:
            try:
                reset, m, log = pipe.recv()
            except EOFError:  # the parent closed its end: it is gone, or has replaced us
                os._exit(0)
            out = p.command(reset, m, log)
            if ckpt and reset:
                _checkpoint(p, ckpt)  # a reset must not be undone by a stale checkpoint after a crash
            pipe.send(out)

        loop.add_reader(pipe.fileno(), cmd)
        srv = await asyncio.start_server(p.handle, sock=sock, limit=1 << 22)

        async def watch() -> None:  # the parent is gone (killed): so are we
            while os.getppid() == parent:
                await asyncio.sleep(2)
            os._exit(0)

        async def flush() -> None:
            last: tuple[int, ...] = ()
            while True:
                await asyncio.sleep(CHECKPOINT_S)
                sig = (*p.n.values(), len(p.log))
                if ckpt and sig != last:
                    last = sig
                    _checkpoint(p, ckpt)

        await asyncio.gather(srv.serve_forever(), watch(), flush())

    asyncio.run(main())


RESTARTS = (
    int(os.environ.get("TRACE_DB_PROXY_MAX_RESTARTS", "10")),
    60.0,
)  # more than this many restarts within this many seconds: give up (exit, free the port)


def serve_proxy(port: int, model: dict[str, float] | None = None, workers: int = WORKERS, target: int = PORT) -> None:
    """The proxy: ``workers`` processes accept on one socket (so one process is not the ceiling), share the total
    throughput and request-rate buckets, and count separately; the counts on ``port + 1`` are their sums.

    The parent supervises the workers: a dead one is reaped and replaced (its last checkpointed counts are banked, so
    the sums stay right), each restart is logged to stderr with the exit code or signal, and if restarts keep
    happening the parent exits non-zero so that the port is freed instead of staying claimed with no one serving."""
    import multiprocessing as mp
    import shutil
    import tempfile

    model = dict(MODEL if model is None else model)
    ctx = mp.get_context("spawn")
    sock = socket.socket()
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((HOST, port))
    sock.listen(2048)
    total, rate = ctx.Value("d", 0.0), ctx.Value("d", 0.0)
    ckdir = tempfile.mkdtemp(prefix="s3proxy-")
    state: dict[str, Any] = {"fatal": False, "gen": 0}
    slots: list[dict[str, Any]] = []
    banked: list[dict[str, Any]] = []  # checkpoints of dead workers since the last reset
    restarts: list[float] = []
    lock = threading.RLock()
    main_thread = threading.current_thread() is threading.main_thread()
    if main_thread:
        signal.signal(signal.SIGHUP, signal.SIG_IGN)

    def spawn(i: int) -> None:
        state["gen"] += 1
        mine, theirs = ctx.Pipe()
        ck = os.path.join(ckdir, f"w{i}-{state['gen']}.json")
        pr = ctx.Process(target=_worker, args=(sock, target, model, total, rate, theirs, os.getpid(), ck), daemon=True)
        pr.start()
        theirs.close()
        slots[i] = {"proc": pr, "pipe": mine, "ck": ck}

    def salvage(sl: dict[str, Any]) -> None:
        try:
            with open(sl["ck"]) as f:
                banked.append(json.load(f))
        except (OSError, ValueError):
            pass  # died before its first checkpoint: it had counted nothing
        sl["pipe"].close()

    def supervise() -> None:
        with lock:
            for i in range(len(slots)):
                sl = slots[i]
                pr = sl["proc"]
                if pr.is_alive():
                    continue
                pr.join(0)
                code = pr.exitcode
                why = f"signal {signal.Signals(-code).name}" if code is not None and code < 0 else f"exit code {code}"
                now = time.monotonic()
                restarts[:] = [t for t in restarts if now - t < RESTARTS[1]] + [now]
                print(f"s3local proxy {port}: worker {i} (pid {pr.pid}) died: {why}; restarting", file=sys.stderr,
                      flush=True)  # fmt: skip
                salvage(sl)
                if len(restarts) > RESTARTS[0]:
                    print(f"s3local proxy {port}: workers keep dying; giving up", file=sys.stderr, flush=True)
                    state["fatal"] = True
                    if main_thread:
                        os.kill(os.getpid(), signal.SIGTERM)
                    return
                spawn(i)

    for i in range(workers):
        slots.append({})
        spawn(i)
    if main_thread:

        def term(*_: Any) -> None:  # daemon workers are stopped at exit
            sys.exit(1 if state["fatal"] else 0)

        signal.signal(signal.SIGTERM, term)

    def watch() -> None:
        while not state["fatal"]:
            time.sleep(0.5)
            supervise()

    threading.Thread(target=watch, daemon=True).start()

    def ask(reset: bool, m: dict[str, float] | None, log: bool) -> dict[str, Any]:
        with lock:
            supervise()
            rs: list[dict[str, Any]] = []
            for sl in list(slots):
                try:
                    sl["pipe"].send((reset, m, log))
                    if not sl["pipe"].poll(10):
                        raise TimeoutError
                    rs.append(sl["pipe"].recv())
                except (OSError, EOFError, TimeoutError):  # died just now: its checkpoint is banked by the next look
                    sl["proc"].join(0.2)
            supervise()
            dead = [{**b["n"], "kinds": b["kinds"], "log": b["log"] if log else []} for b in banked]
            if reset:
                banked.clear()
            return _combine(rs + dead or [ZERO])

    async def control(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        """One line of JSON resets the counts or changes the model; answers with the counts until then."""
        req = json.loads(await r.readline())
        m = req.get("model") or {}
        if "delay_ms" in req:
            m = m | {"first_byte_ms": float(req["delay_ms"])}
        got = await asyncio.get_running_loop().run_in_executor(
            None, ask, bool(req.get("reset")), m or None, bool(req.get("log"))
        )
        model.update(m)
        w.write(
            (
                json.dumps(got | {"delay_ms": model["first_byte_ms"], "model": model, "instrument": INSTRUMENT}) + "\n"
            ).encode()
        )
        await w.drain()
        w.close()

    async def main() -> None:
        srv = await asyncio.start_server(control, HOST, port + 1)
        await srv.serve_forever()

    try:
        asyncio.run(main())
    finally:
        shutil.rmtree(ckdir, ignore_errors=True)


def counts(reset: bool = False, delay_ms: float | None = None, port: int = PROXY,
           model: dict[str, float] | None = None, log: bool = False) -> dict[str, Any]:  # fmt: skip
    import socket

    ask: dict[str, Any] = {"reset": reset, "log": log, **({} if delay_ms is None else {"delay_ms": delay_ms}),
                           **({} if model is None else {"model": model})}  # fmt: skip
    with socket.create_connection((HOST, port + 1), timeout=10) as s:
        s.sendall((json.dumps(ask) + "\n").encode())
        out: dict[str, Any] = json.loads(s.makefile().readline())
    return out


def healthy(port: int = PROXY, timeout: float = 3.0, tries: int = 3) -> bool:
    """Does the proxy on ``port`` answer a data request (any HTTP status) and the counts port, within ``timeout`` s?
    Several tries, since each request goes to one of the workers."""
    import http.client

    try:
        counts(port=port)
        for _ in range(tries):
            c = http.client.HTTPConnection(HOST, port, timeout=timeout)
            try:
                c.request("HEAD", "/")
                c.getresponse().read()
            except (http.client.RemoteDisconnected, ConnectionResetError):
                pass  # a worker answered by closing: the server behind the proxy is down, the proxy is not
            finally:
                c.close()
    except (OSError, ValueError, http.client.HTTPException):
        return False
    return True


# ------------------------------------------------------------------------ server


def serve(directory: Path, delay_ms: float) -> None:
    """Run the server and the proxy until this process is stopped."""
    directory = directory.resolve()
    (directory / "data").mkdir(parents=True, exist_ok=True)
    (directory / "offline.sb").write_text(SANDBOX)
    actions = ["Admin", "Read", "Write", "List", "Tagging"]
    who = {"name": "bench", "credentials": [{"accessKey": KEY, "secretKey": SECRET}], "actions": actions}
    (directory / "s3.json").write_text(json.dumps({"identities": [who]}))
    cmd = ["sandbox-exec", "-f", str(directory / "offline.sb"), str(BUNDLE / "seaweedfs" / "weed"), "server",
           f"-dir={directory}/data", f"-ip={HOST}", f"-ip.bind={HOST}", "-filer", "-s3", f"-s3.port={PORT}",
           f"-s3.config={directory}/s3.json", "-master.volumeSizeLimitMB=8000", "-volume.max=200",
           "-master.telemetry=false"]  # fmt: skip
    for _ in range(60):  # a server that is still stopping holds the port
        try:
            socket.create_connection((HOST, 9333), timeout=1).close()
        except OSError:
            break
        time.sleep(0.5)
    else:
        raise SystemExit("another server is running")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(directory), "GOMEMLIMIT": "1500MiB"}
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # so that the server is stopped as well
    with open(directory / "server.log", "w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=log, env=env)
        try:
            for _ in range(120):
                try:
                    if request("PUT", f"/{BUCKET}")[0] in (200, 409):
                        break
                except OSError:
                    pass
                if server.poll() is not None:
                    raise SystemExit(f"server stopped; see {directory / 'server.log'}")
                time.sleep(0.5)
            else:
                raise SystemExit("server did not answer")
            print(f"ready: s3 on {PORT}, delayed by {delay_ms} ms on {PROXY}", flush=True)
            serve_proxy(PROXY, MODEL | {"first_byte_ms": delay_ms})
        finally:
            server.terminate()
            try:
                server.wait(15)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


# ------------------------------------------------------------------------ places


class Ranges:
    """A file of which only some byte ranges were fetched."""

    def __init__(self, parts: list[tuple[int, bytes]]) -> None:
        self.parts, self.pos, self.closed = parts, 0, False

    def read(self, n: int = -1) -> bytes:
        for start, data in self.parts:
            if start <= self.pos and self.pos + n <= start + len(data):
                at = self.pos - start
                self.pos += n
                return data[at : at + n]
        raise OSError(f"bytes {self.pos}+{n} were not fetched")

    def seek(self, offset: int, whence: int = 0) -> int:
        # the footer was read already, so the end only has to lie behind every range
        self.pos = offset + (0, self.pos, 1 << 40)[whence]
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def close(self) -> None:
        self.closed = True


class Place:
    """Where a store lives: a directory, or ``s3://bucket/prefix`` on the server above."""

    def __init__(self, root: str | Path, port: int | None = None) -> None:
        text = str(root)
        self.s3 = text.startswith("s3:/")
        self.root = "s3://" + text[3:].lstrip("/") if self.s3 else text
        self.port = port or int(os.environ.get("TRACE_DB_S3_PORT", PORT))
        self._fs = filesystem(self.port) if self.s3 else None
        self._local = threading.local()

    def prepare(self, con: Any) -> None:
        if self.s3:
            prepare(con, self.port)

    def open(self, path: str) -> Any:
        return self._fs.open_input_file(path[5:]) if self._fs and path.startswith("s3:") else open(path, "rb")  # noqa: SIM115

    def fetch(self, path: str, span: str) -> bytes:
        """Bytes of an object, e.g. ``0-99`` or ``-100`` for the last hundred, on a connection of this thread."""
        for again in (False, True):
            con = getattr(self._local, "con", None)
            if con is None:
                con = self._local.con = http.client.HTTPConnection(HOST, self.port, timeout=60)
            try:
                status, data, _ = request("GET", path[4:], headers={"Range": f"bytes={span}"}, port=self.port, con=con)
                break
            except (OSError, http.client.HTTPException):  # an idle connection was closed
                con.close()
                self._local.con = None
                if again:
                    raise
        if status not in (200, 206):
            raise OSError(f"GET {path} {span}: {status}")
        return data

    def get(self, name: str) -> tuple[bytes | None, str]:
        """(content, version) of a small object; (None, "") if there is none."""
        if not self.s3:
            p = Path(self.root, name)
            data = p.read_bytes() if p.exists() else None
            return data, "" if data is None else hashlib.md5(data).hexdigest()
        status, body, head = request("GET", f"{self.root[4:]}/{name}", port=self.port)
        if status == 404:
            return None, ""
        if status != 200:
            raise OSError(f"GET {name}: {status}")
        return body, head["etag"]

    def swap(self, name: str, data: bytes, version: str) -> bool:
        """Replace the object only if it still is ``version`` ("": only if it does not exist)."""
        if not self.s3:
            import fcntl

            Path(self.root).mkdir(parents=True, exist_ok=True)
            with open(Path(self.root, f"{name}.lock"), "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if self.get(name)[1] != version:
                    return False
                tmp = Path(self.root, f"{name}.tmp")
                with open(tmp, "wb") as f:
                    f.write(data)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, Path(self.root, name))
            return True
        rule = {"If-Match": version} if version else {"If-None-Match": "*"}
        status, _body, _head = request("PUT", f"{self.root[4:]}/{name}", data, rule, self.port)
        if status in (409, 412):
            return False
        if status != 200:
            raise OSError(f"PUT {name}: {status}")
        return True

    def exists(self, name: str) -> bool:
        if not self.s3:
            return Path(self.root, name).exists()
        return request("HEAD", f"{self.root[4:]}/{name}", port=self.port)[0] == 200

    def upload(self, directory: Path, name: str, files: list[Path],
               resume: bool = False) -> int:  # fmt: skip
        """Copy these files of a finished batch under ``name``; ``resume`` skips files there with the same size."""
        from concurrent.futures import ThreadPoolExecutor

        from pyarrow import fs

        store = self._fs
        assert store is not None
        base = f"{self.root[5:]}/{name}".rstrip("/")  # no name: the store itself
        found = store.get_file_info(fs.FileSelector(base, allow_not_found=True, recursive=True))
        have = {i.path: i.size for i in found}

        def one(f: Path) -> int:
            to, size = f"{base}/{f.relative_to(directory)}", f.stat().st_size
            if not resume or have.get(to) != size:
                with open(f, "rb") as a, store.open_output_stream(to) as b:
                    while data := a.read(8 << 20):
                        b.write(data)
            return size

        with ThreadPoolExecutor(6) as ex:
            return sum(ex.map(one, files))


def proxy(port: int, delay_ms: float, owner: str | None = None, model: dict[str, float] | None = None) -> None:
    """One more delaying, counting, bandwidth-limited proxy in front of the running server, on ``port`` (counts on
    ``port + 1``).

    Each benchmark job gets its own, so jobs that run at the same time do not mix their counts. With ``owner`` the
    port is claimed in the machine-wide registry (``ports``) for as long as the proxy runs; a port someone else holds
    is refused."""
    m = (MODEL if model is None else model) | {"first_byte_ms": delay_ms}
    if owner is None:
        serve_proxy(port, m)
        return
    from trace_db.bench import ports

    if not ports.claim(port, owner):
        raise SystemExit(f"port {port} is claimed by someone else")
    try:
        serve_proxy(port, m)
    finally:
        ports.release(port, owner)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve", "proxy"])
    ap.add_argument("directory", type=Path, nargs="?")
    ap.add_argument("--delay-ms", type=float, default=MODEL["first_byte_ms"])
    ap.add_argument("--port", type=int, default=PROXY)
    ap.add_argument("--conn-mb-s", type=float, default=MODEL["conn_mb_s"])
    ap.add_argument("--total-mb-s", type=float, default=MODEL["total_mb_s"])
    ap.add_argument("--gets-per-s", type=float, default=MODEL["gets_per_s"])
    ap.add_argument("--model-json", help="a model override (OVERRIDE_KEYS) as JSON, applied over the flags above")
    ap.add_argument("--owner", help="claim the port in the port registry under this name (experiment id or tool)")
    a = ap.parse_args()
    if a.cmd == "proxy":
        if a.model_json:  # a model override replaces the flags above
            model = override_model(json.loads(a.model_json))
        else:
            model = MODEL | {"conn_mb_s": a.conn_mb_s, "total_mb_s": a.total_mb_s, "gets_per_s": a.gets_per_s}
        proxy(a.port, model["first_byte_ms"] if a.model_json else a.delay_ms, a.owner, model)
    elif a.directory is None:
        raise SystemExit("serve needs a directory")
    else:
        serve(a.directory, a.delay_ms)


if __name__ == "__main__":
    main()
