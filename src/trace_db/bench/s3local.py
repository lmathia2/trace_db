"""S3 without the internet: a SeaweedFS server on this machine, and a proxy that delays and counts requests.

The server runs in a macOS sandbox that only allows loopback connections, with credentials that exist only here;
the host's cloud credentials are never looked up. The proxy stands between a reader and the server, waits a fixed
time before it passes a request on, and counts requests and bytes. The delay is an assumption, not a measurement
of S3; results are reported together with it.

    python -m trace_db.bench.s3local serve DIR [--delay-ms 30]
"""

from __future__ import annotations

import argparse
import asyncio
import datetime
import hashlib
import hmac
import http.client
import json
import os
import signal
import socket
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


class Proxy:
    def __init__(self, target: int, delay_ms: float, mbps: float = 0) -> None:
        self.target, self.delay_ms, self.mbps = target, delay_ms, mbps
        self.free_at = 0.0  # when the shared link can send again; 0 Mbit/s: no limit
        self.n = {"requests": 0, "gets": 0, "heads": 0, "puts": 0, "bytes_out": 0, "bytes_in": 0}
        self.kinds: dict[str, list[int]] = {}  # file kind (name without digits and suffix): [requests, bytes out]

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

    async def _up(self, r: asyncio.StreamReader, w: asyncio.StreamWriter, cur: list[str] | None = None) -> None:
        """Client to server, one request at a time: headers, then the body they announce."""
        while head := await r.readuntil(b"\r\n\r\n"):
            verb = head.split(b" ", 1)[0].decode()
            fk = self.kind(head)
            self.kinds.setdefault(fk, [0, 0])[0] += 1
            if cur is not None:
                cur[0] = fk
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
            await asyncio.sleep(self.delay_ms / 1000)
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

    async def _down(self, r: asyncio.StreamReader, w: asyncio.StreamWriter, cur: list[str] | None = None) -> None:
        while data := await r.read(1 << 20):
            self.n["bytes_out"] += len(data)
            if cur is not None:  # one request at a time on a connection: the bytes belong to its last request
                self.kinds.setdefault(cur[0], [0, 0])[1] += len(data)
            if self.mbps:  # one link for all readers: bytes wait their turn
                now = time.monotonic()
                self.free_at = max(now, self.free_at) + len(data) * 8 / (self.mbps * 1e6)
                await asyncio.sleep(self.free_at - now)
            w.write(data)
            await w.drain()

    async def handle(self, r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        try:
            ur, uw = await asyncio.open_connection(HOST, self.target, limit=1 << 22)
        except OSError:
            w.close()
            return
        cur = ["other"]
        tasks = [asyncio.create_task(self._up(r, uw, cur)), asyncio.create_task(self._down(ur, w, cur))]
        _done, rest = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in rest:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        for x in (w, uw):
            x.close()

    async def control(self, r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        """One line of JSON sets the delay or resets the counts; answers with the counts until then."""
        ask = json.loads(await r.readline())
        out = {**self.n, "delay_ms": self.delay_ms, "mbps": self.mbps, "kinds": self.kinds}
        w.write((json.dumps(out) + "\n").encode())
        if ask.get("reset"):
            self.n = dict.fromkeys(self.n, 0)
            self.kinds = {}
        self.delay_ms = float(ask.get("delay_ms", self.delay_ms))
        self.mbps = float(ask.get("mbps", self.mbps))
        await w.drain()
        w.close()

    async def serve(self, port: int) -> None:
        a = await asyncio.start_server(self.handle, HOST, port, limit=1 << 22)
        b = await asyncio.start_server(self.control, HOST, port + 1)
        await asyncio.gather(a.serve_forever(), b.serve_forever())


def counts(reset: bool = False, delay_ms: float | None = None, port: int = PROXY,
           mbps: float | None = None) -> dict[str, Any]:  # fmt: skip
    import socket

    ask: dict[str, Any] = {"reset": reset, **({} if delay_ms is None else {"delay_ms": delay_ms}),
                           **({} if mbps is None else {"mbps": mbps})}  # fmt: skip
    with socket.create_connection((HOST, port + 1), timeout=10) as s:
        s.sendall((json.dumps(ask) + "\n").encode())
        out: dict[str, Any] = json.loads(s.makefile().readline())
    return out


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
            asyncio.run(Proxy(PORT, delay_ms).serve(PROXY))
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


def proxy(port: int, delay_ms: float, mbps: float = 0, owner: str | None = None) -> None:
    """One more delaying, counting proxy in front of the running server, on ``port`` (counts on ``port + 1``).

    Each benchmark job gets its own, so jobs that run at the same time do not mix their counts. With ``owner`` the
    port is claimed in the machine-wide registry (``ports``) for as long as the proxy runs; a port someone else holds
    is refused."""
    if owner is None:
        asyncio.run(Proxy(PORT, delay_ms, mbps).serve(port))
        return
    from trace_db.bench import ports

    if not ports.claim(port, owner):
        raise SystemExit(f"port {port} is claimed by someone else")
    try:
        asyncio.run(Proxy(PORT, delay_ms, mbps).serve(port))
    finally:
        ports.release(port, owner)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve", "proxy"])
    ap.add_argument("directory", type=Path, nargs="?")
    ap.add_argument("--delay-ms", type=float, default=30.0)
    ap.add_argument("--port", type=int, default=PROXY)
    ap.add_argument("--mbps", type=float, default=0)
    ap.add_argument("--owner", help="claim the port in the port registry under this name (experiment id or tool)")
    a = ap.parse_args()
    if a.cmd == "proxy":
        proxy(a.port, a.delay_ms, a.mbps, a.owner)
    elif a.directory is None:
        raise SystemExit("serve needs a directory")
    else:
        serve(a.directory, a.delay_ms)


if __name__ == "__main__":
    main()
