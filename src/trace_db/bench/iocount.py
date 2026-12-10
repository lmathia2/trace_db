"""A local fsspec filesystem that counts what a query engine reads.

Registered with DuckDB under the ``counted://`` protocol for the accounting pass.
``read_calls`` approximates object-store range GETs; ``bytes_read`` is what a remote
store would transfer. Both are deterministic for a given layout and query, unlike
wall-clock latency, which makes them the preferred hill-climbing signals.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from fsspec.implementations.local import LocalFileSystem

PROTOCOL = "counted"


class CountingFS(LocalFileSystem):  # type: ignore[misc]
    protocol = PROTOCOL
    cachable = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.reset()

    def reset(self) -> None:
        self._lock = threading.Lock()
        self._readers: list[_CountingReader] = getattr(self, "_readers", [])
        self.files_opened = 0
        self.read_calls = 0
        self.bytes_read = 0

    def snapshot(self) -> dict[str, int]:
        return {
            "files_opened": self.files_opened,
            "read_calls": self.read_calls,
            "bytes_read": self.bytes_read,
        }

    @classmethod
    def _strip_protocol(cls, path: Any) -> Any:
        path = str(path)
        if path.startswith(f"{PROTOCOL}://"):
            path = path[len(PROTOCOL) + 3 :]
        return super()._strip_protocol(path)

    def _open(self, path: str, mode: str = "rb", **kwargs: Any) -> Any:
        if "r" not in mode or "+" in mode:
            return super()._open(path, mode, **kwargs)
        reader = _CountingReader(self._strip_protocol(path), self)
        with self._lock:
            self.files_opened += 1
            self._readers = [r for r in self._readers if not r.closed]
            self._readers.append(reader)
        return reader

    def close_all(self) -> None:
        """Close every handle this filesystem opened (the engine does not always close them)."""
        with self._lock:
            readers, self._readers = self._readers, []
        for r in readers:
            r.close()

    def _count(self, n: int) -> None:
        with self._lock:
            self.read_calls += 1
            self.bytes_read += n


class _CountingReader:
    """Read-only file handle that is safe to share across threads.

    DuckDB's fsspec bridge issues ``seek`` + ``read`` pairs on one shared handle from
    several threads, which corrupts reads on a normal file object (we observed both
    decompression errors and silently wrong aggregates). Here each thread keeps its
    own position and reads use ``os.pread`` at that position, so pairs can't interleave.
    """

    def __init__(self, path: str, fs: CountingFS):
        self.path = path
        self._fd = os.open(path, os.O_RDONLY)
        self._size = os.fstat(self._fd).st_size
        self._fs = fs
        self._local = threading.local()
        self.closed = False
        self.mode = "rb"

    @property
    def _pos(self) -> int:
        return getattr(self._local, "pos", 0)

    @_pos.setter
    def _pos(self, v: int) -> None:
        self._local.pos = v

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self._pos, 2: self._size}[whence]
        self._pos = base + offset
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, n: int = -1) -> bytes:
        pos = self._pos
        if n is None or n < 0:
            n = max(0, self._size - pos)
        chunks = []
        while n > 0:
            b = os.pread(self._fd, n, pos)
            if not b:
                break
            chunks.append(b)
            pos += len(b)
            n -= len(b)
        data = b"".join(chunks)
        self._pos = pos
        self._fs._count(len(data))
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    @property
    def size(self) -> int:
        return self._size

    def close(self) -> None:
        if not self.closed:
            os.close(self._fd)
            self.closed = True

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> _CountingReader:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
