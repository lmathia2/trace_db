"""A shared read-through disk cache for the small structures of a store (X0082).

Reader processes on one machine share a directory (``data/cache/<experiment>``, bounded, 4 GB by default). It holds
only small structures, never bulk text pages:

- whole objects of the store named in ``SMALL`` (run locator input, skip zones, call ids, the word index's
  directory and sizes, the tool-span tables, the footers sidecar);
- structures derived from them (``derived``): the run locator as a DuckDB database file, built once and opened
  read-only by every later process, instead of building the in-memory table in each.

An entry's key is the object's key and its version (the ETag the store gives on HEAD, or size and mtime of a local
file), so an entry is never stale: a changed object has a new key. Every process checks the versions once (one HEAD
per object, in parallel) and fills what is missing (the cold path); fills are atomic (temporary file, then rename)
under a per-entry lock, so processes that start together fill an entry once. Least recently used entries are
removed when the cache is over its size. Each process appends its hits, misses and bytes to ``stats.jsonl``.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

GB = 1 << 30
DEFAULT_GB = 4.0
SMALL = frozenset({"runloc.parquet", "zones.parquet", "callids.parquet", "index.parquet", "sizes.parquet",
                   "tools.parquet", "errors.parquet", "footers.parquet", "errtext.parquet"})  # fmt: skip


class DiskCache:
    """Entries of the store ``place`` (``s3local.Place``) under ``root``, at most ``max_bytes`` in all."""

    def __init__(self, root: Path | str, place: Any, max_bytes: int = int(DEFAULT_GB * GB)) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.place, self.max_bytes = place, max_bytes
        self.versions: dict[str, str | None] = {}
        self.stats = {"hits": 0, "misses": 0, "bytes_filled": 0, "bytes_hit": 0, "heads": 0, "fill_s": 0.0}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ versions

    def _version(self, name: str) -> str | None:
        """The object's version, or None if there is none."""
        if not self.place.s3:
            p = Path(self.place.root, name)
            if not p.exists():
                return None
            st = p.stat()
            return f"{st.st_size}-{st.st_mtime_ns}"
        from trace_db.bench import s3local

        status, _b, head = s3local.request("HEAD", f"{self.place.root[4:]}/{name}", port=self.place.port)
        with self._lock:
            self.stats["heads"] += 1
        return head.get("etag", "").strip('"') if status == 200 else None

    def check(self, names: list[str]) -> None:
        """Versions of these objects, all at once (one HEAD each, in parallel)."""
        todo = [n for n in names if n not in self.versions]
        with ThreadPoolExecutor(min(16, max(1, len(todo)))) as ex:
            for n, v in zip(todo, ex.map(self._version, todo), strict=True):
                self.versions[n] = v

    def version(self, name: str) -> str | None:
        if name not in self.versions:
            self.check([name])
        return self.versions[name]

    def _key(self, parts: list[str]) -> str:
        return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:40]

    # ------------------------------------------------------------------ entries

    @contextlib.contextmanager
    def _locked(self, key: str) -> Iterator[None]:
        with open(self.root / f"{key}.lock", "w") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _entry(self, key: str, suffix: str, fill: Callable[[Path], None]) -> Path:
        path = self.root / f"{key}{suffix}"
        if path.exists():
            self._hit(path)
            return path
        with self._locked(key):
            if path.exists():  # another process filled it meanwhile
                self._hit(path)
                return path
            t0 = time.perf_counter()
            tmp = self.root / f"{key}.{os.getpid()}.tmp{suffix}"
            try:
                fill(tmp)
                os.replace(tmp, path)
            finally:
                if tmp.exists():
                    tmp.unlink()
            with self._lock:
                self.stats["misses"] += 1
                self.stats["bytes_filled"] += path.stat().st_size
                self.stats["fill_s"] += time.perf_counter() - t0
        self.evict(keep=path)
        return path

    def _hit(self, path: Path) -> None:
        os.utime(path)  # recency for eviction
        with self._lock:
            self.stats["hits"] += 1
            self.stats["bytes_hit"] += path.stat().st_size

    def file(self, name: str) -> str | None:
        """A local copy of the store's object ``name`` (relative to the store), or None if the object is missing."""
        v = self.version(name)
        if v is None:
            return None
        suffix = "".join(Path(name).suffixes[-1:])

        def fill(tmp: Path) -> None:
            if self.place.s3:
                with self.place.open(f"{self.place.root}/{name}") as src, open(tmp, "wb") as dst:
                    while data := src.read(8 << 20):
                        dst.write(data)
            else:
                shutil.copyfile(Path(self.place.root, name), tmp)

        return str(self._entry(self._key([self.place.root, name, v]), suffix, fill))

    def derived(self, tag: str, inputs: list[str], build: Callable[[Path], None], suffix: str = "") -> Path | None:
        """A structure built by ``build(path)`` from the objects ``inputs``; None if an input is missing."""
        self.check(inputs)
        vs = [self.versions[n] for n in inputs]
        if any(v is None for v in vs):
            return None
        return self._entry(self._key([tag, self.place.root, *inputs, *(str(v) for v in vs)]), suffix, build)

    # ------------------------------------------------------------------ size

    def entries(self) -> list[Path]:
        return [p for p in self.root.iterdir() if p.is_file() and not p.name.endswith((".lock", ".jsonl"))
                and ".tmp" not in p.name]  # fmt: skip

    def size(self) -> int:
        return sum(p.stat().st_size for p in self.entries())

    def evict(self, keep: Path | None = None) -> int:
        """Remove least recently used entries until the cache fits; returns the bytes removed."""
        es = sorted(self.entries(), key=lambda p: p.stat().st_mtime)
        total = sum(p.stat().st_size for p in es)
        gone = 0
        for p in es:
            if total <= self.max_bytes:
                break
            if p == keep:
                continue
            n = p.stat().st_size
            with contextlib.suppress(OSError):
                p.unlink()
                total -= n
                gone += n
        return gone

    def write_stats(self, **extra: Any) -> None:
        """Append this process's counts to ``stats.jsonl``."""
        row = {"pid": os.getpid(), "at": time.time(), **self.stats, "size": self.size(), **extra}
        with open(self.root / "stats.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")


def clear(root: Path | str) -> None:
    """Empty the cache (before the first process of a cold-client run)."""
    shutil.rmtree(root, ignore_errors=True)


def summary(root: Path | str) -> dict[str, Any]:
    """Hits, misses, hit rate and the largest size over the processes that wrote ``stats.jsonl``."""
    p = Path(root) / "stats.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
    hits, misses = sum(r["hits"] for r in rows), sum(r["misses"] for r in rows)
    return {
        "processes": len(rows),
        "hits": hits,
        "misses": misses,
        "hit_rate": hits / (hits + misses) if hits + misses else None,
        "bytes_filled": sum(r["bytes_filled"] for r in rows),
        "bytes_hit": sum(r["bytes_hit"] for r in rows),
        "max_size": max((r["size"] for r in rows), default=0),
        "fill_s": sum(r["fill_s"] for r in rows),
    }


class CachedPlace:
    """``place`` with whole-object reads (``fetch(path, "0-")``) of the ``SMALL`` objects served from the cache."""

    def __init__(self, place: Any, cache: DiskCache) -> None:
        self._place, self._cache = place, cache

    def __getattr__(self, name: str) -> Any:
        return getattr(self._place, name)

    def fetch(self, path: str, span: str) -> bytes:
        root = self._place.root
        if span == "0-" and path.startswith(root + "/") and Path(path).name in SMALL:
            local = self._cache.file(path[len(root) + 1 :])
            if local is not None:
                return Path(local).read_bytes()
        data: bytes = self._place.fetch(path, span)
        return data
