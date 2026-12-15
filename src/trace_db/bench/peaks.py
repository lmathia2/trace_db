"""Per-query memory peak: a sampler of this process's footprint, with optional phase marks (stdlib only).

``Sampler`` reads the process footprint (``memory.footprint``, the number guarded jobs are held to) every 20 ms
while a query runs. ``mark(name)`` (a no-op when nobody samples) closes a phase: the highest footprint seen since
the previous mark is kept under that name, so a pilot can say which phase holds the peak.
"""

from __future__ import annotations

import os
import threading
import time
from types import TracebackType

from trace_db.bench import memory

INTERVAL_S = 0.02
CURRENT: Sampler | None = None


class Sampler:
    def __init__(self, interval: float = INTERVAL_S) -> None:
        self.interval, self.pid = interval, os.getpid()
        self.start_bytes = 0
        self.peak_bytes = 0
        self.phases: dict[str, int] = {}
        self.seconds: dict[str, float] = {}
        self._t = time.perf_counter()
        self._phase_peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def _sample(self) -> int:
        n = memory.footprint(self.pid)
        self.peak_bytes = max(self.peak_bytes, n)
        self._phase_peak = max(self._phase_peak, n)
        return n

    def __enter__(self) -> Sampler:
        global CURRENT
        self.start_bytes = self.peak_bytes = self._phase_peak = memory.footprint(self.pid)
        self._t = time.perf_counter()
        CURRENT = self
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_a: type[BaseException] | BaseException | TracebackType | None) -> None:
        global CURRENT
        self.mark("rest")
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        self._sample()
        CURRENT = None

    def mark(self, name: str) -> None:
        self._sample()
        self.phases[name] = max(self.phases.get(name, 0), self._phase_peak)
        now = time.perf_counter()
        self.seconds[name] = self.seconds.get(name, 0.0) + now - self._t
        self._t = now
        self._phase_peak = memory.footprint(self.pid)


def mark(name: str) -> None:
    """Close the phase ``name`` of the query being sampled, if any."""
    s = CURRENT
    if s is not None:
        s.mark(name)
