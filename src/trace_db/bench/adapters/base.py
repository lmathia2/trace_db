"""Store adapter contract. Every candidate implements this; the runner owns timing,
validation and reporting (see the execution plan's harness spec)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Literal, Protocol

# warm: engine caches on · cold: fresh instance (OS page cache not dropped) · accounting: 1 thread, caches
# off, engine prefetching off, reads counted (deterministic demand reads) · accounting_prefetch: as
# accounting but with the engine's default prefetching (realistic, not deterministic) · warm_counted: like
# warm (caches on, N threads) but reads counted at the FS boundary
Mode = Literal["warm", "cold", "accounting", "accounting_prefetch", "warm_counted"]


class Connection(Protocol):
    def run(self, query: dict[str, Any]) -> Any:
        """Execute one query instance and return its raw (un-normalized) result."""

    def io(self) -> dict[str, int] | None:
        """Cumulative I/O counters (accounting mode only), else None."""

    def cursor(self) -> Connection:
        """A connection for another thread that shares this one's database and caches."""

    def close(self) -> None: ...


class Adapter(Protocol):
    name: str
    description: str

    def ingest(self, tier: str, exclude: set[str] | None = None) -> dict[str, Any]:
        """Build the store from the tier's canonical OTLP corpus (minus ``exclude``). Returns counts."""

    def append(self, tier: str, docs: list[dict[str, Any]], batch: int) -> dict[str, Any]:
        """Durably commit a small batch of traces; visible to readers that connect afterwards."""

    def footprint(self, tier: str) -> dict[str, Any]:
        """Retained bytes, total and by category (payload, attributes, structure, ...)."""

    def reconstruct(self, tier: str) -> Iterator[tuple[str, str]]:
        """Yield (trace_id, canonical OTLP digest) for every stored trace."""

    def connect(self, tier: str, mode: Mode, threads: int) -> Connection:
        """Open a query connection. ``cold`` must not share caches with prior connections."""

    def settings(self) -> dict[str, Any]:
        """Engine versions and settings to record in the run manifest."""
