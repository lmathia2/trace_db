"""Text I/O pipeline: range requests on their own threads, decoding on others, under a byte budget.

A text scan reads many row groups of many Parquet files. Doing the fetch and the decode on the same threads keeps
only as many requests in flight as there are threads. Here:

- ``spans_of`` merges the wanted row groups of a file into byte spans (a gap of less than ``GAP_BYTES`` is read
  rather than skipped; a span is at most ``SPAN_MAX`` bytes, one request each);
- ``scan`` plans every item (a file and the groups wanted), fetches the spans on an I/O executor of many threads,
  gated by a budget of fetched-but-not-yet-decoded bytes, and decodes (and matches) each fetched span, 8 groups at a
  time, on a CPU executor, in completion order. The planning of an item (parsing its footer) waits for the budget,
  so footers are not all held at once.

Engine code: needs pyarrow. Results are the values the decode function returns, in completion order.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from trace_db.bench import s3local

GAP_BYTES = 256 << 10  # unwanted bytes worth reading to save a request
SPAN_MAX = 8 << 20  # largest request
UNIT = 8  # row groups decoded together
BUDGET_BYTES = 256 << 20  # compressed bytes fetched and waiting to be decoded
WINDOW = 96  # items (files) planned or in flight at once


def spans_of(md: Any, groups: list[int], gap: int = GAP_BYTES, cap: int = SPAN_MAX) -> list[tuple[int, int, list[int]]]:
    """(first byte, end byte, row groups) of the requests that read these row groups (in file order)."""
    out: list[tuple[int, int, list[int]]] = []
    for g in sorted(set(groups)):
        cols = [md.row_group(g).column(i) for i in range(md.num_columns)]
        lo = min(c.dictionary_page_offset or c.data_page_offset for c in cols)
        hi = lo + sum(c.total_compressed_size for c in cols)
        if out and lo - out[-1][1] < gap and hi - out[-1][0] <= cap:
            out[-1] = (out[-1][0], max(hi, out[-1][1]), [*out[-1][2], g])
        else:
            out.append((lo, hi, [g]))
    return out


def fetcher(place: s3local.Place) -> Callable[[str, int, int], bytes]:
    """``fetch(path, first, end)``: the bytes first..end-1 of a file, from S3 or from disk."""

    def fetch(path: str, lo: int, hi: int) -> bytes:
        if path.startswith("s3:"):
            return place.fetch(path, f"{lo}-{hi - 1}")
        with open(path, "rb") as fh:
            fh.seek(lo)
            return fh.read(hi - lo)

    return fetch


class Budget:
    """Bytes that may be held at once; a request larger than the whole budget still runs, alone."""

    def __init__(self, total: int) -> None:
        self.total, self.used = total, 0
        self.cv = threading.Condition()
        self.peak = 0

    def take(self, n: int) -> None:
        with self.cv:
            while self.used and self.used + n > self.total:
                self.cv.wait()
            self.used += n
            self.peak = max(self.peak, self.used)

    def give(self, n: int) -> None:
        with self.cv:
            self.used -= n
            self.cv.notify_all()


@dataclass
class Plan:
    """What one item needs: its footer (parsed) and the row groups wanted."""

    md: Any
    groups: list[int]


class Failed(RuntimeError):
    pass


def scan(items: Iterable[Any], path_of: Callable[[Any], str], plan: Callable[[Any], Plan],
         decode: Callable[[Any, pa.Table], Any], fetch: Callable[[str, int, int], bytes], io: Executor,
         cpu: Executor, *, budget: int = BUDGET_BYTES, window: int = WINDOW, planners: int = 4,
         unit: int = UNIT, gap: int = GAP_BYTES, cap: int = SPAN_MAX,
         finish: Callable[[Any, list[Any]], Any] | None = None,
         after: Executor | None = None) -> list[Any]:  # fmt: skip
    """Run ``decode(item, table)`` over the wanted row groups of every item; the list of its results.

    With ``finish``, the results of an item are not listed: when its last block is decoded, ``finish(item, results)``
    runs on the ``after`` executor (default ``cpu``) and the list holds what it returns (None is left out)."""
    results: list[Any] = []
    per_item: dict[Any, list[Any]] = {}
    errors: list[BaseException] = []
    lock = threading.Lock()
    idle = threading.Condition(lock)
    todo = [0]
    room = Budget(budget)
    slots = threading.Semaphore(window)

    def begin() -> None:
        with lock:
            todo[0] += 1

    def end() -> None:
        with idle:
            todo[0] -= 1
            if not todo[0]:
                idle.notify_all()

    class Count:
        """Tasks left of a span or an item; ``done`` runs when the last one ends."""

        def __init__(self, n: int, done: Callable[[], None]) -> None:
            self.n, self.done, self.lk = n, done, threading.Lock()

        def one(self) -> None:
            with self.lk:
                self.n -= 1
                last = self.n == 0
            if last:
                self.done()

    def decode_task(item: Any, md: Any, lo: int, data: bytes, groups: list[int], span: Count) -> None:
        try:
            if not errors:
                src = pa.PythonFile(s3local.Ranges([(lo, data)]), "r")
                t = pq.ParquetFile(src, metadata=md, pre_buffer=False).read_row_groups(groups, use_threads=False)
                got = decode(item, t)
                with lock:
                    (results if finish is None else per_item.setdefault(item, [])).append(got)
        except BaseException as e:  # noqa: BLE001 - re-raised by the caller
            errors.append(e)
        finally:
            span.one()
            end()

    def fetch_task(item: Any, md: Any, span_at: tuple[int, int, list[int]], whole: Count) -> None:
        lo, hi, groups = span_at
        try:
            data = b"" if errors else fetch(path_of(item), lo, hi)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            data = b""
        chunks = [groups[i : i + unit] for i in range(0, len(groups), unit)]

        def release() -> None:
            room.give(hi - lo)
            whole.one()

        span = Count(len(chunks), release)
        for c in chunks:
            begin()
            cpu.submit(decode_task, item, md, lo, data, c, span)
        end()

    def finish_task(item: Any) -> None:
        try:
            if not errors:
                with lock:
                    mine = per_item.pop(item, [])
                got = finish(item, mine)  # type: ignore[misc]
                if got is not None:
                    with lock:
                        results.append(got)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
        finally:
            end()

    def item_done(item: Any) -> None:
        slots.release()
        if finish is not None:
            begin()
            (after or cpu).submit(finish_task, item)

    def plan_task(item: Any) -> None:
        try:
            p = plan(item) if not errors else Plan(None, [])
            spans = spans_of(p.md, p.groups, gap, cap) if p.groups else []
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            spans = []
            p = Plan(None, [])
        whole = Count(len(spans) + 1, lambda: item_done(item))
        for sp in spans:
            room.take(sp[1] - sp[0])
            begin()
            io.submit(fetch_task, item, p.md, sp, whole)
        whole.one()
        end()

    with ThreadPoolExecutor(planners) as plans:
        for item in items:
            slots.acquire()
            begin()
            plans.submit(plan_task, item)
            if errors:
                break
        with idle:
            while todo[0]:
                idle.wait()
    if errors:
        raise Failed(f"{type(errors[0]).__name__}: {errors[0]}") from errors[0]
    return results
