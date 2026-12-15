"""Run jobs in separate processes under one hard limit on their total memory.

A fixed worker count does not bound memory when job sizes differ by 1000x: two pool builds with
12-14 workers exhausted a 64 GB machine and the kernel watchdog rebooted it. Here:

- A job starts only if the reservations of all running jobs plus its own estimate fit the
  budget, and only if the system would still have ``min_free`` left.
- Large jobs run one at a time, biggest first; small jobs fill the rest of the budget.
- Estimates can be wrong, so every process is measured continuously. When the total nears the
  budget, the job furthest over its reservation is killed and retried later with a larger one.
  A job that does not fit even alone is reported as ``too_big``; it never runs past the limit.
- If the system itself runs short (free memory below ``min_free``, or swap growing), every job
  is killed and ``LowMemory`` is raised.

Each job gets a fresh process, so its memory returns to the system when it ends.
"""

from __future__ import annotations

import contextlib
import fcntl
import multiprocessing as mp
import os
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from trace_db.bench import memory
from trace_db.bench.memory import GB

MACHINE_GB = float(os.environ.get("TRACE_DB_MACHINE_GB", "32"))  # all guarded jobs on this machine together
SHARED = Path(os.environ.get("TRACE_DB_MEMORY_DIR", str(Path.home() / ".cache" / "trace_db" / "memory")))


def _register(pid: int, reserved: int, owner: int) -> None:
    SHARED.mkdir(parents=True, exist_ok=True)
    (SHARED / f"{pid}.json").write_text(f'{{"pid": {pid}, "reserved": {reserved}, "owner": {owner}}}')


def _unregister(pid: int) -> None:
    (SHARED / f"{pid}.json").unlink(missing_ok=True)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def machine_use(exclude_owner: int | None = None) -> int:
    """Memory held by guarded jobs of other runs on this machine: for each registered job still alive, the larger
    of its reservation and its measured footprint. Entries of dead processes are removed."""
    import json

    total = 0
    for f in SHARED.glob("*.json") if SHARED.exists() else []:
        try:
            e = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not _alive(int(e["pid"])):
            f.unlink(missing_ok=True)
            continue
        if e.get("owner") == exclude_owner:
            continue
        total += max(int(e["reserved"]), memory.footprint(int(e["pid"])))
    return total


class LowMemory(RuntimeError):
    """The system ran short of memory; all jobs were stopped."""


class AlreadyRunning(RuntimeError):
    """Another process holds the lock."""


@dataclass(frozen=True)
class Limits:
    budget: int = 16 * GB  # hard limit: this process plus all of its jobs
    min_free: int = 8 * GB  # stop everything if the system has less than this
    max_swap_growth: int = 1 * GB
    workers: int = 8
    admit: float = 0.8  # reservations may fill this share of the budget
    kill: float = 0.92  # total use that triggers a kill; the rest absorbs growth between polls
    large: float = 0.25  # a job estimated above this share of the budget is large (one at a time)
    poll_s: float = 0.05
    wait_s: float = 60.0  # how long to wait for free memory when nothing is running


@dataclass
class Job:
    id: str
    payload: Any
    estimate: int


@dataclass
class Result:
    id: str
    status: str  # ok | error | crashed | too_big
    value: Any = None
    peak: int = 0
    estimate: int = 0
    seconds: float = 0.0


@dataclass
class _Running:
    job: Job
    proc: Any
    conn: Connection
    reserved: int
    large: bool
    t0: float = field(default_factory=time.monotonic)
    use: int = 0
    peak: int = 0


@contextmanager
def exclusive(path: Path) -> Iterator[None]:
    """Hold an advisory lock on ``path``; the OS releases it even if this process is killed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            fh.seek(0)
            raise AlreadyRunning(f"{path} is held by pid {fh.read().strip() or '?'}") from None
        fh.truncate(0)
        fh.write(str(os.getpid()))
        fh.flush()
        yield


def _exit_with_parent(parent: int) -> None:
    while os.getppid() == parent:
        time.sleep(0.5)
    os._exit(1)


def _child(target: Callable[[Any], Any], payload: Any, conn: Connection, parent: int) -> None:
    # Timed benchmark runs keep the CPU first: every other guarded job (builds, pilots) runs at low priority.
    # trace_db.bench.suite sets TRACE_DB_NICE=0 for its own jobs.
    with contextlib.suppress(OSError):
        os.nice(max(0, int(os.environ.get("TRACE_DB_NICE", "10")) - os.nice(0)))
    threading.Thread(target=_exit_with_parent, args=(parent,), daemon=True).start()
    try:
        out = ("ok", target(payload))
    except Exception as e:  # noqa: BLE001 - reported to the parent
        traceback.print_exc()
        out = ("error", f"{type(e).__name__}: {str(e)[:200]}")
    conn.send(out)
    conn.close()


def _stop(r: _Running) -> None:
    r.proc.kill()
    r.proc.join()
    r.conn.close()


def run(target: Callable[[Any], Any], jobs: list[Job], limits: Limits | None = None) -> Iterator[Result]:
    """Yield one Result per job, in completion order. ``target`` must be a module-level function."""
    lim = limits or Limits()
    ctx = mp.get_context("spawn")
    me = os.getpid()
    cap = int(lim.budget * lim.admit)
    swap0 = memory.swap_used()
    # (reservation, job), largest first; an estimate above the cap means "run it alone"
    todo = sorted(((min(j.estimate, cap), j) for j in jobs), key=lambda x: (-x[0], x[1].id))
    running: list[_Running] = []
    idle_since: float | None = None

    def is_large(n: int) -> bool:
        return n > lim.budget * lim.large

    def pick() -> int | None:
        """Index of the next job that may start now."""
        if not todo or len(running) >= lim.workers:
            return None
        own = memory.footprint(me)
        used = own + sum(max(r.reserved, r.use) for r in running)
        pending = sum(max(0, r.reserved - r.use) for r in running)
        spare = memory.available() - pending - lim.min_free
        # the machine-wide budget, shared with every other guarded run (other experiments, builds, pilots)
        spare = min(spare, int(MACHINE_GB * GB) - machine_use(exclude_owner=me) - used)
        large_running = any(r.large for r in running)
        # Hold room for the next large job, so a stream of small ones cannot starve it.
        hold = todo[0][0] if is_large(todo[0][0]) and not large_running else 0
        for i, (need, _job) in enumerate(todo):
            large = is_large(need)
            if large and large_running:
                continue
            if need > spare:
                continue
            if not running:
                return i
            if used + need + (0 if large else hold) <= cap:
                return i
        return None

    try:
        while todo or running:
            i = pick()
            if i is not None:
                need, job = todo.pop(i)
                recv, send = ctx.Pipe(duplex=False)
                proc = ctx.Process(target=_child, args=(target, job.payload, send, me), daemon=True)
                proc.start()
                send.close()
                _register(proc.pid or 0, need, me)
                running.append(_Running(job, proc, recv, need, is_large(need)))
                idle_since = None
            elif not running:
                now = time.monotonic()
                idle_since = idle_since or now
                if machine_use(exclude_owner=me) > 0:  # others hold the memory: wait for them, however long
                    idle_since = now
                if now - idle_since > lim.wait_s:
                    raise LowMemory(
                        f"{memory.available() / GB:.1f} GB available: no remaining job fits with "
                        f"{lim.min_free / GB:.1f} GB kept free"
                    )

            for r in running:
                r.use = memory.footprint(r.proc.pid)
                r.peak = max(r.peak, r.use)
            free, swap = memory.available(), memory.swap_used() - swap0
            # macOS also moves idle memory to swap while plenty is available; that alone is no shortage
            short = swap > lim.max_swap_growth and free < max(2 * lim.min_free, 16 * GB)
            if running and (free < lim.min_free or short):
                raise LowMemory(f"{free / GB:.1f} GB available, swap grew {swap / GB:.1f} GB")
            if running and memory.footprint(me) + sum(r.use for r in running) > lim.budget * lim.kill:
                r = max(running, key=lambda r: (r.use - r.reserved, r.use))
                alone = len(running) == 1
                _stop(r)
                running.remove(r)
                if alone:
                    yield Result(r.job.id, "too_big", None, r.peak, r.job.estimate, time.monotonic() - r.t0)
                else:
                    todo.append((min(cap, max(2 * r.use, r.reserved)), r.job))
                    todo.sort(key=lambda x: (-x[0], x[1].id))
                continue

            for r in list(running):
                got = None
                if r.conn.poll():
                    try:
                        got = r.conn.recv()
                    except EOFError:
                        got = None
                elif r.proc.is_alive():
                    continue
                r.proc.join()
                _unregister(r.proc.pid)
                r.peak = max(r.peak, r.use)
                r.conn.close()
                running.remove(r)
                status, value = got or ("crashed", f"exit code {r.proc.exitcode}")
                yield Result(r.job.id, status, value, r.peak, r.job.estimate, time.monotonic() - r.t0)
            if running or todo:
                time.sleep(lim.poll_s)
    finally:
        for r in running:
            _stop(r)
            _unregister(r.proc.pid)
