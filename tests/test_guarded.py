"""The memory-guarded runner: total use stays under the budget even when estimates are wrong."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from trace_db.bench import memory
from trace_db.bench.guarded import AlreadyRunning, Job, Limits, LowMemory, exclusive, run

MB = 1024**2


def _hold(p: dict[str, Any]) -> str:
    """Allocate ``mb`` of touched memory in steps, hold it briefly, log start and end."""
    log = Path(p["log"])
    with open(log, "a") as fh:
        fh.write(f"start {p['id']}\n")
    held = []
    for _ in range(p["mb"] // 16):
        held.append(os.urandom(16 * MB))  # incompressible, every page touched
        time.sleep(0.005)
    time.sleep(p.get("sleep", 0.2))
    with open(log, "a") as fh:
        fh.write(f"end {p['id']}\n")
    return str(p["id"])


def _fail(_p: Any) -> None:
    raise ValueError("bad input")


def _die(_p: Any) -> None:
    os._exit(7)


def _limits(budget_mb: int, **kw: Any) -> Limits:
    # the budget covers this test process too
    return Limits(budget=memory.footprint(os.getpid()) + budget_mb * MB, min_free=0, max_swap_growth=1 << 50, **kw)


def _job(tmp: Path, name: str, mb: int, est_mb: int, **kw: Any) -> Job:
    return Job(name, {"id": name, "mb": mb, "log": str(tmp / "log"), **kw}, est_mb * MB)


class _Watch:
    """Sample this process plus its children from a thread; keep the highest total."""

    def __enter__(self) -> _Watch:
        import multiprocessing as mp

        self.peak, self.stop = 0, False

        def loop() -> None:
            while not self.stop:
                pids = [os.getpid(), *(p.pid for p in mp.active_children() if p.pid)]
                self.peak = max(self.peak, sum(memory.footprint(x) for x in pids))
                time.sleep(0.01)

        self.t = threading.Thread(target=loop, daemon=True)
        self.t.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop = True
        self.t.join()


def test_probes_see_an_allocation() -> None:
    before = memory.footprint(os.getpid())
    held = os.urandom(64 * MB)
    assert memory.footprint(os.getpid()) - before > 50 * MB
    assert memory.peak_footprint(os.getpid()) >= before + 50 * MB
    assert memory.available() > 0 and memory.swap_used() >= 0
    assert len(held) == 64 * MB


def test_underestimated_jobs_never_exceed_the_budget_and_all_finish(tmp_path: Path) -> None:
    """The crash scenario: every job needs far more than estimated, and together more than fits."""
    lim = _limits(900, workers=6)
    jobs = [_job(tmp_path, f"j{i}", 320, 20) for i in range(6)]
    with _Watch() as w:
        res = list(run(_hold, jobs, lim))
    assert sorted(r.id for r in res if r.status == "ok") == [f"j{i}" for i in range(6)]
    assert w.peak <= lim.budget


def test_job_that_cannot_fit_alone_is_reported_and_the_rest_finish(tmp_path: Path) -> None:
    lim = _limits(500, workers=3)
    jobs = [_job(tmp_path, "huge", 4000, 10_000), _job(tmp_path, "a", 32, 60), _job(tmp_path, "b", 32, 60)]
    with _Watch() as w:
        res = {r.id: r.status for r in run(_hold, jobs, lim)}
    assert res == {"huge": "too_big", "a": "ok", "b": "ok"}
    assert w.peak <= lim.budget


def test_large_jobs_run_one_at_a_time(tmp_path: Path) -> None:
    lim = _limits(2000, workers=4)
    list(run(_hold, [_job(tmp_path, f"L{i}", 16, 700) for i in range(3)], lim))
    ev = [x.split()[0] for x in (tmp_path / "log").read_text().splitlines()]
    assert ev == ["start", "end"] * 3


def test_errors_and_crashes_are_reported_per_job() -> None:
    assert [(r.status, r.value) for r in run(_fail, [Job("x", None, MB)], _limits(500))] == [
        ("error", "ValueError: bad input")
    ]
    assert [(r.status, r.value) for r in run(_die, [Job("x", None, MB)], _limits(500))] == [("crashed", "exit code 7")]


def test_stops_everything_when_the_system_runs_short(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import multiprocessing as mp

    lim = Limits(budget=memory.footprint(os.getpid()) + 900 * MB, min_free=100 * MB, workers=2)
    t0 = time.monotonic()
    monkeypatch.setattr(memory, "available", lambda: 10_000 * MB if time.monotonic() - t0 < 1 else 50 * MB)
    with pytest.raises(LowMemory):
        list(run(_hold, [_job(tmp_path, f"j{i}", 32, 60, sleep=30) for i in range(2)], lim))
    assert not mp.active_children()
    assert time.monotonic() - t0 < 10


def test_does_not_start_without_free_memory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "available", lambda: 120 * MB)
    lim = Limits(budget=memory.footprint(os.getpid()) + 900 * MB, min_free=100 * MB, wait_s=0.2)
    with pytest.raises(LowMemory):
        list(run(_hold, [_job(tmp_path, "j", 32, 60)], lim))
    assert not (tmp_path / "log").exists()


def test_second_holder_is_refused_and_the_lock_is_released(tmp_path: Path) -> None:
    with exclusive(tmp_path / "lock"), pytest.raises(AlreadyRunning), exclusive(tmp_path / "lock"):
        pass
    with exclusive(tmp_path / "lock"):
        pass
