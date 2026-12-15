import os
from pathlib import Path

import pytest

from trace_db.bench import guarded
from trace_db.bench.memory import GB


def _sleep(s: float) -> float:
    import time

    time.sleep(s)
    return s


def test_machine_ledger_counts_other_runs_and_waits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(guarded, "SHARED", tmp_path)
    guarded._register(os.getpid(), 3 * GB, owner=-1)  # another run's job, alive (this process)
    guarded._register(999_999_999, 5 * GB, owner=-1)  # a dead one: dropped
    assert guarded.machine_use() == max(3 * GB, guarded.memory.footprint(os.getpid()))
    assert not (tmp_path / "999999999.json").exists()
    # with the machine budget nearly used by others, a job that does not fit waits; when they leave it runs
    monkeypatch.setattr(guarded, "MACHINE_GB", guarded.machine_use() / GB + 0.5)
    import threading

    threading.Timer(1.0, guarded._unregister, args=(os.getpid(),)).start()
    (r,) = guarded.run(_sleep, [guarded.Job("a", 0.1, 1 * GB)], guarded.Limits(budget=4 * GB, min_free=0, wait_s=0.5))
    assert r.status == "ok" and not list(tmp_path.glob("*.json"))
