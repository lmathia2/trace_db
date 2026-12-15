"""CPU governor: keep timed benchmark runs (and the person using the machine) free of CPU contention.

Every few seconds it reads the CPU use of every process (``ps``). When the machine as a whole uses more than
``--high`` cores, it pauses (SIGSTOP) the busiest background job: a process of this project's Python running at a
lowered priority (nice > 0), which is how guarded builds, uploads and analyses run (``TRACE_DB_NICE``). Timed
suites run at normal priority and are never paused. When use falls below ``--low`` cores, it resumes (SIGCONT) the
job paused first. A paused job keeps its memory and simply continues later. On exit every paused job is resumed.

    python -m trace_db.bench.governor --high 11 --low 8
"""

from __future__ import annotations

import argparse
import contextlib
import os
import signal
import subprocess
import sys
import time

MARK = "trace_db"  # only processes whose command line names this project's venv or modules


def _ps() -> list[tuple[int, int, float, str]]:
    out = subprocess.run(["ps", "-axo", "pid=,nice=,%cpu=,command="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            try:
                rows.append((int(parts[0]), int(parts[1]), float(parts[2]), parts[3]))
            except ValueError:
                continue
    return rows


def _background(cmd: str, nice: int) -> bool:
    return nice > 0 and "python" in cmd and (MARK in cmd or "multiprocessing" in cmd) and "governor" not in cmd


def run(high: float, low: float, every: float = 5.0) -> None:
    paused: list[int] = []

    def resume_all(*_: object) -> None:
        for pid in paused:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGCONT)
        sys.exit(0)

    signal.signal(signal.SIGTERM, resume_all)
    signal.signal(signal.SIGINT, resume_all)
    while True:
        rows = _ps()
        alive = {p for p, *_ in rows}
        paused[:] = [p for p in paused if p in alive]
        cores = sum(c for _, _, c, _ in rows) / 100
        if cores > high:
            cand = sorted(((c, p) for p, n, c, cmd in rows if _background(cmd, n) and p not in paused), reverse=True)
            if cand and cand[0][0] > 20:
                os.kill(cand[0][1], signal.SIGSTOP)
                paused.append(cand[0][1])
                print(f"{time.strftime('%H:%M:%S')} {cores:.1f} cores: paused {cand[0][1]}", flush=True)
        elif cores < low and paused:
            pid = paused.pop(0)
            try:
                os.kill(pid, signal.SIGCONT)
                print(f"{time.strftime('%H:%M:%S')} {cores:.1f} cores: resumed {pid}", flush=True)
            except ProcessLookupError:
                pass
        time.sleep(every)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--high", type=float, default=11.0, help="pause background jobs above this many busy cores")
    ap.add_argument("--low", type=float, default=8.0, help="resume them below this many")
    ap.add_argument("--every", type=float, default=5.0)
    a = ap.parse_args()
    run(a.high, a.low, a.every)


if __name__ == "__main__":
    main()
