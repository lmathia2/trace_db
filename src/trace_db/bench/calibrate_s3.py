"""Calibration of the simulated S3: aggregate GB/s of ranged GETs (8 MB) at several concurrencies, through a proxy of
the current model, through one old-style process (``--legacy``: the pre-v5 single event loop is not kept, so use a
worker count of 1 with the model's total set very high) and straight to the server (the machine's own ceiling).

    python -m trace_db.bench.calibrate_s3 --port 9040 [--workers N] [--direct] [--total-mb-s X]

Sizes only: no key, path or content is printed."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from trace_db.bench import ports, s3local

SPAN = 8_000_000
ROOT = Path(os.environ.get("TRACE_DB_CAL_STORE", "data/stores/v3-full/parquet_unnested/batches/00000/shards"))


def _client(args: tuple[int, int, int, list[tuple[str, int]], int]) -> tuple[int, float]:
    port, threads, n, files, seed = args
    place = s3local.Place("s3://traces/unnested", port)
    rnd = random.Random(seed)
    jobs = []
    for _ in range(n):
        name, size = rnd.choice(files)
        lo = rnd.randrange(0, size - SPAN)
        jobs.append((f"s3://traces/unnested/batches/00000/shards/{name}/strings.parquet", f"{lo}-{lo + SPAN - 1}"))
    place.fetch(*jobs[0])
    with ThreadPoolExecutor(threads) as ex:
        t = time.perf_counter()
        got = sum(len(b) for b in ex.map(lambda j: place.fetch(*j), jobs))
        return got, time.perf_counter() - t


def run(port: int, conc: int, per_conn: int, procs: int) -> tuple[float, float]:
    """(aggregate GB/s, mean MB/s per connection) with ``conc`` simultaneous connections."""
    names = sorted(os.listdir(ROOT))[:60]
    files = [(n, (ROOT / n / "strings.parquet").stat().st_size) for n in names]
    procs = min(procs, conc)
    per = [conc // procs + (i < conc % procs) for i in range(procs)]
    jobs = [(port, per[i], per[i] * per_conn, files, i) for i in range(procs)]
    with mp.get_context("spawn").Pool(procs) as pool:
        t = time.perf_counter()
        res = pool.map(_client, jobs)
        wall = time.perf_counter() - t
    total = sum(g for g, _ in res)
    return total / max(wall - 0.0, 1e-9) / 1e9, total / wall / conc / 1e6


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=9040)
    ap.add_argument("--workers", type=int, default=s3local.WORKERS)
    ap.add_argument("--direct", action="store_true", help="no proxy: the server itself")
    ap.add_argument("--total-mb-s", type=float, default=s3local.MODEL["total_mb_s"])
    ap.add_argument("--conc", type=int, nargs="*", default=[1, 16, 64, 192])
    ap.add_argument("--attach", type=int, help="measure a proxy that already runs on this port (e.g. the old one)")
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    p = None
    port = s3local.PORT if a.direct else a.attach or a.port
    if not a.direct and not a.attach:
        assert ports.claim(a.port, "calibrate"), "port busy"
        env = dict(os.environ, TRACE_DB_PROXY_WORKERS=str(a.workers))
        p = subprocess.Popen([sys.executable, "-m", "trace_db.bench.s3local", "proxy", "--port", str(a.port),
                              "--total-mb-s", str(a.total_mb_s)], env=env, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)  # fmt: skip
        for _ in range(50):
            try:
                s3local.counts(port=a.port)
                break
            except OSError:
                time.sleep(0.2)
    try:
        for c in a.conc:
            gbs, per = run(port, c, max(2, 400 // c), a.procs)
            print(
                f"workers {a.workers if not a.direct else '-'} direct {a.direct} conc {c:4d}: {gbs:6.2f} GB/s,"
                f" {per:6.1f} MB/s per connection",
                flush=True,
            )
    finally:
        if p:
            p.terminate()
            p.wait()
            ports.release(a.port, "calibrate")


if __name__ == "__main__":
    main()
