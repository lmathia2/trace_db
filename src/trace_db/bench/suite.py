"""Scorecard v4 suite: every frozen query (587) read from the simulated S3, repeated in fresh processes.

One experiment = one candidate store/reader configuration ("arm"), measured the same way every time:

- the S3 server must be running (``s3local serve``); each experiment starts its own proxy (30 ms per request, no
  bandwidth limit, as in the report) on its own port, claimed machine-wide (``ports``) for the experiment, so
  experiments that run at the same time never share a proxy and do not mix counts; each job event records whether
  the proxy was still exclusively ours (``exclusive``), and counts of a shared one are scored as n/a;
- ``reps`` repetitions (default 5); every repetition runs the queries in chunks, each chunk a fresh guarded process
  with the report's tuned S3 settings (12 threads, DuckDB 5 GB, process limit 14.4 GB);
- every query runs twice in a row; the first run is timed (``s_first``, ``ledger.TIMING``) with its own error and
  S3 counts (``error_first``, ``requests_first``, ``mb_first``); the repeat run gives ``s``, the digest and the counts;
- a chunk that is stopped (memory) is retried one query per process; a query that still fails is a failed row;
- each row: qid, class, variant, rep, s, s_first, right (digest equals the frozen answer), digest, error, requests,
  mb and requests/MB by file kind for the counted run, and the process peak (peak_gb, sampled) during it.
  Nothing else is kept (no answers, no copied logs).
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from trace_db.bench import guarded, ledger, paths, peaks, ports, s3local, warmup
from trace_db.bench.memory import GB

QUERIES = paths.SHARED / "workload" / "v3-full" / "queries.json"
THREADS, DUCK_GB, PROCESS_GB = 12, 5.0, 14.4  # tuned.CHOSEN["indexed", True] and tuned.LIMIT_GB
CHUNK = 40
FOOTERS = "SET GLOBAL parquet_metadata_cache = true"


def query_path(exp_id: str | None = None) -> Path:
    """The query file of an experiment: the one recorded in its setup.json (``queries.path``), else the frozen set."""
    if exp_id:
        setup = ledger.ROOT / exp_id / "setup.json"
        if setup.exists() and (q := (json.loads(setup.read_text()).get("queries") or {}).get("path")):
            return Path(q)
    return QUERIES


def queries(exp_id: str | None = None) -> list[dict[str, Any]]:
    return list(json.loads(query_path(exp_id).read_text())["queries"])


def _connect(spec: dict[str, Any], port: int) -> Any:
    from trace_db.bench.adapters.parquet_indexed import IndexedConn
    from trace_db.bench.adapters.parquet_unnested import UnnestedConn

    st = spec.get("settings", {})
    IndexedConn.POOL = int(st.get("pool", 16))
    IndexedConn.REQUESTS = int(st.get("s3_requests", 64))
    IndexedConn.ERRTEXT = bool(st.get("errtext", False))
    if spec["reader"] == "indexed":
        conn: Any = IndexedConn(spec["root"], "warm", THREADS, DUCK_GB, port)
    else:
        UnnestedConn.LOCAL = dict(spec.get("local", {}))
        UnnestedConn.BLOCKED = bool(st.get("blocked", False))
        UnnestedConn.PIPELINE = bool(st.get("pipeline", False))
        UnnestedConn.PROJECT = bool(st.get("steps_projection", False))
        UnnestedConn.EAGER_INPUT = bool(st.get("eager_input", False))
        UnnestedConn.PREWARM = bool(st.get("steps_prewarm", False))
        UnnestedConn.TEXTIDX = bool(st.get("textidx", False))
        UnnestedConn.CPU = int(st.get("cpu_threads", 12))
        UnnestedConn.BUDGET = int(float(st.get("budget_mb", 256)) * (1 << 20))
        UnnestedConn.SPAN = int(float(st.get("span_mb", 8)) * (1 << 20))
        conn = UnnestedConn(spec["root"], "warm", THREADS, DUCK_GB, port)
    conn.con.execute(FOOTERS)
    return conn


def _warm(conn: Any, arm: ledger.Arm, port: int, rep: int, first: str) -> None:
    """Service mode (s3-v6): the process runs the warm-up set once, untimed and unchecked (an error is not a result
    here), before its timed queries; S3 counts are reset after it. Its seconds are the ``warmup`` event."""
    t0 = time.perf_counter()
    qs = warmup.load()
    errors = 0
    for w in qs:
        try:
            conn.run(w)
        except Exception:  # noqa: BLE001 - warm-up results are not used
            errors += 1
    s3local.counts(reset=True, port=port)
    arm.event("warmup", rep=rep, first=first, warmup_s=round(time.perf_counter() - t0, 3), queries=len(qs),
              errors=errors)  # fmt: skip


def _job(a: dict[str, Any]) -> int:
    from trace_db.bench import workload_pool
    from trace_db.bench.workload import digest

    port = a["port"]
    conn = _connect(a["spec"], port)
    exp = ledger.load(a["exp"])
    arm = exp.arm(a["arm"])
    if ledger.instrument_of(exp.meta) in warmup.INSTRUMENTS:
        _warm(conn, arm, port, a["rep"], a["queries"][0]["qid"])
    for q in a["queries"]:
        row: dict[str, Any] = {"qid": q["qid"], "class": q["class"], "variant": q["params"].get("variant"),
                               "rep": a["rep"], "error": None}  # fmt: skip

        sample: dict[str, Any] = {}

        def once(q: dict[str, Any] = q, sample: dict[str, Any] = sample) -> tuple[float, str | None, str | None]:
            s3local.counts(reset=True, port=port)
            t0 = time.perf_counter()
            with peaks.Sampler() as sm:
                try:
                    raw = conn.run(q)
                    out: tuple[float, str | None, str | None] = (
                        round(time.perf_counter() - t0, 4),
                        digest(workload_pool.normalize(q["class"], raw)),
                        None,
                    )
                except Exception as e:  # an engine's own error is a result
                    out = round(time.perf_counter() - t0, 4), None, f"{type(e).__name__}: {e}"[:200]
            sample.update(sm.__dict__)
            return out

        first, _, err_first = once()  # the timed run (ledger.TIMING); a transient failure here reruns the row
        n_first = s3local.counts(port=port)
        retries = 0
        while True:  # a transient S3 failure is retried (twice), not counted
            t, d, err = once()
            n = s3local.counts(port=port, log=True)
            if err is None or not ledger.transient({"error": err}) or retries == 2:
                break
            retries += 1
        row |= {
            "digest": d,
            "error": err,
            "retries": retries,
            "error_first": err_first,
            "requests_first": n_first["requests"],
            "mb_first": round(n_first["bytes_out"] / 1e6, 2),
        }
        times = [first, t]
        row |= {
            "s": times[1],
            "s_first": times[0],
            "right": row["error"] is None and row["digest"] == q["expected"]["digest"],
            "requests": n["requests"],
            "mb": round(n["bytes_out"] / 1e6, 2),
            "kinds": {k: [v[0], round(v[1] / 1e6, 2)] for k, v in n.get("kinds", {}).items()},
            # process footprint sampled every 20 ms during the counted run (GB); the start is what earlier queries
            # of the same process left behind
            "peak_gb": round(sample["peak_bytes"] / GB, 2),
            "start_gb": round(sample["start_bytes"] / GB, 2),
        }
        if os.environ.get("TRACE_DB_PHASES"):  # pilots: highest footprint of each phase of the query (GB)
            row["phases"] = {k: round(v / GB, 2) for k, v in sample["phases"].items()}
            row["phase_s"] = {k: round(v, 2) for k, v in sample["seconds"].items()}
        arm.query(row)
        arm.requests(q["qid"], a["rep"], n.get("log", []))
    conn.close()
    return len(a["queries"])


def _proxy_cmd(port: int, model: dict[str, Any] | None) -> list[str]:
    """The command of a proxy: the default model, or the experiment's own (``s3_model``)."""
    extra = ["--model-json", json.dumps(model)] if model else []
    return [sys.executable, "-m", "trace_db.bench.s3local", "proxy", "--port", str(port), *extra]


def _proxy(owner: str, port: int, *, strict: bool = False,
           model: dict[str, Any] | None = None) -> tuple[subprocess.Popen[bytes] | None, int]:  # fmt: skip
    """Claim a proxy port for ``owner`` (the experiment) and make sure a proxy runs on it. Returns the proxy process
    (None if one this experiment left behind is reused) and the port actually used: the first free unclaimed port
    from ``port`` on. A proxy someone else claimed, or that nobody claimed, is never shared (``strict``: an error)."""
    port, reuse = ports.acquire(owner, port, strict=strict)
    if reuse:
        return None, port
    p = subprocess.Popen(_proxy_cmd(port, model), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)  # fmt: skip
    if not _wait_up(port):
        p.kill()
        ports.release(port, owner)
        raise SystemExit(f"proxy on {port} did not start")
    return p, port


def _wait_up(port: int) -> bool:
    for _ in range(50):
        try:
            s3local.counts(port=port)
            return True
        except OSError:
            time.sleep(0.2)
    return False


def _stop_proxy(proxy: subprocess.Popen[bytes] | None, port: int) -> None:
    """Stop whatever serves ``port`` (our handle, or by listener when the proxy was left by an earlier run)."""
    if proxy is not None:
        proxy.terminate()
        try:
            proxy.wait(5)
        except subprocess.TimeoutExpired:
            proxy.kill()
            proxy.wait()
    out = subprocess.run(["lsof", "-t", "-a", f"-iTCP:{port}-{port + 1}", "-sTCP:LISTEN"], capture_output=True,
                         text=True).stdout  # fmt: skip
    for pid in out.split():  # a parent whose workers died, or workers that outlived it
        with contextlib.suppress(OSError):
            os.kill(int(pid), 9)
    for _ in range(50):
        if not ports.listening(port):
            return
        time.sleep(0.2)


def ensure_proxy(proxy: subprocess.Popen[bytes] | None, port: int, owner: str, log: ledger.Arm | None = None,
                 model: dict[str, Any] | None = None) -> tuple[subprocess.Popen[bytes] | None, bool]:  # fmt: skip
    """Check the proxy with a cheap request (a few seconds); if it does not answer, restart it on the same port (we
    own the claim) and record a ``proxy_restart`` event. Returns the proxy process and whether it was restarted."""
    if s3local.healthy(port):
        return proxy, False
    t0 = time.time()
    _stop_proxy(proxy, port)
    p = subprocess.Popen(_proxy_cmd(port, model), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                         start_new_session=True)  # fmt: skip
    ok = _wait_up(port) and s3local.healthy(port)
    if log is not None:
        log.event("proxy_restart", port=port, ok=ok, seconds=round(time.time() - t0, 1), pid=p.pid)
    if not ok:
        p.kill()
        raise SystemExit(f"proxy on {port} could not be restarted")
    return p, True


def _requeue_if_proxy_died(proxy: subprocess.Popen[bytes] | None, port: int, owner: str, log: ledger.Arm, rep: int,
                           chunk: list[dict[str, Any]], a: dict[str, Any], limits: guarded.Limits,
                           model: dict[str, Any] | None = None) -> subprocess.Popen[bytes] | None:  # fmt: skip
    """After a job: if the proxy is down now, the failed queries of the job failed because of it, not the reader's:
    mark them transient (a resume reruns them), restart the proxy, and run them again once."""
    if s3local.healthy(port):
        return proxy
    qids = {q["qid"] for q in chunk}
    bad = [r for r in ledger.dedupe(log.rows()) if r.get("rep") == rep and r["qid"] in qids and r.get("error")
           and not ledger.transient(r)]  # fmt: skip
    for r in bad:
        log.query({"qid": r["qid"], "class": r["class"], "variant": r.get("variant"), "rep": rep, "s": None,
                   "right": False, "digest": None,
                   "error": f"TimeoutError: simulated S3 proxy was down ({r['error'][:100]})"})  # fmt: skip
    proxy, _ = ensure_proxy(proxy, port, owner, log, model)
    again = [q for q in chunk if q["qid"] in {r["qid"] for r in bad}]
    if again:
        _guarded(guarded.Job(f"{owner}-{rep}-redo", a | {"queries": again}, int(13 * GB)), limits)
    return proxy


def _peaks(arm: ledger.Arm) -> dict[str, float]:
    """Largest measured peak (GB) per chunk, keyed by its first qid (and by its index, for older events)."""
    out: dict[str, float] = {}
    for e in ledger._jsonl(arm.dir / "trace.jsonl"):
        if e.get("kind") == "job" and e.get("peak_gb") is not None and e.get("status") == "ok" and "qid" not in e:
            for k in (e.get("first"), f"#{e.get('chunk')}"):
                if k:
                    out[k] = max(out.get(k, 0.0), e["peak_gb"])
    return out


def _estimate(seen: dict[str, float], first: str, i: int) -> int:
    """Reserve 1.5x what this chunk used before (at least 1 GB); 13 GB for a chunk never measured."""
    p = seen.get(first, seen.get(f"#{i}"))
    return int(13 * GB) if p is None else int(max(1.0, 1.5 * p) * GB)


def _guarded(job: guarded.Job, limits: guarded.Limits) -> guarded.Result:
    """One job; if the machine runs short of memory (all jobs stopped), wait and try again instead of dying."""
    while True:
        try:
            (r,) = guarded.run(_job, [job], limits)
            return r
        except guarded.LowMemory:
            time.sleep(60)


TIMED = 1  # timed runs (suites, pilots, service benches) at once on this machine: one, so timings never overlap


def _timed_others() -> set[int]:
    """Processes holding a timed slot (registered in the shared ``timed`` folder), other than this one.

    Only registered slots count. A run still waiting for the slot holds nothing, so two waiters never block each
    other (counting unregistered suite processes, as before, made two waiting suites wait on each other forever)."""
    d = guarded.SHARED / "timed"
    pids = set()
    for f in d.glob("*") if d.exists() else []:
        if not f.name.isdigit():
            continue
        pid = int(f.name)
        if pid != os.getpid() and guarded._alive(pid):
            pids.add(pid)
        elif pid != os.getpid():
            f.unlink(missing_ok=True)
    return pids


def _take_timed_slot() -> Path:
    """Wait until fewer than TIMED other timed runs hold a slot, then hold one (released by ``unlink``). The check and
    the registration happen under one file lock, so two waiters cannot both take the same free slot."""
    import fcntl

    d = guarded.SHARED / "timed"
    d.mkdir(parents=True, exist_ok=True)
    f = d / str(os.getpid())
    while True:
        with open(guarded.SHARED / "timed.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if len(_timed_others()) < TIMED:
                f.write_text("")
                return f
        time.sleep(30)


def run(exp_id: str, spec: dict[str, Any], *, arm: str = "main", reps: int = 5, port: int = 8400,
        only: list[str] | None = None, strict: bool = False, force_reps: bool = False) -> int:  # fmt: skip
    """Run the suite into the experiment's arm (``ledger.start`` must have made the experiment). Returns the proxy
    port used (the first free one from ``port``; also written to run.json)."""
    exp = ledger.load(exp_id)
    qs = [q for q in queries(exp_id) if not only or q["qid"] in only]
    os.environ["TRACE_DB_NICE"] = "0"  # timed: normal CPU priority, never paused by the governor
    slot = _take_timed_slot()
    model = exp.meta.get("s3_model")  # the experiment's own S3 model, if it has one
    inst = ledger.instrument_of(exp.meta) if model else s3local.INSTRUMENT
    proxy, port = _proxy(exp_id, port, strict=strict, model=model)
    rj = ledger.ROOT / exp_id / ("run.json" if arm == "main" else f"run-{arm}.json")
    rj.write_text(json.dumps((json.loads(rj.read_text()) if rj.exists() else {"pid": os.getpid(), "at": time.time()})
                             | {"port": port, "arm": arm}))  # fmt: skip
    limits = guarded.Limits(budget=int(PROCESS_GB * GB), min_free=8 * GB, workers=1)
    log = exp.arm(arm)
    try:
        for rep in range(reps):
            done = {r["qid"] for r in ledger.dedupe(log.rows()) if r.get("rep") == rep and not ledger.transient(r)}
            todo = [q for q in qs if q["qid"] not in done]
            log.event("rep", rep=rep, todo=len(todo), load=os.getloadavg()[0])
            seen = _peaks(log)
            for i in range(0, len(todo), CHUNK):
                chunk = todo[i : i + CHUNK]
                a = {"exp": exp_id, "arm": arm, "spec": spec, "port": port, "rep": rep}
                proxy, _ = ensure_proxy(proxy, port, exp_id, log, model)
                est = _estimate(seen, chunk[0]["qid"], i if len(todo) == len(qs) else -1)  # same split only
                r = _guarded(guarded.Job(f"{exp_id}-{rep}-{i}", a | {"queries": chunk}, est), limits)
                log.event("job", rep=rep, chunk=i, first=chunk[0]["qid"], status=r.status,
                          peak_gb=round(r.peak / GB, 2), reserved_gb=round(est / GB, 1),
                          load=round(os.getloadavg()[0], 1), port=port,
                          instrument=inst, exclusive=ports.holds(port, exp_id))  # fmt: skip
                proxy = _requeue_if_proxy_died(proxy, port, exp_id, log, rep, chunk, a, limits, model)
                if r.status == "ok":
                    continue
                have = {x["qid"] for x in ledger.dedupe(log.rows()) if x.get("rep") == rep and not ledger.transient(x)}
                for q in (q for q in chunk if q["qid"] not in have):
                    proxy, _ = ensure_proxy(proxy, port, exp_id, log, model)
                    r1 = _guarded(guarded.Job(q["qid"], a | {"queries": [q]}, int(13 * GB)), limits)
                    log.event("job", rep=rep, qid=q["qid"], status=r1.status, peak_gb=round(r1.peak / GB, 2),
                              port=port, instrument=inst,
                              exclusive=ports.holds(port, exp_id))  # fmt: skip
                    if r1.status != "ok":
                        log.query({"qid": q["qid"], "class": q["class"], "variant": q["params"].get("variant"),
                                   "rep": rep, "s": None, "right": False, "digest": None,
                                   "error": f"{r1.status}: {str(r1.value)[:150]}"})  # fmt: skip
            if (
                rep + 1 >= ledger.MIN_REPS
                and rep + 1 < reps
                and not only
                and not force_reps
                and ledger.enough(exp_id, arm)
            ):
                log.event("stop", after_reps=rep + 1, why="comparison settled or nothing to compare with")
                break
    finally:
        slot.unlink(missing_ok=True)
        if proxy:
            proxy.terminate()  # the proxy may have been restarted: this is the current one
            ports.release(port, exp_id)  # a reused proxy keeps its claim (stale once we exit): the next resume takes it
    return port


def launch(exp_id: str, title: str, question: str, spec: dict[str, Any], *, parent: str | None, store_gb: float,
           index_gb: float, reps: int = 5, port: int = 8400,
           remeasure_of: str | None = None, evaluate_against: str | None = None,
           s3_model: dict[str, Any] | None = None, only: list[str] | None = None,
           query_file: str | None = None) -> dict[str, Any]:  # fmt: skip
    """Make the experiment, mark it running in the queue, run the suite, score it and decide keep or discard.
    ``s3_model``: a simulated S3 model of its own for this experiment (instrument ``s3-v5/<label>``, see
    ``s3local.override_tag``); ``only``: the qids to run (a fixed subset).
    With ``evaluate_against`` (an evaluation run, not a loop candidate; "" = nothing to compare with):
    all ``reps`` repetitions run (no early stop),
    the result is compared with that experiment (``ledger.evaluate``: vs_<id>.json, the verdict ``decide`` would
    give, information only) and best.json and decisions.jsonl are never touched.
    ``query_file`` (a queue entry's ``queries``): another query file (same format as the frozen set) for this
    experiment; its path and sha256 are recorded in setup.json. Default: the frozen set."""
    qpath = Path(query_file) if query_file else QUERIES
    if (ledger.ROOT / exp_id / "experiment.json").exists():
        exp = ledger.load(exp_id)  # resume: repetitions and chunks already written are skipped
    else:
        exp = ledger.start(title, question, {"main": spec | {"store_gb": store_gb, "index_gb": index_gb}},
                           parent=parent, queries=qpath, exp_id=exp_id,
                           total=reps * sum(1 for q in json.loads(qpath.read_text())["queries"]
                                            if not only or q["qid"] in only),
                           s3_model=s3_model,
                           command=[sys.executable, "-m", "trace_db.bench.suite", exp_id])  # fmt: skip
    (ledger.ROOT / exp_id / "run.json").write_text(json.dumps({"pid": os.getpid(), "port": port, "at": time.time()}))
    ledger.set_status(exp_id, "running", started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    evaluating = evaluate_against is not None  # "" is an evaluation without a reference
    run(exp_id, spec, reps=reps, port=port, only=only, force_reps=evaluating)  # run.json: the port claimed
    # decide only against a decided parent
    while parent and not remeasure_of and not evaluating and not (ledger.ROOT / parent / "scorecard.json").exists():
        time.sleep(60)
    card = ledger.score(exp)
    if evaluating:
        ev = ledger.evaluate(exp_id, evaluate_against)
        exp.finish(f"EVALUATED vs {evaluate_against or 'nothing'} (would be {ev['would_be']}): {ev['why']}")
        ledger.set_status(exp_id, "done", finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          decision=f"EVALUATED (would be {ev['would_be']})")  # fmt: skip
        return card
    if remeasure_of:  # same code on a new instrument: scored, not judged; the best's re-measure is the new best
        why = f"REMEASURE of {remeasure_of} on {ledger.instrument_of(exp.meta)}"
        if ledger.best() == remeasure_of:
            (ledger.ROOT / "best.json").write_text(json.dumps({"id": exp_id, "since": ledger._now()}))
            why += "; current best on this instrument"
        exp.finish(why)
        ledger.set_status(exp_id, "done", finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                          decision="REMEASURE")  # fmt: skip
        return card
    # a resume pass re-decides against the best it was first decided against, never against itself
    d = ledger.decide(exp_id, against=ledger.decided_against(exp_id) or None)
    exp.finish(f"{d['status']}: {d['why']}")
    ledger.set_status(exp_id, "done", finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), decision=d["status"])
    return card


def run_arm(exp_id: str, arm: str, reps: int, port: int) -> int:
    """Measure an extra arm of a finished experiment (same store and reader as ``main``), for example one only to
    count requests and bytes on a proxy of its own. Not scored or decided here: ``ledger.use_counts`` does that."""
    exp = ledger.load(exp_id)
    meta = exp.meta
    own = meta["arms"].get(arm) or meta["arms"]["main"]
    spec = {k: v for k, v in own.items() if k not in ("store_gb", "index_gb")}
    if arm not in meta["arms"]:
        exp._write_meta(meta | {"arms": meta["arms"] | {arm: meta["arms"]["main"]}})
    return run(exp_id, spec, arm=arm, reps=reps, port=port)


def main() -> None:
    import argparse

    os.environ["TRACE_DB_NICE"] = "0"  # timed runs keep normal priority; builds and pilots run below them

    ap = argparse.ArgumentParser(description="run the v4 suite for one queued experiment")
    ap.add_argument("exp")
    ap.add_argument("--port", type=int, default=8400)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--arm", default="main", help="an extra arm of a finished experiment (run only, not decided)")
    a = ap.parse_args()
    if a.arm != "main":
        run_arm(a.exp, a.arm, a.reps, a.port)
        return
    e = next(x for x in ledger.queue() if x["id"] == a.exp)
    launch(a.exp, e["title"], e["question"], e["spec"], parent=e.get("parent"), store_gb=e["store_gb"],
           index_gb=e["index_gb"], reps=a.reps, port=a.port, remeasure_of=e.get("remeasure_of"),
           evaluate_against=e.get("evaluate_against"), s3_model=e.get("s3_model"), only=e.get("only"),
           query_file=e.get("queries"))  # fmt: skip


if __name__ == "__main__":
    main()
