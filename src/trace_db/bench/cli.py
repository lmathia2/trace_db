"""``trace-bench``: build corpora and workloads, ingest stores, run scorecards."""

from __future__ import annotations

import argparse

from trace_db.bench import paths


def _fetch(args: argparse.Namespace) -> None:
    from huggingface_hub import hf_hub_download

    from trace_db.bench.corpus import SOURCE_REPO, SOURCE_REVISION

    for i in range(9):
        f = f"data/train/{i:04d}.parquet"
        hf_hub_download(SOURCE_REPO, f, repo_type="dataset", revision=SOURCE_REVISION,
                        local_dir=paths.RAW_EXGENTIC.parents[1])  # fmt: skip
        print("ok", f)


def _fetch_all(args: argparse.Namespace) -> None:
    """Download every pinned source in the catalog to data/raw/hf/<owner>__<name>/ (needs network)."""
    import hashlib
    import json
    import urllib.request

    from trace_db.bench.sources.catalog import URL_SOURCES, all_sources, local_dir_name

    for u in URL_SOURCES:
        dest = paths.SHARED / "raw" / "url" / u.name / u.url.rsplit("/", 1)[1]
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == u.sha256:
            print("have", u.name)
            continue
        if args.only and u.name not in args.only:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print("fetch", u.name, flush=True)
        urllib.request.urlretrieve(u.url, dest)
        got = hashlib.sha256(dest.read_bytes()).hexdigest()
        if got != u.sha256:
            dest.unlink()
            raise SystemExit(f"checksum mismatch for {u.name}: {got}")
        print("ok", u.name, flush=True)
    root = paths.SHARED / "raw" / "hf"
    from trace_db.bench.sources.catalog import SOURCES, tagged_sources
    from trace_db.bench.sources.fetch import fetch_repo

    pinned = {s.repo for s in SOURCES}
    chosen = [s for s in tagged_sources() if s.repo not in pinned] if args.tagged_only else list(all_sources())
    for s in chosen:
        if args.only and s.repo not in args.only:
            continue
        if args.max_gb is not None and s.gb > args.max_gb:
            print("skip (size)", s.repo, s.gb)
            continue
        dest = root / local_dir_name(s.repo)
        done = dest / ".fetched.json"
        if done.exists() and json.loads(done.read_text()).get("revision") == s.revision:
            print("have", s.repo)
            continue
        print("fetch", s.repo, s.revision[:7], f"{s.gb} GB", flush=True)
        try:
            method = fetch_repo(s.repo, s.revision, dest, args.workers)
        except Exception as e:  # keep going; a rerun retries only what is not marked fetched
            print("FAIL", s.repo, type(e).__name__, str(e)[:200], flush=True)
            continue
        print("ok", s.repo, method, flush=True)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="trace-bench")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download the pinned Exgentic traces-v2 shards (needs network)")
    po = sub.add_parser("pool", help="convert every downloaded source into the v3 pool (resumable)")
    po.add_argument("--workers", type=int, default=8, help="most processes at once; memory may allow fewer")
    po.add_argument("--max-gb", type=float, default=16.0, help="hard memory limit for the whole build")
    po.add_argument("--min-free-gb", type=float, default=8.0, help="stop if the system has less free memory")
    po.add_argument("--limit", type=int, help="convert only the first N remaining tasks")
    po.add_argument("--only", help="substring of repo names to restrict to")
    po.add_argument("--exclude", help="substring of repo names to leave out")
    lp = sub.add_parser("load-pool", help="load the whole v3 pool into Parquet (checked, resumable)")
    lp.add_argument("--workers", type=int, default=8, help="most processes at once; memory may allow fewer")
    lp.add_argument("--max-gb", type=float, default=16.0, help="hard memory limit for the whole load")
    lp.add_argument("--min-free-gb", type=float, default=8.0, help="stop if the system has less free memory")
    lp.add_argument("--limit", type=int, help="run only the first N remaining jobs")
    sub.add_parser("labels", help="write the human failure marks to data/labels/ (never part of the pool)")
    sub.add_parser("sources", help="record where every loaded run came from -> docs/DATA_SOURCES.md, data_sources.json")
    wp = sub.add_parser("workload-pool", help="queries + answers for the whole v3 pool, by streaming (resumable)")
    wp.add_argument("--seed", type=int, default=0)
    wp.add_argument("--n", type=int, default=15, help="instances per point-query class and stratum")
    wp.add_argument("--workers", type=int, default=8)
    wp.add_argument("--max-gb", type=float, default=16.0, help="hard memory limit for all processes")
    rb = sub.add_parser("run-pool", help="benchmark the loaded full-pool store -> runs/v3-full/<adapter>/<stamp>/")
    rb.add_argument("--adapter", default="parquet_pool")
    rb.add_argument("--store", help="directory of another build of the store, e.g. from build-layout")
    rb.add_argument("--repeats", type=int, default=3)
    rb.add_argument("--trials", type=int, default=5)
    rb.add_argument("--max-gb", type=float, default=16.0, help="hard memory limit for all processes")
    rb.add_argument("--queries", help="another frozen query file")
    rb.add_argument("--rescore", metavar="RUN_DIR", help="only recompute the statistics of this finished run directory")
    fs = sub.add_parser("failure-search", help="rank all steps for each human failure description")
    fs.add_argument("--workers", type=int, default=8)
    fs.add_argument("--max-gb", type=float, default=16.0, help="hard memory limit for all processes")
    for cmd, text in (("pool-storage", "full store: duplicate messages and generic compression"),
                      ("pool-context", "full store: run sizes in tokens, what fits, which evidence survives"),
                      ("pool-layout", "full store: 16 Parquet layouts from a sample of files, and a lookup table"),
                      ("pool-serving", "full store: concurrent queries, and appends to a clone")):  # fmt: skip
        px = sub.add_parser(cmd, help=text)
        px.add_argument("--max-gb", type=float, default=14.0, help="hard memory limit for all processes")
    tu = sub.add_parser("run-tuned", help="the final comparison: every system with the settings chosen by tuning")
    tu.add_argument("system", choices=["plain", "indexed", "lance"])
    tu.add_argument("--users", action="store_true", help="several users at once instead of every query in turn")
    tu.add_argument("--s3", action="store_true", help="read from the simulated S3, which must be running")
    tu.add_argument("--cache", help="indexed store on S3: local copy of some of its files")
    pb = sub.add_parser("build-layout", help="the whole store in another Parquet layout (checked, resumable)")
    pb.add_argument("layout", help="row group MiB, page index 0/1, bloom filters 0/1, e.g. 128,0,1")
    pb.add_argument("--max-gb", type=float, default=14.0)
    ms = sub.add_parser("meaning-search", help="failure search by meaning on a random sample (needs the embed extra)")
    ms.add_argument("--base", required=True, metavar="RUN_DIR", help="finished failure-search run to compare with")
    ms.add_argument("--files", required=True, help="JSON list of the store files that run searched")
    ms.add_argument("--n", type=int, default=100_000, help="sampled steps")
    ms.add_argument("--models", nargs="+", default=["gemma2"], choices=["gemma2", "qwen3"])
    ms.add_argument("--max-gb", type=float, default=16.0, help="hard memory limit for all processes")
    dd = sub.add_parser("dedup", help="label cross-repo duplicate runs in the v3 pool (resumable)")
    dd.add_argument("--workers", type=int, default=8)
    dd.add_argument("--max-gb", type=float, default=16.0, help="hard memory limit for the signature step")
    c3 = sub.add_parser("corpus-v3", help="sample a v3 tier from the deduplicated pool (v3-dev|v3-s10k|v3-s100k)")
    c3.add_argument("--tier", default="v3-dev")
    c3.add_argument("--seed", type=int, default=0)
    fa = sub.add_parser("fetch-all", help="download every pinned source in sources/catalog.py (needs network)")
    fa.add_argument("--only", nargs="*", default=None)
    fa.add_argument("--max-gb", type=float, default=None)
    fa.add_argument("--workers", type=int, default=8)
    fa.add_argument("--tagged-only", action="store_true", help="only the format:agent-traces crawl and URL sources")
    c = sub.add_parser("corpus", help="sample a tier and write canonical OTLP (B0)")
    c.add_argument("--tier", default="dev")
    c.add_argument("--seed", type=int, default=0)
    w = sub.add_parser("workload", help="generate frozen queries + oracle answers for a tier")
    w.add_argument("--tier", default="dev")
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--n", type=int, default=100, help="instances per point-query class")
    an = sub.add_parser("analyze", help="store-independent shape / dedup ceiling / context headroom")
    an.add_argument("--tier", default="dev")
    i = sub.add_parser("ingest", help="build an adapter's store from the tier corpus")
    i.add_argument("--tier", default="dev")
    i.add_argument("--adapter", default="parquet_spans")
    r = sub.add_parser("run", help="gates + metrics -> runs/<tier>/<adapter>/<stamp>/scorecard.json")
    r.add_argument("--tier", default="dev")
    r.add_argument("--adapter", default="parquet_spans")
    r.add_argument("--repeats", type=int, default=None, help="independent repetitions, fresh ingest each (default 5)")
    r.add_argument("--trials", type=int, default=None, help="warm trials per repetition (default 10)")
    r.add_argument("--no-mixed", action="store_true", help="skip the concurrent mixed workload")
    r.add_argument("--no-append", action="store_true", help="skip the append/freshness experiment")
    r.add_argument("--threads", type=int, default=None, help="engine threads per query (default 8)")
    r.add_argument("--skip-fidelity", action="store_true")
    r.add_argument("--classes", nargs="*")
    r.add_argument("--require-clean", action="store_true", help="refuse to run with uncommitted src/ changes")
    rp = sub.add_parser("reproduce", help="verify inputs -> corpus -> workload -> analyze -> sensitivity -> run")
    rp.add_argument("--tier", default="dev")
    rp.add_argument(
        "--adapters",
        nargs="*",
        default=["parquet_spans", "tuned"],
        help="adapters to run; 'tuned' = the B1' chosen by the sensitivity sweep",
    )
    rp.add_argument("--repeats", type=int, default=None)
    rp.add_argument("--relock", action="store_true", help="accept changed inputs and rewrite the tier's lock")
    rp.add_argument("--allow-dirty", action="store_true")
    sv = sub.add_parser("sensitivity", help="B1 layout sweep on deterministic metrics; picks B1' by a fixed rule")
    sv.add_argument("--tier", default="dev")
    sv.add_argument("--variants", nargs="*", help="layout specs like rg=8,pi=1,bloom=256 (default: full grid)")
    rpt = sub.add_parser("report", help="report datasets, numbers.json and paper.md from scorecards only")
    rpt.add_argument("runs", nargs="+", help="run directories (each with scorecard.json)")
    rpt.add_argument("--tier", default="dev")
    rpt.add_argument("--sensitivity", default=None, help="sensitivity run dir (default: latest for this experiment)")
    rpt.add_argument("--template", default=None)
    cmp_ = sub.add_parser("compare", help="hill-climbing verdict: candidate run vs baseline run, with intervals")
    cmp_.add_argument("base", help="baseline run directory (with rep-NN/scorecard.json)")
    cmp_.add_argument("cand", nargs="?", default=None, help="candidate run directory (omit to show the baseline only)")
    cmp_.add_argument("--detail", action="store_true", help="also print the per-query metrics")
    lk = sub.add_parser("lock", help="record the tier's input digests (shards, corpus, workload) in bench.lock.json")
    lk.add_argument("--tier", default="dev")
    vf = sub.add_parser("verify", help="check the tier's inputs against bench.lock.json")
    vf.add_argument("--tier", default="dev")
    ex = sub.add_parser("exp", help="experiment ledger: list | show ID | score ID | replay ID [--run]")
    ex.add_argument("action", choices=["list", "show", "score", "replay", "board", "next", "dashboard"])
    ex.add_argument("id", nargs="?")
    ex.add_argument("--run", action="store_true", help="replay: execute the commands instead of printing them")
    a = sub.add_parser("all", help="corpus -> workload -> ingest -> run")
    a.add_argument("--tier", default="dev")
    a.add_argument("--adapter", default="parquet_spans")

    args = p.parse_args(argv)
    if args.cmd == "fetch":
        _fetch(args)
    elif args.cmd == "pool":
        from trace_db.bench.pool import build as build_pool

        print(
            build_pool(
                workers=args.workers,
                only=args.only,
                exclude=args.exclude,
                max_gb=args.max_gb,
                min_free_gb=args.min_free_gb,
                limit=args.limit,
            )
        )
    elif args.cmd == "load-pool":
        from trace_db.bench.adapters import parquet_pool

        res = parquet_pool.load(workers=args.workers, max_gb=args.max_gb, min_free_gb=args.min_free_gb,
                                limit=args.limit)  # fmt: skip
        print(res)
        if res["failed"]:
            raise SystemExit(1)
    elif args.cmd == "workload-pool":
        from trace_db.bench import workload_pool

        print(workload_pool.build(seed=args.seed, n=args.n, workers=args.workers, max_gb=args.max_gb))
    elif args.cmd == "run-pool":
        from pathlib import Path

        from trace_db.bench import pool_bench

        if args.rescore:
            print(pool_bench.rescore(Path(args.rescore)))
            return
        store = Path(args.store) if args.store else None
        qs = Path(args.queries) if args.queries else None
        print(pool_bench.run(args.adapter, store, qs, repeats=args.repeats, trials=args.trials, max_gb=args.max_gb))
    elif args.cmd == "failure-search":
        from trace_db.bench import failure_search

        print(failure_search.run(workers=args.workers, max_gb=args.max_gb))
    elif args.cmd == "run-tuned":
        from pathlib import Path

        from trace_db.bench import tuned

        if args.users:
            print(tuned.users(args.system))
        else:
            print(tuned.queries(args.system, s3=args.s3, cache=Path(args.cache) if args.cache else None))
    elif args.cmd == "exp":
        from trace_db.bench import ledger

        if args.action == "list":
            for e in ledger.ledger():
                print(e["id"], e["finished"][:10], e["title"], "|", e["verdict"], "| next:", ", ".join(e["next"]))
        elif args.action == "show":
            print((ledger.ROOT / args.id / "scorecard.md").read_text())
        elif args.action == "next":
            for e in ledger.pick():
                print(e["id"], e.get("priority"), f"{e.get('memory_gb')} GB", e["title"])
        elif args.action == "dashboard":
            from trace_db.bench import dashboard

            print(dashboard.write())
        elif args.action == "board":
            print(ledger.board())
        elif args.action == "score":
            print(ledger.markdown(ledger.score(ledger.load(args.id)), ledger.load(args.id).meta))
        else:
            print("\n".join(ledger.replay(args.id, run=args.run)))
    elif args.cmd == "pool-storage":
        from trace_db.bench import pool_storage

        print(pool_storage.run(max_gb=args.max_gb))
    elif args.cmd == "pool-context":
        from trace_db.bench import pool_context

        print(pool_context.run(max_gb=args.max_gb))
    elif args.cmd == "pool-layout":
        from trace_db.bench import pool_layout

        print(pool_layout.sweep(max_gb=args.max_gb))
    elif args.cmd == "build-layout":
        from trace_db.bench import pool_layout

        rg, pi, bloom = (int(x) for x in args.layout.split(","))
        print(pool_layout.build((rg, pi, bloom), max_gb=args.max_gb))
    elif args.cmd == "pool-serving":
        from trace_db.bench import pool_serving

        print(pool_serving.run(max_gb=args.max_gb))
    elif args.cmd == "meaning-search":
        import json
        from pathlib import Path

        from trace_db.bench import meaning_search

        files = json.loads(Path(args.files).read_text())
        print(meaning_search.run(Path(args.base), files, n=args.n, models=tuple(args.models), max_gb=args.max_gb))
    elif args.cmd == "dedup":
        import json as _json

        from trace_db.bench import dedup

        print(_json.dumps(dedup.run(workers=args.workers, max_gb=args.max_gb), indent=1)[:4000])
    elif args.cmd == "corpus-v3":
        from trace_db.bench import corpus_v3

        print(corpus_v3.build(args.tier, seed=args.seed))
    elif args.cmd == "labels":
        from trace_db.bench.paths import SHARED
        from trace_db.bench.sources import labelled

        print(labelled.build_labels(SHARED / "raw" / "labelled", SHARED / "labels" / "failures.jsonl"))
    elif args.cmd == "sources":
        from trace_db.bench import provenance

        print(provenance.write())
    elif args.cmd == "fetch-all":
        _fetch_all(args)
    elif args.cmd == "corpus":
        from trace_db.bench import corpus

        print(corpus.build(args.tier, seed=args.seed))
    elif args.cmd == "workload":
        from trace_db.bench import workload

        print(workload.build(args.tier, seed=args.seed, n=args.n))
    elif args.cmd == "analyze":
        import json

        from trace_db.bench import analysis

        res = analysis.analyze(args.tier)
        print(json.dumps({k: res[k] for k in ("shape", "dedup")}, indent=1))
    elif args.cmd == "ingest":
        import json

        from trace_db.bench import runner

        print(json.dumps(runner.ingest(args.adapter, args.tier), indent=1))
    elif args.cmd == "run":
        from trace_db.bench import runner

        runner.run(args.adapter, args.tier, repeats=args.repeats or runner.REPEATS,
                   trials=args.trials or runner.TRIALS, threads=args.threads or runner.THREADS,
                   fidelity=not args.skip_fidelity, classes=args.classes, mixed=not args.no_mixed,
                   append=not args.no_append, require_clean=args.require_clean)  # fmt: skip
    elif args.cmd == "reproduce":
        from trace_db.bench import reproduce

        reproduce.run(args.tier, adapters=args.adapters, repeats=args.repeats, relock=args.relock,
                      require_clean=not args.allow_dirty)  # fmt: skip
    elif args.cmd == "sensitivity":
        from trace_db.bench import sensitivity

        sensitivity.run(args.tier, args.variants)
    elif args.cmd == "report":
        from pathlib import Path

        from trace_db.bench import report

        report.build(args.runs, tier=args.tier, sensitivity_dir=args.sensitivity,
                     template=Path(args.template) if args.template else None)  # fmt: skip
    elif args.cmd == "compare":
        from pathlib import Path

        from trace_db.bench import scorecard

        base = Path(args.base)
        if args.cand:
            names = (base.parent.name, Path(args.cand).parent.name)
            print(scorecard.markdown(scorecard.compare_dims(base, Path(args.cand)), *names))
            if args.detail:
                print("\nPer-query detail\n")
                print(scorecard.markdown(scorecard.compare(base, Path(args.cand)), *names))
        else:
            base_rows = scorecard.dataset(base, None)
            for row in base_rows:
                print(f"{row['label']:<48} {row['b1']!s:>14}  [{row['b1_lo']}, {row['b1_hi']}] {row['unit']}")
    elif args.cmd in ("lock", "verify"):
        import json

        from trace_db.bench import lock

        if args.cmd == "lock":
            lock.write(args.tier)
            print(f"locked tier {args.tier} in {lock.LOCK_FILE}")
        res = lock.check(args.tier, shards=True)
        print(json.dumps(res, indent=1))
        if res["status"] != "pass":
            raise SystemExit(1)
    elif args.cmd == "all":
        from trace_db.bench import analysis, corpus, runner, workload

        corpus.build(args.tier)
        workload.build(args.tier)
        analysis.analyze(args.tier)
        runner.ingest(args.adapter, args.tier)
        runner.run(args.adapter, args.tier)


if __name__ == "__main__":
    main()
