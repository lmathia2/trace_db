# Plan: baseline paper v2 (reproducible end to end)

Goal: every number in the baseline paper comes from one pinned command on locked inputs.
No one-off scripts, no hand-copied numbers, no manual steps.
Status: [x] done · [~] in progress · [ ] todo · [-] deferred (with reason).

Inputs: mock review `2026-12-10-baseline-review.md` (M1–M7, m1–m8), and an independent reviewer pass
(W1–W9, minors; summarized in `2026-12-10-baseline-review.md` §Independent review).
User requirements: repetitions baked in (≥5, report run uses 10); explicit, tracked faithful-reconstruction
metrics; data review and scale-up plan.

## A. Harness: reproducibility by default

- [x] A1 `run --repeats N` (default 5); each repetition re-ingests; median scorecard + `repeats.spread`. (M6, W9)
- [x] A2 Determinism gate over footprint, I/O, read amplification, cost, fidelity counts. Unit-tested. (M6)
- [x] A3 Percentile floors p95 n ≥ 20, p99 n ≥ 1000. (M6)
- [x] A4 Latency percentiles over per-instance medians (n = instances; no pseudo-replication). (W9)
- [x] A5 Sweep doubles workers until p95 SLO breach (cap 64), reports `censored`. (M6, W4)
- [x] A6 "cold" → "fresh_conn". (m1)
- [x] A7 Input lock `bench.lock.json` (shard sha256, corpus digest, workload digests); `trace-bench
      lock|verify`; gate `inputs_locked`; dev rebuild verified bit-identical.
- [x] A8 `valid` requires every required gate to *pass* (skipped ≠ pass). (W9)
- [x] A9 Manifest: storage device + filesystem, `uv.lock` sha256, exact command, refuse dirty tree for
      reported runs. (W9)
- [x] A10 `trace-bench report <run>`: report datasets + paper numbers generated from the scorecard only
      (replaces `scripts/report_data.py`). (W7)
- [x] A11 `trace-bench reproduce --tier T`: verify → corpus → verify → workload → verify → analyze → run
      → report.
- [x] A12 dev: `reproduce` rebuilt corpus + workload from shards; lock verified bit-identical; both systems valid.
- [x] A15 Pilot s1k ×10 failed the determinism gate: DuckDB parquet prefetching makes bytes/read calls
      vary run to run (same file, 1 thread; Q2 7.9–8.5 MB vs 1.05 MB demand-read). Fix: accounting = demand
      reads (prefetch off, verified 394/394 instances stable ×3); engine-default prefetch I/O reported
      separately with spread. The gate did its job.
- [x] A16 s1k ×10 re-run on demand-read accounting: B1 and B1′ valid, determinism pass, full pipeline exit 0.
- [ ] A18 Append atomicity: B1 publishes a multi-day batch file by file (one os.replace per day), so a reader
      can see part of a batch; s1k shows negative visible_ms in 2/10 batches. The visibility probe checks only
      the batch's last trace. Fix: probe every trace in the batch, record first-seen and all-seen times, and count
      batches observed partially; add a gate/metric `append_atomic` (B1 expected to fail).
- [ ] A17 Next experiment: sensitivity rule v2 = min demand bytes s.t. read calls ≤ 1.1× B1 and footprint
      ≤ 1.25× (v1 picked a variant with 5.7–7.8× read calls). Not changed now: this report must reproduce
      under the rule it declared.
- [x] A13 s1k: `trace-bench reproduce --tier s1k --repeats 10 --relock` (workload changed: Q7) on a clean commit.
- [x] A14 Fixed: counted file handles leaked FDs across accounting connections (EMFILE); regression test.

## F. Faithful reconstruction (tracked metrics, not just a gate)

- [x] F1 Source fidelity: Exgentic row → OTLP → row inverse for every selected row at corpus build;
      manifest `source_fidelity` (exact rate, mismatch classes, not-representable rows, declared
      normalizations); gate `source_fidelity`.
- [x] F2 Store fidelity metrics: exact rate, missing/extra, structural mismatch classes (`otlp.diff`),
      bulk reconstruction traces/s and MB/s.
- [x] F3 Q7 `reconstruct`: lossless single-trace reconstruction as a query class (oracle = corpus digest),
      so it gets parity, I/O, latency and amplification like every query.
- [x] F4 Fidelity after append: every trace reconstructed from the appended store; gate.
- [x] F5 Negative tests: source and store diffs detect dropped attributes, type coercion, timestamp
      truncation, missing spans/events.

## R. Measurement fixes from review

- [x] R1 Read amplification vs zstd-compressed result (correct ≥1× floor) + store fraction read for
      scans/aggregates; logical-bytes ratio kept but no longer headlined. (W2)
- [x] R2 Tuned baseline B1′: a guessed config was *worse* (Q1 4.5 MB vs 1.0 MB), so B1′ is chosen by
      `trace-bench sensitivity`: 16-variant layout grid (row group 128/32/8/2 MiB × page index × bloom),
      deterministic metrics + parity, selection rule fixed in code (min geomean point-query bytes,
      footprint ≤ 1.25× B1). (W1, M3)
- [x] R3 Mixed sweep: measured filesystem bytes during the sweep (counted warm pass at peak level) and
      process CPU utilization per level; drop the derived GB/s figure. (W3, W4)
- [x] R4 Visibility: reader polls continuously from before commit; report poll resolution; claim
      reframed. (W8)
- [x] R5 Context: uncapped gold evidence (no circularity); comparators final-call conversation and raw
      tail; calibrated tokens; skinny reported as structure-only upper bound. (M5, W5)
- [x] R6 Storage floor: B0 variants (per-trace zstd-19 long, per-file long-window); dedup ceiling scaling
      over nested subsets (250/500/1000; s10k later). (W6)
- [x] R7 Backing data for claims: error-type distribution; unclassified-call denominator; mutation
      definition stated. (minors)
- [x] R8 Corpus characterization + token calibration in `analyze`. (M2, M7)

## C. Runs

- [x] C1 Final s1k: B1 and B1′, `--repeats 10`, clean commit e608cab, locked inputs, all gates pass.

## D. Paper

- [x] D1–D7 written; rendered on s1k as `docs/reports/2026-12-10-baseline-paper.md`; prose checked
      claim by claim against the numbers (6 claims corrected). Was: drafted as `docs/reports/paper.md.tmpl`: every number is a `{{key}}` resolved from
      `numbers.json` (unresolved key = error; paper not rendered if any run is invalid). Prose to be
      checked against the s1k numbers.
- [x] D1 Abstract, introduction, hypothesis, RQs, contributions. (M1)
- [x] D2 Data (with data-review findings and scale-up plan). (M2)
- [x] D3 Systems under test B0/B1/B1′ exact configs. (M3, W1)
- [x] D4 Workload Q1–Q7, mixed, append. (M3)
- [x] D5 Metrics/method: headroom and ideals (achievable / bound / constructed), gates, fidelity,
      statistics, cache modes, cost assumptions. (M4, W2, m2)
- [x] D6 Results per RQ (medians + min–max over 10 repetitions).
- [x] D7 Threats to validity, related work, reproducibility appendix. (m6–m8)
- [x] D8 `BENCHMARK.md` reconciled to harness v3, hand-typed reference numbers removed (point to the
      generated report). Remaining: publish artifact page from the generated datasets.
- [x] D8b Artifact page rewritten from the s1k generated datasets (+ `headline` dataset mapped key-by-key
      from numbers.json). Was: Publish artifact page + `docs/reports/` markdown from the same generated datasets; reconcile
      `BENCHMARK.md` reference numbers (generated, not hand-typed). (W7)

## S. Data review and scale (user request)

- [x] S1 Data review + scale-up options. Findings: 27% of spans rebuilt, 20.5% zero-duration (fabricated
      timing), retries mostly rate limits, mutation mostly one harness; no tenants/scopes; no public 10^6+
      dataset with full per-call inputs. Recommended tiers: s1k/s10k real → synthetic twin validated on s10k
      → m1 (10^6 hybrid) → m10 (10^7) → 10^8/10^9 only as cloud metadata stress tests.
- [x] S1b Data-quality flags now computed in `analyze` (rebuilt/zero-duration/estimated-token shares,
      error types, run status), so the paper cites them reproducibly.
- [x] S3 After C1 (not concurrently: it would perturb timing): `corpus` + `analyze --tier s10k` so the
      full-corpus characterization in the paper is generated, not from scratch scripts.
- [x] S3b s10k: 10,573/10,573 source rows exact; s1k matches the full corpus on call classes, error rate,
      context size; global dedup per run flat from 1.3k to 10.6k runs. Locked in bench.lock.json; cited in the paper.
- [x] S2 Fold findings into paper §Data and a scale-up plan (tiers, generator design) for a later experiment.
