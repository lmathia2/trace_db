# Mock peer review: "Trace store baseline: headroom report" (v1, 2026-12-10)

Written as a reviewer would for a systems / data-management venue (e.g. VLDB EA&B, CIDR, SIGMOD
industry). The review is followed by the plan used to answer it in the v2 report.

## Summary of the submission

The report benchmarks a span-per-row Parquet + DuckDB store (B1) on 998 agent runs from Exgentic
traces-v2. It argues that storage is near its compression floor while read amplification and LLM
context size leave large headroom.

## Overall assessment: weak reject in current form (major revision)

The measurement harness is careful: oracle parity, deterministic I/O counting and fidelity gates are
strengths. But the write-up is a results dashboard, not a paper. A reader can't reconstruct what was
measured, on what data, against what claim.

## Major concerns

**M1. No problem statement or research question.** The report never says what decision it informs
or what hypothesis it tests. The project's actual hypothesis ("basic primitives suffice; a new engine
must be justified by measured failure") is absent. "Headroom" is used without a definition.

**M2. The data setup is under-specified.** There is no table of the corpus by benchmark (runs,
spans, LLM calls, sizes, success rate, models, harnesses). It doesn't say how runs map to OTel
traces, what "canonical OTLP" means, why 2 runs were excluded, or whether a 1k-run sample is
representative of the 10.6k corpus. The time span of the data (which drives daily file partitioning
and hence file counts) is not reported.

**M3. The baseline is not specified precisely enough to reproduce, and its tuning is not argued.**
- The schema (columns, types, which attributes are promoted) is missing.
- The partitioning, sort order, row-group size and compression are mentioned only in a footnote.
- With 128 MiB row-group targets and a 44 MB store, every file is one row group, so min/max pruning
  on `trace_id` cannot help Q1. Is B1 a strawman? A reviewer will ask for at least one sensitivity
  point (smaller row groups) or a clear argument why the configuration is the realistic default
  (ClickHouse `otel_traces`, Tempo vParquet).
- The six queries are named but not defined (predicates, outputs, parameter sampling).

**M4. "Headroom" relies on ideals of unequal standing.**
- Read amplification ≈1× is a bound, not an achievable target.
- The payload dedup floor is computed, not built.
- The context headroom (raw vs "gold evidence", ~1,800×) compares against a representation defined
  by the authors. Each ideal needs a definition and a statement of whether it is achievable.

**M5. Potential circularity in the context-coverage result.** Gold evidence is derived from span
status, error type, tool results and score events. The skinny timeline keeps exactly those fields.
So skinny ≈100% coverage is partly true by construction. The meaningful comparison is raw
head/tail truncation versus the gold set; the skinny result should be framed as an upper bound for
structure-only views, not as evidence that it "keeps nearly all evidence" for diagnosis generally.

**M6. Statistical reporting.** Latency and throughput come from one run on one machine. There are no
repeated runs, no dispersion across runs and no confidence intervals. p95 from n=9 (Q4) and n=3 (Q6)
instances is not meaningful. The "max QPS at SLO" is censored, because the sweep stops at 16 workers
while still within the SLO.

**M7. Token estimates are uncalibrated.** bytes/4 is asserted without validation. The traces carry
`gen_ai.usage.input_tokens`, so the estimate can be calibrated against provider-reported counts at no
cost.

## Minor concerns

- m1. "Cold" does not drop the OS page cache, so cold and warm are near-identical. Either rename it or
  drop it from claims.
- m2. The cost model prices each read call as one range GET. DuckDB on S3 coalesces reads, so this is
  an upper bound. Say so where the $ figure appears, not only in a footnote.
- m3. The append experiment is small (100 runs, 10 batches). Fragmentation should be stated per batch
  (files per batch), not only as a total.
- m4. CPU-bound claim: give CPU-ms vs wall-ms side by side and note DuckDB's thread count.
- m5. The comparison with TrajectoryDB's "80% of sessions mutate context" mixes definitions (sessions
  vs calls, production vs benchmark). Define mutation exactly and qualify the comparison.
- m6. No related work: OTel storage backends (Jaeger/Tempo/ClickHouse), LLM observability tools
  (Langfuse, Phoenix), trajectory databases (TrajectoryDB), columnar formats (Parquet, Lance).
- m7. No threats-to-validity section. Single host, benchmark-generated traces, one model family mix.
- m8. Reproducibility: give the command lines, pinned revisions and software versions in one place.

## Questions for the authors

1. What decision will this baseline inform, and what result would change it?
2. Why is B1 the right baseline, rather than a tuned variant (small row groups, bloom filters)?
3. How much of Q1's I/O is footer/metadata versus data pages?
4. Is the 1k sample representative of the 10.6k corpus on the metrics that matter (trace size, calls)?
5. How stable are the timing results across repeated runs?
6. How accurate is bytes/4 against reported token usage?

---

# Response plan

| # | Concern | Action | Type |
|---|---|---|---|
| M1 | No research question | Write an introduction with the project hypothesis, three research questions (RQ1 storage, RQ2 read path, RQ3 LLM-consumption) and contributions | writing |
| M2 | Data setup | Corpus table by benchmark (runs, spans, LLM/tool calls, canonical MB, success, models, harnesses, date span) computed from the s1k corpus. Compare s1k to the full corpus on runs per benchmark (from the raw shards) | new analysis |
| M3 | Baseline spec | Full schema and layout section. Explain the one-row-group-per-file consequence explicitly. Defer a row-group sensitivity sweep to the first experiment and say so (it changes the baseline, so it is its own experiment) | writing + future work |
| M3 | Queries undefined | Define Q1–Q6 precisely: inputs, outputs, how parameters are sampled, controls | writing |
| M4 | Headroom ideals | Define headroom = baseline ÷ ideal. Label each ideal achievable / bound / authored | writing |
| M5 | Circularity | Reframe skinny result as an upper bound for structure-only views; lead with raw-truncation loss | writing |
| M6 | Statistics | 3 independent ingest+run repetitions; report median and min–max across runs. Drop p95 for Q4/Q6 (n<20). Label max-QPS as censored at 16 workers | new runs |
| M7 | Token calibration | Compare bytes/4 with `gen_ai.usage.input_tokens` per LLM call; report the ratio distribution | new analysis |
| m1–m8 | Minor | Rename "cold" to "fresh connection", move caveats next to figures, add related work, threats to validity and a reproducibility appendix | writing |
| Q3 | Q1 I/O breakdown | Explain from read calls/files (footer + metadata per file); a byte-level split requires instrumenting the reader by file offset, deferred | writing + future work |

---

# Independent review (second reviewer, v1 report)

A second pass by a reviewer who did not see the first review. Items are tracked in `PLAN.md` as W1–W9.

- **W1. B1 may be a strawman.** "128 MiB row groups" is measured as uncompressed payload weight; the store
  has 41 row groups of about 1 MB, so min/max pruning on `trace_id` barely helps. Show a tuned variant.
- **W2. The read-amplification ideal is wrong.** Dividing by the logical (uncompressed) answer size lets a
  store beat "1×". Use the compressed answer, and use store fraction read for scans.
- **W3. The 2.7 GB/s figure is derived, not measured.** Measure bytes requested from the filesystem under load.
- **W4. "CPU-bound" is unsupported.** DuckDB threads are shared across workers and Python holds the GIL;
  report CPU utilization per level.
- **W5. Context circularity and a strawman comparator.** Gold evidence was capped by the same limits as the
  skinny view; raw-head truncation is not what practitioners do. Uncap gold evidence; add the final-call
  conversation and raw-tail views.
- **W6. The B0 floor is weak.** Per-trace zstd-3 is not the best generic compression; add stronger and
  cross-trace variants, and show how dedup scales with corpus size.
- **W7. Inconsistent numbers.** 2.6× vs 2.48×, "compacted" vs bulk-built, mean vs p50, BENCHMARK.md
  reference numbers that disagree with the report, GB vs GiB, median of ratios vs ratio of medians.
  Generate every number from the scorecard.
- **W8. Visibility measures reader latency.** The reader started polling after the commit; poll from before
  the commit and report poll resolution.
- **W9. Statistics and validity.** A single run, pseudo-replicated percentiles, p95 from n = 3 and n = 9, a dirty
  tree, and skipped gates counted as passes.
- Minor: back the "rate limits" claim; give the denominator for call classes (unclassified calls); define
  TrajectoryDB's statistic; explain 39 opens for 19 files; mention HEAD requests; note that the oracle and
  adapters share `semconv.py`.
