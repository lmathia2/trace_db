# Plan: the baseline paper on the full dataset

Written before the experiments ran. It repeats the five experiments of the 2026-12-10 paper (998 Exgentic runs,
7 query classes) on the combined dataset (16,644,630 runs, 532 sources, 17 query classes) and adds a sixth.
Every number in the new paper comes from a scorecard under `runs/v3-full/`. All jobs stay under 16 GB together.

## What has to differ from the first paper, and why

| first paper | now | reason |
|---|---|---|
| store rebuilt 10 times | loaded once, 3 measured repetitions | one load takes 1.5 hours; the store is 176 GB |
| every input logged in full | conversations stored once, inputs as references, for all sources but Exgentic, HAL and TRAIL | that is what the sources record; sizes "as if logged in full" are computed |
| sweep rebuilds the store 16 times | 16 layouts on a sample of files, footer bytes scaled to all files; the chosen one is then built in full | 16 full stores would need 2.8 TB |
| zstd floors on all data | on a random sample of files, with an interval | zstd-19 on 1.3 TB of JSON takes days |
| mix of Q1, Q3, Q4, Q6 only | that mix, and the same mix without the full scans | one text search takes over a minute at this size |
| 100 runs held out | 100 runs re-appended under new ids, to a clone | holding runs out would mean rewriting files |

The overall figures are dominated by one source (SWE-ZERO, 74% of runs), so results are also given per group of
sources. Rows of the two aisa-group repos that are training data, and TraceLab, which has no text, are shown apart.

## Experiments and expectations

- **E1 storage.** Lossless; within 2x of the best generic compression built. New: storing each message once saves
  more than in the first paper, because the same tasks and prompts recur across sources.
- **E2 reads.** All 17 classes. Expect footers to dominate point lookups: their cost grows with the number of
  files, not with the answer. Expect text conditions to need a full scan (over a minute).
- **E3 layout.** Expect no layout of the grid to halve point-lookup bytes at full size.
- **E4 serving.** Expect the 50 ms target to be missed with one worker, in both mixes; throughput bound by CPU.
  Appends become visible within one poll; each batch adds at least one file.
- **E5 use by a model.** Expect most runs stored once to fit 128k tokens, and most not to fit if every input is
  logged in full. Expect truncation to lose tool errors.
- **E6 finding failures.** Human descriptions (TRAIL, Who&When, AgentRx) as queries. Expect word search to fail on
  the whole dataset; expect embeddings to help most where the description does not quote the step; expect searching
  only the text a step added to help on TRAIL.

Rules fixed now: layout rule = fewest geometric-mean bytes over Q1, Q2, Q5, Q7 at full size, footprint at most 1.25x
B1, **and** read calls at most 1.1x B1 (the first paper's rule lacked that cap). Serving target p95 <= 50 ms.
Differences between layouts count from 0.5% for exact counts; for times, two standard errors.

## Added after the first full benchmark: a latency target

Set by the project owner on 2026-12-12, with the earlier benchmark's results known: querying should take seconds.
We read that as **every query under 5 s, warm**. In that benchmark (20261212T214649Z, before CodeTraceBench and
AgentRx) 559 of 587 queries met it. The 28 that did not:

- 15 read the text of many or all runs (Q4, the needles of Q8, Q16, and the text conditions of Q10 and Q13): 35 to 166 s;
- 9 look up all runs of one task (Q15): 13 s, reading 10 GB because no column holds the task id;
- 3 count over all runs (Q6): 12 to 15 s;
- 1 follows parent links over all spans (Q12): 9 s.

The baseline report states this share. Candidates that answer it are separate experiments: a text index for the
first group, a typed task column for the second, a table of per-run facts for the third.
