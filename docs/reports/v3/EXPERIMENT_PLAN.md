# Experiment plan: how should traces be laid out?

14 December 2026. Figures marked † are small pilots or estimates; the others come from the report's measurements or from
the linked sources. Experiments continue the report's numbering (E1 to E7).

**Where experiments are tracked.** Every run of an experiment gets an id (X0001, X0002, ...) and a folder under
`runs/experiments/` on this machine, with its setup, code patch, every query row, traces, answers, logs, scorecard and the
next arms its scorecard suggests. [EXPERIMENTS.md](EXPERIMENTS.md) is generated from those folders and from the queue
(`runs/experiments/queue.json`): what ran, where, the result, and what runs next. This file is the plan; that one is the status.

| Plan | Experiment | Status |
|---|---|---|
| E8 Unnesting | X0001 local, X0002 S3 | X0001 done: 127 GB against 182 GB, all 587 answers the same. X0002 running |
| E9 Packing | X0006 | next |
| E10, E11 Reading and search from S3 | X0002, X0003, X0004 | X0002 running, the others next |
| E12 New data | X0007 | planned |
| E13 Comparing runs | X0005 | next |
| E14 Readable view | X0008 | planned |
| E15 Permitted loss | X0009 | planned |

Order changed at the user's request: everything at full size, as many experiments at once as fit in 32 GB.

## Summary

The report shows that indexes matter more than the engine. It leaves three things open: whether our layout is the right one,
whether text search can run straight from S3, and whether the tables can show where a run went wrong.

| | Experiment | Question | Decides |
|---|---|---|---|
| **E8** | Unnesting | What do we gain by taking JSON out of JSON? | the form in which text is stored and searched |
| **E9** | Packing | Compress whole steps together, or store each message once? | the file layout |
| **E10** | Reading from S3 | What does each layout cost to read? | the block size |
| **E11** | Search | Word positions, filters, fewer files: what makes text search fast from S3? | the index |
| **E12** | New data | Can we add data daily without packing everything again? | how files are merged |
| **E13** | Comparing runs | Can SQL show where a failed run left the path of one that passed? | the table of actions |
| **E14** | Readable view | Should a plain-text form of a run be stored? | the output for readers |
| **E15** | Permitted loss | How much space does a stated loss save? | an optional smaller copy |

**Rules for all.** Storage and retrieval only, no model calls. At most 16 GB of memory in total. Existing stores are never changed or
deleted. Every layout must give back the original bytes, except in E15, which says what it lost. Pass/fail results stay in
`data/labels/`. Simulated S3, no internet. Expectations are fixed here, before any run.

**Data.** Samples of about 3 GB per source first, then 30 GB, then everything for the winner only.

| Kind of trace | Source | Why |
|---|---|---|
| Every call logged in full, not split into messages | HAL | our weakest case: storing messages once saves nothing (81.7 GB before and after) |
| Every call logged in full, split into messages | Exgentic | 95% of message bytes repeat within a run |
| Each message logged once | SWE-ZERO, leaderboard | most of our data; repeats are between runs |
| Structure without text | TraceLab | stands in for ordinary application traces |

---

## E8. Unnesting

**Problem.** A step is stored as JSON text, and its messages are strings inside that text. Tool arguments are often JSON
inside such a string, and tool results may be JSON again. Each level adds escaping: a line break becomes `\n`, then `\\n`.
From reading our code, this does three things:

1. **Search sees the escaped text.** Our index splits on anything that is not a letter, digit or `_`. A line break before `Error` is stored
   as `\nError`, so the indexed word is `nerror`. The step is still found, because we also look inside longer words, but the word list
   is longer and the search slower. A phrase with quotes or a line break, such as `print("hi")`, is stored as `print(\"hi\")` and is **not
   found** if typed as a person would read it. Our 587 queries do not cover this: their right answers were defined on the stored text.
2. **Repeats are missed.** The same text at two depths has different bytes. [AgentFootprint](https://arxiv.org/abs/2607.11149) saw this in other
   systems: matching pieces found 1.01 copies in a store that long-window compression shrank 142 times.
3. **SQL cannot reach the fields.** This is one reason why a tool name is in a column for only 0.8%† of runs.

**Levels compared.**

| Level | What is done |
|---|---|
| U0 | as now |
| U1 | strings are taken out of the record, unescaped, and stored as texts; the record keeps a pointer |
| U2 | U1, and strings that hold a JSON object or list are opened too, at most five levels deep |
| U3 | U2, and frequent fields also become typed columns: by hand, or with DuckDB's [`VARIANT`](https://duckdb.org/docs/2.0/sql/data_types/variant.html), which can split common fields into Parquet columns |

**Getting the original back.** Reading and rewriting JSON can change spaces, key order, `\u` escapes, number forms (`1.0`, `1e3`) and
repeated keys. So each string is rewritten in a few known styles; if one gives exactly the original bytes, we store the opened form and the
style. If none does, the string stays as it was. (We already do this for the step lists of some sources.) `VARIANT` would be an extra
column, not the only copy, until we have checked what it preserves.

**Measured.** Share of bytes that are escapes; share of strings that hold JSON, by depth; share restored exactly; size with the block size unchanged;
distinct words; time to build; tool names, arguments and results that reach a column. Also 100 new searches with quotes, line breaks and words
at the start of a line, with right answers worked out on the text as a person reads it.

**Expected.** At least 99% of opened strings are restored exactly. HAL shrinks at least 5 times, other sources change by less than 5%. The word list
loses at least 10% of its words. U0 misses most of the new searches.

**Decision.** Adopt U1 or U2 if everything is restored exactly and search improves, even if space does not. The answers of some old
queries will change; each change is listed and checked, not assumed to be right.

---

## E9. Packing

**What packing means.** A *pack* is a file of complete steps in which similar ones are compressed together, cut into blocks that can each be read
alone. It involves three choices: which steps go together, how a repeat is found, and how much must be read to get one step back.

**Why.** Braintrust [reports](https://www.braintrust.dev/blog/the-bitter-lesson-of-trace-storage) that packing whole steps beats storing each message once: 13.5 MB
against 279.8 MB for the same 2.9 GB. If that holds here, one conclusion of our report is wrong. Three cautions:
- Their test changes two things at once. After removing 88% reuse, about 347 MB remain, which their version with messages once shrinks only 1.2 times. Our
  distinct text shrinks 4.6 times. **The missing case is messages once with equally large blocks.**
- Their samples are about 15, 60 and 200 traces. In production, one customer's median file shrank by 29%, against their own older format.
- They withhold the method and do not report the size of the search index. We can test their observations, not copy their method.

**What is stored (on the best level of E8).**

| Layout | A repeat is found by |
|---|---|
| a. Raw steps | the compressor, within a block |
| b. Raw steps grouped by kind and field | the same, with similar fields side by side |
| c. Messages once, with references | equal messages (ours now) |
| d. Pieces once, with references | equal pieces, cut where the content says so: a file with one changed line shares the rest |
| e. Raw steps against a fixed reference | a sample of 0.1% or 1% of the source, as in [relative Lempel-Ziv](https://arxiv.org/abs/1106.2587); each step opens alone |
| f. Raw steps as a difference | the most similar earlier text, at most one step away, as in [dbDedup](https://www.pdl.cmu.edu/PDL-FTP/Database/xu-sigmod17.pdf) |

**Blocks** of 256 KB (now), 1, 4, 16 and 64 MB, with a compression window as large as the block. **Order** by trace, and by task (now).

**How far to look:** within a run, a task, a source, or everything. For equal messages we know the answer: 6%, then 47% within a source,
and still 47% over all sources. Only near copies could change that. Whatever the result, packs do not cross owners (here, sources):
shared text would tie one owner's deletion to another's data.

**Measured.** Bytes, with references and dictionaries included; time and memory to write; every step restored exactly. Calls whose input does
not simply extend the one before (compaction, rewinding, subagents) are counted and checked separately.

**Expected.** a. with 16 MB blocks beats today's layout by more than 5 times on HAL (before E8) and by less than 1.3 times on SWE-ZERO and the
leaderboard. With equal blocks, c. is within 20% of a. The fixed reference (e) is within 25% of large blocks. Looking beyond one source saves less than 5%.

**Decision.**
- Raw steps at least 25% smaller than messages once *with equal blocks*, and E10 finds a run opens as fast: switch, and correct the report.
- Within 25%: keep messages once, use larger blocks.
- A gain only where calls are logged in full: choose the layout per source.
- **Stop** if nothing beats today's layout by 10%.

---

## E10. Reading from S3

**First, fix the simulator.** It adds 30 ms per request but has no limit on bandwidth, so reading more bytes looks free. Add limits of 1 and 10
Gbit/s, and test delays of 10, 30 and 100 ms.

**Compared.** Today's layout and the two best of E9. **Reads:** one step; one model call with its full input; a whole run; steps 40 to 60; the errors of a run.

**Also, one at a time:** all file summaries in one file; nearby reads joined across gaps of 256 KB, 1 MB and 4 MB; a local disk cache of 1, 5 and 20 GB.

**Measured.** Median, 95% and 99% time; requests; bytes; rounds (requests that wait for an earlier answer); time to decompress.

**Expected.** Blocks of 1 to 4 MB open a run at least as fast as now, and are slower for one step at 1 Gbit/s.

**Decision.** The smallest block within 10% of the best size that does not slow down opening a run.

---

## E11. Search

**Problem.** From S3, a phrase that occurs nowhere takes 38 s and about 40,000 requests, and 7.5 s with the indexes on local disk. A search must ask
1,242 shards, and then fetch texts only to check the order of the words.

| Change | What it avoids |
|---|---|
| Word positions in the index | fetching texts to check a phrase |
| 64 or 8 index files in place of 1,242 | asking many places |
| A filter of words per shard, in memory | asking shards that cannot match |
| A filter of words and word pairs per block | fetching blocks that cannot match |

**Filters.** A Bloom filter says "certainly not here" or "perhaps here". Every hit is checked, so a **false positive costs time and never a
wrong answer**. Rates tested: 10%, 1% and 0.1%. At 1%, one filter per shard would take about 2 GB†, against 10.8 GB for today's word lists.
Limits: filters know whole words only, while we also find `Error` inside `RateLimitError`, so filters over short letter sequences are tested too;
and they help little with phrases made of common words.

**If steps stay raw,** a word in a message sent 100 times is in 100 steps. Compared: an index that points to steps, one that points to distinct
texts, and one over distinct texts that lists the steps holding each. Two questions: where was this text first produced, and which calls
received it? The second is new.

**Measured.** Size and build time of the index; requests, bytes and time; shards and blocks opened for nothing. All answers checked.

**Expected.** Positions bring the phrase that occurs nowhere under 5 s from S3. Filters per shard cut its requests at least 10 times. An index
that points to steps is at least 5 times larger on Exgentic.

**Decision.** If phrase searches still take more than five seconds from S3 with all changes together, "it is only indexing" fails for this
question, and the report says so.

---

## E12. New data

**Rule.** Nothing already published is packed again because new data arrived.
1. Each batch gets its own packs and its own index. It may use its source's fixed reference, which never changes, but never another batch.
2. Small packs are merged by size, as Git does with [geometric repacking](https://github.blog/engineering/architecture-optimization/scaling-monorepo-maintenance/), so a run is rewritten a few times in its life.
3. If new data compresses 10% worse than the old, a new reference is made **for new packs only**. [Tong and others](https://nbjl.nankai.edu.cn/_upload/article/files/b8/df/788a01c9442a8597ae8379cb37f1/9bcaead2-3f37-4300-88f7-2a350237a8f6.pdf) add a small extra one instead.

Our store already does the first part without a reference: 38 s for a day of 36,967 runs.

**Test.** The 38 batches of E4: never merge; merge by size; pack everything again each time (the best possible size).
**Measured.** Size; bytes written per byte added; time per batch; query times after the last batch.
**Expected.** Merging by size stays within 10% of the best size and writes each byte fewer than 5 times.

---

## E13. Comparing runs

**Question.** Can ordinary tables show where a failed attempt left the path of one that passed, within five seconds?

**Data.** 11,596 leaderboard setups (same harness, model, effort and task) with traces of both a passed and a failed attempt.

**What is stored.** One short row per action: run, position, tool, arguments in a normal form (paths, numbers and ids replaced), a fingerprint of
the arguments and of the result, and whether it failed. It builds on E8. The parsers for each recording format are checked by hand on 50 runs each.

**Questions in SQL.** (1) The first action at which two attempts differ. (2) Actions common in failed attempts at a task and rare in passed ones.
(3) The same action repeated. (4) The last failed action and what followed.

**Measured.** Time, bytes and space, against the same questions on today's tables, and answers checked by a separate program. And whether the answers help:
how well each signal separates failed from passed attempts of one setup, with intervals over tasks; and on TRAIL, Who&When and AgentRx, how often the step it
points to is the one a person marked, against a random step.

**Expected.** Under one second per comparison, a few percent more space. Exact comparison finds a difference too early to be useful; the normal form helps.

---

## E14. Readable view

**Question.** Should a run also be stored as plain text: instructions, messages, actions, results and errors in order, each with a pointer to the original?

**Why.** On 200 leaderboard runs†, the median is 141,000 tokens as OpenTelemetry, 96,000 as recorded and 74,000 as plain text. 47%, 62% and 72% fit in 128,000.

**Compared.** Made when asked, or stored. **Measured.** Tokens; space; time for a whole run and for a part (errors only, steps 40 to 60, results cut to 500
characters). Every string of the original must be in the view or on a list of fields left out on purpose.

**Decision.** Store it only if it costs under 10% more space *and* is clearly faster than making it when asked.

---

## E15. Permitted loss

**A filter's error is checked against the text. Lost text leaves nothing to check against.** Hence three rules: the complete copy stays; every
loss is marked; the search index is built before anything is dropped, so a search still finds the run and says "matched, text not kept".

| Loss | Limit that is set |
|---|---|
| Long tool results cut in the middle | 2, 8 or 32 KB kept, with length and fingerprint of the rest |
| Near copies replaced by one of them | at most 0.1%, 1% or 5% of bytes differ |
| Times, ids and paths dropped | by kind; numbers, exit codes and error texts are always kept |
| Only some runs kept complete, as in [Mint](https://arxiv.org/abs/2411.04605) | share of runs; the structure of every run is kept |

**The limit is on answers:** at most 1% of the answers in any class of query may change. Showing this takes about 300 queries per class without a miss, so
more are drawn. Also measured: the share of tool errors, failed calls, final answers and marked failure steps that survive.

**Expected.** Cutting long results pays off. Near copies do not: if two texts differ by 1%, storing the difference costs about 1%, and the difference
is often the point.

---

## Order and stopping points

1. **E8 and E9 on 3 GB samples**, sizes only. Each can end the matter early. → review
2. The best three layouts on 30 GB, then **E10**. → choose the layout
3. **E11** on that layout. → choose the index
4. **E13**, which needs only E8. It can run beside step 3.
5. **E12**, then the winner on all runs, as a new store, with all 587 queries.
6. **E14 and E15.**

Later: live traces (steps that arrive in pieces, deletions, many users at once).

## For your review

1. **Search on the text as people read it (E8).** It changes the right answers of some of the 587 queries. Proposed: yes, with the old results kept beside the new.
2. **Comparing runs (E13) beside search, not after it.** Proposed: yes; it depends only on E8.
3. **The limit of 1% changed answers (E15).** Proposed as a start; the right number depends on what you would use the smaller copy for.
