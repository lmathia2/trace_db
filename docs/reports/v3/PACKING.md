# Plan: raw spans packed together, or each message once?

Nothing here has been run. Written 2026-12-14 after Braintrust's post
[The bitter lesson of trace storage](https://www.braintrust.dev/blog/the-bitter-lesson-of-trace-storage) (Steere and Goyal).
It says that keeping the original spans and letting the storage layer find what they share ("trace packing") beats storing
each message once, in space and in speed. Our report says the opposite works well. One of the two needs correcting.

## What they claim and what supports it

| Claim | Their evidence | What is missing |
|---|---|---|
| Far smaller than storing messages once | coding agents 2,941 MB -> 13.5 MB packed, 279.8 MB with messages once in ClickHouse; production agents 1,499 -> 17.0, 68.2; plain application traces 2.19 MB -> 0.115, 0.246 | **The decisive comparison.** With 88.2% and 92.4% reuse, storing messages once leaves about 347 and 114 MB. Their prototype then shrinks that only 1.2 and 1.7 times; our distinct text shrinks 4.6 times. Their test changes two things at once: what is stored, and how many bytes are compressed together |
| Holds in production | better for all six customer groups (4 to 48 times the old ratio); one customer's median file 50.6 -> 35.8 GiB (29% smaller) | The comparison is with their older codec, not with messages once |
| Opening is faster | whole trace P50 200 -> 167 ms, P95 292 -> 278, half the reads; one span P50 215 -> 199 ms | One span at P99 is slower (491 -> 535 ms). No decompression cost, write time or memory |
| Richer queries | an example: find every span that contains an error, also when it was sent again | No measurement, and no size of the search index |
| Messages once loses what a model was sent | the example of two subagents, one compacting and one rewinding | True of one flat list. Not true of references: ours keep the exact list of messages per call |

The samples are small: dividing the totals by the size per trace gives about 15, 60 and 200 traces. How packing works is withheld on
purpose. **We can test their observations, not copy their implementation.** What they do say: raw spans stay whole; spans
are ordered by trace; all spans of a trace are in one segment; not every span is compressed the same way; there is no
separate dictionary to fetch; more bytes are read at first, in fewer requests; similar text across traces is used.

## What we mean by packing

**Pack:** a file of complete spans, grouped so that similar ones are compressed together, and cut into blocks that can each be read
alone. **Packing** is three separate choices: which spans go together, how a repeat is found, and how much must be read to
get one span back. Messages once is one way to find repeats (equal whole messages). Others, from weakest to strongest:

| Repeat is found by | Finds | Source |
|---|---|---|
| equal whole texts | the same message again | our store today |
| equal pieces, cut where the content says so | a file with one changed line | content-defined chunking, used in backup systems |
| a window of many MB | any repeat nearby | Zstandard, long-distance matching |
| a fixed shared reference | any repeat of typical text, anywhere; each span still opens alone | [relative Lempel-Ziv](https://arxiv.org/abs/1106.2587): a sample of 0.1% of a collection as dictionary |
| difference from a similar text | near copies far apart | [Finesse](https://www.usenix.org/conference/fast19/presentation/zhang), [dbDedup](https://www.pdl.cmu.edu/PDL-FTP/Database/xu-sigmod17.pdf), Git packs |
| a template and its variables | structured tool calls | [CLP](https://www.uber.com/blog/reducing-logging-cost-by-two-orders-of-magnitude-using-clp) |

A warning from [AgentFootprint](https://arxiv.org/abs/2607.11149): JSON inside JSON changes the bytes of a repeated text
(`\n` becomes `\\n`), so repeats are missed. In one framework's store, matching of pieces found 1.01 copies while long-window
compression shrank it 142 times. Undo the escaping before looking for repeats, and keep what is needed to restore it. HAL is
such a case.

## Why it matters for us

- Storing messages once removes 47% of our message bytes overall, but that is an average of opposites. Within a run
  it removes 95% in Exgentic and almost nothing in HAL (81.73 GB before and after), because HAL's calls are kept as one large
  text each and our step only finds texts that are equal as a whole. That is the weakness the post describes.
- We compress texts in blocks of 256 KB. Anything that repeats further apart is found only if it is exactly equal.
- The gain is limited where a source records each message once. Our plain files are 14% larger than the same runs compressed
  as one long stream. SWE-ZERO is most of the data, so we do not expect 20 times overall.

## Question 1: is it the raw spans, or the block size? (sizes only)

Every layout must give back the original bytes of every span. Two things vary independently:

**What is stored:** (a) raw spans; (b) raw spans, grouped by kind (model call, tool call, other) and field inside a block;
(c) each message once plus references, with HAL's calls split into messages; (d) pieces once: text cut where its content
says so, so that two versions of a file share most pieces, plus references.

(e) raw spans against a fixed shared reference, chosen per source from 0.1% and 1% of its text; (f) raw spans as the
difference from the most similar earlier text in the same source, at most one step away, so that no chain must be followed.

**How it is compressed:** blocks of 256 KB, 1, 4, 16 and 64 MB with a window as large as the block; Zstandard levels 3 and 9.
Also, at 256 KB, a trained dictionary (their old method) and the first block of a shard as a shared prefix.

**Order:** by trace id, as they do, and by task, as we do.

References, offsets and dictionaries count as space. Baselines: our two stores as they are, and raw spans in Parquet. We
do not run Langfuse or ClickHouse, so their columns are quoted and not reproduced.

| Their workload | Ours |
|---|---|
| Coding agents, 88% reuse | HAL; and leaderboard runs written out with every call in full. The second is constructed, and labelled so |
| Production agents, 92% reuse | Exgentic |
| Application traces, no reuse | TraceLab (no text) |
| none | SWE-ZERO and leaderboard runs as recorded: little reuse within a run, much between runs |

Two sample sizes: about 3 GB each, like theirs, and 30 GB where a source has it, because repeats between traces grow with
the sample. Intervals over tasks. We report reuse for every sample by their description: bytes in messages seen before.

## How far should packing look?

In a run, in a task, in a source, or in everything? Measured already, for equal messages: within a run saves 6%, within a source
47%, over all sources 47% (432.3 and 430.0 GB left). **Almost nothing is shared between sources as equal messages.** Near copies
may differ, so we measure the same four ranges for layouts (d), (e) and (f).

Whatever the sizes say, a pack does not cross an ownership scope. Shared text ties owners together: one cannot be deleted
without the other, and sizes can reveal that someone else holds the same text. Here a source stands for an owner.

## How new data is added

Nothing published is ever packed again because new data arrived.
1. A new batch becomes its own packs with its own index. It may point to a **frozen, numbered reference** of its source, never to
   another batch. This is how our indexed store works now: 38 s for a day of 36,967 runs.
2. Small packs are merged by size, as Git does with [geometric repacking](https://github.blog/engineering/architecture-optimization/scaling-monorepo-maintenance/):
   merge only until each pack is at least twice the next smaller. A run is then rewritten a few times in its life, not every day.
3. When a source's new data compresses clearly worse (by 10%) than its old data did, a new reference is made **for new packs only**. Old
   packs keep theirs. [Tong and others](https://nbjl.nankai.edu.cn/_upload/article/files/b8/df/788a01c9442a8597ae8379cb37f1/9bcaead2-3f37-4300-88f7-2a350237a8f6.pdf)
   make a small additional dictionary instead.

Test: the 38 batches of E4, with three rules: never merge, merge by size, and everything packed again each time (as the best possible
size). Report size, bytes written per byte added, time per batch, and the queries after the last batch. Expected: merging by size stays
within 10% of the best possible size and writes each byte fewer than 5 times.

## Question 2: what does it cost to read? (simulated S3)

Only the two best layouts of Question 1 and the present one. One span, one model call with its full input, a whole run,
steps 40 to 60, and the errors of a run. P50, P95, P99, requests, bytes, rounds, and time spent decompressing. Also time
and memory to write.

**The simulator must change first.** It adds 30 ms per request and has no limit on bandwidth. Packing trades requests for
bytes, so without a limit it would win for free. Add a limit, and test 1 and 10 Gbit/s, with 10, 30 and 100 ms.

## Question 3: what does it do to search?

The post does not report this, and it may decide the matter. If spans stay raw, a word in a message that was sent 100 times
is in 100 spans. Compare an index that points to spans with one that points to distinct texts: size, build time, and the
phrase searches. Two versions of the question, with answers worked out separately:
- where was this text **first** produced?
- **every** model call that received it, also when it was sent again. Our 587 queries do not ask this yet.

A third design keeps both strengths: spans stored raw and packed, and an index over distinct texts with a list of the spans
that hold each. Larger blocks also make it slower to check scattered candidates, so the text searches of Table 8 are run again.

**Probabilistic filters.** A Bloom filter answers "certainly not here" or "perhaps here". Every hit is checked against the text, so a
false positive costs time and never a wrong answer. Two uses:
- **Which shards to skip.** One filter of words per shard, kept in memory. One shard that we looked at has 1.4 million words; if all
  1,242 are alike, 1% false positives need about 2 GB (10 bits a word), 0.1% about 3 GB, against 10.8 GB for the word lists now.
  Binary fuse filters need about 20% less and suit files that never change.
- **Which blocks to skip.** The same per block of text, with words and pairs of neighbouring words, so that most texts that
  hold the words of a phrase but not next to each other are skipped. Compare with exact word positions.

The limit: filters know whole words. Our searches also find parts of words ("Error" in "RateLimitError"), which needs the word
list or filters over short letter sequences. Test both, and report whole-word search separately. False-positive rates of 10%, 1% and 0.1%;
measured: memory, shards and blocks opened for nothing, requests, time. Also [COPR](https://arxiv.org/abs/2402.18355), which stores which words are in which
batch approximately: its authors report up to 93% less space than an inverted index.

## Question 4: is anything lost?

For every sampled call, rebuild the exact input from each layout and compare bytes. Report separately the calls whose input does
not simply extend the one before (compaction, rewinding, subagents), and how many of these our sources contain.

## Question 5: what does a permitted loss buy?

A filter's error is harmless because it is checked. Losing text is different: nothing is left to check against. So a lossy layout
must **say what it lost** and is never the only copy here. The complete store stays; the lossy one is a smaller, faster copy.

| Loss | The limit that is set | Guarantee |
|---|---|---|
| Packaging dropped (ids, field names, escaping) | none needed | every word of every message is kept |
| Long tool results cut in the middle | bytes kept per result, e.g. 2, 8, 32 KB | marked, with length and hash of what is missing |
| Near copies replaced by one of them | share of bytes that differ, e.g. 0.1%, 1%, 5% | marked, with the share |
| Variables dropped from templates (times, ids, paths) | kinds of variable | marked by kind; numbers, exit codes and error texts are never dropped |
| Only some runs kept complete, as in [Mint](https://arxiv.org/abs/2411.04605) | share of runs | structure of every run kept |

The search index is built **before** anything is dropped. A search then still finds every run, and a hit in dropped text is
reported as "matched, text not kept". As with a Bloom filter, the error goes one way only.

**The limit is set on answers, not only on bytes.** For each setting: space saved; share of the 587 queries whose answer changes, by
class; share of tool errors, failed calls, final answers and marked failure steps that survive. A setting passes if at most 1% of
answers in each class change. Showing that takes about 300 queries per class without a miss, so more queries are drawn for this test.

The doubt to settle first: near copies. If two texts differ by 1%, storing the difference exactly costs about 1% of the text,
so dropping it saves little, and the difference is often the point (the changed line, the exit code). We expect loss to pay off for
long tool results and not for near copies.

## What we expect, fixed before any run

1. Raw spans in blocks of 16 MB or more beat our present layout by more than 5 times on HAL, and by less than 1.3 times on
   SWE-ZERO and the leaderboard runs as recorded.
2. Most of the gain is the block size: with equal blocks, messages once is within 20% of raw spans where calls repeat messages.
3. Pieces once is the smallest at 256 KB, because it needs no large block.
4. On S3, blocks of 1 to 4 MB open a whole run as fast as now or faster, and are slower for one span at 1 Gbit/s.
5. A fixed reference (e) comes within 25% of the large blocks and opens a single span with the fewest bytes.
6. Looking beyond one source saves less than 5% more.
7. Filters per shard cut requests for a word that occurs nowhere by at least 10 times, and help little for phrases of common words.
8. An index that points to spans is at least 5 times larger than one over distinct texts on Exgentic.

## Decisions

- Raw packed at least 25% smaller than messages once **with equal blocks**, and no slower to open a run: store raw spans, and rewrite
  our conclusion that storing messages once is what makes indexes cheap.
- Equal within 25%: keep messages once and use larger blocks.
- It wins only where calls are logged in full: choose the layout per source, as they suggest per span, and split HAL's calls.
- A layout that puts a text search that now meets five seconds above it on local disk is not adopted as the only copy.

## Order of work

1. Sizes on 3 GB samples, all layouts. About 15 combinations per workload; stop here if nothing beats the present layout by 10%.
2. The same on 30 GB for the best three.
3. Bandwidth limit in the simulator, then reads.
4. Search, with filters.
5. New batches, with the two best layouts.
6. Permitted loss, on the winner.
7. The winner on all runs of one source, then on everything. New stores only; nothing existing is changed or deleted. Under 16 GB.
