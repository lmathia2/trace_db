# Plan: raw spans packed together, or each message once?

Nothing here has been run. Written 2026-12-14 after Braintrust's post
[The bitter lesson of trace storage](https://www.braintrust.dev/blog/the-bitter-lesson-of-trace-storage) (Steere and Goyal).
It says that keeping the original spans and letting the storage layer find what they share ("trace packing") beats storing
each message once, in space and in speed. Our report says the opposite works well. One of the two needs correcting.

## What they claim and what supports it

| Claim | Their evidence | What is missing |
|---|---|---|
| Far smaller than storing messages once | coding agents 2,941 MB -> 13.5 MB packed, 279.8 MB with messages once in ClickHouse; production agents 1,499 -> 17.0, 68.2; plain application traces 2.19 MB -> 0.115, 0.246 | **The decisive comparison.** With 88.2% and 92.4% reuse, storing messages once leaves about 347 and 114 MB. Their prototype then shrinks that only 1.2 and 1.7 times; our distinct text shrinks 4.6 times. Their test changes two things at once: what is stored, and how many bytes are compressed together |
| Holds in production | better for all six customer groups (2 to 48 times the old ratio); one customer's median file 50.6 -> 35.8 GiB (29% smaller) | The comparison is with their older codec, not with messages once |
| Opening is faster | whole trace P50 200 -> 167 ms, P95 292 -> 278, half the reads; one span P50 215 -> 199 ms | One span at P99 is slower (491 -> 535 ms). No decompression cost, write time or memory |
| Richer queries | an example: find every span that contains an error, also when it was sent again | No measurement, and no size of the search index |
| Messages once loses what a model was sent | the example of two subagents, one compacting and one rewinding | True of one flat list. Not true of references: ours keep the exact list of messages per call |

The samples are small: dividing the totals by the size per trace gives about 15, 60 and 200 traces. How packing works is withheld on
purpose. **We can test their observations, not copy their implementation.** What they do say: raw spans stay whole; spans
are ordered by trace; all spans of a trace are in one segment; not every span is compressed the same way; there is no
separate dictionary to fetch; more bytes are read at first, in fewer requests; similar text across traces is used.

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

## Question 4: is anything lost?

For every sampled call, rebuild the exact input from each layout and compare bytes. Report separately the calls whose input does
not simply extend the one before (compaction, rewinding, subagents), and how many of these our sources contain.

## What we expect, fixed before any run

1. Raw spans in blocks of 16 MB or more beat our present layout by more than 5 times on HAL, and by less than 1.3 times on
   SWE-ZERO and the leaderboard runs as recorded.
2. Most of the gain is the block size: with equal blocks, messages once is within 20% of raw spans where calls repeat messages.
3. Pieces once is the smallest at 256 KB, because it needs no large block.
4. On S3, blocks of 1 to 4 MB open a whole run as fast as now or faster, and are slower for one span at 1 Gbit/s.
5. An index that points to spans is at least 5 times larger than one over distinct texts on Exgentic.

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
4. Search.
5. The winner on all runs of one source, then on everything. New stores only; nothing existing is changed or deleted. Under 16 GB.
