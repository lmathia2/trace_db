# Diagnostic: which storage decision limits which question?

The 587 queries say how fast a system is, not why, and they only ask what the tables can already answer. This test
explains the times and looks for what cannot be asked. No model calls. Written before any of it is run, except the pilots.

## Order
1. **Packing** (`PACKING.md`): raw spans compressed together, or each message once. First, because it decides the layout of the
   files on which the rest is tested.
2. D1, tool calls as columns, and the comparison of runs in `NEXT.md`.
3. D3 and D4, reads and text search from S3, on the layout that won.
4. D2, the readable view. 5. D5, order on disk.

## Parts

**D1. What is in a column.** Share of runs whose tool, arguments, result, error, time and role are columns, not text inside
the record. Then the same after parsing each recording format (chat messages, session logs, HAL, ATIF) into actions, checked
by hand on 50 runs per format. Also a set of questions over actions that the present tables cannot answer.

**D2. The readable view.** Store the words of a run apart from their packaging: one row per item (instruction, message,
thinking, action, result, error), in order, with a pointer to the original record. Four forms: OTLP, source record, readable
view made when asked, readable view stored. Measured: tokens; space; time and bytes to produce a whole run and to produce one part (errors
only, steps 40 to 60, results cut to 500 characters); loss. Loss is checked mechanically: every string in the original must be
in the view or on a list of fields left out on purpose, and the original must be recoverable through the pointer.

**D3. Where the time goes.** For each query class: requests, bytes, rounds (requests that must wait for an earlier answer),
bytes read per byte used, and time split into waiting, reading and computing. Delay varied (0, 10, 30, 100 ms): the slope
shows the rounds. Bandwidth limited to 1 and 10 Gbit/s; the simulator has no limit today, which favours reading more.

**D4. One change at a time, on S3.** Same files otherwise, same answers required:
1. word positions, so that texts need not be fetched to check a phrase;
2. fewer, larger index files (1,242 now; 64; 8), so that a search asks fewer places;
3. a small top-level word list, kept in memory, that says which shards hold a word at all;
4. all footers in one file, read once;
5. larger blocks of text, from `PACKING.md`, and reads joined at 256 KB, 1 MB and 4 MB gaps;
6. a disk cache of 1, 5 and 20 GB, filled by a realistic order of queries.
Each is reported with its extra space and its extra build time.

**D5. Order on disk by task.** Runs sorted by id, by source and time, and by task: look-up, filter, trend and comparison of
attempts. Is one order enough, or is a second copy of a few columns worth its space?

## What would change our mind
- A question stays above five seconds from S3 after D4: the claim "just indexing" fails for that question.
- The stored readable view costs more than 10% extra space, or is not faster than making it when asked: do not store it.
- Parsing into actions fails for a large format: comparing runs needs better recording, not better storage.

## Pilots (2026-12-14)
- 2,082,382 runs (an eighth of the first load): tool name in a column for 0.8%, result and arguments for 0.06%.
- 200 leaderboard runs, Qwen3 tokenizer: median 141,074 tokens as OTLP, 96,297 as the source record, 74,485 as plain text.
  Within 128,000 tokens: 47%, 62% and 72%.
- A phrase that occurs nowhere takes 38 s from S3 and 7.5 s with the indexes on local disk.
