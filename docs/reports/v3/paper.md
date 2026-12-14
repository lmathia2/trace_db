# Do Agent Traces Need a New Database? Plain Files, Indexed Files and LanceDB on 16.6 Million Runs

trace_db project · Technical report · December 2026

## Abstract

A trace records every step an AI agent took: each call to a model, each tool it used, and all the text that passed between them. We ask whether storing and searching such traces needs a new kind of database. On 16.6 million runs from 532 public sources, we compare plain Parquet files, Parquet files with indexes, and LanceDB, using 587 queries whose answers are known in advance. All three systems answer every query correctly. They differ in speed, and almost entirely on text search: 15 of the 587 queries account for 68% to 84% of each system's total time. With a word index, 6 queries take more than five seconds, against 28 for plain files and 20 for LanceDB. The indexed files are only 3% larger than the plain ones, while LanceDB needs 1.75 times the space of the indexed files but is about twice as fast at look-ups. We conclude that storing and searching finished traces takes good indexes, not a new database engine. The harder open problem is the reader: no simple way of shortening a long trace keeps all the evidence a model needs, and searching with a person's description of a failure finds the failed step 8.5% (6.7–10.2) of the time. Search by meaning improves this only slightly.

## 1 Introduction

When an agent works on a task, it calls a model many times. Each call sends the whole conversation again: the instructions, the tool descriptions, and everything said and done so far. A trace that records these calls in full is therefore mostly repetition. In our data, 94.3% (93.1–95.4) of the bytes sent to models had already been sent earlier in the same run.

This makes traces unlike the records that databases usually hold. They consist mostly of text, the text repeats, and the questions people ask mix exact look-ups ("show me this run"), counts ("which model fails most often?") and text search ("which runs hit this error?"). More and more often the reader is another model, which can take in only a limited amount of text at once.

One response is to build a database for this kind of data [1]. The alternative is to combine parts that already exist: a common file format, an embedded query engine, and the kinds of index that search engines have used for decades. We compare the two approaches by measuring how far existing parts go. The paper answers four questions:

1. How much space do traces take, and what do indexes add? (Section 4.1)

1. Which questions can be answered within seconds, and what limits the others? (Section 4.2)

1. Do the answers hold when files are on remote storage, when new data arrives every day, and when several people search at once? (Sections 4.3 and 4.4)

1. Can a model make use of what is stored, and what do repeated attempts show? (Sections 4.5 to 4.7)

Figure 1: The dataset. (a) One source, SWE-ZERO, holds 74% of the runs and 61% of the bytes. (b) The share of runs no larger than a given number of tokens, if each message is kept once and if every call is logged in full. Dashed lines mark two common context limits.

## 2 Data

### 2.1 Sources

The dataset combines 532 public sources, each fixed to one version. Together they hold 16,644,630 runs with 771 million steps, of which 227 million are model calls. Written out as JSON, this is 1.33 TB. Table 1 lists the groups. SWE-ZERO is a very large collection of coding runs. The trajectory sets are published runs on coding and terminal tasks. The coding sessions are conversations between people and coding agents. HAL, Exgentic and TRAIL record every model call in full, as a monitoring tool would. The training rows are short question-and-answer records with little agent behaviour, and TraceLab has no text at all.

Table 1: The dataset by group of sources. Some sources hold runs of two kinds and are counted in both groups, so the source counts add up to more than the total.

| Group | Sources | Runs | Share of runs | Share of bytes | Steps in the median run |
| --- | --- | --- | --- | --- | --- |
| SWE-ZERO | 1 | 12,290,800 | 73.8% | 61.1% | 48 |
| Training rows | 2 | 3,026,259 | 18.2% | 1.0% | 4 |
| Trajectory sets | 258 | 1,096,891 | 6.6% | 18.4% | 71 |
| Coding sessions | 418 | 154,359 | 0.9% | 8.6% | 22 |
| HAL | 1 | 58,046 | 0.3% | 6.5% | 15 |
| Exgentic | 1 | 10,069 | 0.1% | 4.0% | 42 |
| TraceLab | 1 | 8,058 | under 0.1% | 0.2% | 41 |
| TRAIL | 1 | 148 | under 0.1% | under 0.1% | 19 |

Because SWE-ZERO is so large, an average over all runs mostly describes SWE-ZERO. Where the groups behave differently, we report them separately.

Three sources come with notes in which a person says which step caused a failure. We keep these notes out of every store, in a separate file, so that no search can find an answer by finding the note.

### 2.2 An example run

Figure 2 follows one run from Exgentic. A fixed rule chose it: of 52 runs with six to twelve model calls, at least one tool call and a failed call that was retried, it is the one of median size. The first two model calls fail, and each retry sends the same input again. After that the agent alternates between calling the model and using a tool. Every model call repeats what came before and adds a few hundred tokens. The figure leaves out the tool descriptions, which are sent with every call and make up nearly all of the 759,768 tokens this run takes when logged in full.

Figure 2: One run, step by step, in tokens. Grey is text the model had already received in an earlier call. Tool descriptions are not drawn.

### 2.3 Preparation

Every run is converted to one format, OpenTelemetry's JSON for traces [2], which keeps its values and times exactly. Most sources record a conversation once rather than the full input of every call. For those we also store it once, and each model call refers to the messages it received. The full input of any call can be rebuilt from these references, and this is one of the queries we test.

About 98% of the runs carry no date, so queries over time concern the other 2%. Times inside many runs were reconstructed by their publishers, and we draw no conclusions from them.

## 3 Systems and Method

### 3.1 The three systems

*Plain Parquet* is the simplest reasonable design. Each step is a row in a Parquet file [3], each distinct message is stored once per source, and DuckDB [4] runs the queries. There is no index. To find something, DuckDB reads the summary that Parquet keeps at the end of each file and skips the parts that cannot match.

*Indexed Parquet* keeps the same data in the same kind of files, also queried with DuckDB, and adds three things (Figure 3). First, runs are sorted so that attempts at the same task lie together, and grouped into 1,242 shards of about 1 GB of JSON each. Second, a small table lists every run with its shard, task, model and outcome, so many questions never touch the large files. Third, each shard has a list of its words and, for each word, the texts that contain it. This is an inverted index, the standard structure behind search engines [5]. A search looks up its words, finds the texts that contain all of them, and then reads those texts to confirm the exact match. The index only narrows the search, so it cannot produce a wrong match.

**Catalog.** One small file that names the current set of files. Replacing it publishes new data in a single step.

**Run table.** One row per run: shard, source, task, model, outcome, counts of calls and errors.

**Shard, one of 1,242.** About 1 GB of JSON, cut into:**Steps**: one row per step, with typed columns

**Texts**: each distinct message once

**Words**: every word in the texts

**Word positions**: for each word, the texts that contain it

Figure 3: The indexed Parquet store. A query reads the catalog and the run table first, and opens only the shards it needs.

*LanceDB* [6] is an existing system for data that mixes text with typed columns. It has its own file format and built-in indexes. We store the same runs, steps and texts in it and use its indexes for identifiers, categories, numbers and text. Its text index is built on three-letter sequences rather than words. Look-ups and text searches go through LanceDB. Counts and joins go through DuckDB, which can read the same tables.

### 3.2 Queries

Table 2 lists the 587 queries in seventeen classes. They were drawn from the data with a fixed seed. A separate program, which shares no query code with the three systems, worked out every answer in advance. For the analysis we sort the queries into three kinds. Look-ups start from a known run, step, task or identifier. Filters and counts use typed columns such as the model or the status. Text searches look for a phrase or pattern in the text of all runs.

Table 2: The queries.

| Class | Question | What it returns | Queries |
| --- | --- | --- | --- |
| Q1 | Open a run | every step of a run, in order | 121 |
| Q2 | One call's full input | the messages a model call received | 105 |
| Q3 | Filter steps | steps by model, status, tool, source and time | 34 |
| Q4 | Phrase search | matches of a phrase in all text, by source | 5 |
| Q5 | Retries of a run | repeated attempts and what they repeated | 90 |
| Q6 | Count by group | runs, calls and errors by source, model, tool or outcome | 4 |
| Q7 | Rebuild a run | the original document, byte for byte | 120 |
| Q8 | Exact string or id | the steps that hold a given string or tool-call id | 17 |
| Q9 | Numeric range | steps or runs by duration, tokens or calls; the largest ones | 13 |
| Q10 | Order of events | recoveries, streaks of failures, A before B | 12 |
| Q11 | Steps around a step | the neighbours of a step, or the last success before it | 36 |
| Q12 | Parent and sibling links | failed children; errors under errors | 4 |
| Q13 | Combined conditions | for example, failed runs that mention a phrase | 4 |
| Q14 | Follow a tool result | the later calls that received a tool's result | 8 |
| Q15 | All runs of a task | the outcome of every attempt at one task | 9 |
| Q16 | Pattern search | matches of a regular expression, by source | 2 |
| Q17 | Trend over time | calls, errors and tokens by month | 3 |

### 3.3 Measurement

Table 3: How we measured.

| Aspect | Rule |
| --- | --- |
| Correctness | Every answer is compared with the known one. A wrong answer does not count, however fast. |
| Speed | Each query runs twice in a row and we report the second time, when recently used data is in memory. One user at a time, with the settings of Section 3.4. Text searches on plain files use 6 threads, because most of them run out of memory with 12, and 4 threads when the files are on S3. On disk all queries were run three times; on S3, once. |
| Target | Every query in under 5 seconds. |
| Memory | At most 16 GB for everything that runs at the same time. |
| Remote storage | A local S3-compatible server [7], cut off from the internet, with 30 ms added to every request. |
| Uncertainty | Brackets give 95% intervals for samples, and the lowest and highest value for repeated runs. |
| Machine | Apple M4 Max with 64 GB of memory and a local SSD. |

### 3.4 Tuning

A comparison is only fair if each system runs at its best. We therefore tried the settings that each vendor's documentation names for reading, one at a time, under the same limits: 12 threads for computing and 14.4 GB of memory for the whole process. Reads that wait for storage could use more threads. The test queries were four phrases and one pattern that are not among the 587 measured queries, and a tenth of the measured look-ups and counts. A setting was kept if it made either the text searches or the other queries at least 5% faster without slowing the rest, and the kept settings were then checked together. We had planned to judge by total time alone, but text searches make up almost all of it and would have hidden gains on look-ups. Table 4 shows the outcome and the appendix lists everything we tried. A setting also had to stay within the memory limit on the 587 queries. One did not: 256 reading threads made the indexed files on S3 6% faster in the test, but one of the measured phrase searches then used too much memory, so we returned to the starting point. Plain files on S3 also ran out of memory on three of the measured queries. We ran those classes of query again with fewer threads, 4 for text searches and 6 for class Q13, and all answers were then correct.

Table 4: The settings chosen for each system, and the change in total time of the test queries compared with the settings we started from. A minus sign means faster.

| System | Files on | Chosen setting | Text searches | Other queries |
| --- | --- | --- | --- | --- |
| Plain Parquet | disk | file summaries kept in memory; 12 threads, 6 for text searches | −1% | −7% |
|  | S3 | the same, with 32 threads, 4 for text searches and 6 for Q13 | – | −63% |
| Indexed Parquet | disk | file summaries kept in memory | 0% | −23% |
|  | S3 | starting point kept | – | – |
| LanceDB | disk | 32 threads for reading | −21% | −4% |
|  | S3 | starting point kept | – | – |

We also tried to give LanceDB a word index like the one in the indexed files. It failed at full size for a structural reason. LanceDB finds whole words only, so a search also needs a list of all words to find "Error" inside "RateLimitError". With that list, the word index takes 160 GB, against 66 GB for the three-letter index. Opening it loads the complete dictionary of every part of the index into memory. For our 702 million distinct words these dictionaries take 31 GB, and every attempt to open the index passed 13 GB within seconds. Most of these words are not language but random identifiers, which agent traces contain in great numbers. A third kind of index that LanceDB offers, made for exact matches, would take about 450 GB, estimated from a 1% sample. LanceDB therefore keeps its three-letter index. The indexed files do not have this problem because DuckDB reads only the part of the word list that a search needs.

### 3.5 Experiments

Table 5: The experiments.

| Experiment | Question | What we expected | What we measure |
| --- | --- | --- | --- |
| E1 Storage | How large is each store, and what do indexes add? | Plain files within twice the size of the best general compression | size by part |
| E2 Query speed | Which queries meet the target, and what limits the others? | Plain files need over a minute for text search; an index brings it to seconds | time per query, share of total time |
| E3 Remote storage | Can the files stay on S3? | Yes for look-ups, no for broad text search | time, requests and bytes per query |
| E4 Daily use | What do new data and several users cost? | New data visible within minutes; a 50 ms limit for several users missed | time to add a batch; queries per second |
| E5 Use by a model | Does a run fit in a model's context, and what is lost if it is cut? | Most runs fit if each message is kept once, and most do not if every call is logged in full | tokens per run; evidence that survives |
| E6 Finding failures | Can search find the step a person blamed? | Word search rarely works on the whole dataset; search by meaning helps a little | share found in the first ten results |
| E7 Repeated attempts | How often does the same setup both pass and fail? | No expectation stated in advance | share of pairs of attempts that disagree; cost of adding a source |

## 4 Results

Table 6: Summary of the three systems on local disk. The middle of three runs; brackets give the lowest and highest.

| Measure | Plain Parquet | Indexed Parquet | LanceDB |
| --- | --- | --- | --- |
| Queries |  |  |  |
| Correct answers | 587 of 587 | 587 of 587 | 587 of 587 |
| Queries over 5 seconds | 28 (28–28) | 6 (6–6) | 20 (20–20) |
| Median query | 0.26 s (0.26–0.26) | 0.038 s (0.038–0.044) | 0.018 s (0.017–0.018) |
| Slowest query | 161 s (161–161) | 24.2 s (24.0–24.3) | 54.0 s (53.6–54.0) |
| All queries, one after another | 24.1 min (23.9–24.3) | 2.1 min (2.1–2.2) | 5.3 min (5.3–5.4) |
| Cost |  |  |  |
| Size on disk | 176 GB | 182 GB | 320 GB |
| Most memory used | 8.5 GB | 8.6 GB | 8.8 GB |

### 4.1 E1: Storage

Plain Parquet is already compact. On a random sample of files it takes 0.77 times (0.75–0.80) the space of the same runs compressed one by one, and 1.14 times (1.12–1.17) the space of all of them compressed as one long stream. The stream is close to the best that general compression can do, but nothing in it can be looked up without unpacking what comes before. So the plain store pays about 14% for being searchable at all, far less than the factor of two we expected.

Storing each message once also matters. Sizes in this paragraph are before compression. The sources' messages add up to 810 GB. Removing repeats within each run saves 6%, because most sources already record a conversation once. Removing repeats across the runs of a source saves 47% and leaves 432 GB. Agents make many attempts at the same task, and those attempts begin with the same instructions and read the same files. A store that treats runs as separate documents misses this saving.

Indexes cost little overall. The text index takes 58 GB, or 32% of the indexed store, yet that store is only 3% larger than the plain one. The likely reason is the sort order, which puts similar texts next to each other where the compressor can use them; we did not measure its effect alone. In the indexed files, 457 GB of distinct text shrinks 4.6 times. In LanceDB the same text shrinks 2.3 times, and this accounts for most of the difference between the two stores (Figure 4). The two text indexes are similar in size.

Figure 4: Size of each store in GB, by what the space is used for. The plain store has no text index, and its size is shown as a whole.

*Finding.* A full text index over 1.33 TB of traces can be had for almost no extra space, provided that similar runs are stored together and each message is stored once.

### 4.2 E2: Query speed

Figure 5 shows every class of query and Table 7 groups them by kind. The three kinds behave so differently that a single average would hide the result.

Figure 5: Time per query by class, on a logarithmic scale. Dots are medians and lines reach the slowest query of the class. The dashed line is the 5-second target.

Table 7: Query times by kind of query. The last column is the share of the system's total time for all 587 queries.

| Kind (queries) | System | Median | Slowest | Over 5 s | Share of time |
| --- | --- | --- | --- | --- | --- |
| Look-ups (502) | Plain Parquet | 0.26 s | 6.9 s | 9 | 13% |
|  | Indexed Parquet | 0.034 s | 0.51 s | – | 17% |
|  | LanceDB | 0.017 s | 0.66 s | – | 6% |
| Filters and counts (70) | Plain Parquet | 0.12 s | 7.9 s | 4 | 3% |
|  | Indexed Parquet | 0.15 s | 1.9 s | – | 14% |
|  | LanceDB | 0.026 s | 12.4 s | 7 | 22% |
| Text searches (15) | Plain Parquet | 77.5 s | 161 s | 15 | 84% |
|  | Indexed Parquet | 3.9 s | 24.2 s | 6 | 68% |
|  | LanceDB | 11.9 s | 54.0 s | 13 | 72% |

*Look-ups are solved by any index.* Both indexed systems answer every one of the 502 look-ups in under a second. LanceDB is the faster of the two, and over all queries it beats the indexed files on 526 of 587. The difference is a few hundredths of a second, which one person will not notice, though it could matter to a service with many users. Plain files are also fast when they can skip most of the data, but finding all runs of one task takes them nearly seven seconds because no column holds the task.

*Counts depend on having the right small table.* The indexed store answers questions such as "how many runs failed, by source" from its run table, and none of its 70 filters and counts takes more than about two seconds. LanceDB is faster on simple filters but needs up to 12 seconds where a question must combine many rows, as when following links between parent and child steps or adding up tokens by month.

*Text search decides the outcome.* Only 15 queries search all text, yet they take 84% of the total time with plain files, 72% with LanceDB and 68% with the indexed files. Plain files must read everything, so even a phrase that occurs nowhere takes about 79 seconds. They also need more memory: with 12 threads, 11 of the 15 text searches exceeded the 10 GB given to the database and failed, so we ran those with 6 threads. The plain files might be faster on a machine with more memory. On those five phrase searches, the word index is 7 to 20 times faster than plain files and two to three times faster than LanceDB.

The two indexes narrow the search differently. A word such as "RateLimitError" is rare as a whole, but its three-letter pieces are everywhere, so LanceDB's index lets through many texts that do not match. In the searches we traced, it looked up the candidates in under a tenth of a second and then read 31 to 37 GB of text to check them. The word index spends longer on the look-up and reads less in all, between 11 and 31 GB for the phrases in Table 10.

All 6 of the indexed store's misses are text searches, and the slowest, a pattern that begins with "exit code", is also the one that has to read the most text. How common the words are matters more than how many results there are: one exact string with only four results takes 6.3 seconds, because the words in it occur in a great many other texts. The search for "Segmentation fault" sits right at the limit: it took 4.9 to 5.0 seconds in the three runs.

Table 8: Where the indexed store spends its time in text searches: finding candidate texts in the index, reading and checking those texts, and everything else, such as joining the matches to their steps. For Q16-000 the index gave no help in 52 parts of the store, which were read in full and are not counted as candidates.

| Search | Text | Candidates | Matches | Index | Reading | Rest | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Q16-000 | exit code:? [1-9][0-9]* | 4,636,040 | 641,013 | 4.8 s | 17.7 s | 1.1 s | 23.6 s |
| Q4-001 | Traceback (most recent call last) | 884,728 | 881,400 | 2.4 s | 7.2 s | 1.7 s | 11.3 s |
| Q4-002 | Permission denied | 125,893 | 90,774 | 3.4 s | 3.4 s | 1.5 s | 8.3 s |
| Q4-003 | RateLimitError | 26,641 | 22,778 | 4.3 s | 2.2 s | 1.5 s | 8.0 s |
| Q16-001 | permission denied | 125,893 | 105,909 | 3.5 s | 3.0 s | 1.3 s | 7.7 s |
| Q8-002 | a string from a trace | 449,373 | 4 | 2.3 s | 4.1 s | 0.0 s | 6.4 s |
| Q4-000 | Segmentation fault | 16,256 | 3,312 | 1.9 s | 1.5 s | 1.4 s | 4.8 s |
| Q4-004 | xyzzy-no-such-phrase | 8,766 | 0 | 1.9 s | 1.2 s | 0.7 s | 3.8 s |
| Q13-003 | AssertionError and git diff, without Traceback | 511,998 | 261,325 | 0.6 s | 2.9 s | 0.2 s | 3.7 s |
| Q8-000 | a string from a trace | 109,249 | 109,219 | 2.8 s | 0.4 s | 0.1 s | 3.2 s |
| Q13-002 | RateLimitError | 2,392 | 888 | 1.0 s | 0.5 s | 0.0 s | 1.5 s |
| Q10-009 | ModuleNotFoundError, then pip install | 153,850 | 113,361 | 0.2 s | 1.1 s | 0.1 s | 1.4 s |
| Q8-003 | a string from a trace | 236 | 4 | 1.1 s | 0.0 s | 0.0 s | 1.1 s |
| Q8-001 | a string from a trace | 18 | 11 | 0.7 s | 0.0 s | 0.0 s | 0.7 s |
| Q10-010 | SyntaxError, then submit | 180,499 | 177,756 | 0.1 s | 0.5 s | 0.0 s | 0.7 s |

Table 8 shows two separate costs. Over all 15 searches, reading and checking texts takes 53% of the time, the index 36%, and everything else 11%. Reading dominates when a search has many candidates. That cost is partly unavoidable, because a search with 881,400 matches has to visit them. It is wasted when the candidates turn out not to match: the string with four results has 449,373 candidates, since the index records which words a text contains but not their order. An index that also stored word positions could rule such texts out, at the price of more space.

The index itself sets a lower limit. On the phrase searches it takes about two to four seconds, even for a phrase that occurs nowhere. Two kinds of work are involved: finding which indexed words the phrase may be part of, and reading the lists of texts for those words. The first is largest for a single word, which may lie inside a longer one, as "RateLimitError" does in "RateLimitErrorHandler", so the list of all words has to be scanned. We did not time the two parts separately. "RateLimitError" is the clearest case: the index takes 4.3 of its 8.0 seconds.

*Finding.* With indexes, 581 of 587 queries finish within five seconds on a laptop, and the same six miss the target in each of three runs. What remains slow is searching all text for strings made of common words.

### 4.3 E3: Remote storage

In practice the files would live on cloud storage such as S3, where every read is a separate request with a delay. We simulate this with a local server and 30 ms per request, and compare three arrangements of the indexed store with plain files and LanceDB (Table 9).

Table 9: All queries with the files on simulated S3.

| Arrangement | Correct | Over 5 s | Median | Slowest |
| --- | --- | --- | --- | --- |
| Indexed, full local copy | 587 of 587 | 6 | 0.038 s | 22.0 s |
| Indexed, indexes local and texts on S3 | 587 of 587 | 11 | 0.070 s | 90.9 s |
| Indexed, everything read from S3 | 587 of 587 | 16 | 0.070 s | 110 s |
| Plain Parquet, everything read from S3 | 587 of 587 | 29 | 0.28 s | 252 s |
| LanceDB, everything read from S3 | 587 of 587 | 22 | 0.21 s | 238 s |

Reading everything from S3, the indexed store answers 16 queries in more than five seconds, against 6 on local disk, and LanceDB 22 against 20. Look-ups remain fast because they need few requests, and data read once stays in memory. Broad text searches do not: the slowest, a pattern search, takes 110 s on the indexed store and 238 s on LanceDB. For these two systems the reason is the number of requests rather than the amount of data (Table 10). A phrase search over the indexed store makes 40,000 to 63,000 requests. One after another, at 30 ms each, these would take 20 to 30 minutes; the store finishes in 30 to 72 seconds only because about 37 requests are in flight at any time.

Table 10: Phrase searches with everything read from S3.

| Phrase | Indexed Parquet: Requests | Indexed Parquet: Read | Indexed Parquet: Time | LanceDB: Requests | LanceDB: Read | LanceDB: Time |
| --- | --- | --- | --- | --- | --- | --- |
| Segmentation fault | 48,567 | 12 GB | 30 s | 103,347 | 38 GB | 52 s |
| Traceback (most recent call last) | 54,787 | 30 GB | 72 s | 251,564 | 48 GB | 138 s |
| Permission denied | 62,974 | 19 GB | 48 s | 133,239 | 39 GB | 83 s |
| RateLimitError | 48,779 | 17 GB | 39 s | 240,706 | 50 GB | 142 s |
| xyzzy-no-such-phrase | 40,675 | 11 GB | 38 s | 17,613 | 32 GB | 20 s |

LanceDB makes two to almost five times as many requests for the four phrases that do occur and takes 1.7 to 3.6 times as long. It wins on the phrase that occurs nowhere. There the word index still has to read the long lists for common words such as "no" and "such", while LanceDB can rule the phrase out with fewer reads.

Figure 6: The five phrase searches under each arrangement, in seconds.

Plain files show what happens without an index. Their look-ups stay fast, with a median over all queries of 0.28 s against 0.26 s on disk, but every phrase search reads 166 GB of text in about 84,000 requests and takes 118 to 123 seconds, whatever the phrase. On disk the same searches take 75 to 80 seconds. The slowest query, an exact string, takes 252 s. Our simulation adds delay but does not limit bandwidth, so it is kind to plain files: over a network of 10 gigabits per second, moving 166 GB alone would take more than two minutes for each search.

Keeping only the indexes on local disk removes part of the delay, but the matching texts still have to be fetched. A full local copy removes all of it.

*Finding.* S3 works well as the permanent home of the data, and look-ups can run straight from it. Text search needs a full copy on the machine that answers queries. At 182 GB, that copy fits on an ordinary laptop.

### 4.4 E4: Daily use

*New data.* We held back 554,318 runs and added them in 38 batches, 14 of a day and 24 of an hour. Most runs have no date, so the assignment to days is ours. This experiment compares each store with itself before and after, and uses the settings from before tuning. Table 11 shows the cost.

Table 11: Adding data. Brackets give the shortest and longest time. The LanceDB times leave out preparing the incoming runs, which the indexed times include, so the two columns of times cannot be compared directly.

| Measure | Indexed Parquet | LanceDB |
| --- | --- | --- |
| Add one day (about 36,967 runs) | 38 s (36–43) | 12 s (11–13) |
| Add one hour (about 1,533 runs) | 7.1 s (6.8–9.0) | 1.0 s (0.9–1.9) |
| Space for all 38 batches | 7.9 GB | 15.6 GB |
| Correct answers afterwards | 587 of 587 | 587 of 587 |
| Median query, before and after | 0.062 s, 0.081 s | 0.018 s, 0.022 s |
| Queries over 5 s, before and after | 6, 8 | 20, 20 |

For the indexed store, the time to add a batch is a fixed cost of about 6 seconds plus about 0.9 ms per run. Hourly batches are therefore affordable, but adding runs one at a time would not be. Each batch leaves its own small set of files, and broad queries must visit them all, which is why the median query slows by about a third after 38 batches. Merging the batches takes a little over six minutes and restores the median to 0.062 s and the misses to 6. One merge a night is enough.

The two systems also differ in what a reader can see during an update. The indexed store publishes a batch by replacing one small file, so a reader sees all of it or none of it. LanceDB updates its four tables one after another, so for a moment a run can be in one table and missing from another.

*Several users.* One, four and eight users send queries at once, first look-ups only and then a mix in which one query in ten is a phrase search. Each user sends the next query as soon as the last one is answered, and all users share one process with 12 threads. The limit we set is that 95% of look-ups finish within 50 ms. Plain files are left out of the second mix because most text searches on them run out of memory even for one user unless half the threads are switched off.

Table 12: Several users at once, the middle of three repetitions. The first three figures are for look-ups alone; "95% within" is the time in which 95% of them finish. The last two are medians from the mix with text searches. * With the starting settings of LanceDB, because the chosen ones ran out of memory. Every answer given was correct.

| System | Users | Look-ups per second | Median | 95% within | Opening a run, in the mix | Phrase search, in the mix |
| --- | --- | --- | --- | --- | --- | --- |
| Plain Parquet | 1 | 7 | 117 ms | 270 ms | – | – |
|  | 4 | 9 | 425 ms | 736 ms | – | – |
|  | 8 | 9 | 892 ms | 1,509 ms | – | – |
| Indexed Parquet | 1 | 22 | 25 ms | 149 ms | 22 ms | 8 s |
|  | 4 | 42 | 64 ms | 320 ms | 40 ms | 22 s |
|  | 8 | 48 | 96 ms | 605 ms | 90 ms | 35 s |
| LanceDB | 1 | 58 | 10 ms | 33 ms | 12 ms | 17 s |
|  | 4 | 145 | 12 ms | 81 ms | 30 ms | 48 s |
|  | 8 | 188 | 18 ms | 207 ms | 25 ms* | 61 s* |

LanceDB serves the most users. With eight of them it answers 188 look-ups per second, about four times as many as the indexed files and 21 times as many as plain files. It is also the only system that meets the 50 ms limit for one user. With four users, 95% of its look-ups finish within 81 ms in the middle repetition, and only one of the three stayed under 50. The indexed files miss the limit even for one user, because filtering steps takes them about 147 ms. Opening a run, the most common look-up, takes them 22 ms.

Eight users do not get eight times the work done. Throughput rises 3.3 times for LanceDB, 2.2 times for the indexed files and 1.3 times for plain files, so each user waits longer. Text searches suffer most: with eight users the median phrase search takes 35 seconds on the indexed files and 61 seconds on LanceDB, more than three times as long as for one. They do not hold up the other users much. On the indexed files, opening a run with eight users takes 90 ms while others search text and 86 ms when nobody does. On LanceDB it takes 25 and 15 ms.

Settings chosen for one user do not always suit eight. With 32 threads for reading, LanceDB went over our memory limit in all three repetitions of the mix with eight users, so the figures marked * come from its starting settings, which stayed within the limit at 11 GB. With four users the chosen settings ran, but were no faster: the median phrase search took 48 seconds, against 40 with the starting settings. A service that mixes look-ups with text searches should therefore tune for the number of users it expects, or limit how many text searches run at once.

*Finding.* Files that never change once written can still take in new data every hour, at the price of a short nightly merge. LanceDB is the better choice when many people look things up at once, but no system reliably meets a 50 ms limit with several users, and text searches slow each other down.

### 4.5 E5: Use by a model

Whether a trace fits in a model's context depends more on how it is recorded than on what the agent did. With each message kept once, the median run is 19,332 (19,212–19,463) tokens and 99.1% (99.0–99.1) of runs fit in 128,000. With every call logged in full, the same runs have a median of 103,564 (102,558–104,784) tokens and 69.5% (68.5–70.4) fit. That is more than we expected: we had thought that most runs would not fit when logged in full. The average is set by SWE-ZERO, whose runs are short, and Table 13 shows that the groups differ widely. In the trajectory sets, keeping each message once raises the share that fits from 33% to 90%. In Exgentic, which logs every call in full, only a quarter of the runs fit.

Table 13: Run size in tokens and the share of runs that fit in 128,000 tokens. Exgentic, HAL, TraceLab and TRAIL are shown as their sources recorded them, so both figures are the same. TraceLab has no text, so its figures count only the structure of the runs.

| Group | Median, in full | Median, once | Fits, in full | Fits, once |
| --- | --- | --- | --- | --- |
| SWE-ZERO | 113,485 | 20,255 | 65% | 100% |
| Training rows | 1,060 | 962 | 100% | 100% |
| Trajectory sets | 405,989 | 47,329 | 33% | 90% |
| Coding sessions | 47,099 | 23,663 | 75% | 93% |
| HAL | 122,160 | 122,160 | 51% | 51% |
| Exgentic | 342,443 | 342,443 | 25% | 25% |
| TraceLab | 26,194 | 26,194 | 85% | 85% |
| TRAIL | 117,432 | 117,432 | 51% | 51% |

A run that does not fit has to be shortened. To see what that costs, we take the three groups with the most long runs, give each run a budget of 32,000 tokens, and shorten it in four ways. In these groups only 5%, 4% and 35% of the runs fit the budget whole. Table 14 shows how often four kinds of evidence survive.

Table 14: Share of runs in which all evidence of a kind survives a limit of 32,000 tokens, counting the runs that have such evidence. A dash means the group does not record it. Failed calls in HAL rest on 97 runs.

| Group | What the model is given | Outcome | Failed calls | Tool errors | Final answer |
| --- | --- | --- | --- | --- | --- |
| Exgentic | Start of the run | 77% | 1% | 8% | 6% |
|  | End of the run | 6% | 3% | 5% | 77% |
|  | End of the last model call | 0% | 0% | 3% | 90% |
|  | Outline of the steps | 100% | 99% | 16% | 29% |
| HAL | Start of the run | 100% | 14% | – | 4% |
|  | End of the run | 4% | 51% | – | 80% |
|  | End of the last model call | 9% | 0% | – | 98% |
|  | Outline of the steps | 100% | 100% | – | 0% |
| Trajectory sets | Start of the run | – | – | 35% | 35% |
|  | End of the run | – | – | 35% | 100% |
|  | End of the last model call | – | – | 61% | 100% |
|  | Outline of the steps | – | – | 2% | 17% |

Cutting a long run at either end loses most of what a reader would look for. The start keeps the outcome, which our format records on the first step, and little else. The end keeps the final answer and little else. Two other views do much better at what they cover. An outline, which lists every step with only the beginning of its text, keeps the outcome and at least 99% of failed calls. The last model call keeps the final answer in 90% to nearly 100% of runs, because it carries the conversation up to that point.

Put together, the outline and the last call would cover three of the four kinds. Tool errors are the exception. They sit in the middle of a run and are often long, and no view keeps them in more than 16% of the Exgentic runs that have them or 61% in the trajectory sets. They have to be picked out of the trace on purpose, which is a query and not a cut.

*Finding.* Keeping each message once is what makes most traces readable by a model. For long runs, the evidence has to be selected: an outline, the last call, and the tool errors found by a query.

### 4.6 E6: Finding failures

TRAIL [8], Who&When [9] and AgentRx come with notes in which a person describes what went wrong in a run and points to the step. We use each description as a search and ask whether the step the person chose is among the first ten results. The search covers the 537 million steps that contain text.

Table 15: Word search. Share of descriptions for which the right step is among the first ten results, by how the description is written.

| Source | The description | Number | Whole dataset | Inside the failed run |
| --- | --- | --- | --- | --- |
| Who&When | quotes the step | 20 | 75.0% (55.0–90.0) | 100.0% (100.0–100.0) |
| Who&When | describes the mistake | 124 | 18.6% (12.1–25.0) | 77.0% (69.1–84.1) |
| Who&When | names no detail | 30 | 26.7% (13.3–43.3) | 76.0% (61.8–88.7) |
| TRAIL | quotes the step | 154 | 7.5% (3.6–11.7) | 76.9% (70.1–83.0) |
| TRAIL | describes the mistake | 503 | 1.8% (0.8–3.0) | 67.1% (63.1–70.9) |
| AgentRx | quotes the step | 12 | 20.8% (0.0–41.7) | 79.2% (54.2–100.0) |
| AgentRx | describes the mistake | 113 | 10.9% (5.7–16.5) | 45.1% (36.2–53.8) |
| AgentRx | names no detail | 21 | 7.1% (0.0–19.1) | 53.6% (33.6–75.2) |

Over all 978 descriptions, word search finds the right step 8.5% (6.7–10.2) of the time. The wording of the description matters most. In Who&When, a description that quotes the step leads to it 75% of the time, and one that only describes the mistake 19% of the time. People describe a mistake in their own words, and those words often do not occur in the step. TRAIL is harder still: even a quote leads to the step only 7% of the time. Its model calls are logged in full, so the same text appears in many steps of a run and a match does not single one out.

If the failed run is already known, the search finds the step 68.2% (65.4–71.0) of the time. That is less impressive than it sounds, because many runs are short: ten steps picked at random would include the right one 48% of the time.

Search by meaning may help where the words differ. It compares embeddings, lists of numbers that a model computes so that texts about the same thing get similar ones. We use the model EmbeddingGemma 2, and combine the two searches by adding up the reciprocal ranks they give each step. Embedding every step would take too long on one machine, so this comparison uses the labelled runs and 69,871 other steps with text, drawn at random. Finding a step in this sample is much easier than finding it in the whole dataset, so the sample shows which search is better and not how well it would do at full size.

Table 16: Word search, search by meaning and both combined. Share of descriptions for which the right step is among the first ten results, and the difference from word search on the full step. Brackets give 95% intervals.

| Search | Text searched | Inside the failed run | Difference | Among the sample | Difference |
| --- | --- | --- | --- | --- | --- |
| Words | the full step | 68.2% (65.4–71.0) | – | 21.3% (18.8–23.7) | – |
|  | only what the step adds | 68.4% (65.8–71.1) | +0.3 (-2.8 to +3.7) | 25.9% (23.2–28.5) | +4.6 (+2.5 to +6.9) |
| Meaning | the full step | 71.5% (69.0–74.2) | +3.3 (+0.6 to +6.2) | 24.9% (22.1–27.5) | +3.6 (+0.8 to +6.6) |
|  | only what the step adds | 67.2% (64.5–70.0) | -1.0 (-4.0 to +2.2) | 22.1% (19.4–24.6) | +0.8 (-1.7 to +3.4) |
| Both | the full step | 72.1% (69.5–74.9) | +4.0 (+1.7 to +6.2) | 27.3% (24.5–30.0) | +6.0 (+3.8 to +8.4) |
|  | only what the step adds | 68.9% (66.1–71.7) | +0.7 (-2.1 to +3.5) | 27.4% (24.6–30.1) | +6.1 (+3.8 to +8.5) |

Table 17: The same comparison by kind of description, on the full step.

| Source | The description | Number | Words, in run | Meaning, in run | Both, in run | Words, sample | Meaning, sample | Both, sample |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Who&When | quotes the step | 20 | 100% | 100% | 100% | 95% | 80% | 90% |
| Who&When | describes the mistake | 124 | 77% | 78% | 76% | 36% | 25% | 35% |
| Who&When | names no detail | 30 | 76% | 75% | 75% | 30% | 10% | 30% |
| TRAIL | quotes the step | 154 | 77% | 82% | 81% | 35% | 54% | 52% |
| TRAIL | describes the mistake | 503 | 67% | 72% | 74% | 10% | 15% | 16% |
| AgentRx | quotes the step | 12 | 79% | 75% | 75% | 42% | 50% | 42% |
| AgentRx | describes the mistake | 113 | 45% | 47% | 44% | 18% | 25% | 23% |
| AgentRx | names no detail | 21 | 54% | 49% | 54% | 19% | 11% | 19% |

Search by meaning helps, but not much. Combining it with word search raises the share found from 68% to 72% inside the failed run, and from 21% to 27% in the sample. Both gains are larger than the uncertainty. Most of the gain comes from TRAIL. In Who&When, search by meaning alone does worse than word search, above all when the description names no detail (10% against 30% in the sample). Combining the two largely avoids that loss. For AgentRx the differences are within the uncertainty.

In the sample, much of the gain is available without a model. If word search looks only at the text that a step adds, and skips the conversation repeated from earlier steps, it finds 26%. For quotes from TRAIL its share rises from 35% to 54%, as high as search by meaning on the full step (54%). Inside a single run, skipping the repeated text makes no clear difference.

None of this makes search over the whole dataset work. From the sample we estimate how many steps in the whole dataset would rank above the right one. For the middle description this is about 138,000 steps with word search and 23,000 with the combination. That is several times better, and still far from a list that a person could read.

*Finding.* Word search suits people who can quote what they are looking for. Neither word search nor search by meaning reliably finds a failure from a description of the mistake. Leaving out repeated text and combining the two searches both help, but by a few percentage points.

### 4.7 E7: Repeated attempts

The data so far says little about why a run fails, because it rarely holds the same agent trying the same task again. The Harness Leaderboard [14] does. It gives each of 195 tasks from Terminal-Bench 2.1 and DeepSWE to 20 coding agents ("harnesses") with 6 models, up to three scored times each. We added its 93,599 scored attempts as one new batch after all other measurements, so the rest of this paper does not include them. A trace with at least one model call was published for 92,916 of them, and those are what we stored; the results below use all scored attempts. We took one file per attempt and left out logs and replaced attempts. The results of the attempts are kept in a separate file, like the notes of Section 2.1.

Building and publishing the batch in the indexed store took 9 minutes and 16 GB. All 587 queries were then asked again of the enlarged store. The 577 answers that the new runs should not change stayed the same, and the 10 that changed match a separate calculation on the plain files. Seven queries took more than five seconds, against six before, and the slowest took 30 seconds instead of 24.

Table 18: How often one attempt passes and the other fails, for two attempts at the same task. Brackets give 95% intervals over tasks.

| The two attempts share | They differ in | Disagree |
| --- | --- | --- |
| Harness, model and effort | Nothing but chance | 25.0% (23.4–26.5) |
| Model and effort | Harness | 28.0% (26.2–29.7) |
| Harness | Model | 38.3% (36.0–40.6) |

Chance explains most of what looks like a difference between harnesses. Two attempts with the same setup disagree 25% of the time, and changing the harness raises this only to 28%. Changing the model raises it to 38%. Comparing one run of each agent therefore says little. Of the 31,200 setups, 11,692 both passed and failed.

The size of a run does not give the answer away. Within a setup, failed attempts make 96% as many model calls as passed ones at the median, and in 44% of setups the failed attempts are the longer ones. To find out why an attempt failed, its steps have to be compared with those of one that passed.

*Finding.* Agents should be compared over repeated attempts. Setups that both pass and fail are also the right test for a store that should show where a run went wrong: the task, the agent and the length are nearly the same, and only the events differ.

## 5 Discussion

### 5.1 Which design for which use

Table 19: What the measurements suggest.

| If the main need is | Then use | Because |
| --- | --- | --- |
| Keeping traces and reading single runs | Plain Parquet | Look-ups take about 0.3 seconds and there is nothing to maintain |
| Look-ups for a service | LanceDB | Median look-up of 0.017 seconds, at 1.75 times the space. With eight users, four times as many look-ups per second as the indexed files. |
| Searching text, counting and comparing runs | Indexed Parquet | Fewest slow queries, smallest searchable store, updates that appear all at once |

### 5.2 Why others call for a new database

TrajectoryDB [1] and SmithDB [13] both argue that traces need a database of their own, and our results seem to say the opposite. Most of the disagreement is about what counts as a new database and which questions it has to answer.

*SmithDB is built from the same parts.* Its makers describe immutable files on object storage, a small catalog, large texts kept apart from the facts about each step, an inverted index, and a background job that merges small files. It runs on an existing query engine and an existing file format. Our indexed store has the same outline and was designed for the same data. We read this as support for our result: what makes traces fast to search is the layout and the index. What SmithDB adds is mostly the service around them, for steps that are still running, deletions, many customers at once and answers straight from object storage. Its makers report a median of 0.4 seconds for text search. That cannot be compared with our times, because neither the amount of data searched nor the test is published.

*TrajectoryDB asks for more than we tested.* The paper is a vision. It measures how agents behave in one production system but has no working database to compare. Table 20 sets its requirements against our measurements. Those about structure, order and repeated text are covered by ordinary tables and by storing each message once. Two are not covered: questions that a model has to judge, such as "which steps make an unsupported claim", and keeping track of which evidence a judgement came from. An index does not answer these.

Table 20: What a trace database is said to need, and what we found.

| Need | Named by | Our result |
| --- | --- | --- |
| Open a run, a step or a role | both | Met: under a second |
| Sequences of events, parent and child steps | both | Met on finished runs, with ordinary SQL |
| Rebuild what a model saw | TrajectoryDB | Met; but few of our sources record how agents rewrite their context |
| Repeated text | TrajectoryDB | Met: storing each message once removes 47% |
| Text search | SmithDB | Met on disk for all but 6 queries; not met when everything is read from S3 |
| New data | SmithDB | Met for hourly batches; steps still running were not tested |
| Many users, deletions, separate customers | SmithDB | 50 ms limit missed with several users; the others not tested |
| Questions a model must judge | TrajectoryDB | Not tested; search by meaning helped little (Section 4.6) |
| Which evidence supports a judgement | TrajectoryDB | Not tested |

*Some tools go the other way.* Atel [15] records the sessions of coding agents in one SQLite file per project, without a text index. It pairs the start and the result of every tool call into one action, so that a failed attempt can be set beside the one that worked. It is made for the history of one project and we have not measured it, but comparing actions rather than raw text is the idea behind our first next step (Section 5.4).

*Why indexing was enough here.* Three properties of our setting make the problem easier. A finished trace never changes, so the hardest work of a database, coordinating changes, largely disappears. The repetition in traces is regular enough to remove in the data model, before any engine sees it. And the one slow question, text search, has had a standard answer for decades. The result should hold for finished traces on one machine. It may not hold for a live service with many customers, and our data cannot show that it does.

### 5.3 Limitations

We compare three systems that we set up ourselves and no existing trace product, so we cannot say how any of them would do against Grafana Tempo or Langfuse. We tuned all three by the same rules, but we designed the indexed store ourselves and know it best, and a LanceDB expert might still improve on our setup. The queries are ours rather than taken from the logs of real users, and the indexed store was tuned with them, so its results on new questions may be worse. We chose the five-second target knowing how plain files perform.

The queries also ask only what our tables can answer. In a sample of 2.1 million runs, the name of the tool is in a column of its own for 0.8% and the result of a tool call for 0.06%. In the other runs, tool calls are part of the text of a message. Such text can be searched, but SQL cannot compare the actions of two runs.

All times come from one fast laptop with recently used data in memory. The S3 delay is an assumed 30 ms per request, without limits on bandwidth. We have not tested what happens when a machine fails during an update, how to delete a person's data, or how to limit who may see which runs. A real service needs all three.

### 5.4 Next steps

Each step tests a part of the claim that this paper leaves open. All of them concern storage and retrieval, and none needs a model.

Table 21: Next steps, in order.

| Step | Test | What would count against our claim |
| --- | --- | --- |
| 1. Comparing runs | Take tool calls out of the text of messages. Store a short signature of each: the tool, its arguments and its result in a normal form, and whether it failed. Then ask in SQL where two attempts at a task first differ, and which steps are common in failed attempts and rare in passed ones. | The comparison takes more than five seconds, or needs an operation that SQL cannot express well |
| 2. Text search from S3 | Store word positions, use fewer and larger index files, and join nearby reads into fewer requests. | Phrase searches still take more than five seconds without a local copy |
| 3. A readable view | Keep the words of a run apart from the format they were recorded in, so that a whole run or a part of it can be returned as plain text. Compare its length, its space and the time to produce it. | The view loses content, or is no faster to read than one made when asked |
| 4. Live traces | Steps that arrive in pieces, deletions, and many users at once. | Small batches and merging cannot keep up, or look-ups stay above 50 ms |

## 6 Related Work

Monitoring systems for software services keep traces in tables with one row per step, as ClickHouse and Grafana Tempo do [10, 11]. Our plain store follows the same pattern. Its file format descends from work on storing nested records by column [12]. The inverted index we add is the standard structure behind text search engines [5].

Lance [6] redesigns the file format so that single rows can be read quickly, which fits its fast look-ups here. TrajectoryDB [1] and SmithDB [13] argue that agent runs need a database of their own (Section 5.2). Tools for observing AI applications, such as Langfuse, Arize Phoenix and LangSmith, record the same kind of data, but we know of no published measurements of what it costs them to store and search it.

## 7 Conclusion

We asked whether agent traces need a new database. Our measurements on 16.6 million runs support five conclusions.

1. **A new engine is not needed to store and search finished traces.** Parquet files, DuckDB and standard indexes answer 581 of 587 queries within five seconds, all of them correctly, in less than 16 GB of memory.

1. **The index matters more than the engine.** The same files and the same engine go from 28 slow queries to 6 once indexes are added. Between the two indexed systems, the kind of text index separates them on text search: whole words leave less text to check than three-letter sequences do. The engine does matter for a service with many users, where LanceDB answers about four times as many look-ups per second.

1. **Indexes are nearly free in space if the data is arranged well.** Storing each message once removes 47% of the message text, and the indexed store ends up 3% larger than the plain one.

1. **Remote storage and daily updates do not change the picture, with one condition.** Text search needs a local copy, because tens of thousands of small requests are slow at any realistic delay. New data can be added every hour with a short merge each night.

1. **The open problem is the reader.** No single way of shortening a long trace keeps all the evidence, and a description of a failure rarely leads to the failed step. Adding search by meaning helps by only a few percentage points.

These conclusions concern finished traces on one machine. For a live service with many customers the case for a new kind of database is still open. The next step is to store each step in a form that can be compared, so that a query can show where a failed attempt left the path of one that passed.

## Appendix: All settings tried

Table 22: Total seconds for the test queries with each setting. Text is the sum over the five text searches for the two indexed systems, and over the first two or three phrases for plain files. Other is the sum over the look-ups and counts. "Out of memory" means more than 10 GB inside DuckDB or more than 13 GB for the whole process.

| System and place | Setting | Text | Other | Peak memory |
| --- | --- | --- | --- | --- |
| Plain Parquet, disk | starting point (6 threads) | 268 s | 30.2 s | 4.0 GB |
|  | 8 threads | out of memory | 26.5 s | 4.1 GB |
|  | 12 threads, 12 GB for DuckDB | out of memory | 23.0 s | 6.2 GB |
|  | keep file summaries in memory | 266 s | 27.7 s | 4.3 GB |
|  | the same, and do not check files for changes | 256 s | 27.4 s | 4.5 GB |
|  | 16 threads for reading | 261 s | 31.1 s | 3.9 GB |
|  | 12 threads, no text searches | left out | 23.1 s | 0.9 GB |
|  | 12 threads, file summaries in memory, no text searches | left out | 21.6 s | 1.8 GB |
| Plain Parquet, S3 | starting point (6 threads) | 163 s | 69.7 s | 10.6 GB |
|  | 32 threads | out of memory | 37.8 s | 11.5 GB |
|  | 128 threads for reading | out of memory | 68.9 s | 10.2 GB |
|  | 256 threads for reading | 162 s | 68.8 s | 10.2 GB |
|  | read further ahead | out of memory | 56.7 s | 10.0 GB |
|  | let the file cache use the disk | 194 s | 72.8 s | 10.6 GB |
|  | 32 threads, file summaries in memory, no text searches | left out | 25.7 s | 7.7 GB |
|  | the same, and read further ahead | left out | 26.2 s | 7.7 GB |
| Indexed Parquet, disk | starting point (12 threads) | 109 s | 4.1 s | 7.5 GB |
|  | 8 threads | 150 s | 4.3 s | 7.4 GB |
|  | 16 threads (over the limit, for information) | 102 s | 4.2 s | 8.1 GB |
|  | 8 GB for DuckDB instead of 5 GB | 111 s | 4.3 s | 7.9 GB |
|  | keep file summaries in memory | 109 s | 3.2 s | 8.6 GB |
|  | the same, and do not check files for changes | 109 s | 3.1 s | 9.0 GB |
| Indexed Parquet, S3 | starting point (64 requests at once) | 518 s | 4.7 s | 12.2 GB |
|  | 128 requests at once | 523 s | 5.8 s | 12.2 GB |
|  | 256 threads for reading | 486 s | 4.7 s | 12.7 GB |
|  | the same, and keep file summaries in memory | 489 s | 4.7 s | 12.6 GB |
| LanceDB, disk | starting point (8 threads for reading) | 277 s | 2.5 s | 6.3 GB |
|  | 16 threads for reading | 232 s | 2.4 s | 7.2 GB |
|  | 32 threads for reading | 220 s | 2.4 s | 7.0 GB |
|  | 32 threads for reading, repeated | 211 s | 2.3 s | 5.6 GB |
|  | 64 threads for reading | 256 s | 2.3 s | 5.8 GB |
|  | 128 threads for reading | 393 s | 2.4 s | 8.1 GB |
|  | 32 threads for reading, batches of 128 rows instead of 256 | 218 s | 2.4 s | 4.3 GB |
|  | 32 threads for reading, batches of 512 rows | 202 s | 2.4 s | 8.3 GB |
|  | batches of 1,024 rows | out of memory | – | 13.4 GB |
|  | batches of 8,192 rows (the default) | out of memory | – | 13.4 GB |
|  | 12 threads for computing in LanceDB | 286 s | 2.4 s | 5.3 GB |
|  | 1 GB read buffer | 277 s | 2.4 s | 7.7 GB |
|  | 32 threads for reading, 1 GB read buffer | 212 s | 2.4 s | 5.6 GB |
|  | 5 GB of index kept in memory | 280 s | 2.4 s | 7.1 GB |
|  | 8 GB for DuckDB instead of 5 GB | 270 s | 2.3 s | 5.8 GB |
|  | word index (six variants, all alike) | out of memory | – | 13.7 GB |
| LanceDB, S3 | starting point (64 threads for reading) | 873 s | 15.6 s | 10.7 GB |
|  | 128 threads for reading | out of memory | – | 13.4 GB |
|  | 256 threads for reading | out of memory | – | 13.5 GB |
|  | batches of 1,024 rows | out of memory | – | 13.3 GB |
|  | 128 threads for reading, batches of 128 rows | out of memory | – | 13.4 GB |

On a 1% sample we also compared ways of compressing LanceDB's texts. The strongest compression saved 3% of the space for three times the writing time, and no other layout was both smaller and faster than the one we use.

## References

1. TrajectoryDB: A New Database for Agent Trajectories. arXiv:2609.07782, 2026.

1. OpenTelemetry. Semantic conventions for generative AI systems. opentelemetry.io/docs/specs/semconv/gen-ai.

1. Apache Software Foundation. Apache Parquet file format. parquet.apache.org.

1. M. Raasveldt and H. Mühleisen. DuckDB: an embeddable analytical database. In Proc. SIGMOD, 2019.

1. J. Zobel and A. Moffat. Inverted files for text search engines. ACM Computing Surveys 38(2), 2006.

1. Lance: Efficient Random Access in Columnar Storage through Adaptive Structural Encodings. arXiv:2504.15247, 2025.

1. SeaweedFS. github.com/seaweedfs/seaweedfs.

1. TRAIL: Trace Reasoning and Agentic Issue Localization. arXiv:2505.08638, 2025.

1. Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems. arXiv:2505.00212, 2025.

1. ClickHouse. OpenTelemetry exporter and traces schema. clickhouse.com/docs.

1. Grafana Labs. Tempo Parquet backend. grafana.com/docs/tempo.

1. S. Melnik et al. Dremel: interactive analysis of web-scale datasets. Proc. VLDB Endowment 3(1), 2010.

1. A. Gola. We built SmithDB, the data layer for agent observability. LangChain, May 2026. langchain.com/blog/introducing-smithdb. Architecture: docs.langchain.com/langsmith/self-host-smithdb-architecture.

1. J. Niklaus. Harness Leaderboard, release 0.1.17. huggingface.co/spaces/harness-hub/harness-leaderboard, December 2026.

1. G. Helton. atel: project-local agent telemetry, stored in SQLite. github.com/grahamhelton/atel, December 2026.

Datasets, all but one of them on huggingface.co: AlienKevin/SWE-ZERO-12M-trajectories, agent-evals/hal_traces, Exgentic/traces-v2, PatronusAI/TRAIL, Kevin355/Who_and_When, microsoft/AgentRx, and 526 others. The project's file DATA_SOURCES.md lists each one with its version and licence.
