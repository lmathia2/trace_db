# Next experiment: can a model read a run?

Question: given a passed and a failed attempt of the same setup, with the result removed, can a model tell which passed?

- **Pairs:** one passed and one failed attempt per setup, from the 11,692 setups of the Harness Leaderboard that have both.
  Sample by task (195 tasks), a few hundred pairs, fixed seed. Intervals over tasks. Verdicts stay in `data/labels/`.
- **Ways of reading, same token budget (32,000 for both attempts together, tool calls and their answers included):**
  1. plain cut: the start, or the end;
  2. short view: outline, tool errors, last call;
  3. look-up commands, after the interface of atel (github.com/grahamhelton/atel, commit 33cec48): `actions` lists the
     actions of a run with previews of 160 characters, `action` opens one with its output up to 8 KB, `search` looks in
     the inputs, and as a variant also in the outputs, which atel does not search.
- **Our store answers the commands.** atel itself is not run on these traces: it turns only the event types of Pi, omp and
  Codex into actions, so runs of the other harnesses would show up as raw events.
- **Measured:** share of pairs answered correctly (chance is 50%), tokens used, and which steps were opened.
- **Controls:** the order of the two attempts is random; a baseline that always picks the attempt with more calls;
  traces are checked for text that gives the verdict away (test results, mentions of the grader).
- **Expectation, fixed before any run:** commands > short view > cut, with the commands ahead mostly on long runs.
- **To decide:** which model reads. A local one keeps trace text on this machine; a hosted one does not.

Second, smaller: at what size does a project's SQLite file stop being enough? Load 100, 1,000 and 10,000 runs into
SQLite without a text index, with SQLite's own text index, and into the indexed store; same phrase searches and look-ups.
