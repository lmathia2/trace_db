# Next experiment: comparing runs in the store

Scope, set by the project owner on 2026-12-14: database, storage and retrieval. The representation should make it
efficient to compare runs and to find where things went wrong, **without a model call**.

Question: can ordinary tables show where a failed attempt left the path of one that passed, within five seconds?

- **Data:** the 11,596 setups of the Harness Leaderboard (same harness, model, effort and task) with traces of both a passed and a
  failed attempt (11,692 by score alone).
  Verdicts stay in `data/labels/` and are joined in at query time, never stored with the runs.
- **Representation to test:** one narrow row per action: run, position, tool, arguments in a normal form (paths, numbers and
  identifiers replaced), hash of that form, hash of the result, failed or not. Results and arguments stay in the text table.
- **Queries:** (a) the first action at which two attempts differ; (b) the actions that are frequent in failed attempts of a
  task and rare in passed ones; (c) repeated identical actions within a run; (d) the last failed action and what followed.
- **Compared with:** the same questions on the present tables, where the action has to be parsed from the stored record.
- **Measured:** time, bytes read, extra space; answers checked against a separate program.
- **Do the answers help?** Without a model: how often a feature such as "repeats a failed command" separates failed from
  passed attempts within a setup, with intervals over tasks. On TRAIL, Who&When and AgentRx: how often a query's suspect
  step is the one a person marked, against picking a step at random.
- **Expectation, fixed before any run:** (a) to (d) under a second per pair or task; a few percent more space. Exact first
  differences come too early to be useful, because agents rarely repeat a command word for word; the normal form helps.

Then: phrase search straight from S3 (word positions, fewer and larger reads); live traces (steps in pieces, deletions,
many users).
