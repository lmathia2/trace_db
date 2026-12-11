from trace_db.bench.sources.fetch import case_aliases, colliding


def test_case_aliases() -> None:
    paths = ["a/eval_FINAL.log", "a/eval_final.log", "a/x.txt", "B/y", "b/y", "café", "café"]
    al = case_aliases(paths)
    # sorted(): uppercase and unaccented code points sort first and keep their names
    assert al == {"a/eval_final.log": "a/eval_final.log.~case1", "b/y": "b/y.~case1", "caf\u00e9": "caf\u00e9.~case1"}
    assert sorted(colliding(paths)) == sorted(set(paths) - {"a/x.txt"})
    stored = {al.get(p, p).casefold() for p in paths}
    assert len(stored) == len(paths)
