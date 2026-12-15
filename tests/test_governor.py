from trace_db.bench import governor


def test_only_lowered_priority_project_python_is_background() -> None:
    py = "/x/.venv/bin/python -c from multiprocessing.spawn import spawn_main"
    assert governor._background(py, 10)
    assert not governor._background(py, 0)  # timed suites run at normal priority
    assert not governor._background("/Applications/VLC.app/Contents/MacOS/VLC", 10)
    assert not governor._background("/x/python -m trace_db.bench.governor", 10)
    assert governor._background("/x/python -m trace_db.bench.tool_edges build", 15)
