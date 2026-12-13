from __future__ import annotations

import json
from pathlib import Path

import pytest

from trace_db.bench import meaning_search as ms

np = pytest.importorskip("numpy")


def _record(kind: str) -> str:
    return json.dumps({"timestamp": "t", "span_name": "step", "events": [], "logs": [],
                       "span_attributes": {"openinference.span.kind": kind, "input.value": "earlier talk",
                                           "llm.input_messages.0.message.content": "earlier talk",
                                           "output.value": "the answer"}})  # fmt: skip


def test_new_text_drops_the_repeated_conversation() -> None:
    assert ms.new_text(_record("LLM")) == "step\nthe answer"
    assert ms.new_text(_record("TOOL") + "\nfailed") == "step\nearlier talk\nthe answer\nfailed"
    for other in ('{"role":"user"}', '{"timestamp":"t","type":"user"}'):  # other sources are unchanged
        assert ms.new_text(other) == other


@pytest.mark.parametrize("n", [1, 200, 1999, 2000, 2001, 3800, 3801, 9000])
def test_pieces_cover_the_text(n: int) -> None:
    text = "".join(chr(97 + i % 26) for i in range(n))
    p = ms.pieces(text)
    assert p[0] + "".join(x[ms.OVERLAP :] for x in p[1:]) == text
    assert all(len(x) <= ms.PIECE for x in p)


def test_draw_follows_the_number_of_rows() -> None:
    sizes = [("a", 0, 9000), ("a", 1, 0), ("b", 0, 1000)]
    want = ms.draw(sizes, 100_000, 0)
    assert sum(sum(g.values()) for g in want.values()) == 100_000
    assert 1 not in want["a"] and 0.88 < want["a"][0] / 100_000 < 0.92
    assert want == ms.draw(sizes, 100_000, 0)


def test_ranks_and_fusion() -> None:
    s = np.array([[3.0], [1.0], [3.0], [0.0]])
    hi, eq = ms.ranks(s)
    assert hi[:, 0].tolist() == [0, 2, 0, 3] and eq[:, 0].tolist() == [2, 1, 2, 1]
    f = ms.fuse(s, np.array([[0.1], [0.2], [0.9], [0.3]]))[:, 0]
    assert f.argmax() == 2  # best by words and by meaning; the last one is not found by words
    assert f[3] == pytest.approx(1 / 62)


def test_gain_resamples_whole_runs() -> None:
    qs = [{"qid": str(i), "gold": [[f"run{i // 5}", "s"]]} for i in range(20)]
    a = {q["qid"]: float(int(q["qid"]) < 10) for q in qs}
    g = ms.gain(qs, a, dict.fromkeys(a, 0.0))
    assert g["mean"] == 0.5 and g["lo"] == 0.0 and g["hi"] == 1.0


def test_scoring_places_gold_steps(tmp_path: Path) -> None:
    pl = pytest.importorskip("polars")
    steps = [("r", "a", _record("LLM")), ("r", "b", '{"content":"rocket failure"}'), ("z", "c", '{"content":"rocket"}')]
    parts = tmp_path / "part.parquet"
    pl.DataFrame(steps[2:], schema=["trace_id", "span_id", "text"], orient="row").write_parquet(parts)
    files = {k: str(tmp_path / f"{k}.parquet") for k in ("texts", "pieces", "cut")}
    orig = ms.fs._runs_job
    ms.fs._runs_job = lambda a: steps[:2]  # type: ignore[assignment]
    try:
        info = ms._prepare_job({"files": [], "labelled": ["r"], "parts": [str(parts)], **files})
    finally:
        ms.fs._runs_job = orig
    assert (info["own"], info["sample"]) == (2, 1)
    # vectors: only the piece with "the answer" alone points at the question
    texts = pl.read_parquet(files["pieces"])["text"].to_list()
    vec = np.array([[1.0, 0.0] if t == "step\nthe answer" else [0.0, 1.0] for t in texts], "float16")
    np.save(tmp_path / "v.npy", vec)
    np.save(tmp_path / "q.npy", np.array([[1.0, 0.0]], "float16"))
    out = ms._score_job({
        "questions": [{"qid": "q", "gold": [["r", "a"]]}], "labelled": ["r"], "texts": files["texts"], "cut": files["cut"],
        "model": {"use": [["q", "rocket", 2.0]], "avg_len": 20.0},
        "vectors": {"m": {"pieces": [str(tmp_path / "v.npy")], "questions": str(tmp_path / "q.npy")}},
    })  # fmt: skip
    assert set(out) == {f"{n} · {v}" for n in ("words", "m", "words+m") for v in ("full", "new")}
    (words,), (mean,) = out["words · new"], out["m · new"]
    assert (words["score"], words["run_above"], words["run_steps"], words["other_above"]) == (0.0, 1, 2, 1)
    assert (mean["score"], mean["run_above"], mean["pool_above"]) == (1.0, 0, 0)
    assert out["m · full"][0]["run_equal"] == 2  # in the full record nothing points at the question
