"""The dataset release: which sources are released, and how a partial pool build keeps the full corpus's ids."""

from __future__ import annotations

import pytest

pytest.importorskip("zstandard")

from trace_db.bench import pool, release  # noqa: E402


@pytest.mark.parametrize(
    ("lic", "cls", "out"),
    [
        ("apache-2.0", "permissive", True),
        ("MIT", "permissive", True),
        ("cc-by-4.0", "permissive", True),
        ("cc-by-nc-4.0", "non-commercial", True),
        ("cc-by-nc-sa-4.0", "non-commercial", True),
        ("agpl-3.0", "copyleft", True),
        (None, "no license", False),
        ("unknown", "no license", False),
        ("other", "other", False),
        ("mit (gated: no public resharing)", "gated", False),
        ("cc-by-4.0 (gated)", "gated", False),
    ],
)
def test_license_class(lic: str | None, cls: str, out: bool) -> None:
    assert release.license_class(lic) == cls
    assert release.released(lic) is out


def test_task_key() -> None:
    assert pool.task_key("00042-0123456789ab") == "0123456789ab"
    assert pool.task_key("label-3745e46ba83a") == "label-3745e46ba83a"
    assert pool.task_key("part-0123456789ab-003") == "part-0123456789ab-003"
    assert pool.task_key("hal-0123456789ab") == "hal-0123456789ab"


def test_remap_ids_keeps_full_corpus_numbers() -> None:
    # a build over two sources alone numbers them 0 and 1; the full corpus gave them 7 and 1500
    tasks = [{"id": "00000-aaaaaaaaaaaa", "repo": "a"}, {"id": "00001-bbbbbbbbbbbb", "repo": "b"},
             {"id": "url-cccccccccccc", "repo": "c"}]  # fmt: skip
    ids = {"aaaaaaaaaaaa": "00007-aaaaaaaaaaaa", "url-cccccccccccc": "url-cccccccccccc"}
    out = pool.remap_ids(tasks, ids)
    assert [t["id"] for t in out] == ["00007-aaaaaaaaaaaa", "url-cccccccccccc"]
    assert tasks[0]["id"] == "00000-aaaaaaaaaaaa"  # the input is not changed


def test_manifest_matches_expected_checksums() -> None:
    """docs/dataset/shards.jsonl (in the repository) covers every shard of the corpus, with its expected SHA-256."""
    rows = release.manifest()
    exp = release._expected()
    assert len(rows) == len(exp) == 1923
    assert all(exp[r["file"].removeprefix("shards/")]["orig_sha256"] == r["sha256"] for r in rows)
    assert {r["repo"] for r in release._select(["PatronusAI/TRAIL"])} == {"PatronusAI/TRAIL"}
    assert all(r["released"] for r in release._select(released_only=True))
