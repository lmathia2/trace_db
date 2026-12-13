from __future__ import annotations

from collections import Counter

import pytest

from trace_db.bench import provenance


def _pin(name: str, revision: str = "a" * 40, license: str | None = "mit") -> dict[str, object]:
    return {"source": name, "url": f"https://example.org/{name}", "revision": revision, "license": license,
            "group": "main", "note": None}  # fmt: skip


HAVE = {"x/one": {"formats": ["session"], "runs": 3, "steps": 9, "trace_bytes": 100}}


def test_every_pinned_source_has_an_address_and_a_version() -> None:
    rows = provenance.pins()
    assert len({r["source"] for r in rows}) == len(rows)
    assert all(r["url"].startswith("https://") and r["revision"] for r in rows)


def test_counts_and_the_reason_a_source_is_empty() -> None:
    cov = {"x/two": Counter(files=2, bytes=10, units=2, no_steps=2)}
    one, two = provenance.build([_pin("x/two", license=None), _pin("x/one")], HAVE, {"x/one": "a" * 40}, cov)
    assert (one["source"], one["runs"], one["revision_checked"], one["why_empty"]) == ("x/one", 3, True, None)
    assert (two["runs"], two["why_empty"]) == (0, "files hold no agent steps")
    text = provenance.render([one, two])
    assert "**3 runs**" in text and "**1 sources**" in text and "no runs loaded (1)" in text


def test_unpinned_or_moved_sources_stop_the_record() -> None:
    with pytest.raises(ValueError, match="not pinned"):
        provenance.build([_pin("x/two")], HAVE, {}, {})
    with pytest.raises(ValueError, match="another revision"):
        provenance.build([_pin("x/one")], HAVE, {"x/one": "b" * 40}, {})
