import pytest

from trace_db.otlp import (
    canonical_bytes,
    canonicalize,
    from_any,
    iso_to_unix_nano,
    to_any,
    trace_digest,
)


@pytest.mark.parametrize(
    ("ts", "ns"),
    [
        ("1970-01-01T00:00:00Z", 0),
        ("2026-04-12T08:27:34.511870+00:00", 1775982454511870000),
        ("2026-04-12T08:27:34.123456789Z", 1775982454123456789),
        ("2026-04-12T10:27:34.5+02:00", 1775982454500000000),
    ],
)
def test_iso_to_unix_nano_exact(ts: str, ns: int) -> None:
    assert iso_to_unix_nano(ts) == ns


@pytest.mark.parametrize("v", ["x", "", 0, -(2**63), 2**63 - 1, 0.1, True, False, None, [1, "a", [2.5]], {"k": [None]}])
def test_any_roundtrip(v: object) -> None:
    assert from_any(to_any(v)) == v


def test_int_encoded_as_string() -> None:
    assert to_any(5) == {"intValue": "5"}
    assert to_any(True) == {"boolValue": True}


def test_canonicalize_is_idempotent_and_order_insensitive() -> None:
    span = lambda sid, start: {  # noqa: E731
        "traceId": "AB" * 16, "spanId": sid, "name": "s", "startTimeUnixNano": start, "endTimeUnixNano": start,
        "attributes": [{"key": "b", "value": {"intValue": "1"}}, {"key": "a", "value": {"stringValue": "x"}}],
        "status": {"code": 0, "message": ""}, "parentSpanId": "",
    }  # fmt: skip
    a = {"resourceSpans": [{"resource": {"attributes": []}, "scopeSpans": [{"scope": {"name": "s"},
         "spans": [span("02", "5"), span("01", "9")]}]}]}  # fmt: skip
    b = {"resourceSpans": [{"resource": {}, "scopeSpans": [{"scope": {"name": "s", "version": ""},
         "spans": [span("01", "9")]}]}, {"scopeSpans": [{"scope": {"name": "s"}, "spans": [span("02", "5")]}]}]}  # fmt: skip
    ca = canonicalize(a)
    assert canonicalize(ca) == ca
    assert trace_digest(a) == trace_digest(b)
    s0 = ca["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert s0["spanId"] == "02" and s0["traceId"] == "ab" * 16
    assert [kv["key"] for kv in s0["attributes"]] == ["a", "b"]
    assert "status" not in s0 and "parentSpanId" not in s0
    assert b"\\u" not in canonical_bytes({"resourceSpans": []})
