"""Canonical OTLP/JSON trace documents (stdlib only).

The benchmark's interchange format is one OTLP ``ExportTraceServiceRequest`` JSON
document per trace. Two documents describe the same trace iff their *canonical*
encodings are byte-identical, so fidelity checks compare ``trace_digest`` values.

Canonical form:
- ``resourceSpans`` sorted by canonical JSON of the resource; ``scopeSpans`` by scope.
- spans sorted by (startTimeUnixNano, spanId); attributes sorted by key (stable).
- default/empty fields omitted (empty parentSpanId, status code 0, empty lists, ...).
- int64 values encoded as decimal strings, as the OTLP/JSON spec requires.
- serialized with sorted keys, compact separators, UTF-8 (no ASCII escaping).
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime, timedelta
from typing import Any

JSON = Any  # parsed JSON value
KeyValue = dict[str, Any]  # {"key": str, "value": AnyValue}

SPAN_KIND = {
    "SPAN_KIND_UNSPECIFIED": 0,
    "SPAN_KIND_INTERNAL": 1,
    "SPAN_KIND_SERVER": 2,
    "SPAN_KIND_CLIENT": 3,
    "SPAN_KIND_PRODUCER": 4,
    "SPAN_KIND_CONSUMER": 5,
}
STATUS_UNSET, STATUS_OK, STATUS_ERROR = 0, 1, 2

_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_ISO = re.compile(r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:\.(\d{1,9}))?(Z|[+-]\d{2}:?\d{2})?$")


# --------------------------------------------------------------------------- values


def to_any(value: Any) -> dict[str, Any]:
    """Encode a Python value as an OTLP/JSON AnyValue."""
    if value is None:
        return {}
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, bytes):
        import base64

        return {"bytesValue": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (list, tuple)):
        return {"arrayValue": {"values": [to_any(v) for v in value]}}
    if isinstance(value, dict):
        return {"kvlistValue": {"values": [{"key": str(k), "value": to_any(v)} for k, v in value.items()]}}
    raise TypeError(f"unsupported attribute value type: {type(value).__name__}")


def from_any(av: dict[str, Any]) -> Any:
    """Decode an OTLP/JSON AnyValue to a Python value (inverse of ``to_any``)."""
    if not av:
        return None
    ((kind, v),) = av.items()
    if kind == "stringValue" or kind == "boolValue" or kind == "doubleValue":
        return v
    if kind == "intValue":
        return int(v)
    if kind == "arrayValue":
        return [from_any(x) for x in v.get("values", [])]
    if kind == "kvlistValue":
        return {kv["key"]: from_any(kv.get("value", {})) for kv in v.get("values", [])}
    if kind == "bytesValue":
        import base64

        return base64.b64decode(v)
    raise ValueError(f"unknown AnyValue kind: {kind}")


def any_kind(av: dict[str, Any]) -> str:
    return next(iter(av), "")


def attrs_from_mapping(m: dict[str, Any]) -> list[KeyValue]:
    """Attributes list from a mapping, skipping ``None`` values, sorted by key."""
    return sorted(
        ({"key": k, "value": to_any(v)} for k, v in m.items() if v is not None),
        key=lambda kv: kv["key"],
    )


def attrs_index(attrs: list[KeyValue] | None) -> dict[str, dict[str, Any]]:
    """key -> AnyValue (last one wins on duplicate keys)."""
    return {kv["key"]: kv.get("value", {}) for kv in attrs or []}


def dumps_any(av: dict[str, Any]) -> str:
    """Deterministic compact JSON for an AnyValue (used for typed attribute maps)."""
    return json.dumps(av, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


# --------------------------------------------------------------------------- time


def iso_to_unix_nano(ts: str) -> int:
    """Parse an ISO-8601 timestamp to integer Unix nanoseconds, exactly."""
    m = _ISO.match(ts.strip())
    if not m:
        raise ValueError(f"unparseable timestamp: {ts!r}")
    base, frac, tz = m.groups()
    if tz in (None, "Z"):
        tz = "+00:00"
    elif ":" not in tz:
        tz = tz[:3] + ":" + tz[3:]
    dt = datetime.fromisoformat(base.replace(" ", "T") + tz)
    seconds = (dt - _EPOCH) // timedelta(seconds=1)
    return seconds * 1_000_000_000 + int((frac or "0").ljust(9, "0"))


def unix_nano_to_day(ns: int) -> str:
    return (_EPOCH + timedelta(microseconds=ns // 1000)).strftime("%Y-%m-%d")


# --------------------------------------------------------------------------- canonical


def _canon_attrs(attrs: list[KeyValue] | None) -> list[KeyValue]:
    return sorted(
        ({"key": kv["key"], "value": kv.get("value", {})} for kv in attrs or []),
        key=lambda kv: kv["key"],
    )


def _canon_span(s: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "traceId": s["traceId"].lower(),
        "spanId": s["spanId"].lower(),
        "name": s.get("name", ""),
        "startTimeUnixNano": str(int(s.get("startTimeUnixNano", 0))),
        "endTimeUnixNano": str(int(s.get("endTimeUnixNano", 0))),
    }
    if s.get("parentSpanId"):
        out["parentSpanId"] = s["parentSpanId"].lower()
    if s.get("traceState"):
        out["traceState"] = s["traceState"]
    if s.get("flags"):
        out["flags"] = int(s["flags"])
    kind = s.get("kind", 0)
    kind = SPAN_KIND.get(kind, 0) if isinstance(kind, str) else int(kind)
    if kind:
        out["kind"] = kind
    if attrs := _canon_attrs(s.get("attributes")):
        out["attributes"] = attrs
    events = []
    for e in s.get("events") or []:
        ce: dict[str, Any] = {
            "timeUnixNano": str(int(e.get("timeUnixNano", 0))),
            "name": e.get("name", ""),
        }
        if ea := _canon_attrs(e.get("attributes")):
            ce["attributes"] = ea
        events.append(ce)
    if events:
        out["events"] = sorted(events, key=lambda e: int(e["timeUnixNano"]))  # stable
    links = []
    for ln in s.get("links") or []:
        cl: dict[str, Any] = {"traceId": ln["traceId"].lower(), "spanId": ln["spanId"].lower()}
        if ln.get("traceState"):
            cl["traceState"] = ln["traceState"]
        if la := _canon_attrs(ln.get("attributes")):
            cl["attributes"] = la
        links.append(cl)
    if links:
        out["links"] = links
    status = s.get("status") or {}
    cs: dict[str, Any] = {}
    if status.get("code"):
        cs["code"] = int(status["code"])
    if status.get("message"):
        cs["message"] = status["message"]
    if cs:
        out["status"] = cs
    return out


def _dumps(doc: JSON) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonicalize(doc: dict[str, Any]) -> dict[str, Any]:
    """Return the canonical form of an ExportTraceServiceRequest document.

    Resource/scope groups with identical canonical resource+scope are merged.
    """
    groups: dict[str, dict[str, Any]] = {}
    for rs in doc.get("resourceSpans", []):
        resource = {"attributes": _canon_attrs((rs.get("resource") or {}).get("attributes"))}
        rkey = _dumps(resource)
        g = groups.setdefault(rkey, {"resource": resource, "scopes": {}})
        for ss in rs.get("scopeSpans", []):
            scope = {k: v for k, v in (ss.get("scope") or {}).items() if k in ("name", "version") and v}
            g["scopes"].setdefault(_dumps(scope), {"scope": scope, "spans": []})["spans"].extend(
                _canon_span(s) for s in ss.get("spans", [])
            )
    resource_spans = []
    for rkey in sorted(groups):
        g = groups[rkey]
        scope_spans = []
        for skey in sorted(g["scopes"]):
            sg = g["scopes"][skey]
            spans = sorted(sg["spans"], key=lambda s: (int(s["startTimeUnixNano"]), s["spanId"]))
            scope_spans.append({"scope": sg["scope"], "spans": spans})
        resource_spans.append({"resource": g["resource"], "scopeSpans": scope_spans})
    return {"resourceSpans": resource_spans}


def canonical_bytes(doc: dict[str, Any], *, already_canonical: bool = False) -> bytes:
    # Unpaired surrogates (text cut inside a character) have no UTF-8 form; inside JSON strings,
    # the only place they can be, ``backslashreplace`` writes their exact JSON escape (\\ud835).
    return _dumps(doc if already_canonical else canonicalize(doc)).encode("utf-8", "backslashreplace")


def text_bytes(s: str) -> bytes:
    """Bytes for hashing any source text: escaped raw bytes back to raw, other surrogates as is."""
    try:
        return s.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        return s.encode("utf-8", "surrogatepass")


def trace_digest(doc: dict[str, Any], *, already_canonical: bool = False) -> str:
    return hashlib.sha256(canonical_bytes(doc, already_canonical=already_canonical)).hexdigest()


def iter_spans(doc: dict[str, Any]) -> Any:
    """Yield (resource_attrs, scope, span) for every span in a document."""
    for rs in doc.get("resourceSpans", []):
        rattrs = (rs.get("resource") or {}).get("attributes") or []
        for ss in rs.get("scopeSpans", []):
            scope = ss.get("scope") or {}
            for s in ss.get("spans", []):
                yield rattrs, scope, s


def diff(want: dict[str, Any], got: dict[str, Any]) -> dict[str, int]:
    """Classify how ``got`` fails to reproduce ``want`` (both OTLP trace documents).

    Returns counts per difference class; empty means the two are canonically equal. Classes:
    span.missing / span.extra, span.<field> (name, kind, times, parent, status, trace id),
    attr.missing / attr.extra / attr.type (AnyValue kind changed) / attr.value, the same for
    resource.* and event.*, and links / dropped counts. Used to explain fidelity failures.
    """
    out: dict[str, int] = {}

    def bump(k: str, n: int = 1) -> None:
        out[k] = out.get(k, 0) + n

    def attrs(prefix: str, a: list[KeyValue] | None, b: list[KeyValue] | None) -> None:
        ia, ib = attrs_index(a), attrs_index(b)
        if ia.keys() - ib.keys():
            bump(f"{prefix}.missing", len(ia.keys() - ib.keys()))
        if ib.keys() - ia.keys():
            bump(f"{prefix}.extra", len(ib.keys() - ia.keys()))
        for k in ia.keys() & ib.keys():
            va, vb = ia[k], ib[k]
            if va != vb:
                bump(f"{prefix}.type" if next(iter(va), None) != next(iter(vb), None) else f"{prefix}.value")

    def spans(doc: dict[str, Any]) -> dict[str, tuple[Any, dict[str, Any]]]:
        return {s["spanId"]: (r, s) for r, _scope, s in iter_spans(canonicalize(doc))}

    sa, sb = spans(want), spans(got)
    if sa.keys() - sb.keys():
        bump("span.missing", len(sa.keys() - sb.keys()))
    if sb.keys() - sa.keys():
        bump("span.extra", len(sb.keys() - sa.keys()))
    for sid in sa.keys() & sb.keys():
        (ra, a), (rb, b) = sa[sid], sb[sid]
        for f in (
            "traceId",
            "parentSpanId",
            "name",
            "kind",
            "startTimeUnixNano",
            "endTimeUnixNano",
            "status",
            "traceState",
            "flags",
            "droppedAttributesCount",
            "droppedEventsCount",
            "droppedLinksCount",
        ):
            if a.get(f) != b.get(f):
                bump(f"span.{f}")
        attrs("attr", a.get("attributes"), b.get("attributes"))
        attrs("resource", ra, rb)
        ea, eb = a.get("events") or [], b.get("events") or []
        if len(ea) != len(eb):
            bump("event.count")
        for x, y in zip(ea, eb, strict=False):
            if x.get("name") != y.get("name") or x.get("timeUnixNano") != y.get("timeUnixNano"):
                bump("event.header")
            attrs("event.attr", x.get("attributes"), y.get("attributes"))
        if (a.get("links") or []) != (b.get("links") or []):
            bump("span.links")
    if not out and canonical_bytes(want) != canonical_bytes(got):
        bump("other")  # scope or structure outside spans
    return out
