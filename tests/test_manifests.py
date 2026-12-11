"""Delta-encoded input manifests: exact expansion, linear size for append-only contexts."""

from __future__ import annotations

import json

from trace_db.manifests import EMPTY, ContextTree, attributes, encode, expand_manifests
from trace_db.otlp import attrs_from_mapping


def _doc(calls: list[tuple[str, dict[str, object]]]) -> dict[str, object]:
    spans = [{"traceId": "t" * 32, "spanId": sid, "parentSpanId": "", "name": "chat", "kind": 3,
              "startTimeUnixNano": "0", "endTimeUnixNano": "0", "attributes": attrs_from_mapping(a),
              "status": {"code": 0, "message": ""}} for sid, a in calls]  # fmt: skip
    return {
        "resourceSpans": [{"resource": {"attributes": []}, "scopeSpans": [{"scope": {"name": "x"}, "spans": spans}]}]
    }


def test_encode_expand_branch_and_cut() -> None:
    tree = ContextTree()
    a = EMPTY
    nodes = []
    for r in range(5):  # main line 0..4
        a = tree.push(a, r)
        nodes.append(a)
    side = tree.push(nodes[1], 100)  # a sidechain off record 1: [0, 1, 100]
    cut = tree.push(EMPTY, 200)  # compaction: [200]
    after = tree.push(cut, 201)
    calls = [nodes[1], nodes[3], side, nodes[4], cut, after]
    want = [[0, 1], [0, 1, 2, 3], [0, 1, 100], [0, 1, 2, 3, 4], [200], [200, 201]]
    deltas = encode(tree, calls)
    assert deltas[3] == (1, 4, [4])  # base is the call two back (deepest shared prefix), not the sidechain
    assert deltas[4] == (-1, 0, [200])
    names = [f"c{i}" for i in range(len(calls))]
    doc = _doc([(names[i], attributes(names[b] if b >= 0 else "", k, [str(x) for x in add]))
                for i, (b, k, add) in enumerate(deltas)])  # fmt: skip
    full = expand_manifests(doc)
    assert [[int(x) for x in full[n]] for n in names] == want


def test_append_only_is_linear() -> None:
    tree = ContextTree()
    node, calls = EMPTY, []
    for r in range(2000):
        node = tree.push(node, r)
        if r % 2:
            calls.append(node)
    deltas = encode(tree, calls)
    assert sum(len(add) for _b, _k, add in deltas) == 2000  # each record is added exactly once across all deltas
    assert len(json.dumps(deltas)) < 40 * 2000
