"""Ordered input manifests as deltas (stdlib only).

A model call's input is an ordered list of references (record span ids). Agents append to
their context, so consecutive calls share long prefixes; writing every call's full list costs
O(n^2) in the number of calls. Each call instead stores a delta against an earlier call:

    trace_db.input.manifest.base    span id of the base call ("" = none)
    trace_db.input.manifest.keep    how many leading entries of the base's full list it keeps
    trace_db.input.manifest.add     JSON list of span ids appended after them
    trace_db.input.manifest.length  length of the full list (keep + len(add))

``expand_manifests`` rebuilds every call's full list exactly. ``ContextTree`` builds contexts
as shared linked lists (a node = its parent's list + one record) so producers never copy.
"""

from __future__ import annotations

import json
from typing import Any

BASE = "trace_db.input.manifest.base"
KEEP = "trace_db.input.manifest.keep"
ADD = "trace_db.input.manifest.add"
LENGTH = "trace_db.input.manifest.length"
EMPTY = -1


class ContextTree:
    """Persistent singly linked lists of record indices; node ``EMPTY`` is the empty list."""

    def __init__(self) -> None:
        self.rec: list[int] = []
        self.prev: list[int] = []
        self.depth: list[int] = []

    def push(self, node: int, rec: int) -> int:
        self.rec.append(rec)
        self.prev.append(node)
        self.depth.append(self.dep(node) + 1)
        return len(self.rec) - 1

    def dep(self, node: int) -> int:
        return 0 if node == EMPTY else self.depth[node]

    def path(self, node: int, stop: int = EMPTY) -> list[int]:
        """Records from just after ``stop`` (an ancestor of ``node``) down to ``node``, in order."""
        out = []
        while node != stop and node != EMPTY:
            out.append(self.rec[node])
            node = self.prev[node]
        out.reverse()
        return out

    def lca(self, a: int, b: int, limit: int = 4096) -> int | None:
        """Deepest common ancestor of two nodes, or None if it takes more than ``limit`` steps."""
        steps = 0
        while self.dep(a) > self.dep(b):
            a, steps = self.prev[a], steps + 1
        while self.dep(b) > self.dep(a):
            b, steps = self.prev[b], steps + 1
        while a != b:
            a, b, steps = self.prev[a], self.prev[b], steps + 2
            if steps > limit:
                return None
        return a if steps <= limit else None


def encode(tree: ContextTree, calls: list[int], candidates: int = 4) -> list[tuple[int, int, list[int]]]:
    """Per call (in order), ``(base call index or -1, keep, added records)``.

    The base is whichever of the ``candidates`` preceding calls shares the longest prefix."""
    out: list[tuple[int, int, list[int]]] = []
    for i, node in enumerate(calls):
        best, best_anc = -1, EMPTY
        for j in range(max(0, i - candidates), i):
            anc = tree.lca(calls[j], node)
            if anc is not None and tree.dep(anc) > tree.dep(best_anc):
                best, best_anc = j, anc
        out.append((best, tree.dep(best_anc), tree.path(node, best_anc)))
    return out


def attributes(base_span: str, keep: int, add: list[str]) -> dict[str, Any]:
    return {BASE: base_span, KEEP: keep, ADD: json.dumps(add), LENGTH: keep + len(add)}


def expand_manifests(doc: dict[str, Any]) -> dict[str, list[str]]:
    """Every call's full input list, keyed by the call's span id."""
    from trace_db.otlp import attrs_index, from_any, iter_spans

    deltas: dict[str, tuple[str, int, list[str]]] = {}
    for _r, _c, s in iter_spans(doc):
        a = attrs_index(s.get("attributes"))
        if ADD in a:
            deltas[s["spanId"]] = (str(from_any(a[BASE])), int(from_any(a[KEEP])), json.loads(str(from_any(a[ADD]))))
    full: dict[str, list[str]] = {}

    def get(sid: str) -> list[str]:
        chain = []
        while sid not in full:
            chain.append(sid)
            base = deltas[sid][0]
            if not base:
                break
            sid = base
        for c in reversed(chain):
            base, keep, add = deltas[c]
            full[c] = (full[base][:keep] if base else []) + add
        return full[chain[0]] if chain else full[sid]

    for sid in deltas:
        get(sid)
    return full


Delta = tuple[str, int, list[str]]  # (base call or "", entries kept from it, entries appended)


def expand_call(deltas: dict[str, Delta], call: str) -> list[str]:
    """One call's full input list, reading only its chain of bases (linear in chain + result)."""
    parts: list[list[str]] = []
    need: int | None = None  # entries of the current call's list that are part of the answer
    while call:
        base, keep, add = deltas[call]
        parts.append(add if need is None else add[: max(0, need - keep)])
        need = keep if need is None else min(need, keep)
        call = base if need else ""
    return [x for p in reversed(parts) for x in p]


def input_ids(deltas: dict[str, Delta]) -> dict[str, int]:
    """call -> a number that is equal for two calls iff their full input lists are equal (0 = empty).

    Lists are shared as a trie, so nothing is expanded."""
    nodes: dict[tuple[int, str], int] = {}
    parent, depth = [0], [0]
    out: dict[str, int] = {}
    for start in deltas:
        chain = []
        c = start
        while c and c not in out:
            chain.append(c)
            c = deltas[c][0]
        for c in reversed(chain):
            base, keep, add = deltas[c]
            node = out[base] if base else 0
            while depth[node] > keep:
                node = parent[node]
            for x in add:
                nxt = nodes.get((node, x))
                if nxt is None:
                    nxt = nodes[(node, x)] = len(parent)
                    parent.append(node)
                    depth.append(depth[node] + 1)
                node = nxt
            out[c] = node
    return out


def calls_containing(deltas: dict[str, Delta], ref: str) -> set[str]:
    """Calls whose full input list contains ``ref`` (linear in the deltas; nothing is expanded)."""
    first: dict[str, int | None] = {}  # position of ref's first occurrence in the call's list
    for start in deltas:
        chain = []
        c = start
        while c and c not in first:
            chain.append(c)
            c = deltas[c][0]
        for c in reversed(chain):
            base, keep, add = deltas[c]
            at = first[base] if base else None
            if at is None or at >= keep:
                at = keep + add.index(ref) if ref in add else None
            first[c] = at
    return {c for c, at in first.items() if at is not None}
