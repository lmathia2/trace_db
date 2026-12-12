"""Cross-repo duplicate detection over the v3 pool (nothing is deleted; traces are labelled).

Many repos mirror or re-encode each other (aggregators re-publish sessions from other repos,
sometimes in another format). Corpus sampling must count each run once, so every pooled
trace gets a cluster and one canonical member per cluster.

Two traces are the same run when:
1. ``exact_source``: their source units are byte-identical (``source_digest`` in the index), or
2. ``same_outputs``: the set of lines the model itself wrote (its outputs and tool-call
   arguments) is identical, or
3. ``near_outputs``: those line sets have estimated Jaccard similarity >= ``NEAR`` (MinHash,
   LSH candidate pairs, verified on the signatures).

Model outputs, not inputs: two genuine runs of one task share the system prompt and the task
text but differ in what the model wrote; a re-encoded copy shares both. Traces with fewer than
``MIN_LINES`` output lines (and sizes-only sources) are matched only by rule 1. Rules 2 and 3
never put two traces of one repo in a cluster: within one repo, identical outputs can be
genuine repeated runs (e.g. deterministic decoding), so there only byte-identical units count,
and a mirror that matches several runs of one repo joins the first match only.

Canonical member: richest input provenance first (observed inputs: hal, exgentic; then session
logs; then trajectories; then sizes-only), then more model calls, then more spans, then the
smallest (repo, path, unit). Deterministic.

Layout under ``<pool>/dedup/``::

    sig/<task>.parquet     trace_id, n_lines, lines_sha, minhash (per pool task; resumable)
    clusters.parquet       trace_id, cluster (canonical trace_id), canonical, rule
    summary.json           totals and the repo pairs that share runs
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from trace_db.bench import guarded
from trace_db.bench.memory import GB
from trace_db.bench.pool import POOL

NUM_PERM = 64
BANDS, ROWS = 16, 4  # LSH: candidate pairs above ~0.5 Jaccard; verified at NEAR
NEAR = 0.9
MIN_LINES = 3
MAX_BUCKET_CMP = 64  # compare each bucket member with at most this many earlier members
FORMAT_RANK = {"hal": 0, "exgentic": 0, "session": 1, "trajectory": 2, "tracelab": 3}
_WS = re.compile(r"\s+")
_SKIP_KEYS = {"id", "uuid", "parentUuid", "timestamp", "signature", "requestId", "sessionId", "created"}


def _strings(v: Any, out: list[str], depth: int = 0) -> None:
    if depth > 12:
        return
    if isinstance(v, str):
        if v[:1] in "[{":  # JSON-encoded content (tool arguments, nested messages)
            try:
                _strings(json.loads(v), out, depth + 1)
                return
            except ValueError:
                pass
        out.append(v)
    elif isinstance(v, dict):
        for k, x in v.items():
            if k not in _SKIP_KEYS:
                _strings(x, out, depth + 1)
    elif isinstance(v, list):
        for x in v:
            _strings(x, out, depth + 1)


def output_lines(doc: dict[str, Any]) -> set[str]:
    """Normalized lines the model wrote in this trace (>= 3 words, >= 20 chars)."""
    from trace_db.otlp import attrs_index, from_any, iter_spans

    spans = list(iter_spans(doc))
    by_id: dict[str, dict[str, Any]] = {}
    outs: list[Any] = []
    chats: list[dict[str, Any]] = []
    for _r, _c, s in spans:
        a = attrs_index(s.get("attributes"))
        by_id[s["spanId"]] = a
        if "gen_ai.operation.name" in a and from_any(a["gen_ai.operation.name"]) == "chat":
            chats.append(a)
    for a in chats:
        if "gen_ai.output.messages" in a:
            outs.append(from_any(a["gen_ai.output.messages"]))
        elif "trace_db.output.records" in a:
            for sid in json.loads(str(from_any(a["trace_db.output.records"]))):
                rec = by_id.get(sid, {}).get("trace_db.record")
                if rec is not None:
                    outs.append(from_any(rec))
        elif "trace_db.record" in a and "trace_db.harness" in a and from_any(a["trace_db.harness"]) == "hal":
            rec = json.loads(str(from_any(a["trace_db.record"])))
            outs.append(rec.get("output") if isinstance(rec, dict) else None)
    strs: list[str] = []
    for o in outs:
        _strings(o, strs)
    lines: set[str] = set()
    for s in strs:
        for ln in s.split("\n"):
            n = _WS.sub(" ", ln).strip()
            if len(n) >= 20 and n.count(" ") >= 2:
                lines.add(n)
    return lines


def _seeds() -> tuple[Any, Any]:
    import numpy as np

    rng = np.random.default_rng(20261211)
    xs = rng.integers(1, 2**63 - 1, size=NUM_PERM, dtype=np.uint64)
    ms = rng.integers(1, 2**63 - 1, size=NUM_PERM, dtype=np.uint64) | np.uint64(1)
    return xs, ms


def minhash(lines: set[str]) -> list[int]:
    import numpy as np

    if not lines:
        return []
    xs, ms = _seeds()
    h = np.fromiter(
        (
            int.from_bytes(hashlib.blake2b(x.encode("utf-8", "surrogateescape"), digest_size=8).digest(), "little")
            for x in lines
        ),
        dtype=np.uint64,
        count=len(lines),
    )
    with np.errstate(over="ignore"):
        mixed = (h[None, :] ^ xs[:, None]) * ms[:, None]  # wrapping uint64 multiply
        mixed ^= mixed >> np.uint64(29)
    return [int(v) for v in mixed.min(axis=1)]


def lines_sha(lines: set[str]) -> str:
    return hashlib.sha256("\n".join(sorted(lines)).encode("utf-8", "surrogateescape")).hexdigest()


def sig_task(idx_path: Path, pool: Path = POOL) -> int:
    """Signatures for one pool task (one row per indexed trace); skipped when present."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    import zstandard

    out = pool / "dedup" / "sig" / (idx_path.stem + ".parquet")
    if out.exists():
        return 0
    rows = [json.loads(x) for x in idx_path.read_text().splitlines() if x]
    dctx = zstandard.ZstdDecompressor()
    cols: dict[str, list[Any]] = {"trace_id": [], "n_lines": [], "lines_sha": [], "minhash": []}
    by_file: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)
    for f, rs in by_file.items():
        with open(pool / f, "rb") as fh:
            for r in rs:
                fh.seek(r["offset"])
                data = dctx.decompress(fh.read(r["length"]))
                lines = output_lines(json.loads(data)) if r["format"] != "tracelab" else set()
                cols["trace_id"].append(r["trace_id"])
                cols["n_lines"].append(len(lines))
                cols["lines_sha"].append(lines_sha(lines) if lines else "")
                cols["minhash"].append(minhash(lines) if len(lines) >= MIN_LINES else [])
    tbl = pa.table(
        {
            "trace_id": pa.array(cols["trace_id"], pa.string()),
            "n_lines": pa.array(cols["n_lines"], pa.int32()),
            "lines_sha": pa.array(cols["lines_sha"], pa.string()),
            "minhash": pa.array(cols["minhash"], pa.list_(pa.uint64())),
        }
    )
    tmp = out.with_suffix(".tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    tmp.replace(out)
    return len(rows)


SIG_FACTOR = 6  # peak memory / canonical bytes of the largest trace (bytes + parsed JSON + output lines)


def _sig_estimate(idx_path: Path) -> int:
    largest = 0
    with open(idx_path) as fh:
        for x in fh:
            largest = max(largest, json.loads(x)["canonical_bytes"])
    return 150 * 1024**2 + SIG_FACTOR * largest


def _sig_run(a: tuple[str, str]) -> int:
    return sig_task(Path(a[0]), Path(a[1]))


def signatures(workers: int = 8, pool: Path = POOL, max_gb: float = 16.0) -> int:
    (pool / "dedup" / "sig").mkdir(parents=True, exist_ok=True)
    idx = sorted((pool / "index").glob("*.jsonl"))
    todo = [p for p in idx if not (pool / "dedup" / "sig" / (p.stem + ".parquet")).exists()]
    print(f"dedup signatures: {len(idx)} tasks, {len(todo)} to do", flush=True)
    n, t0 = 0, time.time()
    jobs = [guarded.Job(p.stem, (str(p), str(pool)), _sig_estimate(p)) for p in todo]
    failed = []
    limits = guarded.Limits(budget=int(max_gb * GB), workers=workers)
    with guarded.exclusive(pool / ".build.lock"):  # never alongside a pool build
        for i, r in enumerate(guarded.run(_sig_run, jobs, limits), 1):
            if r.status == "ok":
                n += r.value
            else:
                failed.append(f"{r.id}: {r.status} {r.value or ''} (peak {r.peak / GB:.1f} GB)")
            if i % 50 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)}] {(time.time() - t0) / 60:.1f} min; {n} traces", flush=True)
    if failed:  # clustering without them would silently miss duplicates
        raise RuntimeError("dedup signatures failed for " + "; ".join(failed[:5]))
    return n


class _UF:
    def __init__(self) -> None:
        self.p: dict[int, int] = {}

    def find(self, x: int) -> int:
        p = self.p
        p.setdefault(x, x)
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def _jaccard(a: list[int], b: list[int]) -> float:
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


def cluster(pool: Path = POOL) -> dict[str, Any]:
    """Union exact-source, same-output and near-output matches; pick canonical members."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    meta: list[dict[str, Any]] = []
    for p in sorted((pool / "index").glob("*.jsonl")):
        for x in p.read_text().splitlines():
            if x:
                r = json.loads(x)
                meta.append(
                    {
                        k: r[k]
                        for k in ("trace_id", "repo", "path", "unit", "format", "calls", "n_spans", "source_digest")
                    }
                )
    pos = {m["trace_id"]: i for i, m in enumerate(meta)}
    sig: dict[int, tuple[int, str, list[int]]] = {}
    for p in sorted((pool / "dedup" / "sig").glob("*.parquet")):
        t = pq.read_table(p).to_pydict()
        for tid, n, sha, mh in zip(t["trace_id"], t["n_lines"], t["lines_sha"], t["minhash"], strict=True):
            if tid in pos:
                sig[pos[tid]] = (n, sha, mh)
    uf = _UF()
    rule: dict[int, str] = {}
    repos: dict[int, set[str]] = {}  # cluster root -> repos of its members

    def link(i: int, j: int, why: str) -> bool:
        ri, rj = uf.find(i), uf.find(j)
        if ri == rj:
            return True
        si = repos.get(ri, {meta[i]["repo"]})
        sj = repos.get(rj, {meta[j]["repo"]})
        if why != "exact_source" and si & sj:
            return False  # an output match must not merge two runs of one repo (via a mirror)
        uf.union(i, j)
        repos.pop(ri, None)
        repos.pop(rj, None)
        repos[uf.find(i)] = si | sj
        rule.setdefault(i, why)
        rule.setdefault(j, why)
        return True

    groups: dict[str, list[int]] = defaultdict(list)
    for i, m in enumerate(meta):
        groups["src:" + m["source_digest"]].append(i)
    for i, (n, sha, _mh) in sig.items():
        if n >= MIN_LINES:
            groups["out:" + sha].append(i)
    for key, mem in groups.items():
        if key.startswith("src:"):
            for j in mem[1:]:
                link(mem[0], j, "exact_source")
            continue
        firsts: dict[str, int] = {}  # cross-repo only: the first member of each repo
        for j in mem:
            firsts.setdefault(meta[j]["repo"], j)
        reps = sorted(firsts.values())
        for j in reps[1:]:
            link(reps[0], j, "same_outputs")
    near_pairs = 0
    for b in range(BANDS):
        buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for i, (_n, _sha, mh) in sig.items():
            if mh:
                buckets[tuple(mh[b * ROWS : (b + 1) * ROWS])].append(i)
        for mem in buckets.values():
            for k, j in enumerate(mem[1:], 1):
                for i in mem[max(0, k - MAX_BUCKET_CMP) : k]:
                    if uf.find(i) == uf.find(j):
                        break
                    near = meta[i]["repo"] != meta[j]["repo"] and _jaccard(sig[i][2], sig[j][2]) >= NEAR
                    if near and link(i, j, "near_outputs"):
                        near_pairs += 1
                        break
    members: dict[int, list[int]] = defaultdict(list)
    for i in range(len(meta)):
        members[uf.find(i)].append(i)

    def rank(i: int) -> tuple[Any, ...]:
        m = meta[i]
        return (FORMAT_RANK.get(m["format"], 9), -m["calls"], -m["n_spans"], m["repo"], m["path"], m["unit"])

    out: dict[str, list[Any]] = {"trace_id": [], "cluster": [], "canonical": [], "rule": []}
    pair_counts: Counter[tuple[str, str]] = Counter()
    rules: Counter[str] = Counter()
    for mem in members.values():
        canon = min(mem, key=rank)
        cid = meta[canon]["trace_id"]
        for i in mem:
            out["trace_id"].append(meta[i]["trace_id"])
            out["cluster"].append(cid)
            out["canonical"].append(i == canon)
            r = rule.get(i, "unique") if len(mem) > 1 else "unique"
            out["rule"].append(r)
            if i != canon:
                rules[r] += 1
                pair_counts[(meta[i]["repo"], meta[canon]["repo"])] += 1
    order = sorted(range(len(out["trace_id"])), key=lambda k: out["trace_id"][k])
    tbl = pa.table({k: [v[k2] for k2 in order] for k, v in out.items()})
    pq.write_table(tbl, pool / "dedup" / "clusters.parquet", compression="zstd")
    summary = {
        "traces": len(meta),
        "with_signature": len(sig),
        "canonical": sum(out["canonical"]),
        "duplicates": len(meta) - sum(out["canonical"]),
        "duplicates_by_rule": dict(rules),
        "near_pairs_linked": near_pairs,
        "params": {"num_perm": NUM_PERM, "bands": BANDS, "rows": ROWS, "near": NEAR, "min_lines": MIN_LINES},
        "top_repo_pairs": [
            {"duplicate_in": a, "canonical_in": b, "traces": n} for (a, b), n in pair_counts.most_common(50)
        ],
    }
    (pool / "dedup" / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def run(workers: int = 8, pool: Path = POOL, max_gb: float = 16.0) -> dict[str, Any]:
    signatures(workers, pool, max_gb)
    return cluster(pool)
