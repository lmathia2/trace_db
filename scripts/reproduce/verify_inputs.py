"""Check rebuilt data against the values recorded for the paper (``scripts/reproduce/expected/checksums.json``).

Default checks are cheap: SHA-256 of the query files and other small files, and the counts, sizes and digests that the
build manifests of the stores record (the manifests are read, the multi-GB store files are not hashed).

    python3 scripts/reproduce/verify_inputs.py                 # small files and manifests
    python3 scripts/reproduce/verify_inputs.py --side-tables   # also hash the side tables (about 0.9 GB)
    python3 scripts/reproduce/verify_inputs.py --pool-shards   # also decompress and hash every pool shard
                                                               # (1.33 TB of JSON; hours; needs zstandard)

Each line says ok, DIFF or missing. A difference in a size or digest of a Parquet file can come from another library
version; compare row counts first. Exit status 1 if any check differs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
UNNESTED = "data/stores/v3-full/parquet_unnested/batches/00000"
bad = 0


def say(ok: bool | None, what: str, detail: str = "") -> None:
    global bad
    bad += ok is False
    print(f"{'missing' if ok is None else 'ok' if ok else 'DIFF'}\t{what}{'  ' + detail if detail else ''}")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(1 << 22):
            h.update(b)
    return h.hexdigest()


def same(path: str, want: dict[str, Any], got: dict[str, Any]) -> None:
    for k, v in want.items():
        if isinstance(v, dict):
            same(f"{path}.{k}", v, got.get(k) or {})
        else:
            say(got.get(k) == v, f"{path}.{k}", "" if got.get(k) == v else f"expected {v}, found {got.get(k)}")


def pool_shards(want_file: Path) -> None:
    import zstandard

    shards = ROOT / "data" / "corpus" / "v3-pool" / "shards"
    for line in want_file.read_text().splitlines():
        w = json.loads(line)
        p = shards / w["file"]
        if not p.exists():
            say(None, f"pool shard {w['file']}")
            continue
        h, n, lines = hashlib.sha256(), 0, 0
        with p.open("rb") as f:
            reader = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True)
            while b := reader.read(1 << 24):
                h.update(b)
                n += len(b)
                lines += b.count(b"\n")
        ok = (h.hexdigest(), n, lines) == (w["orig_sha256"], w["orig_bytes"], w["orig_lines"])
        say(ok, f"pool shard {w['file']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--side-tables", action="store_true")
    ap.add_argument("--pool-shards", action="store_true")
    a = ap.parse_args()
    exp = json.loads((HERE / "expected" / "checksums.json").read_text())
    for rel, want in exp["files"].items():
        p = ROOT / rel
        if not p.exists():
            say(None, rel)
            continue
        got = sha256(p)
        say(got == want["sha256"], rel, "" if got == want["sha256"] else f"sha256 {got}")
        if "queries" in want:
            data = json.loads(p.read_text())
            n = len(data["queries"] if isinstance(data, dict) else data)
            say(n == want["queries"], f"{rel} count", str(n))
    for rel, want in exp["fields"].items():
        p = ROOT / rel
        if p.exists():
            same(rel, want, json.loads(p.read_text()))
        else:
            say(None, rel)
    for name, files in exp["side_tables"].items():
        p = ROOT / UNNESTED / name
        if not p.exists():
            say(None, f"{UNNESTED}/{name}")
            continue
        got = json.loads(p.read_text())["files"]
        same(f"{name}", files, got)
        if a.side_tables:
            for f, w in files.items():
                if isinstance(w.get("sha256"), str) and (ROOT / UNNESTED / f).is_file():
                    h = sha256(ROOT / UNNESTED / f)
                    say(h == w["sha256"], f"{UNNESTED}/{f} file sha256")
    cat = ROOT / "data/stores/v3-full/parquet_unnested/catalog.json"
    if cat.exists():
        want_cat = exp["catalogs"]["data/stores/v3-full/parquet_unnested/catalog.json"]
        say(sha256(cat) == want_cat, str(cat.relative_to(ROOT)))
    if a.pool_shards:
        pool_shards(HERE / "expected" / "pool_shards.sha256.jsonl")
    print("all checks passed" if not bad else f"{bad} checks differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
