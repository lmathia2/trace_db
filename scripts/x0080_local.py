"""X0080 build and local check: build the run tool-sequence table of the v3-full store (when no timed run holds the
slot), then answer the frozen queries it serves on the local files and compare with the frozen digests and with the
tool-span tables. Prints qids, digests matched and times only.

``PYTHONPATH=<worktree>/src python scripts/x0080_local.py --store data/stores/v3-full/parquet_unnested
--out data/stores/v3-full/x0080_runseq``
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

TIMED = Path.home() / ".cache" / "trace_db" / "memory" / "timed"


def wait_for_gap() -> None:
    """Wait while any live timed run holds a slot."""
    while True:
        live = []
        for f in TIMED.glob("*") if TIMED.exists() else []:
            try:
                os.kill(int(f.name), 0)
                live.append(f.name)
            except (ProcessLookupError, ValueError):
                continue
            except PermissionError:
                live.append(f.name)
        if not live:
            return
        time.sleep(60)


class _Place:
    def __init__(self, root: Path) -> None:
        self.root = str(root)

    def get(self, name: str) -> tuple[bytes | None, str]:
        p = Path(self.root, name)
        return (p.read_bytes() if p.exists() else None), str(p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--queries", type=Path, default=Path("data/workload/v3-full/queries.json"))
    a = ap.parse_args()
    import duckdb

    from trace_db.bench import runseq, tool_edges
    from trace_db.bench import workload_pool as wp
    from trace_db.bench.workload import digest

    wait_for_gap()
    t0 = time.time()
    print("build", json.dumps(runseq.build(a.store, a.out, max_gb=4.0, threads=2)), round(time.time() - t0), "s",
          flush=True)  # fmt: skip
    cat = json.loads((a.store / "catalog.json").read_text())
    con = duckdb.connect(config={"threads": 2, "memory_limit": "3GB"})
    dirs = [b["dir"] for b in cat["batches"]]
    for view, name in (("tool_spans", "tools"), ("error_spans", "errors")):
        files = [f"{a.store}/{d}/{name}.parquet" for d in dirs]
        con.execute(f"CREATE VIEW {view} AS SELECT * FROM read_parquet({files})")
    reader = runseq.Reader(con, _Place(a.out), cat["batches"])
    qs = [q for q in json.loads(a.queries.read_text())["queries"] if q["params"].get("variant") in runseq.VARIANTS]
    ok = 0
    for q in qs:
        wait_for_gap()
        t1 = time.perf_counter()
        got = reader.run(q)
        s_new = time.perf_counter() - t1
        t1 = time.perf_counter()
        ref = tool_edges.run(type("C", (), {"con": con})(), q)
        s_old = time.perf_counter() - t1
        d_new, d_old = digest(wp.normalize(q["class"], got)), digest(wp.normalize(q["class"], ref))
        right = d_new == q["expected"]["digest"]
        ok += right
        print(q["qid"], q["params"]["variant"], "oracle", right, "same_as_edges", d_new == d_old,
              f"local new {s_new:.3f}s edges {s_old:.3f}s", flush=True)  # fmt: skip
    print(f"{ok}/{len(qs)} right")
    man: dict[str, Any] = {d: json.loads((a.out / d / runseq.MANIFEST).read_text())["file"] for d in dirs}
    print("table", json.dumps(man))


if __name__ == "__main__":
    main()
