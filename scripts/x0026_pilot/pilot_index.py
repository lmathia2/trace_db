"""X0026 pilot: front-coded terms and emptied dense rows on real index parts (size, decode CPU, identical content)."""

import json, sys, time
from pathlib import Path
import duckdb, numpy as np, pyarrow.parquet as pq
from trace_db.bench import x0026

B = Path("/Users/mathiasl/src/trace_db/data/stores/v3-full/parquet_unnested/batches/00000")
OUT = Path("/Users/mathiasl/src/trace_db/data/pilots/x0026/idx")
sizes = np.ones(1242, np.int64)
for s, n in duckdb.sql(f"select shard, searched from read_parquet('{B}/sizes.parquet')").fetchall():
    sizes[s] = max(1, n)
tot = {"src": 0, "dst": 0, "emptied": 0, "sa": 0.0, "da": 0.0, "sd": 0.0, "dd": 0.0}
for part in [int(x) for x in sys.argv[1:]]:
    src, dst = B / f"index/{part:03d}.parquet", OUT / f"{part:03d}.parquet"
    r = x0026.rewrite_index(src, dst, sizes)
    assert r["ok"], part
    tot["src"] += r["src"]
    tot["dst"] += r["dst"]
    tot["emptied"] += r["emptied"]
    for k, p in (("s", src), ("d", dst)):
        t0 = time.process_time()
        pq.read_table(p, use_threads=False)
        tot[k + "a"] += time.process_time() - t0
        t0 = time.process_time()
        duckdb.sql(f"select count(*), sum(length(term)), sum(n) from read_parquet('{p}')").fetchall()
        tot[k + "d"] += time.process_time() - t0
    dst.unlink()
print(json.dumps({**tot, "ratio": tot["dst"] / tot["src"], "pa": tot["da"] / tot["sa"], "dd": tot["dd"] / tot["sd"]}))
