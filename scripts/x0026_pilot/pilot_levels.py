"""X0026 kill-early pilot: strings of 40 random shards at zstd 15, 17, 19 (size, decode time, identical content)."""

import json, random, sys, time
from pathlib import Path
from trace_db.bench import guarded, recompress

SRC = Path("/Users/mathiasl/src/trace_db/data/stores/v3-full/parquet_unnested/batches/00000/shards")
OUT = Path("/Users/mathiasl/src/trace_db/data/pilots/x0026")


def job(a):
    import duckdb, pyarrow.parquet as pq

    s, lv = a["shard"], a["level"]
    src = SRC / f"{s:05d}" / "strings.parquet"
    dst = OUT / f"z{lv}" / f"{s:05d}.parquet"
    t0 = time.process_time()
    r = recompress.rewrite(src, dst, lv)
    enc = time.process_time() - t0
    same = recompress.digest(src) == recompress.digest(dst)
    out = {**r, "same": same, "enc_cpu": enc}
    for k, p in (("src", src), ("dst", dst)):
        t0 = time.process_time()
        pq.read_table(p, use_threads=False)
        out[k + "_pa"] = time.process_time() - t0
        t0 = time.process_time()
        duckdb.sql(f"select count(*), sum(text), sum(length(t)) from read_parquet('{p}')").fetchall()
        out[k + "_dd"] = time.process_time() - t0
    dst.unlink()
    return out


if __name__ == "__main__":
    random.seed(26)
    shards = sorted(random.sample(range(1242), 40))
    for lv in [int(x) for x in sys.argv[1:]]:
        jobs = [guarded.Job(f"z{lv}-{s}", {"shard": s, "level": lv}, 1536 << 20) for s in shards]
        res = [
            r.value
            for r in guarded.run(job, jobs, guarded.Limits(budget=5 << 30, min_free=8 << 30, workers=3, large=0.5))
            if r.status == "ok"
        ]
        tot = lambda k: sum(r[k] for r in res)
        print(
            json.dumps(
                {
                    "level": lv,
                    "n": len(res),
                    "all_same": all(r["same"] for r in res),
                    "src_gb": tot("src") / 1e9,
                    "dst_gb": tot("dst") / 1e9,
                    "ratio": tot("dst") / tot("src"),
                    "enc_cpu_s": tot("enc_cpu"),
                    "pa_ratio": tot("dst_pa") / tot("src_pa"),
                    "dd_ratio": tot("dst_dd") / tot("src_dd"),
                }
            )
        )
