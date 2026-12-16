"""Catalogs for the two local stores, and their copies on the simulated S3 (``s3://traces/full``, ``s3://traces/unnested``).

The paper's stores were copied to the local SeaweedFS server with two helper scripts; this file is those scripts with
the paths made relative to the checkout. Uploads go straight to the server (port 8333, not through a delaying proxy),
so ``python -m trace_db.bench.s3local serve data/s3`` must be running.

    indexed-catalog   data/stores/v3-full/parquet_indexed/catalog.json (publish batch 0 locally, once)
    unnested-catalog  data/stores/v3-full/parquet_unnested/catalog.json (the batch and its 1,242 shards)
    indexed-s3        the files readers need (``indexed_update.batch_files``), then the catalog, to s3://traces/full
    unnested-s3       every file of the unnested store except ``aside/``, per-shard ``words.parquet`` and ``x0044/``,
                      data files first and JSON manifests last, to s3://traces/unnested

Resumable: a file already on S3 with the same size is skipped.

    PYTHONPATH=src .venv/bin/python scripts/reproduce/upload_stores.py indexed-catalog|unnested-catalog|indexed-s3|unnested-s3
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def _stores() -> Path:
    from trace_db.bench import paths

    return paths.SHARED / "stores" / "v3-full"


def indexed_catalog() -> None:
    from trace_db.bench import indexed_update as iu

    home = _stores() / "parquet_indexed"
    if iu.catalog(home)["batches"]:
        print("have", home / "catalog.json")
        return
    print("published version", iu.publish(home, [iu.entry(home, 0)], 0))


def unnested_catalog() -> None:
    home = _stores() / "parquet_unnested"
    shards = sorted(int(p.name) for p in (home / "batches" / "00000" / "shards").iterdir() if p.is_dir())
    if shards != list(range(len(shards))):
        raise SystemExit("the shards are not numbered from 0 without gaps")
    (home / "catalog.json").write_text(json.dumps({"batches": [{"dir": "batches/00000", "shards": shards}]}))
    print(len(shards), "shards")


def indexed_s3() -> None:
    from trace_db.bench import indexed_update as iu
    from trace_db.bench import s3local

    home, to = _stores() / "parquet_indexed", "s3://traces/full"
    batch = iu.catalog(home)["batches"][0]
    place = s3local.Place(to)
    t0 = time.time()
    n = place.upload(home / batch["dir"], batch["dir"], iu.batch_files(home / batch["dir"]), resume=True)
    print("copied", round(n / 1e9, 1), "GB in", round(time.time() - t0), "s", flush=True)
    if not iu.catalog(to)["batches"]:
        print("published version", iu.publish(to, [batch], 0))


def unnested_s3() -> None:
    from trace_db.bench import s3local

    home = _stores() / "parquet_unnested"
    files = [
        p
        for p in sorted(home.rglob("*"))
        if p.is_file()
        and not {"aside", "x0044"} & set(p.relative_to(home).parts)
        and p.name != "words.parquet"
        and not p.name.endswith(".tmp")
        and not p.name.startswith(".")
    ]
    data = [p for p in files if p.suffix != ".json"]
    manifests = [p for p in files if p.suffix == ".json"]
    print(len(files), "files,", round(sum(p.stat().st_size for p in files) / 1e9, 1), "GB", flush=True)
    place = s3local.Place("s3://traces/unnested")
    t0 = time.time()
    n = place.upload(home, "", data, resume=True) + place.upload(home, "", manifests, resume=True)
    print("uploaded", round(n / 1e9, 1), "GB in", round((time.time() - t0) / 60, 1), "min", flush=True)


def main() -> None:
    steps = {"indexed-catalog": indexed_catalog, "unnested-catalog": unnested_catalog, "indexed-s3": indexed_s3,
             "unnested-s3": unnested_s3}  # fmt: skip
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("step", choices=sorted(steps))
    steps[ap.parse_args().step]()


if __name__ == "__main__":
    main()
