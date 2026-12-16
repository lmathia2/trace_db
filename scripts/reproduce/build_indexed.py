"""Build the indexed Parquet store (the baseline, X0033) from the loaded span table.

Reads ``data/stores/v3-full/parquet_pool`` (``trace-bench load-pool``) and writes
``data/stores/v3-full/parquet_indexed/batches/00000`` (resumable). This is the call the paper's store was built with
(``indexed_build.run(max_gb=13.0, keep_cut=True)``); ``keep_cut`` only keeps the intermediate ``cut/`` files after the
build and does not change the store, so it is off here unless asked for.

    PYTHONPATH=src .venv/bin/python scripts/reproduce/build_indexed.py [--max-gb 13] [--keep-cut]

Then write the catalog that ``s3local``/``indexed_update`` expect (``upload_stores.py`` does it for S3; for the local
copy run ``upload_stores.py indexed-catalog``).
"""

from __future__ import annotations

import argparse
import json


def main() -> None:
    from trace_db.bench import indexed_build

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-gb", type=float, default=13.0)
    ap.add_argument("--keep-cut", action="store_true")
    a = ap.parse_args()
    print(json.dumps(indexed_build.run(max_gb=a.max_gb, keep_cut=a.keep_cut), indent=1), flush=True)


if __name__ == "__main__":
    main()
