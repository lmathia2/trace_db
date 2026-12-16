#!/bin/bash
# Fetch the offline bundle (bundle/, gitignored) that the simulated S3 and DuckDB load from disk:
#   bundle/seaweedfs/weed                   SeaweedFS 4.57, darwin_arm64_large_disk (Apache-2.0)
#   bundle/duckdb/httpfs.duckdb_extension   DuckDB 2.0.1 httpfs extension, osx_arm64
# Checksums are those in bundle/SOURCES.txt of the machine that ran the paper. Needs network once.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
B=$ROOT/bundle
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

check() { # file expected-sha256
  got=$(shasum -a 256 "$1" | cut -d' ' -f1)
  if [ "$got" != "$2" ]; then echo "checksum mismatch for $1: $got" >&2; exit 1; fi
}

mkdir -p "$B/seaweedfs" "$B/duckdb"
if [ ! -x "$B/seaweedfs/weed" ]; then
  curl -fsSL -o "$TMP/weed.tar.gz" \
    https://github.com/seaweedfs/seaweedfs/releases/download/4.57/darwin_arm64_large_disk.tar.gz
  check "$TMP/weed.tar.gz" 3bc4295f8944a283b419207a3950f0581d89e4b259b9b677df0ccb381d6f18a1
  tar -xzf "$TMP/weed.tar.gz" -C "$TMP" weed
  mv "$TMP/weed" "$B/seaweedfs/weed"
  chmod +x "$B/seaweedfs/weed"
fi
check "$B/seaweedfs/weed" 7a310ba2cd3dcaec57bc56787628d5f633f7f9e74c28941d5ca74b8d798355a4

if [ ! -f "$B/duckdb/httpfs.duckdb_extension" ]; then
  curl -fsSL -o "$TMP/httpfs.gz" https://extensions.duckdb.org/v2.0.1/osx_arm64/httpfs.duckdb_extension.gz
  gunzip -c "$TMP/httpfs.gz" > "$B/duckdb/httpfs.duckdb_extension"
fi
check "$B/duckdb/httpfs.duckdb_extension" 883b9f2626acd76c4fbe30aa452101465ad0e46adc1fe26b6c36447743b3ba17
echo "bundle ok: $("$B/seaweedfs/weed" version 2>&1 | head -1)"
