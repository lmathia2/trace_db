#!/bin/bash
# Check out the code an experiment ran: a git worktree at the tag named after the experiment (the commit in its
# setup.json), plus its code patch if it had one (re-measures and evaluation runs ran a commit with a small patch to
# the harness or reader). The patch digest is checked against the experiment's setup.json.
#
#   scripts/reproduce/checkout.sh ID [DIR]      default DIR: ../trace_db-repro/ID next to this checkout
#
# The patch is looked for in results/experiments/ID/code.patch, then runs/experiments/ID/code.patch.
# Data (data/) and results (runs/) stay shared with this checkout (trace_db.bench.paths finds the main checkout).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ID=${1:?usage: checkout.sh ID [DIR]}
WT=${2:-${REPRO_WORKTREES:-$ROOT/../trace_db-repro}/$ID}
EMPTY=e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855

# the patch digest: from the experiment's setup.json (results/, then runs/), else from scripts/reproduce/queue.json
want=$(python3 -c '
import json, sys
from pathlib import Path
root, eid = Path(sys.argv[1]), sys.argv[2]
for d in (root / "results" / "experiments", root / "runs" / "experiments"):
    if (d / eid / "setup.json").exists():
        print(json.loads((d / eid / "setup.json").read_text()).get("patch_sha256", ""))
        sys.exit()
e = [x for x in json.loads((root / "scripts/reproduce/queue.json").read_text()) if x["id"] == eid]
print(e[0].get("patch_sha256", "") if e else "missing")
' "$ROOT" "$ID")
if [ "$want" = missing ]; then echo "no setup.json or queue entry for $ID" >&2; exit 1; fi

if [ ! -d "$WT" ]; then
  git -C "$ROOT" worktree add --detach "$WT" "$ID"
  if [ -n "$want" ] && [ "$want" != "$EMPTY" ]; then
    patch=""
    for p in "$ROOT/results/experiments/$ID/code.patch" "$ROOT/runs/experiments/$ID/code.patch"; do
      if [ -s "$p" ]; then patch=$p; break; fi
    done
    if [ -z "$patch" ]; then echo "$ID ran with a code patch (sha256 $want) but none was found" >&2; exit 1; fi
    got=$(shasum -a 256 "$patch" | cut -d' ' -f1)
    if [ "$got" != "$want" ]; then echo "patch digest $got, expected $want" >&2; exit 1; fi
    git -C "$WT" apply "$patch"
    echo "applied $patch"
  fi
fi
echo "$WT at $(git -C "$WT" rev-parse --short HEAD)"
