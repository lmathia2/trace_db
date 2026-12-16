#!/bin/bash
# S3 sensitivity (paper, Table 8 and Appendix E): the baseline and the final design on a fixed subset of 138 queries
# under seven S3 models, 2 repetitions each, then runs/s3sens/report.json. trace_db.bench.s3sens defines the grid:
#   X0061/X0062 ref (s3-v5)      X0063/X0064 lat10 (10 ms)     X0065/X0066 lat60 (60 ms)
#   X0067/X0068 tail (p99 250 ms) X0069/X0070 bw1 (1,000 MB/s) X0071/X0072 conn45 (45 MB/s) X0073/X0074 rate3k
# odd ids: base design (X0033 spec) on the code of tag X0061 (57a4d51 with the baseline reader of b0dd979, its
# code patch); even ids: final design (X0043 spec) on 57a4d51 as committed. `s3sens all` hard-codes the checkouts of
# the machine that ran it, so this script runs `s3sens one ID` from each checkout instead.
#
#   scripts/reproduce/run_s3sens.sh [ID ...]     default: X0061 to X0074
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PY:-$ROOT/.venv/bin/python}
WTS=${REPRO_WORKTREES:-$ROOT/../trace_db-repro}
BASE=$WTS/s3sens-base
FINAL=$WTS/s3sens-final
[ -d "$BASE" ] || "$ROOT/scripts/reproduce/checkout.sh" X0061 "$BASE"
[ -d "$FINAL" ] || git -C "$ROOT" worktree add --detach "$FINAL" 57a4d510c
python3 "$ROOT/scripts/reproduce/install_queue.py" --if-missing X0033 X0043   # s3sens reads their specs
(cd "$FINAL" && PYTHONPATH=src "$PY" -m trace_db.bench.s3sens plan)

IDS=("$@")
if [ ${#IDS[@]} -eq 0 ]; then
  IDS=(X0061 X0062 X0063 X0064 X0065 X0066 X0067 X0068 X0069 X0070 X0071 X0072 X0073 X0074)
fi
for id in "${IDS[@]}"; do
  n=$((10#${id#X}))
  if [ $((n % 2)) -eq 1 ]; then wt=$BASE; else wt=$FINAL; fi
  echo "$id from $wt $(date +%FT%T)"
  (cd "$wt" && TRACE_DB_NICE=0 PYTHONPATH=src "$PY" -m trace_db.bench.s3sens one "$id" \
    >> "$ROOT/runs/experiments/$id.log" 2>&1)
done
(cd "$FINAL" && PYTHONPATH=src "$PY" -m trace_db.bench.s3sens report)
echo "report: $ROOT/runs/s3sens/report.json"
