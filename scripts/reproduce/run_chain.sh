#!/bin/bash
# The paper's suites one after another (one timed run at a time on the machine), each from its own checkout.
# Order: references before the evaluation runs that are compared with them. Adapted from the chain scripts that ran
# the evaluation experiments (X0049-X0058); the held-out pair, X0082 and the search's kept steps are added.
#
#   scripts/reproduce/run_chain.sh [ID ...]     default: the list below
#
# Progress lines go to runs/experiments/repro_chain.status; each suite logs to runs/experiments/ID.log.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
STATUS=$ROOT/runs/experiments/repro_chain.status
mkdir -p "$ROOT/runs/experiments"
IDS=("$@")
if [ ${#IDS[@]} -eq 0 ]; then
  IDS=(X0033 X0032 X0035 X0043 X0049 X0050 X0051 X0052 X0053 X0054 X0055 X0056 X0057 X0058 X0059 X0060 X0082
       X0029 X0031 X0034)
fi
for id in "${IDS[@]}"; do
  echo "$id start $(date +%FT%T)" >> "$STATUS"
  "$ROOT/scripts/reproduce/run_suite.sh" "$id"
  echo "$id exit $? $(date +%FT%T)" >> "$STATUS"
done
echo "chain done $(date +%FT%T)" >> "$STATUS"
