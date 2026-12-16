#!/bin/bash
# Run one experiment's suite from its checkout (scripts/reproduce/checkout.sh), as the paper's runs were started:
#   cd <checkout> && TRACE_DB_NICE=0 PYTHONPATH=src python -m trace_db.bench.suite ID --reps N
# The S3 server must be running (python -m trace_db.bench.s3local serve data/s3); the suite starts its own proxy.
# Resumable: run it again after a stop and finished repetitions and queries are skipped.
#
#   scripts/reproduce/run_suite.sh ID [REPS]     default REPS: the experiment's own (scripts/reproduce/queue.json)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
ID=${1:?usage: run_suite.sh ID [REPS]}
WT=${REPRO_WORKTREES:-$ROOT/../trace_db-repro}/$ID
PY=${PY:-$ROOT/.venv/bin/python}
REPS=${2:-$(python3 -c "import json,sys; e=[x for x in json.load(open(sys.argv[1])) if x['id']==sys.argv[2]][0]; \
print(e.get('reps') or 3)" "$ROOT/scripts/reproduce/queue.json" "$ID")}

[ -d "$WT" ] || "$ROOT/scripts/reproduce/checkout.sh" "$ID" "$WT"
python3 "$ROOT/scripts/reproduce/install_queue.py" --if-missing "$ID"
mkdir -p "$ROOT/runs/experiments"
cd "$WT"
TRACE_DB_NICE=0 PYTHONPATH=src "$PY" -m trace_db.bench.suite "$ID" --reps "$REPS" >> "$ROOT/runs/experiments/$ID.log" 2>&1
echo "$ID done: $ROOT/runs/experiments/$ID/scorecard.md"
