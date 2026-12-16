"""X0048 counterfactual replay (protocol step 2): X0043 rows with the X0044 pilot's chunks (A = X0043 code, B =
X0044), then B's rows of the target queries set to a predicted time; over5 interval by ledger.compare. Counts only."""
import json, os, copy
os.environ["TRACE_DB_RUNS"] = "/Users/mathiasl/src/trace_db/runs/pilots"
from trace_db.bench import ledger
from pathlib import Path
MAIN = Path("/Users/mathiasl/src/trace_db/runs/experiments")


def rows(eid, root):
    ledger.ROOT = root
    return ledger.effective_rows(ledger.load(eid), "main")


root = ledger.ROOT
a, b = rows("P0044A", root), rows("P0044B", root)
x = rows("X0043", MAIN)
reps = sorted({r["rep"] for r in b} & {r["rep"] for r in a})
pq = {r["qid"] for r in a} & {r["qid"] for r in b}
keep = [r for r in x if r["qid"] not in pq and r["rep"] in reps]
base = keep + [r for r in a if r["qid"] in pq and r["rep"] in reps]
cand0 = keep + [r for r in b if r["qid"] in pq and r["rep"] in reps]
SC = {"X0044 as piloted": {},
      "Q8-002, Q4-004 at 2 s": {"Q8-002": 2, "Q4-004": 2},
      "+ Q13-003 at 4 s": {"Q8-002": 2, "Q4-004": 2, "Q13-003": 4},
      "+ Q4-000 at 4 s": {"Q8-002": 2, "Q4-004": 2, "Q13-003": 4, "Q4-000": 4},
      "all 5 non-dense at 2 s (upper bound)": {"Q8-002": 2, "Q4-004": 2, "Q13-003": 2, "Q4-000": 2, "Q4-003": 2}}
out = {}
for name, tgt in SC.items():
    cand = []
    for r in cand0:
        if r["qid"] in tgt:
            r = copy.deepcopy(r); r["s"] = r["s_first"] = float(tgt[r["qid"]])
        cand.append(r)
    v = ledger.compare(base, cand, {}, {})
    out[name] = v["metrics"]["over5"] | {"stop_ok": v["metrics"]["over5"]["hi"] <= ledger.STOP_OVER5}
    print(name, out[name])
json.dump(out, open("/Users/mathiasl/src/trace_db/runs/pilots/x0048/replay.json", "w"), indent=1)
