"""verl_integration/val_rows.py: the validation-row contract (kinds kept, corrupt rows live with a
fixed seed, eval budgets, full batches, train/val disjointness). Path-agnostic, torch-free."""
from pathlib import Path as _P
_FIX = _P(__file__).resolve().parent / "data"
import json
import os
import sys
import tempfile
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ.setdefault("SP_CONSULT_HOME", str(LH))
sys.path.insert(0, str(LH / "verl_integration"))
sys.path.insert(0, str(LH))
import val_rows as vr  # noqa: E402

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


sched = json.loads((_FIX / "schedule_smoke_search_v1.json").read_text(encoding="utf-8"))
tmp = Path(tempfile.mkdtemp(prefix="valrows_"))
val = tmp / "val.jsonl"
rows = [{"pmcid": "PMCA", "task_kind": "ook"}, {"pmcid": "PMCB", "task_kind": "answer"},
        {"pmcid": "PMCB", "task_kind": "corrupt", "corrupt_seed": "val-PMCB"}, {"pmcid": "PMCC", "task_kind": "corrupt"}]
val.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

out = vr.load_val_rows(val, sched, batch_size=2)
check([r["task_kind"] for r in out] == ["ook", "answer", "corrupt", "corrupt"], "task kinds preserved in file order")
check(out[2]["env_kwargs"]["corrupt_rate"] == 1.0 and out[2]["env_kwargs"]["corrupt_seed"] == "val-PMCB", "corrupt row: rate 1.0 + its fixed seed")
check(out[3]["env_kwargs"]["corrupt_seed"] == "val-PMCC", "corrupt row without a seed gets the deterministic default")
check(out[1]["env_kwargs"]["corrupt_rate"] == 0.0 and out[0]["env_kwargs"]["corrupt_rate"] == 0.0, "answer/ook rows are clean")
ev = sched["eval_budgets"]
check(all(r["env_kwargs"]["max_workup_turns"] == ev["max_workup_turns"] and r["env_kwargs"]["max_asks"] == ev["max_asks"]
          and r["env_kwargs"]["max_searches"] == ev["max_searches"] for r in out), "frozen eval budgets on every row")
check(all(abs(r["env_kwargs"]["r_ook"] - sched["r_ook"]["end"]) < 1e-9 for r in out), "r_ook at the ramp end")
check(len(out) == 4, "no truncation to the batch size")
try:
    vr.load_val_rows(val, sched, batch_size=3)
    fails.append("4 rows with batch 3 must be refused (a partial val batch is rejected by the env)")
except ValueError:
    pass
bad = tmp / "bad.jsonl"
bad.write_text(json.dumps({"pmcid": "PMCX", "task_kind": "weird"}) + "\n", encoding="utf-8")
try:
    vr.load_val_rows(bad, sched, batch_size=1)
    fails.append("unknown task_kind must be refused")
except ValueError:
    pass
train = tmp / "train.jsonl"
train.write_text(json.dumps({"pmcid": "PMCB", "task_kind": "answer"}) + "\n", encoding="utf-8")
try:
    vr.assert_disjoint(val, train)
    fails.append("a val case in the train pool must be refused")
except ValueError:
    pass
train.write_text(json.dumps({"pmcid": "PMCZ", "task_kind": "answer"}) + "\n", encoding="utf-8")
vr.assert_disjoint(val, train)

if fails:
    print("FAILED:\n - " + "\n - ".join(fails))
    sys.exit(1)
print("val rows: PASSED (kinds kept, corrupt rows live + seeded, eval budgets, full-batch rule, disjointness)")
