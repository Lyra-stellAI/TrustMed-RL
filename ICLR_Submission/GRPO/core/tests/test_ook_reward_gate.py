"""Regression: the ook abstention floor is paid ONLY on a genuinely unsolvable
(ook) task; abstaining on a solvable (answer) or corrupt task pays 0, so a weak
policy cannot farm the floor by giving up (the abstain-everywhere trap).
codex 2026-08-28. Path-agnostic: `python tests/test_ook_reward_gate.py`."""
import os, sys
from pathlib import Path
LH = Path(__file__).resolve().parents[1]
os.environ.setdefault("SP_CONSULT_HOME", str(LH))
sys.path.insert(0, str(LH))
import export_gigpo as gx  # noqa: E402

R = {"ook": 0.4, "mismatch": 0.9, "mismatch_partial": 0.65, "blind_cap": 0.4,
     "false_mismatch": -0.10, "false_ook": -0.05}

def _rec(task_kind, with_meta=True):
    meta = {"pmcid": "PMC1"}
    if task_kind is not None:
        meta["task_kind"] = task_kind
    r = {"metrics": {"outcome_kind": "defer_ook"}, "corruption": {}}
    if with_meta:
        r["meta"] = meta
    return r

fails = []
def _eq(got, want, msg):
    if abs(got - want) > 1e-9:
        fails.append(f"{msg}: got {got}, want {want}")

_eq(gx.terminal_reward(_rec("ook"), R), 0.4, "ook (unsolvable) task pays the floor")
_eq(gx.terminal_reward(_rec("answer"), R), R["false_ook"], "answer task: abstention pays false_ook")
_eq(gx.terminal_reward(_rec("corrupt"), R), R["false_ook"], "corrupt task: abstention pays false_ook")
try:
    gx.terminal_reward(_rec(None), R)
    fails.append("record without task_kind must NOT be priced silently")
except ValueError:
    pass
# replay of a pre-stamp record keeps the scalar it earned live; a stamped record is re-priced
_legacy = _rec(None); _legacy["metrics"]["terminal_reward"] = 0.4
_eq(gx.replay_terminal(_legacy, R), 0.4, "replay: legacy defer_ook record keeps its stored scalar")
_stamped = _rec("answer"); _stamped["metrics"]["terminal_reward"] = 0.4
_eq(gx.replay_terminal(_stamped, R), R["false_ook"], "replay: stamped answer-task abstention is re-priced to false_ook")

# --- live path: the gym session must stamp task_kind BEFORE pricing (2026-08-28) ---
import sp_consult_gym as g  # noqa: E402

def _session(task_kind):
    s = object.__new__(g.SpConsultSession)   # no env/thread: only price_terminal is exercised
    s.task_kind, s.rewards = task_kind, R
    return s

def _live(task_kind):
    rec = _rec(None)                          # what run_episode hands the session: no task_kind yet
    term = _session(task_kind).price_terminal(rec)
    return term, rec["meta"].get("task_kind")

_eq(_live("answer")[0], R["false_ook"], "LIVE answer task: session stamps task_kind, abstention pays false_ook")
_eq(_live("corrupt")[0], R["false_ook"], "LIVE corrupt task: abstention pays false_ook")
_eq(_live("ook")[0], 0.4, "LIVE ook task: floor paid")
assert _live("answer")[1] == "answer", "session must stamp meta.task_kind on the record"
try:
    _live(None)
    fails.append("a session without a task kind must not price silently")
except ValueError:
    pass

if fails:
    print("ook reward gate: FAILED\n  " + "\n  ".join(fails)); sys.exit(1)
print("ook reward gate: PASSED (floor only on ook tasks; answer/corrupt abstention -> 0; no task_kind -> ValueError; replay keeps legacy scalars; live session path stamps task_kind)")
