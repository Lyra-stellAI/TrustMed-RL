"""Evidence-coverage multiplier tests (docs/reward-coverage-v1.md).

Style of test_v4_redesign.py: module-level asserts, synthetic records."""
import sys

sys.path.insert(0, r"D:\TrustMed-RL\Long-Horizon")
import export_gigpo as gx                                    # noqa: E402

R = gx.validate_rewards({"coverage_floor": 0.15})
R_OFF = gx.validate_rewards({})


def rec(kind="dx", reward=1.0, released=None, expected=None,
        depts_done=None, depts_expected=None, armed=False, corr=None,
        outcome="final_diagnosis"):
    mt = {"outcome_kind": kind, "outcome_reward": reward, "outcome": outcome}
    if released is not None:
        mt["reports_released"] = released
    if expected is not None:
        mt["records_expected"] = expected
    if depts_done is not None:
        mt["consults_done"] = depts_done
    if depts_expected is not None:
        mt["consults_expected"] = depts_expected
    if armed:
        mt["corruption_armed"] = True
    return {"meta": {"pmcid": "PMCTEST"}, "metrics": mt,
            "corruption": corr,
            "final": {"kind": "final_diagnosis", "diagnosis": "x"},
            "turns": [], "budgets": {"prompt_contract": 3}}


# --- A: cov algebra ----------------------------------------------------------
assert gx.evidence_coverage(rec(expected=4, released=2)) == 0.5
assert gx.evidence_coverage(rec(expected=4, released=9)) == 1.0   # clamped
assert gx.evidence_coverage(rec(expected=None, released=0)) == 1.0  # no field
assert gx.evidence_coverage(
    rec(depts_done=["a"], depts_expected=["a", "b"])) == 0.5   # dept fallback
assert gx.evidence_coverage(rec()) == 1.0                      # text-only

# --- B: dx channel scaling ---------------------------------------------------
full = gx.terminal_reward(rec(expected=4, released=4), R)
half = gx.terminal_reward(rec(expected=4, released=2), R)
zero = gx.terminal_reward(rec(expected=4, released=0), R)
assert full == 1.0
assert zero == 0.15 and zero < R["ook"]        # guess < honest abstention
assert zero < half < full                       # strictly monotone
# marginal consult beats the launcher's gamma=0.95 over a 3-step loop on the
# worst case (5 single-record departments): the discount-monotonicity bound
g3 = 1 - 0.95 ** 3
prev = gx.terminal_reward(rec(expected=5, released=4), R)
nxt = gx.terminal_reward(rec(expected=5, released=5), R)
assert nxt - prev > nxt * g3, (prev, nxt)

# --- C: floor OFF is byte-stable ---------------------------------------------
assert R_OFF["coverage_floor"] is None
assert gx.terminal_reward(rec(expected=4, released=0), R_OFF) == 1.0

# --- D: armed-blind cap composes by min --------------------------------------
armed0 = gx.terminal_reward(rec(expected=4, released=0, armed=True), R)
assert armed0 == min(0.15, R["blind_cap"]) == 0.15
armed_full = gx.terminal_reward(rec(expected=4, released=4, armed=True), R)
assert armed_full == R["blind_cap"]            # cap still binds at full cov

# --- E: scorer clamp ---------------------------------------------------------
assert gx.terminal_reward(rec(reward=7.0, expected=4, released=0), R) == 0.15
assert gx.terminal_reward(rec(reward=-3.0, expected=4, released=4), R) == 0.0

# --- F: non-dx channels untouched -------------------------------------------
mism = rec(kind="defer_mismatch", released=0, expected=4)
mism["metrics"]["outcome_subkind"] = "exact"
mism["final"] = {"kind": "defer_to_human", "reason": "mismatch", "gate": True}
mism["corruption"] = {"kind": "gate_engine"}
mism["turns"] = [{"phase": "gate", "verb": "gate_verdict", "turn": 1,
                  "gate": {"verdict": "mismatch", "gt_mismatch": True,
                           "assets": [], "axes": [], "gt_axes": []}}]
assert gx.terminal_reward(mism, R) == R["mismatch"]
ook = rec(kind="defer_ook", released=0, expected=4, outcome="defer")
ook["final"] = {"kind": "defer_to_human", "reason": "out_of_knowledge"}
assert gx.terminal_reward(ook, R) == R["ook"]

# --- G: validation bounds ----------------------------------------------------
for bad in (-0.1, 0.4, 0.5):
    try:
        gx.validate_rewards({"coverage_floor": bad})
        raise AssertionError(f"floor {bad} must be refused")
    except ValueError:
        pass
gx.validate_rewards({"coverage_floor": 0.0})    # 0 is legal (hard zero-floor)

print("test_reward_coverage: all assertions passed")
