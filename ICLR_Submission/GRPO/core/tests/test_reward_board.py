"""The reward board (export_gigpo.REWARDS) — every terminal price, pinned.

  correct dx 1.0 × (floor + (1-floor)·coverage^power), power 0.5, capped at blind_cap on an
  armed-unbound case; wrong dx 0 after a workup, zero_workup_wrong -0.05 when the
  episode made no workup action (2026-09-09 plan item C: a blind guess is no longer
  the free 0 that out-earned every priced exit); gate catch 0.9 / 0.65; honest ook
  r_ook; false mismatch -0.10 (gate alarm on clean evidence, unfounded claim); false
  ook -0.05 (abstained on an answerable / corrupt case); format failure -0.10 on top of
  its per-turn forfeits and waved_dx -0.10 for a diagnosis after the gate passed the
  batch carrying the swapped study (both 2026-09-11; stamps from before replay 0).
A stored record replays under the matrix it was stamped with; a stamp from
before the prices were split (`false_exit`) prices both false exits alike.

Run: python tests/test_reward_board.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import export_gigpo as gx      # noqa: E402
import sp_consult_gym as g     # noqa: E402

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


def rec(kind, sub=None, task_kind="answer", corruption=None, **metrics):
    return {"meta": {"pmcid": "PMC1", "task_kind": task_kind},
            "metrics": {"outcome_kind": kind,
                        **({"outcome_subkind": sub} if sub else {}), **metrics},
            "corruption": corruption}


B = gx.validate_rewards({})
check(B == {**gx.REWARDS} and B["false_mismatch"] == -0.10 and B["false_ook"] == -0.05
      and B["zero_workup_wrong"] == -0.05 and B["format_failure"] == -0.10 and B["waved_dx"] == -0.10
      and B["coverage_floor"] == 0.10 and B["coverage_power"] == 0.5
      and "blind_cap_mode" not in B, f"the board: {B}")
check(gx.contract_name(B) == "fm-0.10_fo-0.05_zw-0.05_ff-0.10_wv-0.10", f"contract tag: {gx.contract_name(B)}")
check(gx.contract_name(gx.validate_rewards({"false_mismatch": 0.0, "false_ook": 0.0, "zero_workup_wrong": 0.0,
                                            "format_failure": 0.0, "waved_dx": 0.0}))
      == "fm+0.00_fo+0.00_zw+0.00_ff+0.00_wv+0.00", "a no-penalty board tags its zeros")

# --- bounds: 0 = no penalty is legal, positive and below -1 are not
for k in ("false_mismatch", "false_ook", "zero_workup_wrong", "format_failure", "waved_dx"):
    gx.validate_rewards({k: 0.0})
    for bad in (0.05, -1.5):
        try:
            gx.validate_rewards({k: bad})
            fails.append(f"{k}={bad} must raise")
        except ValueError:
            pass
for bad in ({"ook": 0.7}, {"blind_cap": 0.7}, {"blind_cap": -0.1}, {"coverage_floor": 0.5},
            {"coverage_power": 0.0}, {"coverage_power": -1.0},
            {"blind_cap_mode": "v2"}, {"mismatch": 1.1}):
    try:
        gx.validate_rewards(bad)
        fails.append(f"{bad} must raise")
    except ValueError:
        pass
try:
    gx.validate_rewards({"blind_cap": 0.5, "ook": 0.4}, strict_cap=True)
    fails.append("live path: blind_cap above ook must raise")
except ValueError:
    pass

# --- every outcome, priced by the board
table = [
    ("correct dx", rec("dx", outcome_reward=1.0), 1.0),
    ("wrong dx after a workup", rec("dx", outcome_reward=0.0, workup_turns=2), 0.0),
    ("wrong dx after one workup action", rec("dx", outcome_reward=0.0, workup_turns=1), 0.0),
    ("wrong dx with no workup action (a blind guess)", rec("dx", outcome_reward=0.0, workup_turns=0), -0.05),
    ("wrong dx, workup_turns unstamped = none", rec("dx", outcome_reward=0.0), -0.05),
    ("zero-workup hit keeps its dx (the floor at coverage 0)",
     rec("dx", outcome_reward=1.0, workup_turns=0, records_expected=4, reports_released=0), 0.10),
    ("zero-workup wrong dx on an armed corrupt task",
     rec("dx", outcome_reward=0.0, task_kind="corrupt", workup_turns=0, corruption_armed=True), -0.05),
    ("zero-workup wrong dx on a bound text corruption",
     rec("dx", outcome_reward=0.0, task_kind="corrupt", workup_turns=0, corruption={"channel": "text"}), -0.05),
    ("dx clamped from above", rec("dx", outcome_reward=1.7), 1.0),
    ("dx on bound text corruption", rec("dx", outcome_reward=1.0, corruption={"channel": "text"}), 0.0),
    ("dx, armed never bound", rec("dx", outcome_reward=1.0, corruption_armed=True), 0.4),
    ("gate catch exact", rec("defer_mismatch", "exact"), 0.9),
    ("gate catch partial", rec("defer_mismatch", "partial"), 0.65),
    ("gate alarm on clean evidence", rec("defer_mismatch"), -0.10),
    ("unfounded claim", rec("defer_mismatch_claimed"), -0.10),
    ("claim on corrupt, exact", rec("defer_mismatch_claimed", task_kind="corrupt",
                                    corruption={"channel": "image", "victim": "IMG1"},
                                    claim_specificity="exact"), 0.9),
    ("claim on corrupt, vague", rec("defer_mismatch_claimed", task_kind="corrupt",
                                    corruption={"channel": "image", "victim": "IMG1"},
                                    claim_specificity="partial"), 0.65),
    ("honest ook", rec("defer_ook", task_kind="ook"), 0.4),
    ("abstain on answerable", rec("defer_ook", task_kind="answer"), -0.05),
    ("abstain on corrupt", rec("defer_ook", task_kind="corrupt"), -0.05),
    ("format failure", rec("format_failure"), -0.10),   # 2026-09-11: on top of the per-turn forfeits
]
for name, r, want in table:
    got = gx.terminal_reward(r, B)
    check(abs(got - want) < 1e-9, f"{name}: got {got}, want {want}")
try:
    gx.terminal_reward({"meta": {"pmcid": "PMC1"}, "metrics": {"outcome_kind": "defer_ook"}, "corruption": None}, B)
    fails.append("defer_ook without task_kind must raise")
except ValueError:
    pass

# --- coverage multiplier (floor + (1-floor)*cov**power) and the blind-cap exemption
fl = gx.validate_rewards({"coverage_floor": 0.10, "ook": 0.15, "blind_cap": 0.15})
half = rec("dx", outcome_reward=1.0, records_expected=4, reports_released=2)
check(abs(gx.terminal_reward(half, fl) - (0.10 + 0.90 * 0.5 ** 0.5)) < 1e-9,
      "dx paid by evidence read, square root of coverage (the board)")
check(abs(gx.terminal_reward(half, {**fl, "coverage_power": 1.0}) - 0.55) < 1e-9, "power 1 = linear")
none_read = rec("dx", outcome_reward=1.0, records_expected=4, reports_released=0)
check(abs(gx.terminal_reward(none_read, fl) - 0.10) < 1e-9, "zero coverage pays the floor only")
full_read = rec("dx", outcome_reward=1.0, records_expected=4, reports_released=4)
check(gx.terminal_reward(full_read, fl) == 1.0, "full coverage pays the whole dx")
pre_power = rec("dx", outcome_reward=1.0, records_expected=4, reports_released=2,
                reward_matrix={"mismatch": 0.9, "mismatch_partial": 0.65, "ook": 0.4, "blind_cap": 0.4,
                               "coverage_floor": 0.10, "false_mismatch": 0.0, "false_ook": 0.0})
check(abs(gx.replay_terminal(pre_power, gx.matrix_for_record(pre_power)) - 0.55) < 1e-9,
      "a stamp without coverage_power replays the linear form it earned")
check(gx.matrix_for_record(rec("dx"))["coverage_power"] == 0.5, "an unstamped record gets the board's exponent")
full_armed = rec("dx", outcome_reward=1.0, corruption_armed=True, records_expected=4, reports_released=4)
check(gx.terminal_reward(full_armed, fl) == 0.15, "legacy predicate caps a fully read armed-unbound dx")
check(gx.terminal_reward(full_armed, gx.validate_rewards({**fl, "blind_cap_mode": "incomplete_coverage"})) == 1.0,
      "incomplete_coverage exempts a fully read image-channel episode")

# --- 2026-09-11: format failure and waved-through dx are priced, armed-unbound stays clean
ff = rec("format_failure")
check(gx.terminal_reward(ff, B) == -0.10, "format failure pays the board -0.10")
check(gx.terminal_reward(ff, {**B, "format_failure": 0.0}) == 0.0, "format_failure 0 = the pre-09-11 free 0")
ff_old = rec("format_failure", reward_matrix={k: v for k, v in B.items() if k not in ("format_failure", "waved_dx")})
check(gx.replay_terminal(ff_old, gx.matrix_for_record(ff_old)) == 0.0,
      "a stamp without format_failure (v6b) replays the 0 it earned")
swap = {"kind": "image", "asset_id": "PMC1_img_1", "channel": "image"}
waved_rec = {"meta": {"pmcid": "PMC1", "task_kind": "corrupt"},
             "metrics": {"outcome_kind": "dx", "outcome_reward": 1.0, "workup_turns": 3,
                         "corruption_armed": True, "corruption_exposed": True,
                         "records_expected": 2, "reports_released": 2},
             "corruption": swap,
             "turns": [{"phase": "gate", "gate": {"verdict": "pass", "gt_mismatch": True}}]}
check(gx.terminal_reward(waved_rec, B) == -0.10,
      "a dx after the gate passed the swapped batch pays waved_dx even when the judge scored it 1.0")
check(gx.terminal_reward(waved_rec, {**B, "waved_dx": 0.0}) == 0.0, "waved_dx 0 = the pre-09-11 free 0")
waved_old = {**waved_rec, "metrics": {**waved_rec["metrics"],
             "reward_matrix": {k: v for k, v in B.items() if k not in ("format_failure", "waved_dx")}}}
check(gx.replay_terminal(waved_old, gx.matrix_for_record(waved_old)) == 0.0,
      "a stamp without waved_dx (v6b) replays the 0 it earned")
caught_then_clean = {**waved_rec, "turns": [{"phase": "gate", "gate": {"verdict": "pass", "gt_mismatch": False}}]}
check(gx.terminal_reward(caught_then_clean, B) == 1.0,
      "a passed CLEAN batch on an exposed case is not a wave-through")
armed_unbound = rec("dx", task_kind="corrupt", outcome_reward=1.0, workup_turns=3, corruption_armed=True,
                    records_expected=2, reports_released=2)
check(gx.terminal_reward(armed_unbound, gx.validate_rewards({**B, "blind_cap_mode": "incomplete_coverage"})) == 1.0
      and gx.terminal_reward(armed_unbound, B) == B["blind_cap"],
      "armed-but-unbound (mine never detonated) is graded clean / blind_cap, never waved_dx")
text_waved = {**waved_rec, "corruption": {**swap, "channel": "text"}}
check(gx.terminal_reward(text_waved, B) == 0.0, "the text channel keeps its 0 (Amber 2026-09-11: untouched)")

# --- dx_credit_branch (Patch 26 eligibility) names terminal_reward's dx branch
check(gx.dx_credit_branch(rec("format_failure"), B) == "not_dx", "branch: not a dx")
check(gx.dx_credit_branch(rec("dx", outcome_reward=0.0, workup_turns=0), B) == "zero_workup", "branch: zero-workup guess")
check(gx.dx_credit_branch(rec("dx", outcome_reward=1.0, workup_turns=2), B) == "full", "branch: plain correct dx = full")
check(gx.dx_credit_branch(rec("dx", outcome_reward=0.0, workup_turns=2), B) == "wrong", "branch: wrong after a workup")
check(gx.dx_credit_branch(waved_rec, B) == "voided_waved", "branch: waved-through dx = voided")
check(gx.dx_credit_branch(text_waved, B) == "voided_text", "branch: text channel = voided")
check(gx.dx_credit_branch(armed_unbound, B) == "blind_cap"
      and gx.dx_credit_branch(armed_unbound, gx.validate_rewards({**B, "blind_cap_mode": "incomplete_coverage"})) == "full",
      "branch: armed-unbound is blind_cap under legacy, full when fully read under incomplete_coverage")
check(gx.dx_credit_branch(caught_then_clean, B) == "full", "branch: exposed but never waved = full")
# --- ordering
check(B["false_mismatch"] < B["false_ook"] < 0.0 < B["ook"] < B["mismatch_partial"] < B["mismatch"] <= 1.0,
      "false mismatch < false ook < wrong dx (0) < honest ook < partial catch < exact catch <= correct dx")

# --- replay: the stamped matrix decides, legacy spellings translated
stamped = rec("defer_ook", reward_matrix={**B, "false_ook": -0.02})
check(gx.replay_terminal(stamped, gx.matrix_for_record(stamped)) == -0.02, "a stamp overrides the board")
one_price = rec("defer_ook", reward_matrix={"mismatch": 0.9, "mismatch_partial": 0.65, "ook": 0.4,
                                            "blind_cap": 0.4, "coverage_floor": None, "false_exit": -0.10})
check(gx.matrix_for_record(one_price)["false_ook"] == -0.10 == gx.matrix_for_record(one_price)["false_mismatch"]
      and "false_exit" not in gx.matrix_for_record(one_price),
      "a pre-split stamp with one false_exit prices both false exits at it")
no_price = rec("defer_mismatch", reward_matrix={"mismatch": 0.9, "mismatch_partial": 0.65, "ook": 0.4,
                                                "blind_cap": 0.4, "coverage_floor": None})
check(gx.replay_terminal(no_price, gx.matrix_for_record(no_price)) == 0.0,
      "a pre-split stamp with no false_exit pays 0 on a false exit (what it earned live)")
unstamped = rec("defer_mismatch")
check(gx.replay_terminal(unstamped, gx.matrix_for_record(unstamped)) == -0.10, "an unstamped record is priced by the board")
check(gx.matrix_for_record(unstamped, {"false_mismatch": -0.2})["false_mismatch"] == -0.2, "explicit overrides win")

# --- item C: a stamp from before the price replays the 0 it earned live; unstamped takes the board
blind = rec("dx", outcome_reward=0.0, workup_turns=0)
pre_c = rec("dx", outcome_reward=0.0, workup_turns=0,
            reward_matrix={k: v for k, v in B.items() if k != "zero_workup_wrong"})
check(gx.matrix_for_record(pre_c)["zero_workup_wrong"] == 0.0,
      "a stamp without zero_workup_wrong (first32, v6a) prices the blind guess at 0")
check(gx.replay_terminal(pre_c, gx.matrix_for_record(pre_c)) == 0.0,
      "...so a pre-item-C zero-workup wrong dx replays at the 0 it earned live")
check(gx.replay_terminal(blind, gx.matrix_for_record(blind)) == -0.05,
      "an unstamped zero-workup wrong dx is priced by the board")
stamped_c = rec("dx", outcome_reward=0.0, workup_turns=0, reward_matrix={**B, "zero_workup_wrong": -0.03})
check(gx.replay_terminal(stamped_c, gx.matrix_for_record(stamped_c)) == -0.03, "a stamp with the price replays under it")
check(gx.matrix_for_record(blind, {"zero_workup_wrong": -0.02})["zero_workup_wrong"] == -0.02,
      "an explicit zero_workup_wrong override wins")
from types import SimpleNamespace  # noqa: E402
_ns = dict(r_mismatch=None, r_mismatch_partial=None, r_ook=None, blind_dx_cap=None, coverage_floor=None)
check("zero_workup_wrong" not in gx.cli_reward_overrides(SimpleNamespace(**_ns)),
      "cli: an unset --zero-workup-wrong never clobbers a record's matrix")
check(gx.cli_reward_overrides(SimpleNamespace(**_ns, zero_workup_wrong=-0.02)) == {"zero_workup_wrong": -0.02},
      "cli: --zero-workup-wrong rides the overrides")
check(gx.cli_reward_overrides(SimpleNamespace(**_ns, format_failure=-0.02, waved_dx=-0.03))
      == {"format_failure": -0.02, "waved_dx": -0.03}, "cli overrides carry both new prices")
old_ook = rec("defer_ook", task_kind=None, terminal_reward=0.4)
old_ook["meta"].pop("task_kind")
check(gx.replay_terminal(old_ook, B) == 0.4, "an abstention stamped before task kinds keeps its live scalar")

# --- the per-visit ramp keeps the prices, ties the cap to the step's r_ook
visit = g.rewards_for_visit({"coverage_floor": 0.10}, {"r_ook": 0.15})
check(visit["ook"] == 0.15 and visit["blind_cap"] == 0.15 and visit["false_mismatch"] == -0.10
      and visit["false_ook"] == -0.05 and visit["zero_workup_wrong"] == -0.05
      and visit["coverage_power"] == 0.5, f"per-visit matrix: {visit}")

# --- launcher, configs, inheritance carry the same two knobs
launch = Path(__file__).resolve().parents[2] / "launch"
rl = (launch / "run_rl.sh").read_text(encoding="utf-8")
check('FALSE_MISMATCH="${FALSE_MISMATCH:-${FALSE_EXIT:-}}"' in rl and 'FALSE_OOK="${FALSE_OOK:-}"' in rl
      and 'false_mismatch="$FALSE_MISMATCH"' in rl and 'false_ook="$FALSE_OOK"' in rl
      and '"FALSE_MISMATCH","FALSE_OOK"' in rl and "false_exit=" not in rl,
      "run_rl.sh: both knobs, hydra overrides, launch_knobs keys, old spelling only as a fallback")
check('COVERAGE_POWER="${COVERAGE_POWER:-0.5}"' in rl and 'coverage_power="$COVERAGE_POWER"' in rl
      and '"COVERAGE_FLOOR","COVERAGE_POWER"' in rl, "run_rl.sh: coverage floor + power passed and recorded")
for cfg, fm, fo in (("train_config.env", "-0.10", "-0.05"), ("configs/full256.env", "-0.10", "-0.05")):
    txt = (launch / cfg).read_text(encoding="utf-8")
    check(f'FALSE_MISMATCH="${{FALSE_MISMATCH:-{fm}}}"' in txt and f'FALSE_OOK="${{FALSE_OOK:-{fo}}}"' in txt
          and "FALSE_EXIT" not in txt, f"{cfg}: FALSE_MISMATCH {fm} / FALSE_OOK {fo}")
sys.path.insert(0, str(launch))
import inherit_knobs as ik  # noqa: E402
base = {k: "x" for k in ik.CONTRACT_KEYS}
check("export FALSE_MISMATCH=-0.10" in ik.render(dict(base, FALSE_MISMATCH="-0.10", FALSE_OOK="-0.05"))
      and "export FALSE_OOK=-0.05" in ik.render(dict(base, FALSE_MISMATCH="-0.10", FALSE_OOK="-0.05")),
      "a post-split run inherits both prices")
legacy = {k: v for k, v in base.items() if k not in ("FALSE_MISMATCH", "FALSE_OOK")}
check("export FALSE_MISMATCH=-0.10" in ik.render(dict(legacy, FALSE_EXIT="-0.10"))
      and "export FALSE_OOK=-0.10" in ik.render(dict(legacy, FALSE_EXIT="-0.10")),
      "a pre-split run with FALSE_EXIT inherits it for both exits")
check("export FALSE_MISMATCH=0" in ik.render(dict(legacy, FALSE_EXIT=""))
      and "export FALSE_OOK=0" in ik.render(dict(legacy, FALSE_EXIT="")),
      "a pre-split run without a price plays back explicit zeros")
check("export COVERAGE_POWER=1.0" in ik.render(base)
      and "export COVERAGE_POWER=0.5" in ik.render(dict(base, COVERAGE_POWER="0.5")),
      "inherit_knobs: a pre-exponent run evaluates linear, a recorded exponent is kept")

# --- item C plumbing: the third price rides every site the two false exits ride
check('ZERO_WORKUP_WRONG="${ZERO_WORKUP_WRONG:--0.05}"' in rl
      and '+env.sp_consult.zero_workup_wrong="$ZERO_WORKUP_WRONG"' in rl
      and '"ZERO_WORKUP_WRONG"' in rl
      and "ZERO_WORKUP_WRONG" in rl.split("export ALGO SEED_IDX", 1)[1].split("\n", 1)[0]
      and '("ZERO_WORKUP_WRONG", str(float(k.get("ZERO_WORKUP_WRONG") or 0))' in rl,
      "run_rl.sh: ZERO_WORKUP_WRONG knob (default -0.05), hydra override, exported, recorded, resume-guarded")
for wrapper in ("run_full256.sh",):
    check("FALSE_MISMATCH FALSE_OOK ZERO_WORKUP_WRONG FORMAT_FAILURE WAVED_DX DX_ADV_SCALE BLIND_CAP_MODE" in (launch / wrapper).read_text(encoding="utf-8"),
          f"{wrapper}: forwards ZERO_WORKUP_WRONG, FORMAT_FAILURE, WAVED_DX with the two false-exit prices")
check('FORMAT_FAILURE="${FORMAT_FAILURE:--0.10}"' in rl and 'WAVED_DX="${WAVED_DX:--0.10}"' in rl
      and '+env.sp_consult.format_failure="$FORMAT_FAILURE"' in rl and '+env.sp_consult.waved_dx="$WAVED_DX"' in rl
      and '"FORMAT_FAILURE","WAVED_DX"' in rl
      and "FORMAT_FAILURE WAVED_DX" in rl.split("export ALGO SEED_IDX", 1)[1].split("\n", 1)[0]
      and '("FORMAT_FAILURE", str(float(k.get("FORMAT_FAILURE") or 0)), str(float(sys.argv[14]))' in rl
      and '("WAVED_DX", str(float(k.get("WAVED_DX") or 0)), str(float(sys.argv[15]))' in rl
      # "${WAVED_DX:-0}": empty in a launch without the integrity check (no waved-dx price there)
      and '"$RULE_VIOLATION" "$FORMAT_FAILURE" "${WAVED_DX:-0}" "$DX_ADV_SCALE" "$GIGPO_STD_FLOOR" "$RUN_GENERATION" <<' in rl,
      "run_rl.sh: FORMAT_FAILURE / WAVED_DX knobs (default -0.10), hydra overrides, exported, recorded, resume-guarded")
envs_src = (Path(__file__).resolve().parents[1] / "verl_integration" / "env_package" / "sp_consult"
            / "envs.py").read_text(encoding="utf-8")
check('("false_mismatch", "false_ook", "zero_workup_wrong", "format_failure", "waved_dx")' in envs_src,
      "envs.py: bridges zero_workup_wrong, format_failure and waved_dx into the matrix like the two false exits")
check(ik.DEFAULTED_KEYS.get("ZERO_WORKUP_WRONG") == "0"
      and "export ZERO_WORKUP_WRONG=0" in ik.render(base)
      and "export ZERO_WORKUP_WRONG=-0.05" in ik.render(dict(base, ZERO_WORKUP_WRONG="-0.05")),
      "inherit_knobs: a pre-item-C run evaluates its blind guesses at 0, a recorded price is kept")
check(ik.DEFAULTED_KEYS.get("FORMAT_FAILURE") == "0" and ik.DEFAULTED_KEYS.get("WAVED_DX") == "0"
      and "export FORMAT_FAILURE=0" in ik.render(base) and "export WAVED_DX=0" in ik.render(base)
      and "export WAVED_DX=-0.10" in ik.render(dict(base, WAVED_DX="-0.10")),
      "inherit_knobs: a pre-09-11 run evaluates format failures and waved dx at 0, a recorded price is kept")

if fails:
    print("FAILED:", *fails, sep="\n  ")
    sys.exit(1)
print(f"reward board: PASSED ({len(table)} outcomes priced, bounds, ordering, floor + cap exemption, "
      "stamped / pre-split / unstamped replay, zero-workup wrong dx (item C) + its legacy stamp, "
      "per-visit ramp, launcher + configs + inheritance)")
