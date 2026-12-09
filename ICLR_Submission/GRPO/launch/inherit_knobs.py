"""Emit `export`/`unset` lines so a held-out evaluation runs under the SAME contract knobs as the
training run it evaluates (docs/2026-09-07-v5-contract-realignment.plan.md section 3; gpt-5.6-sol
review 2026-09-07 finding F5).

    eval "$(python3 launch/inherit_knobs.py <RUN_DIR>/launch_knobs.json)"

Before this, eval_candidate.sh (val-B) built its environment from whatever the calling shell
exported plus its own defaults: under the supervisor that happens to inherit the launcher's
exports, but a standalone invocation silently evaluates a V4-trained policy under V3 pricing
(FALSE_MISMATCH / FALSE_OOK unset), or under a different order cap / anchor scheme. The run's launch_knobs.json is
the record of what the trainer actually ran with, so it is the source of truth here.

Semantics:
  * every CONTRACT key must be PRESENT in the file (value may be empty = the knob's "unset" state,
    e.g. FALSE_OOK "" = the launcher's board); a missing key is a hard error (exit 1) -- the file predates the knob
    and the contract cannot be reconstructed;
  * empty / null values are emitted as `unset K` so run_rl.sh's `${K:+...}` guards skip them;
  * OPTIONAL keys are forwarded when present and skipped otherwise;
  * DEFAULTED keys (the 2026-09-07 image-delivery knobs) are emitted with the pre-knob value when
    the file lacks them: a run recorded before the knob existed ran under legacy single-batch
    delivery, and run_rl.sh's new default (chunked) would otherwise re-serve its evidence
    differently than the policy was trained on.
"""
from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

# the knobs that change what an episode is worth or how it is played -- parity with training is
# non-negotiable for these
CONTRACT_KEYS = ("MAX_ITEMS_PER_ACTION", "FALSE_MISMATCH", "FALSE_OOK", "BLIND_CAP_MODE", "ANCHOR_MODE",
                 "PANEL_POLICY", "SCHEDULE",
                 "DONOR_LIST", "DONOR_LIST_VAL", "PACK_MANIFEST", "PANEL_ASSETS")
# forwarded when the run recorded them (newer knobs; older launch_knobs.json lack them)
OPTIONAL_KEYS = ("GIGPO_MODE", "GIGPO_STD_FLOOR", "STEP_ADV_W", "METRIC",
                 "HEDGE_RULE", "REWARD_CONTRACT", "KEY_EVIDENCE_RHO",
                 "PEN_LOCAL", "PEN_ADV_SCALE", "ROLLOUT_TEMP", "DX_ADV_SCALE", "REQUIRED_TEST_RUBRIC_SHA",
                 # 2026-12-07: the picture budget of one prompt, which a run without the integrity check
                 # derives from ITS prompt limit -- the evaluation plays under the run's value, not under
                 # whatever MAX_PROMPT_LEN the evaluating shell happens to carry ("" = a gated run: unset)
                 "IMAGE_TOKEN_BUDGET", "A4_HOME", "A4_SOURCE", "A4_DATA", "A4_CATALOG", "GIGPO_V2_POLICY_SHA",
                 "PROFILES", "IMAGES_DIR", "PANEL_ASSETS_DIR")
# env-contract knobs that acquired a NEW launcher default after runs without them were recorded:
# absent => the value those runs actually played under
DEFAULTED_KEYS = {"DELIVER_MODE": "legacy", "DELIVER_CHUNK": "6", "MAX_BATCHES_PER_ORDER": "1",
                  "CASE_ENVIRONMENT": "legacy", "PATIENT_MODEL": "gpt-4.1-mini",
                  # 2026-09-08: a run recorded before the exponent knob priced coverage linearly
                  "COVERAGE_POWER": "1.0",
                  # 2026-09-08 forfeit charging + discount: a run recorded before these knobs charged the
                  # penalty inside the return stream at -0.1 with gamma 0.99
                  "REQUIRED_TEST_RUBRICS": "", "KEY_EVIDENCE_VERSION": "1",
                  "MISSING_TEST_PENALTY": "0.25", "LOCAL_REDUNDANT_ORDERS": "0",
                  "PEN_LOCAL": "0", "FORFEIT_PENALTY": "-0.1", "GAMMA": "0.99",
                  # Runs predating this setting used strict validation and charged rule rejections.
                  "RULE_VIOLATION": "forfeit",
                  # 2026-09-09 budget forcing: a run recorded before the knob kept the full workup
                  # menu at the cap -- a path that no longer exists, so its checkpoints are evaluated
                  # under the only contract left (a footnote in any table that mixes them)
                  "CONCLUDE_MODE": "conclude_retry",
                  # NO_DX_FINAL is deliberately absent: run_rl.sh sets it to "reject" unconditionally and the
                  # validator never reads it, so a held-out eval of a pre-rule checkpoint plays under the rule
                  # and stamps "reject" (a contract change the run's own launch_knobs.json records by lacking
                  # the key). An inherited "accept" would only misdescribe that. (codex review 6 finding 5)
                  # 2026-09-09 plan item C: a run recorded before the price played its zero-workup wrong
                  # diagnoses as a free 0; an explicit 0 keeps run_rl.sh's board default (-0.05) out
                  "ZERO_WORKUP_WRONG": "0",
                  # 2026-09-11: same for the format-failure and waved-through-dx prices -- a run recorded
                  # before them played both as a free 0; explicit zeros keep the launcher's -0.10 out
                  "FORMAT_FAILURE": "0", "WAVED_DX": "0",
                  # 2026-12-07: run_rl.sh now launches WITHOUT the integrity check by default
                  # (INTEGRITY_CHECK=0: no gate turn, no corrupt task, no mismatch price, step anchor
                  # v8_nocheck). A run recorded before the switch played with the check, and its
                  # checkpoints are evaluated with it
                  "INTEGRITY_CHECK": "1"}


def _split_false_exit(knobs: dict) -> dict:
    """A run recorded before the false-exit prices were split carried one
    FALSE_EXIT for every false exit ("" = none, i.e. 0): play it back as
    explicit FALSE_MISMATCH / FALSE_OOK so the launcher's board never leaks in."""
    if "FALSE_MISMATCH" in knobs or "FALSE_EXIT" not in knobs:
        return knobs
    v = knobs["FALSE_EXIT"]
    v = "0" if v is None or str(v).strip() == "" else str(v)
    return {**knobs, "FALSE_MISMATCH": v, "FALSE_OOK": knobs.get("FALSE_OOK") or v}


def render(knobs: dict, required=CONTRACT_KEYS, optional=OPTIONAL_KEYS,
           defaulted=DEFAULTED_KEYS) -> list[str]:
    knobs = _split_false_exit(knobs)
    missing = [k for k in required if k not in knobs]
    if missing:
        raise KeyError(f"launch_knobs.json lacks contract knob(s) {missing}: the training contract "
                       f"cannot be reconstructed -- refuse to evaluate under guessed settings")
    lines = []
    for k in list(required) + [k for k in optional if k in knobs]:
        v = knobs.get(k)
        if v is None or str(v) == "":
            lines.append(f"unset {k}")
        else:
            lines.append(f"export {k}={shlex.quote(str(v))}")
    for k, default in defaulted.items():
        v = knobs.get(k)
        v = default if v is None or str(v) == "" else v
        lines.append(f"export {k}={shlex.quote(str(v))}")
    # 2026-12-07: a picture budget travels with the prompt limit it was taken from. A run without the
    # integrity check recorded both; eval_candidate.sh called by hand would otherwise play that budget
    # under run_rl.sh's own, smaller limit (12288 against the full run's 15360), which leaves the text
    # of a prompt less room than the budget assumes -- the over-long prompts are dropped episodes. A run
    # with the check has no budget and keeps the evaluating shell's limit, as every gated evaluation did.
    budget, limit = (str(knobs.get(k) or "") for k in ("IMAGE_TOKEN_BUDGET", "MAX_PROMPT_LEN"))
    if budget and limit:
        lines.append(f"export MAX_PROMPT_LEN={shlex.quote(limit)}")
        # ...and with the three numbers the launcher's room check reads beside the two (run_rl.sh:
        # IMAGE_TOKEN_BUDGET <= MAX_PROMPT_LEN - PROMPT_TEXT_RESERVE, MAX_MODEL_LEN >= MAX_PROMPT_LEN +
        # MAX_RESP_LEN). A run launched with a smaller text reserve or a larger context recorded a budget
        # that the launcher's own defaults refuse. A run recorded before the three were stamped keeps the
        # evaluating shell's, as before.
        for k in ("PROMPT_TEXT_RESERVE", "MAX_MODEL_LEN", "MAX_RESP_LEN"):
            v = str(knobs.get(k) or "")
            if v:
                lines.append(f"export {k}={shlex.quote(v)}")
    return lines


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 64
    path = Path(argv[1])
    if not path.exists():
        print(f"FATAL no launch_knobs.json at {path}: cannot inherit the training contract "
              f"(set ALLOW_NO_KNOBS=1 in eval_candidate.sh only for pre-knob runs)", file=sys.stderr)
        return 1
    knobs = json.loads(path.read_text(encoding="utf-8"))
    try:
        lines = render(knobs)
    except KeyError as e:
        print(f"FATAL {e}", file=sys.stderr)
        return 1
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
