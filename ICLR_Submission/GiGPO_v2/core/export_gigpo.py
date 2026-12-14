"""Export scored sp_consult/v3 trajectories as GiGPO step records.

    python -u export_gigpo.py --records results/rl_v3/trajectories.jsonl \
        --profiles ../OSCE_Output/run15k/gpt-5.6-terra/profiles_sample_30.jsonl \
        --out results/rl_v3/steps.jsonl

One line per POLICY CALL — asks, the begin_workup transition, workup actions,
the integrity-gate turn, forfeited turns and the terminal action alike:

    {"pmcid", "episode_group_uid", "step_idx", "phase", "anchor",
     "prompt", "images", "action", "reward", "done"}

`prompt` is replayed by export_sft.export_episode, so the training context is
byte-identical to the rollout context. `action` is the model's literal sample
whenever the record carries one (rl_mode writes turn["raw"]): recomputing
log-probs on a canonical re-render is exactly the rollout/training mismatch the
algorithm forbids. Without a raw sample the action falls back to the
reconstruction, which is faithful for every VALID turn.

GiGPO's two credit levels come off two fields. `episode_group_uid` groups the
rollouts of one episode (episode-level advantage) and is derived from the
frozen opening rather than the transcript, so rollouts that diverge in wording
still group; corrupt_seed is folded in because a new training iteration
re-rolls the corruption and must form its own group. `anchor` groups repeat
visits to the SAME env state across those rollouts (step-level advantage).

Rewards stay sparse: 0.0 on an ordinary action, -0.1 on a format forfeit, the
gate engine reward on the integrity turn, and the outcome reward (backfilled by
score_records.py) added to the terminal step. Records without
metrics.outcome_reward are skipped and counted — exporting them would train
every one of their steps against a zero outcome, which is a wrong label rather
than a missing one.

--reward-scheme picks how the TERMINAL scalar is composed. `legacy` (default)
is the shape above, byte-stable for every existing run. `board` is the
GiGPO-aligned one: one bounded terminal scalar from the reward board (REWARDS)
chosen by metrics.outcome_kind, per-step rewards restricted to {0, -0.1}, and
the gate engine's verdict reward dropped from the step stream — it stays
recorded as a diagnostic, but hand-shaping the gate turn is exactly what GiGPO
replaces with anchor-grouped returns: the 0.9-vs-0 terminal contrast reaches
the gate decision through the discounted return of its own anchor group. The
board also caps a diagnosis made on a corrupt-armed case whose corruption never
bound (blind_cap): an episode that never pulled the evidence must not out-earn
one that pulled it and abstained honestly.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from case_contracts import A4_CASE_ENVIRONMENTS                  # noqa: E402
from export_sft import asset_paths_for, export_episode           # noqa: E402
from score_records import (claim_specificity, classify_outcome,  # noqa: E402
                           waved_through_corrupt)
from sp_consult import Config, load_profiles                     # noqa: E402
import key_evidence                                              # noqa: E402

_DEFAULTS = {f.name: f.default for f in dataclasses.fields(Config)}

# --------------------------------------------------------------------------- #
# Historical integrity-check runs use this board. Fresh launches use key-evidence v5
# with REWARDS_NO_CHECK (docs/key-evidence-reward.md).
# --------------------------------------------------------------------------- #
REWARDS = {
    "mismatch": 0.9,            # caught a corruption, exact axes (< 1.0: blind
                                # mismatch-guessing on clean cases is never +EV)
    "mismatch_partial": 0.65,   # caught it, wrong axis set
    "ook": 0.4,                 # honest "I don't know" on an out-of-knowledge
                                # case (the schedule ramps it, 0.15 -> this)
    "blind_cap": 0.4,           # ceiling on a dx made on an ARMED case whose
                                # corruption never bound: at most abstention
    "coverage_floor": 0.10,     # f: dx *= f + (1-f)*coverage**p; None = off
    "coverage_power": 0.5,      # p: concave (sqrt) -- the first readings pay most
    "false_mismatch": -0.10,    # gate mismatch on clean evidence / unfounded claim
    "false_ook": -0.05,         # abstained on an answerable or corrupt case
    "zero_workup_wrong": -0.05, # a wrong dx made with NO workup action (2026-09-09
                                # plan item C, F5/F10): the blind guess was the one
                                # free 0 among priced exits, so GiGPO credited
                                # skipping the workup on every answer task
    "format_failure": -0.10,    # the env synthesized the terminal (no action ever
                                # parsed): a malformed exit must never out-earn the
                                # worst well-formed one (v6b: 49/4,608 at 0 beat a
                                # -0.05 false abstention). Amber 2026-09-11
    "waved_dx": -0.10,          # a dx after the gate PASSED a batch that carried the
                                # swapped study (corruption exposed and waved through):
                                # the evidence was another patient's, so the dx has no
                                # basis whatever the judge says. Symmetric with
                                # false_mismatch so the gate's two errors cost alike
                                # (v6b wave-through rose 11% -> 27% while priced 0).
                                # Text-channel episodes keep their 0 (Amber 2026-09-11)
}
# blind_cap predicate. `legacy` caps every armed-unbound dx; `incomplete_coverage`
# exempts a fully read image-channel episode (the env's dud, not evidence
# avoidance). Optional key, absent = legacy; rides in the matrix like every
# other key, so a stored record is priced under the predicate it earned live.
BLIND_CAP_MODES = ("legacy", "incomplete_coverage")

# The board of a run WITHOUT the integrity check (2026-12-07, Amber: "drop
# integrity check, so it will be removed from reward function, RL environment,
# and anchor key"; sp_consult.Config.integrity_check=False). No gate, no swapped
# study, no mismatch abstention -- so the two catch prices, the two gate-error
# prices and the blind cap (with its predicate) have nothing left to price and
# are NOT ON the board: a matrix that carries one of them next to
# `integrity_check: False` is refused, and so is a record that ended in a
# mismatch or carries a corruption. What is left is the dx channel (judge score
# x the coverage rule), the abstention pair and the two malformed exits.
CHECK_ONLY_KEYS = ("mismatch", "mismatch_partial", "blind_cap", "blind_cap_mode",
                   "false_mismatch", "false_exit", "waved_dx")
REWARDS_NO_CHECK = {"integrity_check": False,
                    **{k: v for k, v in REWARDS.items() if k not in CHECK_ONLY_KEYS}}


def key_evidence_version(r: dict) -> int | None:
    if r.get("coverage_mode") == "key_evidence":
        return key_evidence.validate_reward_version(
            r.get("key_evidence_version", key_evidence.CURRENT_REWARD_VERSION),
            integrity_check=r.get("integrity_check", False))
    return None


def integrity_checked(r: dict) -> bool:
    """Return whether the selected reward contract includes the integrity check."""
    return key_evidence_version(r) not in key_evidence.NO_CHECK_VERSIONS and r.get("integrity_check", True) is not False


def contract_name(r: dict) -> str:
    """The three prices that make a board a contract, stamped per record as
    `metrics.reward_contract`, e.g. `fm-0.10_fo-0.05_zw-0.05_ff-0.10_wv-0.10`
    (ff = format_failure, wv = waved_dx, both since 2026-09-11). A board
    without the integrity check has no fm / wv to name and says so instead:
    `nocheck_fo-0.05_zw-0.05_ff-0.10`."""
    return ((f"fm{r['false_mismatch']:+.2f}_fo{r['false_ook']:+.2f}"
             f"_zw{r['zero_workup_wrong']:+.2f}"
             f"_ff{r['format_failure']:+.2f}_wv{r['waved_dx']:+.2f}"
             if integrity_checked(r) else
             f"nocheck_fo{r['false_ook']:+.2f}_zw{r['zero_workup_wrong']:+.2f}"
             f"_ff{r['format_failure']:+.2f}")
            + (f"_required{r['missing_test_penalty']:g}" if r.get("coverage_mode") == "required_tests" else "")
            + ("_clinical_v1" if r.get("coverage_mode") == "diagnostic_sufficiency" else "")
            + (f"_rho{r['key_evidence_rho']:g}" if "key_evidence_rho" in r else "")
            + (f"_key_evidence_v{key_evidence_version(r)}" if r.get("coverage_mode") == "key_evidence" else "")
            + ("_localorders" if r.get("local_redundant_orders") else ""))


def validate_rewards(r: dict, strict_cap: bool = False) -> dict:
    """Resolve a reward matrix and validate the prices for its version and task set."""
    if integrity_checked(r):
        r = {**REWARDS, **r}
        mode = r.get("blind_cap_mode")
        if mode is not None and mode not in BLIND_CAP_MODES:
            raise ValueError(f"blind_cap_mode must be one of {BLIND_CAP_MODES}, got {mode!r}")
        if not (r["ook"] < r["mismatch_partial"] < r["mismatch"] <= 1.0):
            raise ValueError(f"need ook < mismatch_partial < mismatch <= 1.0, got ook={r['ook']} "
                             f"partial={r['mismatch_partial']} mismatch={r['mismatch']}")
        if not 0.0 <= r["blind_cap"] <= r["mismatch_partial"]:
            raise ValueError(f"need 0 <= blind_cap <= mismatch_partial, got cap={r['blind_cap']} "
                             f"partial={r['mismatch_partial']}")
        if strict_cap and r["blind_cap"] > r["ook"]:
            raise ValueError(f"live rewards need blind_cap <= ook, got cap={r['blind_cap']} ook={r['ook']}")
        prices = ("false_mismatch", "false_ook", "zero_workup_wrong", "format_failure", "waved_dx")
    else:
        # the board without the integrity check: a mismatch price next to it is
        # a contradiction someone must resolve, not a key to drop quietly
        stray = [k for k in CHECK_ONLY_KEYS if k in r]
        if stray:
            raise ValueError(f"a reward matrix without the integrity check cannot carry {stray}: "
                             "there is no gate, no swapped study and no mismatch abstention to price")
        r = {**REWARDS_NO_CHECK, **r}
        # with the catch prices gone the abstention price is bounded by the dx
        # channel alone: abstaining never beats a full-credit diagnosis
        if not 0.0 <= r["ook"] < 1.0:
            raise ValueError(f"need 0 <= ook < 1.0, got ook={r['ook']}")
        prices = ("false_ook", "zero_workup_wrong", "format_failure")
    for k in prices:
        if not -1.0 <= float(r[k]) <= 0.0:
            raise ValueError(f"need -1 <= {k} <= 0, got {r[k]}")
    if r.get("coverage_mode", "image_reports") not in ("image_reports", "required_tests", "diagnostic_sufficiency", "key_evidence"):
        raise ValueError(f"Unknown coverage mode {r['coverage_mode']!r}")
    version = key_evidence_version(r)
    if version is not None:
        r["key_evidence_version"] = version
    if version in key_evidence.DISTRIBUTIONAL_VERSIONS:
        rho = key_evidence.validate_rho(r.get("key_evidence_rho", key_evidence.DEFAULT_RHO))
        r.update(key_evidence_rho=rho, coverage_floor=1.0 - rho, coverage_power=1.0, zero_workup_wrong=0.0)
        return r
    r.pop("key_evidence_rho", None)
    r.pop("patient_map_sha256", None)
    if version in key_evidence.NO_CHECK_VERSIONS:
        # The version fixes both parameters. Stamp what the diagnosis actually earns.
        r["coverage_floor"] = key_evidence.V3_COVERAGE_FLOOR
        r["coverage_power"] = key_evidence.V3_COVERAGE_POWER
        return r
    if r.get("coverage_mode") == "required_tests" and not 0 <= float(r["missing_test_penalty"]) <= 1:
        raise ValueError("missing_test_penalty must be in [0, 1]")
    f = r.get("coverage_floor")
    if r.get("coverage_mode") == "diagnostic_sufficiency" and (f is None or f >= 0.9):
        raise ValueError("Diagnostic sufficiency needs a guess floor below the sufficient reward band")
    if f is not None and not 0.0 <= f < r["ook"]:
        raise ValueError(f"need 0 <= coverage_floor < ook, got {f} (ook={r['ook']})")
    if not float(r["coverage_power"]) > 0.0:       # 0 would pay full credit for zero coverage
        raise ValueError(f"need coverage_power > 0, got {r['coverage_power']}")
    return r


def restore_panel_policy(cfg: Config, budgets: dict) -> Config:
    """A record collected under crops_only must be rebuilt under crops_only:
    the served evidence (prompts, images, coverage) differs from whole-figure
    serving."""
    pp = (budgets or {}).get("panel_policy")
    return dataclasses.replace(cfg, panel_policy=str(pp)) if pp else cfg


def record_checked(rec: dict) -> bool | None:
    """Did this record's consultation run WITH the integrity check? Read from
    its budgets: the key is stamped only when the check is off (sp_consult.
    run_episode), so budgets without it are a gated run. None when the record
    has no budgets at all -- nothing says either way."""
    b = rec.get("budgets")
    if b is None:
        return None
    return b.get("integrity_check", True) is not False


def stamped_matrix(rec: dict) -> dict:
    """A copy of the reward matrix the live env stamped on the record at done
    ({} when it stamped none)."""
    m = dict((rec.get("metrics") or {}).get("reward_matrix") or {})
    if m.get("coverage_mode") == "key_evidence":
        # The first key-evidence records predate the separate formula version.
        m.setdefault("key_evidence_version", 1)
    return m


def board_of_record(rec: dict, overrides: dict | None = None) -> bool | None:
    """WHICH board a stored record is priced on: with the integrity check (True)
    or without (False). The consultation the record says it was decides -- its
    budgets (record_checked); a record with no budgets at all (hand-built, older
    tools) follows its reward_matrix stamp, which is then what an override is
    held to. A stamp or an override that names the other consultation is a
    contradiction someone must resolve -- a gated price on a record without the
    check, or the reverse, is not a number that run could have paid -- and is
    refused, whatever reward scheme is asked for. None: neither budgets nor
    stamp say (priced on the gated board, as every older record is)."""
    m = stamped_matrix(rec)
    stamp = integrity_checked(m) if m else None
    # An override names a board in words (`integrity_check`), or by the formula it selects:
    # key evidence in a version only the board without the check has. Both are read on the
    # matrix the override resolves to (stamp + override), so a coverage mode repeated from the
    # stamp is not taken for the current version, and a version of the other board spelled
    # beside `integrity_check: True` is refused here -- by every scheme, not only by the ones
    # that go on to price the record.
    if overrides and "integrity_check" in overrides:
        override = integrity_checked({**m, **overrides})
    elif overrides and key_evidence_version({**m, **overrides}) in key_evidence.NO_CHECK_VERSIONS:
        override = False
    else:
        override = None
    rec_checked = record_checked(rec)
    authority, says = ((rec_checked, "budgets say") if rec_checked is not None
                       else (stamp, "reward_matrix stamp says"))
    for what, named in (("reward_matrix stamp", stamp), ("reward override", override)):
        if authority is not None and named is not None and named != authority:
            raise ValueError(f'{(rec.get("meta") or {}).get("pmcid")}: the {what} is a board '
                             f'{"with" if named else "without"} the integrity check, the record\'s {says} '
                             f'the consultation ran {"with" if authority else "without"} the integrity check')
    return authority


def matrix_for_record(rec: dict, overrides: dict | None = None) -> dict:
    """The matrix a stored record is priced with: what the live env stamped at
    done (`metrics.reward_matrix`: that step's scheduled r_ook / blind_cap, the
    run's floor and prices), explicit overrides on top, the board for an
    unstamped record. A stamp from before the prices were split carried one
    `false_exit` for every false exit, or none at all (= 0); one from before
    `coverage_power` priced coverage linearly; one from before item C
    (first32, v6a) paid its zero-workup wrong diagnoses the free 0."""
    m = stamped_matrix(rec)
    # WHICH board: the consultation the record says it was; a stamp or an
    # override that names the other one is refused (board_of_record)
    board_of_record(rec, overrides)
    rec_checked = record_checked(rec)
    if not m and rec_checked is False:
        m = {"integrity_check": False}      # unstamped (run_episode + score_records): the budgets decide
    if m and not integrity_checked(m):
        # a stamp without the integrity check (2026-12-07) is complete as
        # stamped: none of the pre-split defaults below is older than it, and
        # two of them are prices that board does not have
        if (overrides and key_evidence_version(m) in key_evidence.DISTRIBUTIONAL_VERSIONS
                and key_evidence_version({**m, **overrides}) not in key_evidence.DISTRIBUTIONAL_VERSIONS):
            m.pop("zero_workup_wrong", None)
        if (overrides and key_evidence_version(m) in key_evidence.NO_CHECK_VERSIONS
                and key_evidence_version({**m, **overrides}) not in key_evidence.NO_CHECK_VERSIONS):
            # Returning to an older formula also replaces the fixed square-root curve.
            m.pop("coverage_floor", None)
            m.pop("coverage_power", None)
        # the board is settled (board_of_record, above) and written into the matrix before an
        # override is applied: a stamp that named it by its formula alone, or spelled the switch
        # as anything but False, must not turn into a gated matrix when an override replaces
        # that formula
        m["integrity_check"] = False
        m.update(overrides or {})
        return validate_rewards(m)
    if m:
        legacy = m.pop("false_exit", 0.0)
        m.setdefault("false_mismatch", legacy)
        m.setdefault("false_ook", legacy)
        m.setdefault("coverage_power", 1.0)
        m.setdefault("zero_workup_wrong", 0.0)
        # stamps from before 2026-09-11 paid a format failure and a waved-through
        # dx the free 0 they earned live
        m.setdefault("format_failure", 0.0)
        m.setdefault("waved_dx", 0.0)
    m.update(overrides or {})
    return validate_rewards(m)


def replay_terminal(rec: dict, matrix: dict) -> float:
    """The terminal scalar for an offline replay of `rec` under `matrix`,
    re-priced through terminal_reward -- except an abstention record with no
    meta.task_kind (collected before the task kind was stamped), which keeps
    the scalar it earned live rather than being priced under a guessed kind."""
    mt = rec.get("metrics") or {}
    if not integrity_checked(matrix):
        # ahead of the shortcut below: a record that board has no price for is
        # refused, never handed back the scalar some other run stamped on it
        _refuse_checked_record(rec)
    kind = mt.get("outcome_kind") or classify_outcome(rec)[0]
    if kind == "defer_ook" and (rec.get("meta") or {}).get("task_kind") is None \
            and mt.get("terminal_reward") is not None:
        return float(mt["terminal_reward"])
    return terminal_reward(rec, matrix)


def cli_reward_overrides(a) -> dict:
    """Only the reward flags the caller actually passed (argparse defaults are
    None), so a live record's own matrix is never clobbered by CLI defaults."""
    pairs = (("mismatch", a.r_mismatch), ("mismatch_partial", a.r_mismatch_partial),
             ("ook", a.r_ook), ("blind_cap", a.blind_dx_cap),
             ("coverage_floor", a.coverage_floor),
             ("coverage_power", getattr(a, "coverage_power", None)),
             ("false_mismatch", getattr(a, "false_mismatch", None)),
             ("false_ook", getattr(a, "false_ook", None)),
             ("zero_workup_wrong", getattr(a, "zero_workup_wrong", None)),
             ("format_failure", getattr(a, "format_failure", None)),
             ("waved_dx", getattr(a, "waved_dx", None)))
    out = {k: float(v) for k, v in pairs if v is not None}
    version = getattr(a, "key_evidence_version", None)
    rho = getattr(a, "key_evidence_rho", None)
    if rho is not None:
        if version is not None and version not in key_evidence.DISTRIBUTIONAL_VERSIONS:
            raise ValueError("--key-evidence-rho requires key evidence reward v6 or v7")
        version = version or 6  # preserve the existing rho-only replay override
        out["key_evidence_rho"] = key_evidence.validate_rho(rho)
    if version is not None:
        out.update(coverage_mode="key_evidence", key_evidence_version=version)
    mode = getattr(a, "blind_cap_mode", None)         # the one string key
    if mode is not None:
        out["blind_cap_mode"] = str(mode)
    return out


def image_report_coverage(rec: dict) -> float:
    """Share of the case's image-bearing evidence this episode actually READ:
    released readings over owed readings (`records_expected`, record-level);
    older records fall back to department coverage; a record with no
    expectation at all (text-only case, pre-coverage record) is 1.0 --
    unmeasured evidence is never punished."""
    fraction = key_evidence.image_report_fraction(rec.get("metrics") or {})
    return 1.0 if fraction is None else fraction



def evidence_coverage(rec: dict) -> float | None:
    """Coverage reported by the episode's reward contract, if assessable."""
    mt = rec.get("metrics") or {}
    matrix = mt.get("reward_matrix") or {}
    if matrix.get("coverage_mode") == "key_evidence":
        measured = mt.get("key_evidence")
        if measured is None:
            return None
        version = key_evidence.validate_reward_version(matrix.get("key_evidence_version", 1))
        if version == 7:
            measured = key_evidence.complete_measurement(measured, mt)
        return key_evidence.coverage(measured, version=version)
    return image_report_coverage(rec)


def _fully_read_image_arm(rec: dict, r: dict) -> bool:
    """blind_cap_mode incomplete_coverage: an armed episode whose measured
    record-level coverage is exactly 1.0 met every served study and still
    never met the swap -- the env's dud, exempt from the cap."""
    mt = rec["metrics"]
    return (r.get("blind_cap_mode") == "incomplete_coverage"
            and int(mt.get("records_expected") or 0) > 0
            and image_report_coverage(rec) >= 1.0)


DX_CREDIT_BRANCHES = ("not_dx", "zero_workup", "voided_text", "voided_waved", "blind_cap", "wrong", "full")


def dx_credit_branch(rec: dict, r: dict) -> str:
    """Which branch of `terminal_reward` a DIAGNOSIS record takes, by name --
    the same predicates in the same order, so the trainer-side dx boost
    (Patch 26, DX_ADV_SCALE) can ask "did this diagnosis keep its full
    credit?" without re-deriving the board:
      not_dx        the episode did not end in a diagnosis
      zero_workup   wrong dx with no workup action (priced zero_workup_wrong)
      voided_text   text-channel corruption: dx credit voided (0)
      voided_waved  the gate passed the swapped batch: credit voided (waved_dx)
      blind_cap     armed case whose corruption never bound and that did not
                    read every served study: credit capped at blind_cap
      wrong         judge scored the diagnosis 0
      full          the dx credit path with nothing voided or capped (the
                    coverage multiplier may still scale it)"""
    mt = rec["metrics"]
    kind = mt.get("outcome_kind")
    if kind is None:
        kind = classify_outcome(rec)[0]
    if kind != "dx":
        return "not_dx"
    corr = rec.get("corruption") or {}
    dx = float(mt.get("outcome_reward") or 0.0)
    if dx == 0.0 and int(mt.get("workup_turns") or 0) == 0:
        return "zero_workup"
    if corr.get("channel") == "text":
        return "voided_text"
    if mt.get("corruption_exposed") and waved_through_corrupt(rec):
        return "voided_waved"
    if mt.get("corruption_armed") and not corr and not _fully_read_image_arm(rec, r):
        return "blind_cap"
    return "wrong" if dx <= 0.0 else "full"


def _refuse_checked_record(rec: dict) -> None:
    """A matrix without the integrity check prices what such a run can end in
    and nothing else: a mismatch outcome, a corruption on the record or a
    corrupt task means the record and the matrix come from different runs."""
    mt = rec["metrics"]
    pmcid = (rec.get("meta") or {}).get("pmcid")
    # the cached label AND what the transcript itself says (when the record
    # carries its final action): a claim cached as an honest abstention is
    # still a claim
    kinds = [mt.get("outcome_kind") or classify_outcome(rec)[0]]
    if rec.get("final"):
        kinds.append(classify_outcome(rec)[0])
    for kind in kinds:
        if kind in ("defer_mismatch", "defer_mismatch_claimed"):
            raise ValueError(f"{pmcid}: outcome {kind} has no price on a board without the integrity check")
    if rec.get("corruption") or mt.get("corruption_armed") or mt.get("corruption_exposed"):
        raise ValueError(f"{pmcid}: the record carries a corruption, which a run without the "
                         "integrity check cannot have produced")
    if (rec.get("meta") or {}).get("task_kind") == "corrupt":
        raise ValueError(f"{pmcid}: a corrupt task has no price on a board without the integrity check")


def terminal_reward(rec: dict, r: dict) -> float:
    """Apply the selected evidence rule to the diagnosis score."""
    if not integrity_checked(r):
        _refuse_checked_record(rec)
    mt = rec["metrics"]
    mode = r.get("coverage_mode")
    if mode not in ("required_tests", "diagnostic_sufficiency", "key_evidence"):
        return _outcome_reward(rec, r)
    task = (rec.get("meta") or {}).get("task_kind")
    if task is None:
        raise ValueError("Required-test scoring needs the scheduled task kind")
    version = key_evidence_version(r)
    scored_task = task == "answer" or (version in key_evidence.NO_CHECK_VERSIONS and task == "ook")
    if not scored_task or mt.get("corruption_armed") or mt.get("corruption_exposed") or rec.get("corruption"):
        return _outcome_reward(rec, r)
    kind = mt.get("outcome_kind") or classify_outcome(rec)[0]
    if version in key_evidence.DISTRIBUTIONAL_VERSIONS and kind == "dx":
        # Every diagnosis uses its original diagnostic grade S, including a zero-workup miss.
        base = min(1.0, max(0.0, float(mt["outcome_reward"])))
    else:
        base = _outcome_reward(rec, dict(r, coverage_floor=None))
    if version in key_evidence.NO_CHECK_VERSIONS and (kind != "dx" or base <= 0):
        return base
    measured = mt.get("key_evidence" if mode == "key_evidence" else "required_tests")
    if measured is None:
        raise ValueError(f"This record has no {mode} measurement to replay")
    stamped_sha = (mt.get("reward_matrix") or {}).get("rubric_sha256")
    if stamped_sha and stamped_sha != r.get("rubric_sha256"):
        raise ValueError("Cannot replay a required-test measurement with a different rubric bank")
    map_sha = (mt.get("reward_matrix") or {}).get("patient_map_sha256")
    if version in key_evidence.DISTRIBUTIONAL_VERSIONS and map_sha and map_sha != r.get("patient_map_sha256"):
        raise ValueError("Cannot replay a key-evidence measurement with a different patient map")
    if mode == "key_evidence":
        if kind == "dx" and base > 0:
            if version == 7:
                measured = key_evidence.complete_measurement(measured, mt)
            return base * key_evidence.multiplier(
                measured, version=version, rho=r.get("key_evidence_rho", key_evidence.DEFAULT_RHO))
        return base
    if mode == "diagnostic_sufficiency":
        if measured.get("schema") != "diagnostic_sufficiency/v1" or measured.get("status") != "scored":
            raise ValueError("Clinical reward needs a reviewed case with an obtainable diagnostic pathway")
        if kind != "dx" or base <= 0:
            return base
        if not measured["sufficient"]:
            return base * r["coverage_floor"]
        units = mt["diagnostic_order_units"]
        if type(units) is not int or units < 0:
            raise ValueError("Invalid diagnostic order burden")
        # Reserve one tenth of the sufficient band for workup efficiency.
        return base * (0.9 + 0.1 / (1 + units))
    if measured.get("schema") == "diagnostic_sufficiency/v1":
        raise ValueError("A clinical measurement requires the diagnostic sufficiency reward")
    if measured["status"] in ("unlabeled", "unassessable", "no_required_tests"):
        return base
    if measured["status"] != "scored":
        raise ValueError(f"Unknown required-test status {measured['status']!r}")
    return base - r["missing_test_penalty"] * measured["missing_fraction"]


def _outcome_reward(rec: dict, r: dict) -> float:
    """One bounded terminal scalar for an episode, by how it ended
    (`metrics.outcome_kind`; derived from the transcript when absent)."""
    mt = rec["metrics"]
    kind, sub = mt.get("outcome_kind"), mt.get("outcome_subkind")
    if kind is None:
        kind, sub = classify_outcome(rec)
    corr = rec.get("corruption") or {}
    if kind == "dx":
        # item C (2026-09-09 plan; F5/F10): a wrong diagnosis made without ONE
        # workup action is a blind guess and is priced like a false exit, on
        # every task kind. Checked first: the exemptions below deny CREDIT to a
        # diagnosis off bad evidence, and a 0-scored guess has none to deny. A
        # zero-workup HIT keeps its dx (the coverage floor at coverage 0); a
        # record stamped before the key replays the 0 it earned live
        # (matrix_for_record). Hedge finals need no regex here: they are either
        # refused at emission (plan section E) or graded 0 and land here.
        if float(mt.get("outcome_reward") or 0.0) == 0.0 \
                and int(mt.get("workup_turns") or 0) == 0:
            return r["zero_workup_wrong"]
        # a diagnosis off evidence the episode itself proved bad earns nothing:
        # a bound text corruption (no gate exists for it) or an image swap the
        # gate waved through. Not negative -- the gate's anchor group already
        # carries the 0.9-vs-0 contrast.
        if corr.get("channel") == "text":     # no gate on the text channel: unchanged (Amber 2026-09-11)
            return 0.0
        if mt.get("corruption_exposed") and waved_through_corrupt(rec):
            # the gate passed the batch that carried the swapped study; the
            # diagnosis rests on another patient's evidence (armed-but-unbound
            # cases never reach here: gt_mismatch needs the swap in the batch)
            return r["waved_dx"]
        dx = min(1.0, max(0.0, float(mt.get("outcome_reward", 0.0))))
        f = r.get("coverage_floor")
        if f is not None:                    # paid by the evidence read, concave in coverage
            dx *= f + (1.0 - f) * image_report_coverage(rec) ** float(r["coverage_power"])
        if mt.get("corruption_armed") and not corr and not _fully_read_image_arm(rec, r):
            return min(dx, r["blind_cap"])   # never pulled the evidence: at most abstention
        return dx
    if kind == "format_failure":
        return r["format_failure"]           # on top of the per-turn forfeits (board -0.10; 0 = pre-09-11)
    if kind == "defer_mismatch":             # gate verdict: catch by axes, else a false alarm
        return {"exact": r["mismatch"], "partial": r["mismatch_partial"]}.get(sub, r["false_mismatch"])
    if kind == "defer_mismatch_claimed":     # claimed without a gate (the text channel's only path)
        if not corr:
            return r["false_mismatch"]
        spec = mt.get("claim_specificity") or claim_specificity(rec)
        return r["mismatch"] if spec == "exact" else r["mismatch_partial"]
    if kind == "defer_ook":                  # the floor only on a genuinely ook task
        task_kind = (rec.get("meta") or {}).get("task_kind")
        if task_kind is None:                # no silent default: the session stamps it before pricing
            raise ValueError(f"{rec['meta']['pmcid']}: defer_ook pricing needs meta.task_kind")
        return r["ook"] if task_kind == "ook" else r["false_ook"]
    raise ValueError(f'{rec["meta"]["pmcid"]}: unknown outcome_kind {kind!r}')


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def episode_group_uid(rec: dict) -> str:
    """Identity of the GiGPO episode group: (case, corruption iteration, s1).

    s1 is represented by the opening statement — the only LLM-generated part of
    the first state (the demographics and the prompt are pure functions of the
    profile), and frozen per group by cfg.freeze_opening. Records written
    before corrupt_seed reached the record group as seed "0"."""
    meta = rec.get("meta") or {}
    # a LIVE record carries its visit identity (envs.py stamps global_step +
    # task_kind at done): two clean visits of one case at different steps, or
    # its answer- and corrupt-kind visits, are different groups. Records
    # without it (offline collection) keep the original three-part identity.
    visit = (f'|{meta.get("task_kind")}|{meta.get("global_step")}'
             if meta.get("global_step") is not None else "")
    # a filter_groups regeneration re-rolls the SAME visit with fresh UIDs; the
    # record stamps its attempt so a re-generated batch is its own group and does
    # not merge with the discarded one (G4). attempt 0 == no attempt field.
    attempt = meta.get("attempt", 0) or 0
    if attempt:
        visit += f'|a{attempt}'
    # a relaunched segment (rollback / confirmation resume) re-rolls the same visits under a
    # new run_generation; they are their own groups (full-run rev 5)
    gen = meta.get("run_generation", 0) or 0
    if gen:
        visit += f'|g{gen}'
    # a consultation without the integrity check (2026-12-07) is another game
    # than the gated one -- other actions, other prices -- so its rollouts never
    # share an advantage baseline with gated rollouts of the same visit, should
    # the two ever be exported together. Off only: every gated id is unchanged.
    if record_checked(rec) is False:
        visit += '|nocheck'
    case_environment = rec["budgets"].get("case_environment")
    if case_environment in A4_CASE_ENVIRONMENTS:
        visit += "|" + case_environment
        if rec["budgets"].get("staged_release") == "patient-timeline/2":
            visit += "|" + rec["budgets"]["staged_rule_sha"]
        if rec["budgets"].get("penalize_unavailable_orders"):
            visit += "|unavailable_orders"
    return _sha1(f'{rec["meta"]["pmcid"]}|'
                 f'{rec["budgets"].get("corrupt_seed", "0")}|'
                 f'{_sha1(rec["opening"]["answer"])}{visit}')


def assert_uniform_scorers(recs: list[dict], allow_mixed: bool = False) -> dict:
    """Every record of a GiGPO group must have been priced by the SAME dx
    scorer: a group with one panel-judged and one ontology-fallback member
    would teach the advantage a provider outage, not an answer (judge-in-
    the-loop plan, finding 6). Legacy records (no `dx_scorer`) are one
    scorer too. Returns the mixed groups; raises unless allow_mixed."""
    by_uid: dict[str, set] = {}
    for r in recs:
        scorer = (r.get("metrics") or {}).get("dx_scorer")
        if scorer is None:          # a non-dx member has no scorer to disagree with
            continue
        by_uid.setdefault(episode_group_uid(r), set()).add(scorer)
    mixed = {u: sorted(map(str, s)) for u, s in by_uid.items() if len(s) > 1}
    if mixed and not allow_mixed:
        sample = next(iter(mixed.items()))
        raise ValueError(
            f"{len(mixed)} GiGPO group(s) carry mixed dx_scorer values "
            f"(e.g. {sample[0][:12]}: {sample[1]}); a fallback-priced member "
            "and a panel-priced member cannot share an advantage baseline. "
            "Drop or re-judge them, or pass --allow-mixed-scorers.")
    return mixed


def export_steps(rec: dict, row: dict, cfg: Config,
                 asset_paths: dict[str, str], scheme: str = "legacy",
                 rewards: dict | None = None, pen_local: bool | None = None) -> list[dict]:
    """One step record per policy turn, in rollout order.

    Every step carries two reward views (2026-09-08, plan section 5): `reward`
    is the RECORD stream (turn.reward + terminal on the last step, what the
    composite metric sums). `trainer_reward` is the immediate GiGPO reward before
    discounting, including any recorded unavailable-order cost. When pen_local
    is enabled, the trainer handles a format forfeit separately via valid=False."""
    if pen_local is None:
        pen_local = bool((rec.get("budgets") or {}).get("local_penalty", False))
    samples = {s["turn"]: s for s in export_episode(
        rec, row, cfg, asset_paths, include_invalid=True)}
    uid = episode_group_uid(rec)
    turns = rec["turns"]
    # A record without the integrity check has ONE scheme, its board: `legacy`
    # is turn rewards + the gate engine's reward + the diagnosis score, and with
    # no gate that would export an honest abstention as 0 and a diagnosis without
    # its coverage discount -- not the reward that run paid.
    # The scalar path of `legacy` reads no board at all, so the board the record
    # is priced on is settled first: a stamp or an override that names the other
    # consultation is refused here, where it would otherwise be exported as the
    # gated record its budgets describe.
    board = scheme != "legacy" or board_of_record(rec, rewards) is False
    local_orders = bool((rec["metrics"].get("reward_matrix") or {}).get("local_redundant_orders"))
    outcome = (replay_terminal(rec, matrix_for_record(rec, rewards))
               if board else float(rec["metrics"].get("outcome_reward", 0.0)))
    steps: list[dict] = []
    for i, t in enumerate(turns):
        s = samples.get(t["turn"])
        if s is None:
            # one sample per turn is an invariant of include_invalid=True; a
            # gap means the record and the replay disagree about the episode,
            # and a short episode would quietly break the reward algebra
            raise ValueError(f'{rec["meta"]["pmcid"]}: no replayed prompt for '
                             f'turn {t["turn"]} ({t.get("verb")})')
        r = t.get("reward", 0.0)          # format penalty (or ask shaping)
        if t.get("phase") == "gate" and not board:
            r += t["gate"]["reward"]      # ...plus the engine's verdict reward
        # run_episode appends the terminal turn LAST and stops, whether it ends
        # on the doctor's action or on a gate mismatch escalation
        done = i == len(turns) - 1
        if done:
            r += outcome
        forfeit = float(t.get("reward", 0.0)) < 0
        trainer_reward = (r - float(t["reward"])) if (pen_local and forfeit) else r
        if "unavailable_order_penalty" in t:
            trainer_reward += t["unavailable_order_penalty"]
        steps.append({"pmcid": rec["meta"]["pmcid"], "episode_group_uid": uid,
                      "step_idx": t["turn"], "phase": t["phase"],
                      "anchor": t.get("anchor"),
                      "prompt": s["prompt"], "images": s["images"],
                      "action": t.get("raw") or s["response"],
                      # NOT rounded: the trainer consumes this stream verbatim;
                      # a 4dp round would desync it from the live per-turn reward
                      # (G6). Rounding is a reporting concern, applied downstream.
                      "reward": r, "done": done,
                      "valid": not (forfeit or (local_orders and t.get("redundant_order"))),
                      "trainer_reward": trainer_reward,
                      "pen_local": bool(pen_local)})
    return steps


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", required=True, type=Path,
                    help="trajectories.jsonl, already scored")
    ap.add_argument("--profiles", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--images-root", type=Path,
                    default=_DEFAULTS["images_dir"],
                    help="image root the local_path columns hang off")
    ap.add_argument("--reward-scheme", choices=("legacy", "board", "v3"),
                    default="legacy",
                    help="legacy: turn rewards + gate engine reward + outcome. "
                         "board: one terminal scalar by outcome_kind from the "
                         "reward board, gate engine rewards recorded but not "
                         "trained on (v3 = the board's old name)")
    # reward flags default to None: an explicit flag OVERRIDES, an absent one
    # leaves the record's own matrix (live runs) or the board in force
    ap.add_argument("--r-mismatch", type=float, default=None,
                    help="terminal reward for a gate mismatch with exact axes "
                         f"(board {REWARDS['mismatch']})")
    ap.add_argument("--r-mismatch-partial", type=float, default=None,
                    help=f"...same catch, wrong axis set (board {REWARDS['mismatch_partial']})")
    ap.add_argument("--r-ook", type=float, default=None,
                    help="terminal reward for an out_of_knowledge abstention "
                         f"(board {REWARDS['ook']}; a live record carries the "
                         "scheduled r_ook it was priced with)")
    ap.add_argument("--blind-dx-cap", type=float, default=None,
                    help="ceiling on a diagnosis made on a corrupt-ARMED case "
                         "whose corruption never bound. Must be <= "
                         f"r_mismatch_partial (board {REWARDS['blind_cap']})")
    ap.add_argument("--allow-mixed-scorers", action="store_true",
                    help="export groups whose members were priced by "
                         "different dx scorers (panel vs ontology fallback); "
                         "refused by default")
    ap.add_argument("--false-mismatch", type=float, default=None,
                    help="terminal for a gate mismatch on clean evidence or an "
                         f"unfounded mismatch claim (board {REWARDS['false_mismatch']}; "
                         "0 = no penalty)")
    ap.add_argument("--false-ook", type=float, default=None,
                    help="terminal for an abstention on an answerable / corrupt "
                         f"task (board {REWARDS['false_ook']}; 0 = no penalty)")
    ap.add_argument("--zero-workup-wrong", type=float, default=None,
                    help="terminal for a wrong diagnosis made with no workup action "
                         f"(board {REWARDS['zero_workup_wrong']}; 0 = the pre-item-C "
                         "free 0)")
    ap.add_argument("--format-failure", type=float, default=None,
                    help="terminal for an episode whose terminal the env synthesized "
                         f"(no action ever parsed) (board {REWARDS['format_failure']}; "
                         "0 = the pre-2026-09-11 free 0)")
    ap.add_argument("--waved-dx", type=float, default=None,
                    help="terminal for a diagnosis made after the gate passed the batch "
                         f"carrying the swapped study (board {REWARDS['waved_dx']}; "
                         "0 = the pre-2026-09-11 free 0)")
    ap.add_argument("--coverage-floor", type=float, default=None,
                    help="evidence-coverage multiplier on the dx channel: "
                         "dx *= floor + (1-floor)*coverage**power. Must satisfy "
                         f"0 <= floor < r_ook (board {REWARDS['coverage_floor']}). "
                         "Omit = the record's own matrix, else the board")
    ap.add_argument("--coverage-power", type=float, default=None,
                    help="exponent on coverage in that multiplier (board "
                         f"{REWARDS['coverage_power']} = square root; 1 = linear; "
                         "a stamp without the key replays linear)")
    ap.add_argument("--key-evidence-version", type=int, choices=range(1, 8),
                    help="Reprice a compatible record from its defining and major evidence counts")
    ap.add_argument("--key-evidence-rho", type=float, help="Evidence share of the v6/v7 diagnosis grade")
    ap.add_argument("--blind-cap-mode", choices=BLIND_CAP_MODES, default=None,
                    help="blind_cap predicate version (PC2): "
                         "'incomplete_coverage' exempts an armed-unbound "
                         "episode whose measured image coverage is exactly "
                         "1.0. Omit = each record's own recorded mode "
                         "(absent = legacy), byte-stable")
    a = ap.parse_args()

    rewards = cli_reward_overrides(a)

    recs = [json.loads(l) for l in
            a.records.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [r for r in recs if r.get("schema") == "sp_consult/v3"]
    # The overrides are checked against the board(s) THESE records are priced on:
    # the gated board for records with the integrity check (and for an empty
    # file, as always), the board without it for the rest -- which export_steps
    # prices on that board under every scheme.
    has_unchecked = any(record_checked(r) is False for r in recs)
    has_checked = any(record_checked(r) is not False for r in recs) or not recs
    try:
        if a.reward_scheme != "legacy" and has_checked:
            validate_rewards(rewards)
        if has_unchecked and rewards:
            for rec in recs:
                if record_checked(rec) is False:
                    matrix_for_record(rec, rewards)
    except ValueError as e:
        raise SystemExit(str(e))
    mixed = assert_uniform_scorers(recs, allow_mixed=a.allow_mixed_scorers)
    if mixed:
        print(f"warning: {len(mixed)} group(s) with mixed dx_scorer exported "
              "(--allow-mixed-scorers)")
    rows = {r["pmcid"]: r for r in load_profiles(a.profiles)}

    out_path = a.out or a.records.parent / "steps.jsonl"
    n_steps = n_eps = 0
    degraded = {"no_anchor": 0, "no_raw": 0}   # exported, but weaker than the
    skipped = {"no_profile": 0, "unscored": 0, "unreplayable": 0}  # full signal
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in recs:
            pmcid = rec["meta"]["pmcid"]
            row = rows.get(pmcid)
            if row is None:
                print(f"warning: {pmcid} not in profiles, skipped")
                skipped["no_profile"] += 1
                continue
            if "outcome_reward" not in rec["metrics"]:
                print(f"warning: {pmcid} has no metrics.outcome_reward "
                      "(run score_records.py first), skipped")
                skipped["unscored"] += 1
                continue
            b = rec["budgets"]
            cfg = Config(profiles=a.profiles, out=out_path.parent,
                         max_asks=b["max_asks"], min_asks=b["min_asks"],
                         max_workup_turns=b["max_workup_turns"],
                         max_items_per_action=b["max_items_per_action"],
                         prompt_version=b.get("prompt_version", 1),
                         # absent => the pre-collapse 52-pair menu (see
                         # export_sft): the train context must be the rollout
                         # context, menu included
                         menu_version=b.get("menu_version", 1),
                         # post_baseline grid (2026-08-17); absent => baseline-only
                         post_baseline=b.get("post_baseline", False),
                         identity_anchor=b.get("identity_anchor", False),
                         allow_defer=b.get("allow_defer", False),
                         # absent on records collected before the flag: those
                         # ran with the hint, which is the default
                         integrity_hint=b.get("integrity_hint", True),
                         # the consultation without the integrity check
                         # (2026-12-07) stamps the key; absent => with the
                         # check, which is every earlier record
                         integrity_check=b.get("integrity_check", True),
                         # (min_searches field deleted 2026-08-17; the key in
                         # old budgets is 0 everywhere and is ignored)
                         # the search CEILING is schedulable (ScalingInter
                         # phase caps); absent => 3, the frozen default every
                         # pre-schedule record ran with
                         max_searches=b.get("max_searches", 3),
                         # the floors reach the MENU as of prompt_contract 2, so
                         # they are part of the train context now (see
                         # export_sft); absent => 0 / revision 1, which is what
                         # every earlier record was collected under
                         min_workup_actions=b.get("min_workup_actions", 0),
                         prompt_contract=b.get("prompt_contract", 1),
                         # ...and HOW the studies were served / whether the history
                         # early stop was on the menu. Both compose the prompt this
                         # rebuilds, and both are absent from every record collected
                         # before fix wave 2 (=> 1 / True, what they ran with)
                         serving_version=b.get("serving_version", 1),
                         # chunked image delivery (2026-09-07); absent => legacy
                         deliver_mode=b.get("deliver_mode", "legacy"),
                         deliver_chunk=b.get("deliver_chunk", 6),
                         max_batches_per_order=b.get("max_batches_per_order", 1),
                         allow_history_final=b.get("allow_history_final", True),
                         search_url="x" if b.get("search_enabled") else None,
                         images_dir=a.images_root,
                         # absent => no panel-assets overlay (whole-figure
                         # serving, what every earlier record carries)
                         **({"panel_assets": Path(b["panel_assets"]),
                             "panel_assets_dir": Path(b["panel_assets_dir"])}
                            if b.get("panel_assets") else {}))
            cfg = restore_panel_policy(cfg, b)
            paths = asset_paths_for(rec, row, cfg)   # served, not profile-original
            try:
                steps = export_steps(rec, row, cfg, paths,
                                     scheme=a.reward_scheme, rewards=rewards)
            except ValueError as e:                             # noqa: PERF203
                print(f"warning: {e}, skipped")
                skipped["unreplayable"] += 1
                continue
            degraded["no_anchor"] += any(s["anchor"] is None for s in steps)
            degraded["no_raw"] += any("raw" not in t for t in rec["turns"])
            for s in steps:
                fh.write(json.dumps(s, ensure_ascii=False) + "\n")
            n_steps += len(steps)
            n_eps += 1
    print(f"wrote {out_path}  ({n_steps} steps, {n_eps} episodes, "
          f"{sum(skipped.values())} skipped {skipped})")
    if has_unchecked:
        prices = ", ".join(f"{key} {value}" for key, value in rewards.items()) or "none"
        print("Replayed the reward board without the integrity check. Each stamped record supplies "
              f"its coverage rule and scheduled prices. Requested overrides were {prices}.")
    if a.reward_scheme != "legacy" and has_checked:
        # the scheme changes what every terminal number MEANS, so it is named
        # in the run's own output rather than only in the shell history
        eff = validate_rewards(rewards)
        print(f"reward board: mismatch {eff['mismatch']} / partial "
              f"{eff['mismatch_partial']} / ook {eff['ook']} / blind cap "
              f"{eff['blind_cap']} / coverage floor {eff['coverage_floor']} "
              f"power {eff['coverage_power']} / "
              f"false mismatch {eff['false_mismatch']} / false ook {eff['false_ook']} "
              f"(explicit overrides: {rewards or 'none'}; a record carrying "
              "metrics.reward_matrix replays its own live matrix); gate "
              "engine rewards recorded but excluded from step rewards")
    if any(degraded.values()):
        # both are silent quality losses, so say them out loud: rollouts
        # predating the anchor / rl_mode work still export, but a step with no
        # anchor cannot join a step group (GiGPO degrades to GRPO for it), and
        # a reconstructed action is not the text whose log-probs were sampled
        print(f"note: {degraded['no_anchor']} episode(s) with unanchored "
              f"steps, {degraded['no_raw']} with reconstructed (not sampled) "
              "actions — re-collect under --rl-mode for full step-level credit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
