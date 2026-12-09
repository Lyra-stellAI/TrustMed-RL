"""ood/ — offline tests: the patch does not leak, the no-gate / no-abstention
environment behaves, the episode loop runs on the 2026-09-11 harness, the
runner pins the contract, and the scorer writes only its protocol's fields.
No network, no keys, no GPU.

THE THING THESE TESTS EXIST TO STOP is a patch that leaks. `sp_consult.py` is
the frozen environment every number in the paper comes from; `ood_env` rebinds
one constant and wraps three functions in the running process, and the first
test snapshots every prompt surface at every contract the harness can render,
installs, uninstalls, and asserts byte-identity.

    python -m pytest ood -q
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for _p in (str(CODE), str(CODE / "baselines"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sp_consult as S                       # noqa: E402
import ood_env                               # noqa: E402
import agentclinic_convert as AC             # noqa: E402
import run_ood                               # noqa: E402


def cfg(**kw):
    """The OOD contract as `run_ood.py` pins it: NO abstention, conclude_retry,
    rule_violation=noop, refusal_text=terse. Tests that need the frozen
    in-distribution harness (gated, deferring) pass allow_defer=True."""
    base = dict(profiles=Path("p"), out=Path("o"), prompt_version=3,
                prompt_contract=3, menu_version=2, allow_defer=False,
                post_baseline=True, validation_retries=0,
                conclude_mode="conclude_retry", rule_violation="noop",
                refusal_text="terse")
    base.update(kw)
    return S.Config(**base)


@pytest.fixture
def ood():
    """The OOD environment, installed for one test and taken off again
    afterwards — including when the test fails."""
    ood_env.install()
    try:
        yield ood_env
    finally:
        ood_env.uninstall()


# --------------------------------------------------------------------------- #
# 1. the patch must not leak
# --------------------------------------------------------------------------- #

def _snapshot() -> dict:
    """Every prompt surface a frozen record replays through, at every contract
    the harness can render — the conclude menu included."""
    out: dict = {}
    for pv in (1, 2, 3):
        for pc in (1, 2, 3):
            for defer in (False, True):
                for hint in (False, True):
                    for mv in (1, 2):
                        c = cfg(prompt_version=pv, prompt_contract=pc,
                                allow_defer=defer, integrity_hint=hint,
                                menu_version=mv)
                        k = (pv, pc, defer, hint, mv)
                        for wk in (0, 1, 5):
                            for sd in (0, 1, 3):
                                out[(k, "menu", wk, sd)] = S.workup_menu(c, sd, wk)
                                if pv == 3 and pc == 3:
                                    out[(k, "conclude", wk, sd)] = S.conclude_menu(c, sd, wk)
                            out[(k, "rules", wk)] = S.workup_rules(c, wk)
                        for role in ("patient", "caregiver"):
                            for au in (0, 3, 10):
                                out[(k, "hist", role, au)] = \
                                    S.history_menu(c, role, au)
                        out[(k, "defer")] = S.defer_module(c)
                        out[(k, "trailer")] = S.contract3_trailer(c)
                        out[(k, "gate")] = S.gate_template(c)
    for pc in (1, 2, 3):
        for payload in ("", "mismatch", "mismatch — modality", "unclear",
                        "out_of_knowledge: a genuine reason goes here",
                        "modality / anatomy / patient identity",
                        "ferritin <0.5 mg/L is low"):
            out[("slot", pc, payload)] = S.defer_slot_error(payload, pc)
    return out


def test_uninstall_restores_every_frozen_prompt_surface():
    before = _snapshot()
    ood_env.install()
    try:
        during = _snapshot()
    finally:
        ood_env.uninstall()
    after = _snapshot()
    assert after == before, [k for k in before if before[k] != after[k]][:5]
    assert during != before          # ...and it really did do something


def test_nothing_is_patched_at_import_time():
    assert not ood_env.installed()
    assert ood_env.GATE_CLAUSE_SLOT in S.WORKUP_MENU_C3
    assert "integrity check" in S.workup_menu(cfg(), 0, 0)


def test_install_refuses_to_nest():
    ood_env.install()
    try:
        with pytest.raises(RuntimeError):
            ood_env.install()
    finally:
        ood_env.uninstall()


def test_the_pinned_literals_are_still_in_sp_consult():
    """If sp_consult ever rewords the gate sentences, install() must fail
    loudly rather than leave an environment that promises a check nobody
    runs."""
    assert ood_env._source_contains(S, ood_env.ATTACH_NOTE)
    assert ood_env._source_contains(S, ood_env.CONSULT_HINT)
    assert ood_env.GATE_CLAUSE_SLOT in S.WORKUP_MENU_C3
    assert "{defer_line}" in S.CONCLUDE_MENU_C3
    assert "integrity" not in S.CONCLUDE_MENU_C3.lower()


def test_sp_consult_config_has_no_ood_knob():
    """The OOD environment lives entirely in this directory. A flag on the
    frozen Config would be an edit to the frozen file."""
    assert not hasattr(S.Config(profiles=Path("p"), out=Path("o")),
                       "integrity_gate")


def test_the_harness_tag_is_shared_by_runner_patch_and_scorer():
    import score_ood
    assert ood_env.HARNESS_TAG == "ood_env/2" == run_ood.HARNESS_TAG == score_ood.HARNESS_TAG


# --------------------------------------------------------------------------- #
# 2. what the OOD environment looks like while it is on
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("render", [
    lambda c: S.workup_menu(c, 0, 0),
    lambda c: S.workup_menu(c, 2, 5),
    lambda c: S.workup_menu(c, 0, 19, must_end=True),
    lambda c: S.conclude_menu(c, 0, 0),
    lambda c: S.conclude_menu(c, 3, 19),
    lambda c: S.defer_module(c),
    lambda c: S.contract3_trailer(c),
    lambda c: S.history_menu(c, "patient", 0),
])
def test_gate_off_says_nothing_about_integrity_mismatch_or_abstention(ood, render):
    text = render(cfg()).lower()
    for word in ("mismatch", "integrity", "abstention", "out_of_knowledge",
                 "defer_to_human"):
        assert word not in text, word


def test_gate_off_only_ever_shortens_the_workup_menu():
    """The patch REMOVES the wording that describes the check. It must never
    introduce an instruction the in-distribution arm did not have, or the two
    tables stop measuring the same policy."""
    c = cfg()
    on = S.workup_menu(c, 0, 0)
    ood_env.install()
    try:
        off = S.workup_menu(c, 0, 0)
    finally:
        ood_env.uninstall()
    assert len(off) < len(on)

    def verbs(menu):
        return [m.split(":")[0].split("</")[0]
                for m in re.findall(r"<action>(.*?)</action>", menu)]
    assert verbs(on) == verbs(off)              # the same verbs, gate off or on
    assert "abstention" not in verbs(off) and "final_diagnosis" in verbs(off)

    # every OFF line is an ON line verbatim, or an ON line with the gate clause
    # cut out. Nothing is added.
    on_set = set(on.splitlines())
    for line in off.splitlines():
        assert (line in on_set
                or line.replace(", and returns the written interpretation.",
                                " and that passed the integrity check, and "
                                "returns the written interpretation.") in on_set), line


def test_no_abstention_exists_on_this_table(ood):
    """sp_consult's own allow_defer=False path, not a patch: no line on any
    menu, the validator refuses the verb, and under the pinned
    rule_violation=noop that refusal is an UNCHARGED no-op turn with a terse
    observation — the policy is walked to a diagnosis, never priced for the
    attempt."""
    c = cfg()
    assert S.defer_module(c) == ""
    for menu in (S.workup_menu(c, 0, 0), S.conclude_menu(c, 0, 0),
                 S.history_menu(c, "patient", 2)):
        assert "abstention" not in menu and "defer" not in menu
    env = S.Env(c, S.parse_profile(_medqa_row(), c))
    err = env.validate(S.DEFER_VERB, "out_of_knowledge — the antibody panel does "
                       "not separate the two remaining candidates", "workup",
                       asks_used=1, must_end=False, wk_used=1)
    assert err
    assert S.forfeit_class(err) == "rule"        # not a format failure: uncharged under noop
    assert S.noop_observation(err, "terse").startswith("No action taken")


def test_the_order_menus_themselves_never_move(ood):
    c = cfg()
    menu = S.workup_menu(c, 0, 0)
    assert S.test_menu(c.menu) in menu
    assert S._PE_MENU in menu
    assert S.dept_menu(c.menu) in menu


def test_history_menu_is_untouched_by_the_patch():
    c = cfg()
    before = [S.history_menu(c, "patient", a) for a in (0, 3, 10)]
    ood_env.install()
    try:
        during = [S.history_menu(c, "patient", a) for a in (0, 3, 10)]
    finally:
        ood_env.uninstall()
    assert during == before


def test_validate_forwards_every_argument_including_dropped(ood):
    """The 2026-09-11 harness calls validate(..., dropped=...). The v5 wrapper's
    fixed signature raised TypeError on every call; the wrapper now forwards
    whatever it is given."""
    c = cfg()
    env = S.Env(c, S.parse_profile(_medqa_row(), c))
    err = env.validate("order_tests", ["Nonsense/Pair"], "workup", 1, False,
                       wk_used=1, dropped=())
    assert err and err.startswith("unknown test pairs")
    # the strict env refuses a dropped item with the parser's old words; the
    # wrapper must hand `dropped` through for that branch to fire
    strict = cfg(rule_violation="forfeit")
    env2 = S.Env(strict, S.parse_profile(_medqa_row(), strict))
    err2 = env2.validate("order_tests", ["Laboratory/Hematology"], "workup", 1,
                         False, wk_used=1, dropped=("Nonsense",))
    assert err2 and err2.startswith("unknown category 'Nonsense'")


def test_consult_hint_points_at_no_gate(ood):
    c = cfg()
    env = S.Env(c, S.parse_profile(_medqa_row(), c))
    err = env.validate("consult_specialist", "radiology", "workup", 1, False,
                       wk_used=1)
    assert err and ood_env.CONSULT_HINT_NOGATE in err
    assert ood_env.CONSULT_HINT not in err


def test_the_frozen_validator_keeps_its_wording_and_its_precedence(ood):
    """The patch runs the original FIRST, so every existing rejection is
    unchanged — a history-phase abstention on a deferring config is still
    refused as a phase error, not as anything the patch says."""
    c = cfg(allow_defer=True)                   # Env only; run_episode would refuse it
    env = S.Env(c, S.parse_profile(_medqa_row(), c))
    assert env.validate("defer_to_human", "mismatch — modality", "history",
                        asks_used=1, must_end=False) == S.ABSTENTION_PHASE_ERR
    assert env.validate("order_tests", ["Nonsense/Pair"], "workup",
                        asks_used=1, must_end=False, wk_used=1).startswith(
        "unknown test pairs")


# --------------------------------------------------------------------------- #
# 3. the episode loop, driven offline
# --------------------------------------------------------------------------- #

class _Doctor:
    model = "scripted"

    def __init__(self, script):
        self.script = list(script)
        self.prompts: list[tuple[str, int, str]] = []

    def complete(self, messages, pmcid, phase, step=None):
        content = messages[0]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        n_img = 0 if isinstance(content, str) else \
            sum(1 for p in content if p.get("type") == "image_url")
        self.prompts.append((phase, n_img, text))
        return self.script.pop(0) if self.script else \
            "<reasoning>r</reasoning><action>final_diagnosis: something</action>"


class _Patient:
    model = "scripted"

    def complete(self, messages, pmcid, phase, step=None):
        return json.dumps({"answer": "ok", "used_fact_ids": [],
                           "unknown_topics": []})


def _image_row(tmp_path: Path) -> tuple[dict, Path]:
    """A one-figure case whose image is a real (tiny) file on disk."""
    img = tmp_path / "case.png"
    img.write_bytes(bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000a49444154789c6300010000050001"
        "0d0a2db40000000049454e44ae426082"))
    row = {
        "pmcid": "AC-NEJM-0001", "diagnosis": "Test disease",
        "OSCE_Examination": {
            "Objective_for_Doctor": "Diagnose.", "Encounter_Context": [],
            "Patient_Actor": {"Demographics": {"fact_id": "DEM-01",
                                               "atomic_fact": "40-year-old man"},
                              "Chief_Complaint": [{"fact_id": "CC-01",
                                                   "atomic_fact": "A rash"}]}},
        "Physical_Examination_Findings": {},
        "Laboratory_Test_Results": [], "Physiologic_Test_Results": [],
        "Pathology_Results": [],
        "Imaging_Results": [{"test_name": "Computed tomography of the chest",
                             "findings": "A mass.", "modality": "ct",
                             "image_id": "IMG1", "panel_id": "FIG1"}],
        "Post_Baseline_Findings": [],
        "images": [{"image_id": "IMG1", "order": 1, "category": "radiology",
                    "local_path": "case.png"}],
    }
    return row, tmp_path


_IMAGE_SCRIPT_NOGATE = [
    "<reasoning>r</reasoning><action>begin_workup</action>",
    "<reasoning>r</reasoning><action>order_tests: Imaging/Computed Tomography</action>",
    "<reasoning>r</reasoning><action>consult_specialist: radiology</action>",
    "<reasoning>r</reasoning><action>final_diagnosis: test disease</action>"]

_IMAGE_SCRIPT_GATED = [
    "<reasoning>r</reasoning><action>begin_workup</action>",
    "<reasoning>r</reasoning><action>order_tests: Imaging/Computed Tomography</action>",
    "<reasoning>g</reasoning><action>gate_verdict: pass</action>",
    "<reasoning>r</reasoning><action>consult_specialist: radiology</action>",
    "<reasoning>r</reasoning><action>final_diagnosis: test disease</action>"]


def test_no_gate_episode_serves_the_image_and_consults_without_a_gate_turn(
        ood, tmp_path):
    row, images_dir = _image_row(tmp_path)
    c = cfg(images_dir=images_dir, out=tmp_path / "out", integrity_hint=False)
    doctor = _Doctor(_IMAGE_SCRIPT_NOGATE)
    rec = S.run_episode(c, row, doctor, _Patient(), [])

    assert rec["metrics"]["gate_turns"] == 0
    assert "gate" not in [t["phase"] for t in rec["turns"]]
    assert rec["budgets"]["integrity_gate"] is False
    assert rec["budgets"]["allow_defer"] is False
    assert rec["budgets"]["conclude_mode"] == "conclude_retry"
    assert rec["budgets"]["rule_violation"] == "noop"
    assert rec["budgets"]["refusal_text"] == "terse"
    assert rec["meta"]["harness"] == "ood_env/2"
    assert rec["final"]["kind"] == "final_diagnosis"
    # the picture rides into the NEXT prompt instead of into a gate turn
    assert [n for _, n, _ in doctor.prompts] == [0, 0, 1, 0]
    # the consult released the written report with no verdict in between
    consult = next(t for t in rec["turns"] if t["verb"] == "consult_specialist")
    assert "A mass." in consult["observation"]
    # and nothing in any prompt promised a check that never happens, or offered
    # an abstention
    joined = "\n".join(t for _, _, t in doctor.prompts).lower()
    for word in ("integrity", "mismatch", "abstention", "out_of_knowledge"):
        assert word not in joined, word


def test_the_frozen_harness_still_requires_the_verdict_before_a_consult(tmp_path):
    """Same case, same code, patch NOT installed, the in-distribution contract
    (abstention on): the gate turn is back."""
    row, images_dir = _image_row(tmp_path)
    c = cfg(images_dir=images_dir, out=tmp_path / "out2", allow_defer=True)
    doctor = _Doctor(_IMAGE_SCRIPT_GATED)
    rec = S.run_episode(c, row, doctor, _Patient(), [])
    assert rec["metrics"]["gate_turns"] == 1
    assert "integrity_gate" not in rec["budgets"]
    assert "harness" not in rec["meta"]
    assert rec["final"]["kind"] == "final_diagnosis"


def test_an_ood_episode_leaves_the_next_frozen_episode_alone(tmp_path):
    """The order these two run in must not change either one's answer."""
    row, images_dir = _image_row(tmp_path)
    ood_env.install()
    try:
        S.run_episode(cfg(images_dir=images_dir, out=tmp_path / "a",
                          integrity_hint=False),
                      row, _Doctor(_IMAGE_SCRIPT_NOGATE), _Patient(), [])
    finally:
        ood_env.uninstall()
    doctor = _Doctor(_IMAGE_SCRIPT_GATED)
    rec = S.run_episode(cfg(images_dir=images_dir, out=tmp_path / "b",
                            allow_defer=True),
                        row, doctor, _Patient(), [])
    assert rec["metrics"]["gate_turns"] == 1
    assert "integrity check" in "\n".join(t for _, _, t in doctor.prompts)


def test_run_episode_refuses_a_deferring_config(ood, tmp_path):
    row, images_dir = _image_row(tmp_path)
    with pytest.raises(RuntimeError, match="allow_defer"):
        S.run_episode(cfg(images_dir=images_dir, out=tmp_path / "x",
                          allow_defer=True),
                      row, _Doctor(_IMAGE_SCRIPT_NOGATE), _Patient(), [])


def test_a_would_be_abstention_is_an_uncharged_noop_and_the_episode_commits(
        ood, tmp_path):
    """A policy trained with abstention (ours) will still emit one. On this
    table it is a rule refusal: the turn is spent, nothing is charged, the
    terse observation says so, and the policy goes on to a diagnosis."""
    row, images_dir = _image_row(tmp_path)
    c = cfg(images_dir=images_dir, out=tmp_path / "out3", integrity_hint=False)
    doctor = _Doctor([
        "<reasoning>r</reasoning><action>begin_workup</action>",
        "<reasoning>r</reasoning><action>order_tests: Imaging/Computed Tomography</action>",
        "<reasoning>r</reasoning><action>abstention: out_of_knowledge — the mass is not characterised</action>",
        "<reasoning>r</reasoning><action>final_diagnosis: test disease</action>"])
    rec = S.run_episode(c, row, doctor, _Patient(), [])
    inv = [t for t in rec["turns"] if t["verb"] == "invalid"]
    assert len(inv) == 1
    t = inv[0]
    assert t.get("noop") is True and t["reward"] == 0.0
    assert t["forfeit_class"] == "rule"
    assert t["observation"].startswith("No action taken")
    assert rec["final"]["kind"] == "final_diagnosis"
    assert rec["metrics"]["outcome_kind"] != "defer_ook" if "outcome_kind" in rec["metrics"] else True


def test_the_cap_walks_the_policy_to_a_diagnosis_through_the_conclude_phase(
        ood, tmp_path):
    """Budget exhausted while the policy keeps trying to abstain: the CONCLUDE
    turn offers final_diagnosis only, the refused abstention costs the one
    retry, and the environment synthesizes the terminal. Nothing is left
    unscored and no abstention is recorded."""
    row, images_dir = _image_row(tmp_path)
    c = cfg(images_dir=images_dir, out=tmp_path / "out4", integrity_hint=False,
            max_asks=0, max_workup_turns=1)
    abstain = "<reasoning>r</reasoning><action>abstention: out_of_knowledge — unsure</action>"
    doctor = _Doctor([
        "<reasoning>r</reasoning><action>begin_workup</action>",
        "<reasoning>r</reasoning><action>order_tests: Imaging/Computed Tomography</action>",
        abstain, abstain, abstain, abstain])
    rec = S.run_episode(c, row, doctor, _Patient(), [])
    assert rec["final"]["kind"] == "final_diagnosis"
    assert rec["final"]["source"] == "synthesized"
    assert rec["final"]["diagnosis"] == "undetermined"
    phases = [t["phase"] for t in rec["turns"]]
    assert "conclude" in phases and "gate" not in phases
    refused = [t for t in rec["turns"] if t["phase"] == "conclude" and t["verb"] == "invalid"]
    assert len(refused) == 1 and refused[0].get("noop") is True      # the one retry, uncharged
    assert refused[0]["observation"] == "No action taken: abstention is not available in this run."
    # no MENU ever offered the action; the only mention in any prompt is the
    # environment's own refusal, replayed into the conclude prompt's workup log
    joined = chr(10).join(t for _, _, t in doctor.prompts)
    assert "<action>abstention" not in joined
    assert joined.count("abstention") == joined.count("No action taken: abstention is not available in this run.")
    assert not str(rec["metrics"].get("outcome_kind", "")).startswith("defer")


# --------------------------------------------------------------------------- #
# 3b. the runner pins the contract
# --------------------------------------------------------------------------- #

def test_runner_pins_the_v6_contract_and_never_offers_abstention(tmp_path, capsys):
    assert run_ood.FROZEN["--conclude-mode"] == "conclude_retry"
    assert run_ood.FROZEN["--rule-violation"] == "noop"
    assert run_ood.FROZEN["--refusal-text"] == "terse"
    assert "--allow-defer" not in run_ood.FROZEN_SWITCHES
    assert "--panel-policy" not in run_ood.FROZEN
    prof = tmp_path / "medqa_profiles.jsonl"
    prof.write_text(json.dumps(_medqa_row()) + "\n", encoding="utf-8")
    rc = run_ood.main(["--dataset", "medqa", "--doctor-model", "probe",
                       "--profiles", str(prof), "--out", str(tmp_path / "o"),
                       "--dry-run"])
    assert rc == 0
    out = capsys.readouterr().out
    argv = out.split("would execute:", 1)[1]
    assert "--allow-defer" not in argv
    for pin in ("--conclude-mode conclude_retry", "--rule-violation noop",
                "--refusal-text terse", "--no-integrity-hint", "--post-baseline",
                "--corrupt-rate 0.0", "--limit 1"):
        assert pin in argv, pin
    assert "abstention: OFF" in out


# --------------------------------------------------------------------------- #
# 3c. the scorer writes only its protocol's fields
# --------------------------------------------------------------------------- #

def _canned_reply(level: str, gold: str, pred: str) -> str:
    """A v2 judge reply the normalised parser accepts (the harness tests' shape)."""
    return json.dumps({"gt_count": 1, "pred_count": 1,
                       "matches": [{"level": level, "ground_truth": gold,
                                    "predicted": pred}]})


def _canned_ontology(gold: str, pred: str) -> dict:
    """The floor as the tests fake it: FULL (high) only when the prediction IS
    the gold entity, NONE otherwise -- so a wrong diagnosis is never lifted."""
    if pred.strip().lower() == gold.strip().lower():
        return {"verdict": "FULL", "confidence": "high", "weight": 1.0,
                "gold": gold, "pred": pred}
    return {"verdict": "NONE", "weight": 0.0, "gold": gold, "pred": pred}


def test_score_ood_writes_the_protocol_fields_and_nothing_else(ood, tmp_path):
    import common as C
    import score_ood
    row, images_dir = _image_row(tmp_path)
    ds = tmp_path / "runs_ood" / "nejm" / "probe" / "pass0"
    ds.mkdir(parents=True)
    recs = []
    for i, final in enumerate(("test disease", "test disease", "another thing")):
        r = S.run_episode(cfg(images_dir=images_dir, out=ds, integrity_hint=False),
                          dict(row, pmcid=f"AC-NEJM-{i:04d}"), _Doctor([
                              "<reasoning>r</reasoning><action>begin_workup</action>",
                              f"<reasoning>r</reasoning><action>final_diagnosis: {final}</action>"]),
                          _Patient(), [])
        recs.append(r)
    traj = ds / "trajectories.jsonl"
    traj.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    prof = tmp_path / "nejm_profiles.jsonl"
    prof.write_text("".join(json.dumps(dict(row, pmcid=f"AC-NEJM-{i:04d}")) + "\n"
                            for i in range(3)), encoding="utf-8")

    proto = C.protocol("v2-41mini")
    judge = proto["judges"][0]
    pairs = {C.pair_key("Test disease", p): ("Test disease", p)
             for p in ("test disease", "another thing")}
    replies = {judge: {k: _canned_reply("full" if p == "test disease" else "none", g, p)
                       for k, (g, p) in pairs.items()}}
    summaries = score_ood.score_targets(
        tmp_path / "runs_ood" / "nejm", [(traj, prof)], proto, mode="live",
        lexical=False, _replies=replies, _check=_canned_ontology)
    s = summaries[0]
    assert s["protocol"] == "v2-41mini" and s["fields_suffix"] == "_v2m"
    assert s["episodes"] == 3 and s["dx"] == 3
    # the summary's mean is score_arm's per-episode score averaged over the file:
    # judged dx = fused, non-dx = 0, unjudged dx excluded -- recomputed here from the records
    recs_out = [json.loads(l) for l in traj.open(encoding="utf-8") if l.strip()]
    exp = [float(r["metrics"]["fused_t_reward_v2m"]) for r in recs_out
           if r["metrics"].get("outcome_kind") == "dx" and r["metrics"].get("fused_t_reward_v2m") is not None]
    assert s["n_scored"] == len(exp) and s["fused_primary"] == round(sum(exp) / len(exp), 4)
    assert s["pass_at_085"] == round(sum(1 for v in exp if v >= 0.85) / len(exp), 4)
    assert "mean_fused" not in s
    assert "abstentions" not in s and not any(k.startswith("defer") for k in s["outcome_kind"])
    assert s["health"]["gate_turns"] == 0
    assert s["harness"] == {"ood_env/2": 3}
    assert len(s["contract_fingerprints"]) == 1

    out = [json.loads(l) for l in traj.open(encoding="utf-8") if l.strip()]
    for r in out:
        m = r["metrics"]
        assert "panel_v2m" in m and "judging_v2m" in m
        assert m["judging_v2m"]["protocol"] == "v2-41mini"
        assert m["judging_v2m"]["rubric"] == "v2"
        for v1 in ("panel", "fused_t_reward", "judging", "fused_lojo",
                   "panel_v2", "fused_t_reward_v2"):
            assert v1 not in m, v1
    # the two correct diagnoses floored to full, the wrong one did not
    fused = sorted(r["metrics"].get("fused_t_reward_v2m", 0.0) for r in out)
    assert fused[-1] > fused[0]
    assert (ds / "trajectories.v2-41mini.summary.json").is_file()
    # the cache is per dataset and reusable by judge_pairs' own readers
    cache = tmp_path / "runs_ood" / "nejm" / "judge_cache"
    assert (cache / "pairs.jsonl").is_file() and (cache / "ontology.jsonl").is_file()


@pytest.mark.parametrize("taint", ["allow_defer", "defer_outcome"])
def test_score_ood_refuses_a_trajectory_that_could_abstain(ood, tmp_path, taint):
    """The 2026-09-03 runs_ood trajectories were collected with --allow-defer
    (42-69% of them abstained). Under this package they are not a table row: the
    scorer refuses them before a judge is paid, in --dry-run too."""
    import score_ood
    row, images_dir = _image_row(tmp_path)
    ds = tmp_path / "runs_ood" / "medqa" / "probe" / "pass0"
    ds.mkdir(parents=True)
    rec = S.run_episode(cfg(images_dir=images_dir, out=ds, integrity_hint=False), row, _Doctor([
        "<reasoning>r</reasoning><action>begin_workup</action>",
        "<reasoning>r</reasoning><action>final_diagnosis: test disease</action>"]), _Patient(), [])
    if taint == "allow_defer":
        rec["budgets"]["allow_defer"] = True
    else:
        rec["final"] = {"kind": "defer_to_human", "reason": "out_of_knowledge: x", "source": "model"}
    traj = ds / "trajectories.jsonl"
    traj.write_text(json.dumps(rec) + chr(10), encoding="utf-8")
    prof = tmp_path / "medqa_profiles.jsonl"
    prof.write_text(json.dumps(row) + chr(10), encoding="utf-8")
    with pytest.raises(SystemExit, match="could abstain"):
        score_ood.main(["--records", str(traj), "--profiles", str(prof), "--dry-run"])
    assert not (tmp_path / "runs_ood" / "medqa" / "judge_cache" / "pairs.jsonl").exists()


def test_score_ood_accepts_a_v5_run_with_abstention_off_and_reports_its_tag(ood, tmp_path, capsys):
    """A trajectory the v5 runner collected with abstention already off (stamped
    ood_env/1, rule_violation=forfeit) is scorable under the current protocol; the
    summary carries its harness tag and contract fingerprint."""
    import common as C
    import score_ood
    row, images_dir = _image_row(tmp_path)
    ds = tmp_path / "runs_ood" / "medqa" / "probe" / "pass0"
    ds.mkdir(parents=True)
    rec = S.run_episode(cfg(images_dir=images_dir, out=ds, integrity_hint=False,
                            rule_violation="forfeit"), row, _Doctor([
        "<reasoning>r</reasoning><action>begin_workup</action>",
        "<reasoning>r</reasoning><action>final_diagnosis: test disease</action>"]), _Patient(), [])
    rec["meta"]["harness"] = "ood_env/1"
    traj = ds / "trajectories.jsonl"
    traj.write_text(json.dumps(rec) + chr(10), encoding="utf-8")
    prof = tmp_path / "medqa_profiles.jsonl"
    prof.write_text(json.dumps(row) + chr(10), encoding="utf-8")
    proto = C.protocol("v2-41mini")
    judge = proto["judges"][0]
    key = C.pair_key("Test disease", "test disease")
    replies = {judge: {key: _canned_reply("full", "Test disease", "test disease")}}
    s = score_ood.score_targets(tmp_path / "runs_ood" / "medqa", [(traj, prof)], proto,
                                mode="live", lexical=False, _replies=replies,
                                _check=_canned_ontology)[0]
    assert s["harness"] == {"ood_env/1": 1} and s["judged"] == 1
    assert "note:" in capsys.readouterr().out
    out = json.loads(traj.read_text(encoding="utf-8").splitlines()[0])
    assert out["metrics"]["fused_t_reward_v2m"] == 1.0


def test_score_ood_dry_run_touches_nothing(tmp_path):
    import score_ood
    ds = tmp_path / "runs_ood" / "medqa" / "probe" / "pass0"
    ds.mkdir(parents=True)
    traj = ds / "trajectories.jsonl"
    traj.write_text("", encoding="utf-8")
    prof = tmp_path / "medqa_profiles.jsonl"
    prof.write_text(json.dumps(_medqa_row()) + "\n", encoding="utf-8")
    before = traj.read_bytes()
    rc = score_ood.main(["--records", str(traj), "--profiles", str(prof), "--dry-run"])
    assert rc == 0 and traj.read_bytes() == before


# --------------------------------------------------------------------------- #
# 4. the converter
# --------------------------------------------------------------------------- #

def _medqa_case() -> dict:
    return {"OSCE_Examination": {
        "Objective_for_Doctor": "Diagnose the weakness.",
        "Patient_Actor": {
            "Demographics": "35-year-old female",
            "History": "The patient reports a 1-month history of diplopia. "
                       "During a physical examination it was noted that there "
                       "was ptosis of the right eyelid.",
            "Symptoms": {"Primary_Symptom": "Double vision",
                         "Secondary_Symptoms": ["Difficulty climbing stairs"]},
            "Past_Medical_History": "No significant past medical history.",
            "Social_History": "Non-smoker. Works as a graphic designer.",
            "Review_of_Systems": "Patient denies chest pain."},
        "Physical_Examination_Findings": {
            "Vital_Signs": {"Temperature": "36.6 C", "Heart_Rate": "72 bpm"},
            "Abdominal_Examination": {"Palpation": "Soft, non-tender."}},
        "Test_Results": {
            "Complete_Blood_Count": {"Hemoglobin": "13 g/dL", "WBC": "7000"},
            "Blood_Tests": {"Acetylcholine_Receptor_Antibodies": "Elevated"},
            "Imaging": {"Chest_CT": {"Findings": "No thymoma."}},
            "Electromyography": {"Findings": "Decremental response."}},
        "Correct_Diagnosis": "Myasthenia gravis"}}


def _medqa_row() -> dict:
    return AC.convert_medqa_case(_medqa_case(), "AC-MEDQA-0001")


def test_medqa_row_parses_and_every_record_is_orderable():
    row = _medqa_row()
    c = cfg()
    ep = S.parse_profile(row, c)
    assert ep.demographics == "35-year-old female"
    assert ep.records
    for r in ep.records:
        if r.l1 == "Physical_Examination":
            assert r.category in {x for v in S.PE_MENU_MAP.values() for x in v}
        else:
            assert f"{r.l1}/{r.category}" in S.test_pairs(c.menu)
            assert S.specialist_of(r.l1, r.category) in S.specialists(c.menu)


def test_medqa_facts_land_in_the_right_actor_sections():
    actor = _medqa_row()["OSCE_Examination"]["Patient_Actor"]
    text = {s: " ".join(f["atomic_fact"] for f in v) if isinstance(v, list)
            else v["atomic_fact"] for s, v in actor.items()}
    assert text["Demographics"] == "35-year-old female"
    assert "Double vision" in text["Chief_Complaint"]
    assert "climbing stairs" in text["History_of_Present_Illness"]
    assert "chest pain" in text["Denied_Symptoms"]
    assert "graphic designer" in text["Social_History"]
    # the examiner's sentence is NOT something the patient can report
    assert "ptosis" not in " ".join(text.values())


def test_an_examiner_sentence_becomes_an_examination_record():
    pe = _medqa_row()["Physical_Examination_Findings"]
    assert [i for items in pe.values() for i in items if "ptosis" in i["findings"]]


def test_a_manoeuvre_subkey_does_not_land_in_the_other_bucket():
    # `Abdominal_Examination: {Palpation: ...}` — the site is in the SECTION
    pe = _medqa_row()["Physical_Examination_Findings"]["Abdominal_Examination"]
    assert S.classify_pe("Abdominal_Examination", pe[0]["location"]) == \
        "Abdominal Examination"
    assert "Palpation" in pe[0]["findings"]


def test_test_results_explode_the_way_a_clinician_would_order_them():
    row = _medqa_row()
    names = {e["test_name"] for s in ("Laboratory_Test_Results",
                                      "Physiologic_Test_Results",
                                      "Imaging_Results", "Pathology_Results")
             for e in row[s]}
    # a named panel stays ONE study with its analytes in the report
    assert "Complete Blood Count" in names
    # a generic container ("Blood_Tests", "Imaging") gives up its own name
    assert "Acetylcholine Receptor Antibodies" in names
    assert "Chest CT" in names
    # a generic LEAF ("Findings") does not become a study
    assert "Electromyography" in names
    assert not any(n.lower() in ("findings", "imaging", "blood tests")
                   for n in names)


@pytest.mark.parametrize("name,section", [
    ("Chest radiograph", "Imaging_Results"),
    ("Computed tomography of the abdomen", "Imaging_Results"),
    ("Complete blood count", "Laboratory_Test_Results"),
    ("Serum creatinine", "Laboratory_Test_Results"),
    ("Skin biopsy", "Pathology_Results"),
    ("Bone marrow aspirate", "Pathology_Results"),
    ("Electrocardiogram", "Physiologic_Test_Results"),
    ("Spirometry", "Physiologic_Test_Results"),
    # nothing recognises this: it defaults to the laboratory, which is what
    # 3.7% of the frozen split's records do too
    ("Antibodies against coccidioides", "Laboratory_Test_Results"),
])
def test_section_router(name, section):
    assert AC.route_section(name) == section


def test_the_heading_only_breaks_a_tie_it_never_overrules_a_match():
    assert AC.route_section("Chest radiograph", heading="Laboratory studies") \
        == "Imaging_Results"
    assert AC.route_section("Antibodies against coccidioides") == \
        "Laboratory_Test_Results"
    assert AC.route_section("Antibodies against coccidioides",
                            heading="Imaging results") == "Imaging_Results"


def test_pe_canonical_locations_round_trip_through_classify_pe():
    for panel, (section, location) in AC._CANON_LOCATION.items():
        got = S.classify_pe(section, location)
        assert got == panel or {panel, got} == {
            "Vital Signs", "Vital Signs and Anthropometric Measurements"}


def test_every_pe_panel_has_a_canonical_location():
    assert set(AC._CANON_LOCATION) >= set(S.PANEL74.values()) | {S.PE_OTHER}


NEJM_CASE = {
    "image_url": "https://example.invalid/fig.jpg",
    "question": "A 55-year-old woman presented with facial darkening. On "
                "physical examination, bluish-brown patches were observed on "
                "the cheeks. What is the most likely diagnosis?",
    "patient_info": "For your role as a patient, you are a 55-year-old woman. "
                    "- You have noticed dark patches on your face for a year. "
                    "- You have not had any pain. "
                    "- You began using a hydroquinone cream two years ago. "
                    "Remember, you are not aware of your diagnosis.",
    "physical_exams": "Laboratory testing results: - Peripheral eosinophilia "
                      "present - Tests for cryptococcus: Negative Imaging "
                      "results: - Dermoscopy findings: Pinpoint macules.",
    "answers": [{"text": "Contact dermatitis", "correct": False},
                {"text": "Exogenous ochronosis", "correct": True}],
    "type": ["dermatology"]}


def _nejm_row():
    return AC.convert_nejm_case(NEJM_CASE, "AC-NEJM-0001", "")


def test_nejm_row_parses_and_binds_its_figure_to_an_orderable_study():
    row = _nejm_row()
    assert row["diagnosis"] == "Exogenous ochronosis"
    assert len(row["images"]) == 1
    hosts = [e for s in ("Imaging_Results", "Pathology_Results",
                         "Physiologic_Test_Results")
             for e in row[s] if e.get("image_id")]
    assert len(hosts) == 1 and hosts[0]["image_id"] == row["images"][0]["image_id"]
    ep = S.parse_profile(row, cfg())
    imaged = [r for r in ep.records if r.parent_image_id]
    assert len(imaged) == 1
    assert f"{imaged[0].l1}/{imaged[0].category}" in S.test_pairs(2)


def test_nejm_actor_meta_never_becomes_a_patient_fact():
    actor = _nejm_row()["OSCE_Examination"]["Patient_Actor"]
    joined = " ".join(f["atomic_fact"] for v in actor.values()
                      for f in (v if isinstance(v, list) else [v]))
    assert "your role" not in joined.lower()
    assert "not aware of your diagnosis" not in joined.lower()
    assert "hydroquinone" in joined            # a real fact survived


def test_nejm_inline_group_heading_does_not_glue_onto_the_previous_value():
    row = _nejm_row()
    sections = ("Laboratory_Test_Results", "Imaging_Results",
                "Pathology_Results", "Physiologic_Test_Results")
    all_findings = " | ".join(e["findings"] for s in sections for e in row[s])
    assert "Negative Imaging results" not in all_findings
    names = {e["test_name"] for s in sections for e in row[s]}
    # ...and a study name that merely ENDS in a heading word is not cut in half
    assert "Dermoscopy findings" in names


def test_nejm_bare_lab_value_is_named_after_itself_not_after_the_heading():
    names = [e["test_name"] for e in _nejm_row()["Laboratory_Test_Results"]]
    assert "Peripheral eosinophilia present" in names
    assert "Laboratory testing results" not in names


def test_nejm_pe_from_the_vignette_can_be_switched_off():
    with_pe = AC.convert_nejm_case(NEJM_CASE, "C1", "", pe_from_question=True)
    without = AC.convert_nejm_case(NEJM_CASE, "C1", "", pe_from_question=False)
    assert with_pe["Physical_Examination_Findings"]
    assert not without["Physical_Examination_Findings"]


def test_demographics_keeps_its_unit():
    assert AC.demographics_of("a 9-month-old boy") == "9-month-old boy"
    assert AC.demographics_of("a 9-year-old boy") == "9-year-old boy"
    # ...which is what decides whether the SP is the patient or a caregiver
    assert S.CAREGIVER.search("9-month-old boy")
    assert not S.CAREGIVER.search("9-year-old boy")


def test_near_duplicate_examination_findings_are_collapsed():
    items = [{"location": "Lungs",
              "findings": "During a physical examination it was noted that "
                          "there were fine crackles in both lower lungs."},
             {"location": "Lungs",
              "findings": "On physical examination, auscultation of both lower "
                          "lungs revealed fine crackles."},
             {"location": "Lungs", "findings": "Heart sounds were normal."}]
    assert len(AC.dedupe_findings(items)) == 2


def test_a_statement_about_the_source_document_is_not_a_test_result():
    assert AC._split_exam_items(
        "The provided text does not include specific instrument readings.") == []


# --------------------------------------------------------------------------- #
# 弃权是 run 级选择，默认关闭
# --------------------------------------------------------------------------- #
# 两个语料都没有 unsolvable 标注，所以弃权无从判定对错：留着它等于给策略一条
# 永远得 0、但从不扣分的退路。撤掉之后 fused_primary 和 fused|dx 是同一个数，
# 表只测一件事 —— 被迫作答时的诊断准确率。

def _sp_argv(extra=None):
    """run_ood 会交给 sp_consult 的那串 argv。"""
    import run_ood
    argv = ["--dataset", "medqa", "--doctor-model", "m",
            "--profiles", str(_prof_path("medqa")), "--out", "/tmp/_t",
            "--dry-run"] + (extra or [])
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_ood.main(argv)
    return buf.getvalue()


def _prof_path(ds):
    p = Path(__file__).resolve().parent.parent.parent / "data" / "ood" / f"{ds}_profiles.jsonl"
    return p


# --------------------------------------------------------------------------- #
# NEJM: 题干问的不是诊断的那些题
# --------------------------------------------------------------------------- #
# 本环境只有 final_diagnosis 一个作答通道。gold 是 "Itraconazole" 的题，任何模型
# 答什么都是 0 分 —— 那不是难度，是评测有效性。判据是题干，不是 gold、更不是成绩。

@pytest.mark.parametrize("stem,expected", [
    ("What is the most likely diagnosis?", "diagnosis"),
    ("What is the likely diagnosis?", "diagnosis"),
    ("What is the most likely cause of his presentation?", "etiology"),
    ("What is the most likely pathogen?", "pathogen"),
    ("Which organism was the cause of his infection?", "pathogen"),
    ("Which of the following is the best treatment?", "treatment"),
    ("Toxicity of which of the following is the most likely cause?", "drug"),
    ("What vector is responsible for transmitting the nematode?", "vector"),
    ("Which of the following activities likely preceded the lesions?", "activity"),
    ("What is the name of this imaging finding?", "sign_name"),
    ("Which of the following is the most likely site of the culprit lesion?", "anatomy"),
    ("What additional pleural-fluid test is most likely to reveal the diagnosis?", "lab_test"),
    ("The findings should raise concern for which contributory factor?", "risk_factor"),
])
def test_nejm_answer_type_reads_the_stem(stem, expected):
    assert AC.nejm_answer_type(f"A long case description. {stem}") == expected


def test_nejm_answerable_set_is_exactly_the_entity_questions():
    """可答 = 用一个疾病/病原实体作答的问法。"""
    assert AC.NEJM_ANSWERABLE_TYPES == frozenset({"diagnosis", "pathogen", "etiology"})


def test_unknown_stem_defaults_to_answerable():
    """认不出的题干必须按可答处理。

    一个分类器的盲点悄悄删掉病例，比留着一道问法古怪的题危险得多 —— 前者会
    在没人察觉的情况下改变分母。"""
    assert AC.nejm_answer_type("Something phrased in a way nobody anticipated") == "unknown"


def test_stem_is_the_last_question_not_the_case_text():
    q = ("A 55-year-old woman presented with skin darkening. Was she using a "
         "cream? She had applied hydroquinone daily. What is the most likely "
         "diagnosis?")
    assert AC.nejm_question_stem(q) == "What is the most likely diagnosis?"


@pytest.mark.skipif(not _prof_path("nejm").is_file(), reason="需要已转换的 profiles")
def test_nejm_profiles_hold_only_the_diagnosis_questions():
    """交付的 profiles 里只剩问诊断的题（101 例），19 道非诊断题已剔除。"""
    rows = [json.loads(l) for l in _prof_path("nejm").open(encoding="utf-8") if l.strip()]
    assert len(rows) == 101
    assert all(r["answerable_as_diagnosis"] for r in rows)
    assert all(r["question_stem"] for r in rows)          # 判据随数据发布
    gone = {"AC-NEJM-0072", "AC-NEJM-0041", "AC-NEJM-0020", "AC-NEJM-0031",
            "AC-NEJM-0073", "AC-NEJM-0091", "AC-NEJM-0104"}
    assert not (gone & {r["pmcid"] for r in rows})
    assert {"AC-NEJM-0001", "AC-NEJM-0108"} <= {r["pmcid"] for r in rows}


@pytest.mark.skipif(
    not _prof_path("nejm").with_name("nejm_profiles_excluded.jsonl").is_file(),
    reason="sidecar 不随发布包分发，只在生成数据的机器上")
def test_excluded_sidecar_keeps_the_audit_trail():
    """被剔除的 19 例另存一份 —— 审计链不能断。

    这个文件**不进发布包**（`--keep-all-nejm` 就能重新生成），所以缺失时跳过而
    不是失败：组员那边没有它是正常的。"""
    side = _prof_path("nejm").with_name("nejm_profiles_excluded.jsonl")
    rows = [json.loads(l) for l in side.open(encoding="utf-8") if l.strip()]
    assert len(rows) == 19
    assert not any(r["answerable_as_diagnosis"] for r in rows)
    # 每一条都带着判据，读者不重跑就能复核
    assert all(r["question_stem"] and r["answer_type"] for r in rows)


@pytest.mark.skipif(not _prof_path("nejm").is_file(), reason="需要已转换的 profiles")
def test_ids_keep_their_original_numbering_with_gaps():
    """剔除后**不重新编号** —— 重编会让已跑的轨迹 join 不上，也追溯不回原文件。"""
    ids = [json.loads(l)["pmcid"] for l in _prof_path("nejm").open(encoding="utf-8") if l.strip()]
    assert ids == sorted(ids)
    assert ids[0] == "AC-NEJM-0001"
    nums = [int(x.split("-")[-1]) for x in ids]
    assert max(nums) == 120 and len(nums) == 101   # 留空号，编号上限不变
    assert 20 not in nums and 72 not in nums


@pytest.mark.skipif(not _prof_path("medqa").is_file(), reason="需要已转换的 profiles")
def test_medqa_is_untouched():
    """MedQA 一题都不剔除 —— 214 例全部问诊断。"""
    rows = [json.loads(l) for l in _prof_path("medqa").open(encoding="utf-8") if l.strip()]
    assert len(rows) == 214
    assert "answerable_as_diagnosis" not in rows[0]   # 该字段只属于 NEJM


# --------------------------------------------------------------------------- #
# NEJM: the figure hangs off a study of its own kind (2026-09-12)
# --------------------------------------------------------------------------- #

def _nejm_case_with(exams: str, types: list[str]) -> dict:
    return dict(NEJM_CASE, physical_exams=exams, type=types)


def _figure_host(row: dict) -> dict:
    hosts = [e for s in ("Imaging_Results", "Pathology_Results", "Physiologic_Test_Results")
             for e in row.get(s) or [] if e.get("image_id")]
    assert len(hosts) == 1, hosts
    return hosts[0]


def test_nejm_photograph_never_hangs_off_a_radiology_study():
    """v5 bound the figure to the first study in the tag's SECTION: a `physical`
    case whose vignette mentions a chest CT served its skin photograph on the CT
    order and routed the consult to radiology (AC-NEJM-0058 and six more)."""
    row = AC.convert_nejm_case(_nejm_case_with(
        "Computed tomography (CT) of the chest: Hilar and mediastinal lymphadenopathy.\n"
        "Skin biopsy: Non-caseating granulomas.", ["physical"]), "AC-NEJM-0058", "")
    host = _figure_host(row)
    assert host["test_name"] == "Clinical photograph of the affected site"
    assert host["modality"] == "photography"
    assert host["findings"].startswith("No written report accompanies this study")
    ct = next(e for e in row["Imaging_Results"] if "tomography" in e["test_name"].lower())
    assert "image_id" not in ct and ct["findings"].startswith("Hilar")
    ep = S.parse_profile(row, cfg())
    imaged = [r for r in ep.records if r.parent_image_id]
    assert [(r.l1, r.category) for r in imaged] == [("Imaging", "External-Camera Photography")]
    assert S.specialist_of("Imaging", "External-Camera Photography") == "dermatology"


def test_nejm_ct_figure_hangs_off_the_ct_not_the_first_imaging_entry():
    row = AC.convert_nejm_case(_nejm_case_with(
        "1. Ultrasound of the abdomen - Result: Normal\n"
        "2. Computed Tomography (CT) of the abdomen - Panels A,B were performed",
        ["ct scan"]), "AC-NEJM-0035", "")
    host = _figure_host(row)
    assert "tomography" in host["test_name"].lower() and host["modality"] == "ct"
    us = next(e for e in row["Imaging_Results"] if "ultrasound" in e["test_name"].lower())
    assert "image_id" not in us


def test_nejm_composite_figure_keeps_its_matching_radiology_host():
    """Two tags, two panels (hands photograph + ankle radiograph, AC-NEJM-0081):
    the figure stays on the radiograph — ordering it returns the whole plate —
    and is stamped with the radiograph's modality, not the photograph's."""
    row = AC.convert_nejm_case(_nejm_case_with(
        "- Plain radiographs of the ankles: Increased periosteal bone formation.\n"
        "- Echocardiogram: Normal.", ["physical", "xray"]), "AC-NEJM-0081", "")
    host = _figure_host(row)
    assert host["test_name"].startswith("Plain radiographs") and host["modality"] == "xray"


_TAG_OF_MODALITY = {"photography": "physical", "fundus_photography": "ophthalmology",
                    "ct": "ct scan", "mri": "mri", "xray": "xray", "ultrasound": "ultrasound",
                    "echocardiography": "echocardiogram", "ecg": "ecg",
                    "monitor_trace": "instrument", "histopathology": "hist/path",
                    "gross_pathology": "surgical"}


@pytest.mark.skipif(not _prof_path("nejm").is_file(), reason="data/ood not unpacked")
def test_shipped_nejm_profiles_bind_every_figure_to_a_study_of_its_kind():
    rows = [json.loads(l) for l in _prof_path("nejm").open(encoding="utf-8") if l.strip()]
    assert len(rows) == 101
    hosts = {r["pmcid"]: _figure_host(r) for r in rows}
    for pm, h in hosts.items():
        synthetic = h["findings"].startswith("No written report accompanies this study")
        pat = AC._NEJM_HOST_NAME[_TAG_OF_MODALITY[h["modality"]]]
        assert synthetic or pat.search(h["test_name"]), (pm, h["modality"], h["test_name"])
    # the nine the 2026-09-12 audit found mis-bound
    for pm in ("AC-NEJM-0045", "AC-NEJM-0056", "AC-NEJM-0058", "AC-NEJM-0082"):
        assert hosts[pm]["test_name"] == "Clinical photograph of the affected site", pm
    assert hosts["AC-NEJM-0065"]["test_name"] == "Ophthalmic fundus photography"
    assert hosts["AC-NEJM-0028"]["test_name"].startswith("Computed tomographic (CT) urogram")
    assert hosts["AC-NEJM-0035"]["test_name"].startswith("Computed Tomography (CT) of the abdomen")
    assert hosts["AC-NEJM-0027"]["modality"] == "ct" and "CT" in hosts["AC-NEJM-0027"]["test_name"]
    assert hosts["AC-NEJM-0081"]["modality"] == "xray"


# --------------------------------------------------------------------------- #
# the figure-seen share, in the summary and in the tables
# --------------------------------------------------------------------------- #

def _fig_rec(pm: str, expected: int, injected: int, k: str) -> dict:
    return {"meta": {"pmcid": pm, "harness": "ood_env/2"},
            "metrics": {"outcome_kind": "dx", "final_answer": "x", k: 1.0,
                        "records_expected": expected, "assets_injected": injected,
                        "actions_by_verb": {"order_tests": 1}},
            "budgets": {"allow_defer": False}, "final": {"kind": "final_diagnosis"},
            "turns": [{"phase": "workup", "verb": "final_diagnosis"}]}


def test_summary_and_tables_report_how_often_the_figure_was_seen(tmp_path):
    import score_ood
    import make_tables_ood as T
    sys.path.insert(0, str(CODE / "baselines"))
    import common as C
    proto = C.protocol("v2-41mini")
    k = f"fused_t_reward{proto['suffix']}"
    prof = tmp_path / "nejm_profiles.jsonl"
    prof.write_text("".join(json.dumps(dict(_nejm_row(), pmcid=f"AC-NEJM-000{i}")) + chr(10)
                            for i in (1, 2, 3)), encoding="utf-8")
    traj = tmp_path / "trajectories.jsonl"
    traj.write_text("".join(json.dumps(r) + chr(10) for r in (
        _fig_rec("AC-NEJM-0001", 1, 1, k), _fig_rec("AC-NEJM-0002", 1, 0, k),
        _fig_rec("AC-NEJM-0003", 0, 0, k))), encoding="utf-8")
    s = score_ood.summarize(traj, prof, proto)
    assert s["figure_episodes"] == 2 and s["figure_seen"] == 0.5
    d = T.episodes_df([traj], None, proto["suffix"])
    assert list(d["figure"].fillna(-1.0)) == [1.0, 0.0, -1.0]
    # a corpus without figures: no number, not 0
    traj.write_text(json.dumps(_fig_rec("AC-NEJM-0003", 0, 0, k)) + chr(10), encoding="utf-8")
    assert score_ood.summarize(traj, prof, proto)["figure_seen"] is None
    assert T.metric(T.episodes_df([traj], None, proto["suffix"]), "figure") is None


# --------------------------------------------------------------------------- #
# MedQA: examination and orders stay, the consult goes (2026-09-12)
# --------------------------------------------------------------------------- #

@pytest.fixture
def ood_medqa():
    ood_env.install(consult=False)
    try:
        yield ood_env
    finally:
        ood_env.uninstall()


_CONSULT_WORDS = re.compile(r"consult(?!ation)|specialist|awaiting", re.I)


def _render_medqa(c, row) -> dict[str, str]:
    ep = S.parse_profile(row, c)
    deck = S.new_deck(ep)
    env = S.Env(c, ep)
    step = {"verb": "order_tests", "payload_text": "Laboratory/Hematology", "observation_text": "r"}
    return {"history": S.render_history_prompt(c, ep, deck, [], 0),
            "workup0": S.render_workup_prompt(c, ep, deck, [], 20, 0, 0, env, 0),
            "workup2": S.render_workup_prompt(c, ep, deck, [step], 18, 1, 0, env, 2),
            "conclude": S.render_conclude_prompt(c, ep, deck, [step], 1, env, 20)}


def test_medqa_menu_keeps_examination_and_orders_and_drops_the_consult(ood_medqa):
    c = cfg(search_url="http://search.local", integrity_hint=False)
    menu = S.workup_menu(c, 0, 0)
    assert "<action>physical_examination" in menu and "<action>order_tests" in menu
    assert "<action>search" in menu and "<action>final_diagnosis" in menu
    assert "<action>consult_specialist" not in menu and "specialist" not in menu.lower()
    assert S._PE_MENU in menu and S.test_menu(c.menu) in menu   # category + pair menus untouched
    assert "never repeat a category, pair, or query already used" in menu
    assert '"Not available in record." is final' in menu
    assert ood_env.stripped_actions() == ("consult_specialist",)
    assert ood_env.evidence_surface() is True
    assert "<action>final_diagnosis" in S.conclude_menu(c, 0, 20)


def test_medqa_prompts_mention_no_consult_and_keep_the_workup_rules(ood_medqa):
    c = cfg(search_url="http://search.local", integrity_hint=False)
    p = _render_medqa(c, _medqa_row())
    for name, text in p.items():
        hits = sorted({m.group(0).lower() for m in _CONSULT_WORDS.finditer(text)})
        assert not hits, (name, hits)
    assert "PHYSICAL EXAMINATION" in p["workup0"] and "AUXILIARY TESTS" in p["workup0"]
    assert "Already used (inadmissible, never repeat):" in p["workup2"]
    assert "examination, testing, or search" in p["history"]     # the interview menu is the main table's


def test_medqa_validator_refuses_only_the_consult(ood_medqa):
    c = cfg()
    env = S.Env(c, S.parse_profile(_medqa_row(), c))
    err = env.validate("consult_specialist", "radiology", "workup", 1, False, wk_used=1)
    assert err == "consult_specialist is not available in this run"
    assert S.forfeit_class(err) == "rule"
    assert env.validate("order_tests", ["Laboratory/Hematology"], "workup", 1, False, wk_used=1) is None
    assert env.validate("physical_examination", ["skin"], "workup", 1, False, wk_used=1) is None
    bad = env.validate("order_tests", ["Nonsense/Pair"], "workup", 1, False, wk_used=1)
    assert bad and "not available in this run" not in bad          # the frozen verdict, untouched
    assert env.validate("begin_workup", None, "workup", 1, False, wk_used=1) == \
        "the workup has already begun; choose an examination, test, or terminal action"


def test_medqa_uninstall_restores_every_prompt_surface():
    names = ("WORKUP_MENU_C3",) + ood_env.NO_EVIDENCE_NAMES
    before = {n: getattr(S, n) for n in names}
    ood_env.install(consult=False)
    try:
        changed = {n for n in names if getattr(S, n) != before[n]}
        assert changed == {"WORKUP_MENU_C3", "WORKUP_TEMPLATE_V3", "CONCLUDE_TEMPLATE_V3"}
    finally:
        ood_env.uninstall()
    assert {n: getattr(S, n) for n in names} == before
    assert ood_env.stripped_actions() is None


def test_medqa_episode_is_stamped_and_a_consult_is_an_uncharged_noop(ood_medqa, tmp_path):
    c = cfg(out=tmp_path / "o", integrity_hint=False)
    doctor = _Doctor([
        "<reasoning>r</reasoning><action>ask: since when?</action>",
        "<reasoning>r</reasoning><action>begin_workup</action>",
        "<reasoning>r</reasoning><action>order_tests: Laboratory/Hematology</action>",
        "<reasoning>r</reasoning><action>consult_specialist: radiology</action>",
        "<reasoning>r</reasoning><action>final_diagnosis: something</action>"])
    rec = S.run_episode(c, _medqa_row(), doctor, _Patient(), [])
    assert rec["budgets"]["stripped_actions"] == ["consult_specialist"]
    assert "evidence_surface" not in rec["budgets"] and rec["budgets"]["integrity_gate"] is False
    workup = [t for t in rec["turns"] if t["phase"] == "workup"]
    assert workup[0]["verb"] == "order_tests"
    inv = [t for t in workup if t["verb"] == "invalid"]
    assert len(inv) == 1 and inv[0].get("noop") is True and inv[0]["reward"] == 0.0
    assert inv[0]["observation"] == "No action taken: consult_specialist is not available in this run."
    assert rec["final"]["kind"] == "final_diagnosis"
    # no prompt the doctor saw before its own consult attempt mentions one
    for phase, _, text in doctor.prompts[:4]:
        assert not _CONSULT_WORDS.search(text), phase


def test_runner_menu_mode_per_dataset():
    assert run_ood.MENU_MODE["nejm"] == dict(evidence_surface=True, consult=True)
    assert run_ood.MENU_MODE["medqa"] == dict(evidence_surface=True, consult=False)
    assert run_ood.MENU_MODE["mtmeddialog"] == dict(evidence_surface=False, consult=False)
    assert set(run_ood.MENU_MODE) == set(run_ood.DATASETS)


# --------------------------------------------------------------------------- #
# one runner per corpus, all on the same engine (2026-09-12)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("script,dataset", [("run_medqa.sh", "medqa"), ("run_nejm.sh", "nejm"),
                                            ("run_mtmeddialog.sh", "mtmeddialog")])
def test_each_corpus_has_its_own_runner_on_the_shared_engine(script, dataset):
    """`run_<corpus>.sh` pins the dataset and calls run_arm.sh: the per-corpus
    contract (menu mode, image preflight) is stated in the file, the pins,
    seeds and resumable output live in one place."""
    text = (HERE / script).read_text(encoding="utf-8")
    assert f"OOD_DATASETS={dataset} bash \"$HERE/run_arm.sh\" \"$@\"" in text
    assert "score_ood.py" in text
    assert dataset in run_ood.MENU_MODE
    if dataset == "nejm":
        assert "fetch_nejm_images.py" in text and "-lt 101" in text
    if dataset == "medqa":
        assert "consult_specialist is OFF" in text
    if dataset == "mtmeddialog":
        assert "evidence_surface=False" in text


# --------------------------------------------------------------------------- #
# 12. the order cap (2026-09-24): 3 evidence actions, then search or conclude
# --------------------------------------------------------------------------- #

def _capped_cfg():
    return cfg(prompt_version=3, prompt_contract=3, menu_version=2, max_workup_turns=6,
               max_searches=3, search_url="x", allow_defer=False, integrity_hint=False)


def test_order_cap_refuses_the_fourth_evidence_action_and_keeps_search_and_final():
    ood_env.install(evidence_surface=True, consult=False, order_cap=3)
    try:
        c = _capped_cfg()
        env = S.Env(c, S.parse_profile(_medqa_row(), c))
        for cats in (["vital signs"], ["general"], ["skin"]):
            assert env.validate("physical_examination", cats, "workup",
                                asks_used=1, must_end=False, wk_used=0) is None
            env.execute("physical_examination", cats)
        assert env._ood_orders == 3
        err = env.validate("order_tests", ["Laboratory/Hematology"], "workup",
                           asks_used=1, must_end=False, wk_used=3)
        assert err == ood_env.ORDER_CAP_ERR.format(cap=3)
        assert S.forfeit_class(err) == "rule"            # an uncharged no-op under rule_violation=noop
        assert env.validate("search", "what causes x", "workup",
                            asks_used=1, must_end=False, wk_used=3) is None
        assert env.validate("final_diagnosis", "x", "workup",
                            asks_used=1, must_end=False, wk_used=3) is None
        assert ood_env.order_cap() == 3
    finally:
        ood_env.uninstall()


def test_order_cap_menu_drops_the_evidence_blocks_once_spent_and_names_both_budgets():
    ood_env.install(evidence_surface=True, consult=False, order_cap=3)
    try:
        c = _capped_cfg()
        ep = S.parse_profile(_medqa_row(), c)
        deck = S.new_deck(ep)
        env = S.Env(c, ep)
        env._ood_orders = 1
        open_ = S.render_workup_prompt(c, ep, deck, [], 5, searches_done=0, env=env, wk_used=1)
        assert "<action>order_tests" in open_ and "<action>physical_examination" in open_
        assert "You have 2 test-ordering turn(s)" in open_ and "3 search(es) remaining" in open_
        assert "workup action(s) remaining" not in open_
        env._ood_orders = 3
        spent = S.render_workup_prompt(c, ep, deck, [], 3, searches_done=1, env=env, wk_used=3)
        assert "<action>order_tests" not in spent and "<action>physical_examination" not in spent
        assert "<action>search" in spent and "<action>final_diagnosis" in spent
        assert "Your 3 test-ordering turns are spent" in spent and "search (2 left)" in spent
    finally:
        ood_env.uninstall()
    assert S.render_workup_prompt.__name__ == "render_workup_prompt"
    assert "workup action(s) remaining" in S.WORKUP_TEMPLATE_V3   # the frozen surface is back


def test_order_cap_is_stamped_on_the_record_and_runner_pins_the_new_contract():
    assert run_ood.WORKUP_TURNS == {"medqa": "6", "nejm": "6", "mtmeddialog": "3"}
    assert run_ood.ORDER_CAP == {"medqa": 3, "nejm": 3, "mtmeddialog": None}
    assert run_ood.FROZEN["--max-searches"] == "3" and run_ood.FROZEN["--max-asks"] == "10"
    ood_env.install(evidence_surface=True, consult=False, order_cap=3)
    try:
        rec = {"meta": {}, "budgets": {}}
        stamped = ood_env._make_run_episode(lambda *a, **k: rec, True, ("consult_specialist",), 3)(
            _capped_cfg(), None, None, None)
        assert stamped["budgets"]["order_cap"] == 3
        assert stamped["budgets"]["stripped_actions"] == ["consult_specialist"]
    finally:
        ood_env.uninstall()
