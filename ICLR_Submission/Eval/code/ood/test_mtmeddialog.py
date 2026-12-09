"""The MTMedDialog arm: the converter, and the row it hands `parse_profile`.

Offline and self-contained — no API key, no network, no data files.

    python -m pytest ood -q          (run from `code/`)

WHAT THESE TESTS EXIST TO STOP. This corpus has no examination and no test
results, so almost every way of getting a converted case wrong produces a row
that PARSES, runs, and scores — just against the wrong thing. The three that
would not announce themselves:

  * the gold left as its doctor-voice sentence, so the panel grades a hedge;
  * `enhanced_description` reaching the standardized patient, which would hand
    the diagnosis to the interview;
  * a bare "No." stored as a fact, which pollutes `fact_recall`'s denominator
    with a token that means nothing without its question.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for _p in (str(CODE), str(CODE / "osce_taxonomy"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sp_consult as S                       # noqa: E402
import ood_env                               # noqa: E402
import mtmeddialog_convert as M              # noqa: E402


def cfg(**kw):
    """The OOD contract as run_ood.py pins it: no abstention, conclude_retry,
    rule_violation=noop, refusal_text=terse."""
    base = dict(profiles=Path("p"), out=Path("o"), prompt_version=3,
                prompt_contract=3, menu_version=2, allow_defer=False,
                post_baseline=True, validation_retries=0,
                conclude_mode="conclude_retry", rule_violation="noop",
                refusal_text="terse")
    base.update(kw)
    return S.Config(**base)


@pytest.fixture
def ood():
    ood_env.install()
    try:
        yield ood_env
    finally:
        ood_env.uninstall()


CASE = {
    "self_report": "I have had a burning pain in my upper abdomen for two "
                   "weeks. It is worse after meals. (Male, 41 years old)",
    "dialogue": [
        {"doctor_question": ["Hello, have you had any nausea or vomiting?"],
         "patient_response": ["No."]},
        {"doctor_question": ["Have you taken any painkillers recently?"],
         "patient_response": ["I took ibuprofen for a back strain last month.",
                              "About ten days in total."]},
        {"doctor_question": ["Any black stools?"],
         "patient_response": []},                       # 322 turns are empty
    ],
    "diagnosis": "Based on your symptoms and history, you are likely "
                 "suffering from a peptic ulcer.",
    "recommendation": "Stop the ibuprofen and start a proton pump inhibitor.",
    "category": "Digestive System Diseases",
}


@pytest.fixture
def row():
    return M.convert_case(CASE, "MTMD-0001")


# --------------------------------------------------------------------------- #
# 1. the gold
# --------------------------------------------------------------------------- #

def test_gold_is_the_bare_label_not_the_sentence(row):
    assert row["diagnosis"] == "peptic ulcer"
    assert row["diagnosis_verbatim"] == CASE["diagnosis"]


@pytest.mark.parametrize("sentence,want", [
    ("Based on your symptoms, you likely have gastritis and enteritis.",
     "gastritis and enteritis"),
    ("Based on the symptoms, your baby is likely suffering from infant "
     "constipation.", "infant constipation"),
    ("The diagnosis is an upper respiratory tract infection.",
     "upper respiratory tract infection"),
    ("The child has a fever.", "fever"),
    ("Based on your symptoms and test results, you have esophagitis.",
     "esophagitis"),
    # the hedged-copula family: 3.6% of the corpus, and the two rounds of
    # peeling have to compose -- "it's likely" then "you have"
    ("it is likely gastritis", "gastritis"),
    ("it’s likely you have gastritis", "gastritis"),
    # ...without eating the label of the "related to" family, which the
    # more specific branch must still win
    ("Based on your symptoms, it's likely related to mild hemorrhoids.",
     "mild hemorrhoids"),
])
def test_strip_gold_on_the_corpus_boilerplate_families(sentence, want):
    assert M.strip_gold(sentence) == want


def test_strip_gold_never_empties_a_label():
    """A sentence neither family matches comes back unchanged, not blank —
    losing a gold silently would make the case unscoreable, not just harder."""
    odd = "Irregular menstruation"
    assert M.strip_gold(odd) == odd
    assert M.strip_gold("").strip() == ""


def test_gold_form_separates_an_entity_from_a_symptom_list():
    assert M.gold_form("peptic ulcer") == "entity"
    assert M.gold_form("fever") == "entity"
    assert M.gold_form(
        "Fatigue, prostatitis, urinary tract infection, eye congestion"
    ) == "phrase"
    assert M.gold_form(
        "fever, likely due to an unresolved infection") == "phrase"


# --------------------------------------------------------------------------- #
# 2. what the patient knows
# --------------------------------------------------------------------------- #

def test_the_description_never_becomes_a_fact():
    """`enhanced_description` restates the diagnosis. It may contribute one
    demographic phrase and nothing else — the single read that could hand the
    answer to the interview."""
    case = dict(CASE, self_report="My stomach hurts.",   # no parenthetical tag
                enhanced_description="The patient, a 41-year-old male, has "
                                     "burning epigastric pain. Based on his "
                                     "symptoms, he likely has a peptic ulcer.")
    built = M.convert_case(case, "MTMD-0002")
    served = M.served_text(built).lower()
    assert "41-year-old male" in served          # the phrase is allowed through
    assert "peptic ulcer" not in served          # the sentence around it is not
    assert "burning epigastric" not in served


def test_bare_negation_becomes_a_denial_carrying_its_question(row):
    actor = row["OSCE_Examination"]["Patient_Actor"]
    denials = [f["atomic_fact"] for f in actor["Denied_Symptoms"]]
    assert denials == ["Denies nausea or vomiting"]
    every = [f["atomic_fact"] for section in actor.values()
             for f in (section if isinstance(section, list) else [section])]
    assert "No." not in every


def test_substantive_answers_are_kept_verbatim(row):
    hpi = [f["atomic_fact"]
           for f in row["OSCE_Examination"]["Patient_Actor"]
           ["History_of_Present_Illness"]]
    assert "I took ibuprofen for a back strain last month." in hpi
    assert "About ten days in total." in hpi


def test_empty_patient_response_does_not_raise_or_invent(row):
    """The third turn has no answer. It must produce neither a crash nor a
    denial the patient never made."""
    denials = row["OSCE_Examination"]["Patient_Actor"]["Denied_Symptoms"]
    assert not any("black stool" in f["atomic_fact"].lower() for f in denials)


def test_demographics_keeps_its_unit(row):
    """`sp_consult.CAREGIVER` and `AGE_YEARS` read this exact string; a
    9-month-old is not a 9-year-old."""
    demo = row["OSCE_Examination"]["Patient_Actor"]["Demographics"]
    assert demo["atomic_fact"] == "41-year-old male"
    infant = M.convert_case(
        dict(CASE, self_report="He keeps crying. (Female, 9 months old)"),
        "MTMD-0003")
    assert (infant["OSCE_Examination"]["Patient_Actor"]["Demographics"]
            ["atomic_fact"] == "9-month-old female")


def test_every_case_has_exactly_one_chief_complaint(row):
    cc = row["OSCE_Examination"]["Patient_Actor"]["Chief_Complaint"]
    assert len(cc) == 1
    bare = M.convert_case({"self_report": "", "dialogue": [
        {"doctor_question": ["What brings you in?"],
         "patient_response": ["My knee has been swollen since Friday."]}],
        "diagnosis": "The diagnosis is knee effusion."}, "MTMD-0004")
    assert len(bare["OSCE_Examination"]["Patient_Actor"]
               ["Chief_Complaint"]) == 1


# --------------------------------------------------------------------------- #
# 3. the leak the scorer cannot see
# --------------------------------------------------------------------------- #

def test_leaks_is_word_bounded():
    """`cold` must not match `could`, or the drop would take cases that are
    perfectly good."""
    clean = M.convert_case(
        {"self_report": "Could you tell me what this is? I feel tired.",
         "dialogue": [], "diagnosis": "The diagnosis is a cold."}, "MTMD-0005")
    assert clean["diagnosis"] == "cold"
    assert not M.leaks(clean)


def test_leaks_catches_the_patient_stating_the_gold():
    echoed = M.convert_case(
        {"self_report": "I do suffer from constipation, five days now.",
         "dialogue": [],
         "diagnosis": "Based on your symptoms, you have constipation."},
        "MTMD-0006")
    assert M.leaks(echoed)


# --------------------------------------------------------------------------- #
# 4. the row the environment actually reads
# --------------------------------------------------------------------------- #

def test_row_parses_and_carries_no_workup_surface(row, ood):
    ep = S.parse_profile(row, cfg())
    assert ep.patient_facts, ("the standardized patient would be grounded on "
                              "nothing")
    assert not ep.records, ("this corpus records no examination and no "
                            "studies; a record here came from somewhere else")
    assert all(f["fact_id"] for f in ep.patient_facts)
    assert ep.demographics == "41-year-old male"


def test_fact_ids_are_unique_within_a_case(row):
    ep = S.parse_profile(row, cfg())
    ids = [f["fact_id"] for f in ep.patient_facts]
    assert len(ids) == len(set(ids)), "the patient simulator keys on fact_id"
    assert set(ids) == set(ep.fact_index), ("Env._patient checks used_fact_ids "
                                            "against fact_index")


def test_row_is_json_round_trippable(row):
    """`run_ood.py` hands `sp_consult` a jsonl path, so the row has to survive
    a dump/load with no non-serialisable value in it."""
    again = json.loads(json.dumps(row, ensure_ascii=False))
    assert again == row
    assert S.parse_profile(again, cfg()).patient_facts


def test_the_analysis_only_fields_are_never_served(row):
    served = M.served_text(row)
    assert row["recommendation"] not in served
    assert row["category"] not in served
    assert row["diagnosis_verbatim"] not in served


def test_dataset_is_registered_with_the_runner():
    import run_ood
    assert "mtmeddialog" in run_ood.DATASETS


# --------------------------------------------------------------------------- #
# 5. scoring under the current setup: per-gold_form numbers, protocol fields
# --------------------------------------------------------------------------- #

def test_summary_reports_entity_and_phrase_golds_apart(tmp_path):
    """MTMedDialog golds come in two kinds (`gold_form`): a disease entity the
    ontology can resolve, and a symptom phrase it mostly cannot. The scorer's
    summary carries both kinds apart and never one number over both."""
    import score_ood
    sys.path.insert(0, str(CODE / "baselines"))
    import common as C
    proto = C.protocol("v2-41mini")
    k = f"fused_t_reward{proto['suffix']}"
    rows = [
        dict(M.convert_case(CASE, "MTMD-0001"), gold_form="entity"),
        dict(M.convert_case(dict(CASE, diagnosis="You may have constipation and some gastritis."),
                            "MTMD-0002"), gold_form="phrase"),
        dict(M.convert_case(CASE, "MTMD-0003"), gold_form="entity"),
    ]
    prof = tmp_path / "mtmeddialog_profiles.jsonl"
    prof.write_text("".join(json.dumps(r) + chr(10) for r in rows), encoding="utf-8")

    def rec(pmcid, fused):
        m = {"outcome_kind": "dx", "final_answer": "x"}
        if fused is not None:
            m[k] = fused
        return {"meta": {"pmcid": pmcid, "harness": "ood_env/2"}, "metrics": m,
                "budgets": {"allow_defer": False, "conclude_mode": "conclude_retry",
                            "rule_violation": "noop", "refusal_text": "terse"},
                "models": {"patient": "gpt-4.1-mini"}, "final": {"kind": "final_diagnosis"},
                "turns": [{"phase": "workup", "verb": "final_diagnosis"}]}
    traj = tmp_path / "trajectories.jsonl"
    traj.write_text("".join(json.dumps(r) + chr(10) for r in
                            (rec("MTMD-0001", 1.0), rec("MTMD-0002", 0.0), rec("MTMD-0003", None))),
                    encoding="utf-8")
    s = score_ood.summarize(traj, prof, proto)
    assert s["episodes"] == 3 and s["dx"] == 3 and s["judged"] == 2
    assert s["n_scored"] == 2 and s["fused_primary"] == 0.5          # the unjudged dx is excluded
    bf = s["by_gold_form"]
    assert set(bf) == {"entity", "phrase"}
    assert bf["entity"] == {"episodes": 2, "n_scored": 1, "fused_primary": 1.0, "pass_at_085": 1.0}
    assert bf["phrase"] == {"episodes": 1, "n_scored": 1, "fused_primary": 0.0, "pass_at_085": 0.0}


def test_scorer_refuses_an_mtmd_file_that_could_abstain(tmp_path):
    """The 2026-09-04 MTMD smoke runs were collected with --allow-defer (10 of 20
    episodes abstained): not this table's rows."""
    import score_ood
    ds = tmp_path / "runs_ood" / "mtmeddialog" / "probe" / "pass0"
    ds.mkdir(parents=True)
    traj = ds / "trajectories.jsonl"
    traj.write_text(json.dumps({"meta": {"pmcid": "MTMD-0001", "harness": "ood_env/1"},
                                "metrics": {"outcome_kind": "defer_ook"},
                                "budgets": {"allow_defer": True},
                                "final": {"kind": "defer_to_human", "reason": "out_of_knowledge"},
                                "turns": []}) + chr(10), encoding="utf-8")
    prof = tmp_path / "mtmeddialog_profiles.jsonl"
    prof.write_text(json.dumps(M.convert_case(CASE, "MTMD-0001")) + chr(10), encoding="utf-8")
    with pytest.raises(SystemExit, match="could abstain"):
        score_ood.main(["--records", str(traj), "--profiles", str(prof), "--dry-run"])


# --------------------------------------------------------------------------- #
# 6. no evidence surface: the three actions are gone, explicitly
# --------------------------------------------------------------------------- #

@pytest.fixture
def ood_noev():
    ood_env.install(evidence_surface=False)
    try:
        yield ood_env
    finally:
        ood_env.uninstall()


class _Doctor:
    model = "scripted"

    def __init__(self, script):
        self.script = list(script)
        self.prompts: list[tuple[str, str]] = []

    def complete(self, messages, pmcid, phase, step=None):
        content = messages[0]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        self.prompts.append((phase, text))
        return self.script.pop(0) if self.script else \
            "<reasoning>r</reasoning><action>final_diagnosis: something</action>"


class _Patient:
    model = "scripted"

    def complete(self, messages, pmcid, phase, step=None):
        return json.dumps({"answer": "ok", "used_fact_ids": [], "unknown_topics": []})


def test_no_evidence_menu_offers_only_what_the_corpus_can_answer(ood_noev):
    c = cfg()
    menu = S.workup_menu(c, 0, 0)
    for verb in ood_env.NO_EVIDENCE_VERBS:
        assert f"<action>{verb}" not in menu, verb
    assert "<action>final_diagnosis" in menu
    assert "integrity" not in menu.lower() and "abstention" not in menu.lower()
    # the order menus themselves are gone with their lines, nothing else moved
    assert S._PE_MENU not in menu and S.test_menu(c.menu) not in menu
    assert S.BRACKET_NOTE_C3 in menu
    # the Rules sentence describes what is left, not the repeats of actions gone
    assert "never repeat a query already used" in menu
    assert "category, pair" not in menu and "Not available in record" not in menu
    assert ood_env.evidence_surface() is False
    # the conclude menu never carried those lines; unchanged
    assert "<action>final_diagnosis" in S.conclude_menu(c, 0, 0)


def test_default_install_keeps_the_three_actions(ood):
    menu = S.workup_menu(cfg(), 0, 0)
    for verb in ood_env.NO_EVIDENCE_VERBS:
        assert f"<action>{verb}" in menu, verb
    assert ood_env.evidence_surface() is True


def test_no_evidence_validator_refuses_them_as_an_uncharged_noop(ood_noev, row):
    c = cfg()
    env = S.Env(c, S.parse_profile(row, c))
    for verb, payload in (("physical_examination", ["skin"]),
                          ("order_tests", ["Laboratory/Hematology"]),
                          ("consult_specialist", "radiology")):
        err = env.validate(verb, payload, "workup", 1, False, wk_used=1)
        assert err == f"{verb} is not available in this run", (verb, err)
        assert S.forfeit_class(err) == "rule"
        assert S.noop_observation(err, "terse") == f"No action taken: {verb} is not available in this run."
    # the refusal comes first, whatever the phase or payload: the action does not exist here
    assert env.validate("order_tests", ["Laboratory/Hematology"], "history",
                        1, False) == "order_tests is not available in this run"
    assert env.validate("consult_specialist", "nonsense", "workup", 1, False,
                        wk_used=1) == "consult_specialist is not available in this run"
    # everything else keeps the frozen validator's verdict and precedence
    assert env.validate("final_diagnosis", "peptic ulcer", "workup", 1, False,
                        wk_used=1) is None
    assert env.validate("order_tests", ["Nonsense/Pair"], "workup", 1, False,
                        wk_used=1) == "order_tests is not available in this run"


def test_no_evidence_uninstall_restores_the_menu_byte_for_byte():
    c = cfg()
    before = S.workup_menu(c, 2, 5)
    ood_env.install(evidence_surface=False)
    try:
        during = S.workup_menu(c, 2, 5)
    finally:
        ood_env.uninstall()
    assert during != before and S.workup_menu(c, 2, 5) == before
    assert ood_env.GATE_CLAUSE_SLOT in S.WORKUP_MENU_C3


def test_no_evidence_episode_runs_and_is_stamped(ood_noev, row, tmp_path):
    c = cfg(out=tmp_path / "o", integrity_hint=False)
    doctor = _Doctor([
        "<reasoning>r</reasoning><action>ask: since when?</action>",
        "<reasoning>r</reasoning><action>begin_workup</action>",
        "<reasoning>r</reasoning><action>order_tests: Laboratory/Hematology</action>",
        "<reasoning>r</reasoning><action>final_diagnosis: peptic ulcer</action>"])
    rec = S.run_episode(c, row, doctor, _Patient(), [])
    assert rec["budgets"]["evidence_surface"] == "none"
    assert rec["budgets"]["allow_defer"] is False and rec["meta"]["harness"] == "ood_env/2"
    inv = [t for t in rec["turns"] if t["verb"] == "invalid"]
    assert len(inv) == 1 and inv[0].get("noop") is True and inv[0]["reward"] == 0.0
    assert inv[0]["observation"] == "No action taken: order_tests is not available in this run."
    assert rec["final"]["kind"] == "final_diagnosis"
    joined = chr(10).join(t for _, t in doctor.prompts)
    for verb in ood_env.NO_EVIDENCE_VERBS:
        assert f"<action>{verb}" not in joined, verb
    assert "<action>final_diagnosis" in joined


# --------------------------------------------------------------------------- #
# 7. no evidence surface: no prompt describes it either
# --------------------------------------------------------------------------- #

# Words no MTMedDialog prompt may use: the actions that do not exist on this
# corpus and the evidence they would have produced. A bare "order" is allowed
# ("Cover roughly in order:" in the interview rules); the test-ordering forms
# are not.
_EVIDENCE_WORDS = re.compile(
    r"examin|\btests?\b|\btesting\b|consult(?!ation)|specialist|\bstud(?:y|ies)\b|"
    r"imaging|order_tests|\bordered\b|\bordering\b|under-ordering|patholog|"
    r"\blabs?\b|radiograph|biops|\bECG\b|physiologic", re.I)


def _evidence_words(text: str) -> list[str]:
    return sorted({m.group(0).lower() for m in _EVIDENCE_WORDS.finditer(text)})


def _render_all(c, row) -> dict[str, str]:
    """Every prompt a doctor sees on this corpus: the interview (first turn and
    later), the workup (first turn = full rules, later = brief rule, the cap),
    the conclude turn."""
    ep = S.parse_profile(row, c)
    deck = S.new_deck(ep)
    env = S.Env(c, ep)
    step = {"verb": "search", "payload_text": "q", "observation_text": "r"}
    return {
        "history0": S.render_history_prompt(c, ep, deck, [], 0),
        "history3": S.render_history_prompt(c, ep, deck, [], 3),
        "workup0": S.render_workup_prompt(c, ep, deck, [], 20, 0, 0, env, 0),
        "workup2": S.render_workup_prompt(c, ep, deck, [step], 18, 1, 0, env, 2),
        "workup_cap": S.render_workup_prompt(c, ep, deck, [step], 0, 1, 0, env, 20),
        "conclude": S.render_conclude_prompt(c, ep, deck, [step], 1, env, 20),
    }


@pytest.mark.parametrize("search", [None, "http://search.local"])
def test_no_evidence_prompts_describe_only_the_four_actions(ood_noev, row, search):
    """Amber 2026-09-12: "this dataset should only have ask, begin workup,
    search, final diagnosis. all other does not fit" -- so no prompt on this
    corpus mentions an examination, a test, a consult or a study either."""
    c = cfg(search_url=search, integrity_hint=False)
    prompts = _render_all(c, row)
    for name, text in prompts.items():
        assert not _evidence_words(text), (name, _evidence_words(text))
    hist = prompts["history0"]
    assert "<action>ask:" in hist and "<action>begin_workup</action>" in hist
    assert "<action>final_diagnosis:" in hist
    assert "sufficient to diagnose without further history or search." in hist
    assert "the workup menu appears next turn." in hist
    for name in ("workup0", "workup2", "workup_cap"):
        wk = prompts[name]
        if name != "workup_cap":
            assert ("<action>search:" in wk) is (search is not None), name
        assert "<action>final_diagnosis:" in wk
        assert "Already used" not in wk and "awaiting" not in wk
    assert prompts["workup0"].count("GENERAL RULE") == 1
    assert ("Pick the action with the highest expected diagnostic value: it must support"
            in prompts["workup0"])
    assert "RULE: pick the single action with the highest expected diagnostic value." \
        in prompts["workup2"]
    assert "awaiting" not in prompts["conclude"]
    assert "<action>final_diagnosis:" in prompts["conclude"]


def test_default_install_prompts_keep_the_evidence_wording(ood, row):
    """The same words ARE what the AgentClinic prompts say: the check above is
    not vacuous, and the default install trims nothing."""
    c = cfg(search_url="http://search.local", integrity_hint=False)
    prompts = _render_all(c, row)
    assert "examination, testing, or search" in prompts["history0"]
    assert "PHYSICAL EXAMINATION" in prompts["workup0"]
    assert "Already used (inadmissible, never repeat):" in prompts["workup2"]
    assert "Studies awaiting interpretation:" in prompts["conclude"]
    assert all(_evidence_words(prompts[k]) for k in ("history0", "workup0", "workup2", "conclude"))


def test_no_evidence_begin_workup_refusal_names_no_examination(ood_noev, row):
    c = cfg()
    env = S.Env(c, S.parse_profile(row, c))
    err = env.validate("begin_workup", None, "workup", 1, False, wk_used=1)
    assert err == "the workup has already begun; choose a search or terminal action"
    assert S.terse_reason(err) == "not available in this phase"


def test_no_evidence_uninstall_restores_every_prompt_surface(row):
    names = ("WORKUP_MENU_C3",) + ood_env.NO_EVIDENCE_NAMES
    c = cfg(search_url="http://search.local", integrity_hint=False)
    before = {n: getattr(S, n) for n in names}
    rendered = _render_all(c, row)
    ood_env.install(evidence_surface=False)
    try:
        during = {n: getattr(S, n) for n in names}
        assert not [n for n in names if during[n] == before[n]]
        assert all(_render_all(c, row)[k] != rendered[k] for k in rendered)
    finally:
        ood_env.uninstall()
    assert {n: getattr(S, n) for n in names} == before
    assert _render_all(c, row) == rendered


def test_no_evidence_install_refuses_whole_when_a_pin_moves(monkeypatch):
    """A moved sentence in sp_consult.py must not leave a half-trimmed
    environment behind: nothing is rebound and a second install still works."""
    monkeypatch.setattr(S, "WORKUP_RULES_BRIEF", "RULE: something else entirely")
    before = {n: getattr(S, n) for n in ("WORKUP_MENU_C3",) + ood_env.NO_EVIDENCE_NAMES}
    with pytest.raises(RuntimeError, match="brief workup rule"):
        ood_env.install(evidence_surface=False)
    assert not ood_env.installed()
    assert {n: getattr(S, n) for n in before} == before
    assert S.Env.validate.__qualname__ == "Env.validate"


def test_no_evidence_episode_prompts_are_clean(ood_noev, row, tmp_path):
    """End to end: every prompt the doctor was actually shown on an episode
    (interview, begin_workup, workup, the cap) is free of evidence wording."""
    c = cfg(out=tmp_path / "o", integrity_hint=False, max_workup_turns=1)
    doctor = _Doctor([
        "<reasoning>r</reasoning><action>ask: since when?</action>",
        "<reasoning>r</reasoning><action>begin_workup</action>",
        "<reasoning>r</reasoning><action>begin_workup</action>",      # refused in the workup
        "<reasoning>r</reasoning><action>final_diagnosis: peptic ulcer</action>"])
    rec = S.run_episode(c, row, doctor, _Patient(), [])
    assert rec["final"]["kind"] == "final_diagnosis"
    phases = [p for p, _ in doctor.prompts]
    assert phases[:2] == ["history", "history"] and "workup" in phases
    for phase, text in doctor.prompts:
        assert not _evidence_words(text), (phase, _evidence_words(text))
    inv = [t for t in rec["turns"] if t["verb"] == "invalid"]
    assert inv and inv[0]["observation"] == "No action taken: not available in this phase."
    assert "examination" not in inv[0]["error"]
