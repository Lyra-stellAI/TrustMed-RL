"""staged_consult: one stage per order, in case chronology; the procedures and treatments of the diagnostic course
reported with the results that follow them; records from before presentation listed from the first turn;
`6_Definitive_Plan` never served.

Offline — a synthetic phase-tree profile, a scripted doctor, no network.
Run from Eval/code:  python -m pytest tests/test_staged_consult.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import order_catalog as C                    # noqa: E402
import sp_consult as S                       # noqa: E402
import staged_consult as G                   # noqa: E402

CT = "Imaging/Computed Tomography"
XR = "Imaging/Computed Radiography"
CBC = "Laboratory/Hematology"
# order level "test": a test inside its category
CHEST, ABDOMEN = f"{CT}: CT of chest / lungs", f"{CT}: CT of abdomen"
UNSITED, HRCT = f"{CT}: CT of other or unspecified region", f"{CT}: High-resolution CT"
BLOOD, HGB = f"{CBC}: Complete blood count", f"{CBC}: Hemoglobin"
# every string that lives only where the doctor must never read from: the definitive plan, a procedure that names
# a drug of that plan (PLANDRUG) or is dated after every result on record (LATE), the clinician's reasoning
SECRETS = ("PLAN-SECRET", "PLANDRUG-SECRET", "LATE-SECRET", "ASSESSMENT-SECRET", "PHASE-SECRET",
           "FINALDX-SECRET", "SOURCE-SECRET", "GOLD-SECRET")
# the course of the case as the doctor is told it: what was done, and how the patient responded
DRAINAGE = ("[Case course before the result below — Percutaneous drainage (5 days after presentation): Pus drained. "
            "Sample obtained: Pus.]")
RESPONSE = "[Case course before the result below — clinical response: Fever settled after drainage.]"
AFTER = " (after a procedure or treatment)"
PNG = bytes.fromhex("89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
                    "0000000a49444154789c6300010000050001"
                    "0d0a2db40000000049454e44ae426082")


@pytest.fixture(autouse=True)
def _clean():
    G.uninstall()
    yield
    G.uninstall()


def cfg(tmp_path: Path, **kw) -> S.Config:
    """The live contract (run_baseline.FROZEN) minus the crop manifest: whole figures from a temp tree."""
    base = dict(profiles=Path("p"), out=tmp_path / "run", prompt_version=3, prompt_contract=3, menu_version=2,
                allow_defer=True, post_baseline=True, validation_retries=0, conclude_mode="conclude_retry",
                rule_violation="noop", refusal_text="terse", images_dir=tmp_path)
    base.update(kw)
    return S.Config(**base)


def fact(fid: str, text: str, timeline: str = "T0", **more) -> dict:
    return {"fact_id": fid, "atomic_fact": text, "Timeline": timeline, "source_text": f"SOURCE-SECRET {text}", **more}


def study(name: str, finding: str, timeline: str = "T0", **more) -> dict:
    return {"Test_Name": name, "Finding": finding, "Timeline": timeline, "source_text": f"SOURCE-SECRET {finding}",
            **more}




def phase_row(**case_over) -> dict:
    """One patient of a two-patient article, in the phase-tree schema."""
    case = {
        "OSCE_Examination": {
            "Objective_for_Doctor": "Establish the diagnosis.",
            "Encounter_Context": {"Setting": "Emergency department", "Specialty": "Pulmonology"},
            "Patient_Actor": {
                "0_Patient_Context": {
                    "Demographics": [fact("DEM-01", "58-year-old woman")],
                    "PMH": {"Past_Medical_History": [fact("PMH-01", "Hypertension", "T0-P5Y")],
                            "Medication_History": [fact("MED-01", "Takes amlodipine")],
                            "Surgical_or_Procedural_History": []},
                    "Allergy_History": [fact("ALG-01", "Allergic to penicillin")],
                    "Family_History": [], "Social_History": [fact("SH-01", "Never smoked")]},
                "1_Presentation": {
                    "Chief_Complaint": [fact("CC-01", "Cough", "T0-P3W", Duration="3 weeks")],
                    "History_of_Present_Illness": [fact("HPI-01", "Fever began two days ago", "T0-P2D")],
                    "Denied_Symptoms": [fact("NEG-01", "No chest pain")],
                    "Review_of_Systems": []}}},
        "2_Initial_Dx": {
            "Clinical_Assessment": "ASSESSMENT-SECRET probable abscess",
            "Physical_Exam_Initial": {
                "Vital_Signs": {"Temperature": {"Value": 38.2, "Unit": "°C"},
                                "Heart_Rate": {"Value": None, "Unit": None},
                                "Blood_Pressure": {"Systolic": 120, "Diastolic": 80, "Unit": "mmHg"},
                                "Anthropometrics": {"Weight": {"Value": 60, "Unit": "kg"}}},
                "General_Appearance": "Thin and fatigued.",
                "Organ_System_Findings": [
                    {"System": "Respiratory", "Location": "Right lung base", "Finding": "Crackles.",
                     "Timeline": "T0", "source_text": "SOURCE-SECRET crackles"},
                    {"System": "Neurologic", "Location": "", "Finding": "No focal deficit.", "Timeline": "T0"},
                    {"System": "Integumentary", "Location": None, "Finding": "Pallor.", "Timeline": "T0"}]},
            "Lab_Initial": [study("Complete blood count", "Leukocytosis.", Test_type="Hematology", Results=[
                {"Analyte": "Leukocytes", "Value": "13,000", "Unit": "/mm³", "Reference_Range": "4,000-10,000"}])],
            "Physiologic_Test_Initial": [], "Pathology_Initial": [],
            "Imaging_Initial": [study("Chest CT", "Right lower lobe mass.")]},
        "3_Intervention": {"Procedure": [
            {"Name": "Percutaneous drainage", "Sample_Obtained": "Pus", "Details": "Pus drained.",
             "Timeline": "T0+P5D", "source_text": "SOURCE-SECRET drainage"},
            # names a drug of the definitive plan: never reported, whatever its date
            {"Name": "Trial of PLANDRUG-SECRET", "Sample_Obtained": "", "Details": "Given for three days.",
             "Timeline": "T0+P2D", "source_text": "SOURCE-SECRET trial"},
            # dated after every result on record: nothing the doctor can order follows it
            {"Name": "LATE-SECRET resection", "Sample_Obtained": "", "Details": "LATE-SECRET lobe resected.",
             "Timeline": "T0+P30D", "source_text": "SOURCE-SECRET resection"}]},
        "4_Tx_Response": {
            "Clinical_Response": "Fever settled after drainage. Cough resolved on PLANDRUG-SECRET. "
                                 "The team attributed the mass to ASSESSMENT-SECRET aspiration.",
            "Lab_Response": [study("Complete blood count", "Leukocyte count normal.",
                                        "T0+P10D (after antibiotics)")],
            "Physiologic_Test_Response": [], "Pathology_Response": []},
        "5_Etiology_Dx": [
            {"Phase_Number": 1, "Phase_Name": "PHASE-SECRET one", "Clinical_Assessment": "ASSESSMENT-SECRET two",
             "Lab_Etiology": [study("Complete blood count", "Leukocytes falling.", "T0+P4D (hospital day 4)")],
             "Imaging_Etiology": [study("Chest CT", "The mass has cavitated.", "T0+P4D (hospital day 4)")],
             "Pathology_Etiology": [], "Final_Diagnosis": "FINALDX-SECRET"}],
        "6_Definitive_Plan": {
            "Medication_Definitive": [{"Drug_Name": "PLANDRUG-SECRET", "Indication": "PLAN-SECRET drug",
                                       "Timeline": "T0+P6D"}],
            "Disposition": "PLAN-SECRET discharged",
            "Tx_Response_Followup": [study("Chest CT", "PLAN-SECRET follow-up CT clear.", "T0+P3M"),
                                     study("Complete blood count", "PLAN-SECRET count normal.", "T0+P3M")]},
    }
    case.update(case_over)
    return {"case_id": "PMC1_P2", "pmcid": "PMC1", "gold_diagnosis_article": "Lung abscess",
            "orpha_name": "Rare lung abscess", "rarearena_diagnosis": None,
            "profile": {"Case_Profile": case, "Gold_Answer": "GOLD-SECRET lung abscess"}}


# a corpus of eleven test names: (L1, corpus L2, site, name as written, mentions)
FORMS = [
    ("Imaging", "Computed tomography", "Chest / lungs", "Chest CT", 40),
    ("Imaging", "Computed tomography", "Abdomen (general)", "Abdominal CT", 30),
    ("Imaging", "Computed tomography", "Brain / cranium", "Head CT", 3),
    ("Imaging", "Computed tomography", "", "CT scan", 10),
    ("Imaging", "Computed tomography", "Chest / lungs", "High-resolution CT of the chest", 8),
    ("Imaging", "Radiography & fluoroscopy", "Chest / lungs", "Chest radiograph", 20),
    ("Laboratory", "Hematology", "", "Complete blood count", 50),
    ("Laboratory", "Hematology", "", "Hemoglobin", 20),
    ("Laboratory", "Clinical chemistry", "", "Serum albumin", 30),
    ("Laboratory", "Immunology & autoimmune serology", "", "Serum IgG", 15),
    ("Laboratory", "Immunology & autoimmune serology", "", "Immunoglobulin G", 10),
]
CODES = [("Imaging", "CT", "dcm", "CT", "Computed Tomography"),
         ("Laboratory", "Complete blood count", "loinc", "58410-2", "CBC panel - Blood by Automated count")]


def catalog_file(tmp_path: Path) -> Path:
    """The test catalogue the real builder makes of that corpus."""
    import csv
    path, taxonomy = tmp_path / "catalog.json", tmp_path / "taxonomy"
    if path.exists():
        return path
    taxonomy.mkdir()
    for name, header, rows in (
            ("test_items.csv", ["L1_class", "L2_category", "L3_concept", "anatomy_or_specimen", "L4_surface_form",
                                "n_mentions", "n_cases"], [(l1, l2, "", site, form, n, n) for l1, l2, site, form, n in FORMS]),
            ("concept_ontology.csv", ["L1_class", "L3_concept_local", "code_system", "code", "normalized_concept_name"],
             CODES)):
        with (taxonomy / name).open("w", encoding="utf-8", newline="") as f:
            csv.writer(f).writerows([header, *rows])
    path.write_text(json.dumps(C.build(taxonomy, None)), encoding="utf-8")
    return path


def site_row() -> dict:
    """`phase_row` plus a second CT at presentation, of the abdomen, and a hemoglobin on day 4."""
    row = phase_row()
    case = row["profile"]["Case_Profile"]
    case["2_Initial_Dx"]["Imaging_Initial"].append(study("Abdominal CT", "Normal liver."))
    case["5_Etiology_Dx"][0]["Lab_Etiology"].append(study("Hemoglobin", "Hemoglobin 9 g/dL.", "T0+P4D (hospital day 4)"))
    return row


def unsited_row() -> dict:
    """`phase_row` with CTs whose names state no site: "CT scan" at presentation and on day 4."""
    row = phase_row()
    case = row["profile"]["Case_Profile"]
    case["2_Initial_Dx"]["Imaging_Initial"] = [study("CT scan", "Right lower lobe mass.")]
    case["5_Etiology_Dx"][0]["Imaging_Etiology"] = [study("CT scan", "The mass has cavitated.",
                                                          "T0+P4D (hospital day 4)")]
    return row


def staged_env(tmp_path: Path, row: dict | None = None, hint: bool = True, level: str = "pair", **cfg_kw):
    """An installed environment over one row. `level="test"` orders tests inside a category, over the small
    catalogue of `catalog_file` unless `catalog=` names another (None: the shipped one)."""
    catalog = cfg_kw.pop("catalog", catalog_file(tmp_path) if level == "test" else None)
    G.install(later_hint=hint, image_index=cfg_kw.pop("image_index", tmp_path / "no_index.jsonl"), order_level=level,
              catalog=catalog)
    c = cfg(tmp_path, **cfg_kw)
    ep = S.parse_profile(row or phase_row(), c)
    return S.Env(c, ep), ep, c


def order(env, verb: str, *items: str):
    """What the runner does with one list action: validate, then execute."""
    err = env.validate(verb, list(items), "workup", 1, False, 1)
    assert err is None, err
    return env.execute(verb, list(items))


def refused(env, verb: str, *items: str) -> str | None:
    return env.validate(verb, list(items), "workup", 1, False, 1)


# --------------------------------------------------------------------------- #
# the profile adapter
# --------------------------------------------------------------------------- #

def test_adapted_row_has_the_frozen_layout():
    flat = G.adapt_row(phase_row(), {})
    assert (flat["pmcid"], flat["source_pmcid"]) == ("PMC1_P2", "PMC1")          # unique per patient / the article
    assert (flat["diagnosis"], flat["orpha_name"]) == ("Lung abscess", "Rare lung abscess")
    osce = flat["OSCE_Examination"]
    assert osce["Encounter_Context"] == {"fact_id": "CTX-01", "atomic_fact": "Encounter setting: Emergency department."}
    actor = osce["Patient_Actor"]
    assert set(actor) == set(S.ACTOR_SECTIONS)
    assert actor["Chief_Complaint"] == [{"fact_id": "CC-01", "atomic_fact": "Cough", "duration": "3 weeks",
                                         "onset": "3 weeks before presentation"}]
    assert [f["fact_id"] for f in actor["Medication_History"]] == ["MED-01", "ALG-01"]   # allergies ride here
    exam = flat["Physical_Examination_Findings"]
    assert exam["Vital_Signs"] == [{"location": "Temperature", "findings": "38.2 °C"},
                                   {"location": "Blood Pressure", "findings": "120/80 mmHg"},
                                   {"location": "Weight", "findings": "60 kg"}]              # the null reading is gone
    lab = flat["Laboratory_Test_Results"]
    assert [(it["stage"], it["rank"]) for it in lab] == [("initial", 0), ("tx_response", 1), ("etiology_1", 2)]
    assert lab[0]["findings"] == "Leukocytosis. Results: Leukocytes 13,000 /mm³ (reference 4,000-10,000)."
    assert flat["Post_Baseline_Findings"] == [] and flat["staged"]["schema"] == G.PROFILE_SCHEMA
    assert G.adapt_row(flat) is flat                                              # already adapted: untouched


def test_a_value_the_finding_already_states_is_not_repeated():
    entry = {"Finding": "Hemoglobin was 15 g/dL.", "Results": [
        {"Analyte": "Hemoglobin", "Value": "15", "Unit": "g/dL"},
        {"Analyte": "Leukocytes", "Value": "5", "Unit": "×10⁹/L"}]}        # "5" is inside "15", but not stated
    assert G._findings(entry) == "Hemoglobin was 15 g/dL. Results: Leukocytes 5 ×10⁹/L."


def test_nothing_from_a_hidden_section_reaches_the_adapted_row():
    flat = G.adapt_row(phase_row(), {})
    gold = flat.pop("gold_answer")
    assert gold.startswith("GOLD-SECRET")           # carried for the scorer; no environment code reads it
    blob = json.dumps(flat, ensure_ascii=False)
    for secret in SECRETS:
        assert secret not in blob, secret


def test_a_flat_profile_is_refused(tmp_path):
    old = {"pmcid": "PMC9", "OSCE_Examination": {}, "Imaging_Results": [], "Post_Baseline_Findings": []}
    with pytest.raises(ValueError, match="phase-tree"):
        G.adapt_row(old, {})


@pytest.mark.parametrize("text, kind, seconds, span, context", [
    ("T0", "exact", 0.0, "", ""),
    ("T0+P4D (hospital day 4)", "exact", 345600.0, "4 days", "hospital day 4"),
    ("T0+P4D (Hospital day 4; May 1985)", "exact", 345600.0, "4 days", "hospital day 4; May 1985"),
    ("T0+P4Y (May 1985)", "exact", 4 * 31557600.0, "4 years", "May 1985"),       # a month keeps its capital
    ("T0-P2W", "exact", -1209600.0, "2 weeks", ""),
    ("T0+PT24H", "exact", 86400.0, "24 hours", ""),
    ("T0+P1Y6M", "exact", 31557600.0 + 6 * 2629800.0, "1 year 6 months", ""),
    ("T0+P2.5M", "exact", 2.5 * 2629800.0, "2.5 months", ""),
    ("T0+ (after excision)", "after", None, "", "after excision"),
    ("T0- (Before admission.)", "before", None, "", "before admission"),
    ("T0 (final pathology after colonoscopy; exact interval unreported)", "exact", 0.0, "",
     "final pathology after colonoscopy"),
    ("", "none", None, "", ""),
    ("three days later", "none", None, "", ""),
])
def test_timeline_parsing(text, kind, seconds, span, context):
    when = G.parse_timeline(text)
    assert (when.kind, when.span, when.context) == (kind, span, context)
    assert when.seconds == pytest.approx(seconds) if seconds is not None else when.seconds is None


def test_stage_order_is_the_clock_not_the_container():
    t = G.parse_timeline
    # the initial stage is first even when its own result is dated late
    assert G.order_steps({0: [0], 1: [1]}, {0: t("T0+P30D"), 1: t("T0+P2D")}) == [[0], [1]]
    # an etiology phase dated BEFORE the treatment response is released before it
    assert G.order_steps({0: [0], 1: [1], 2: [2]}, {0: t("T0"), 1: t("T0+P10D"), 2: t("T0+P4D")}) == [[0], [2], [1]]
    # an undated stage stays behind the stage before it; a bare T0 in a later stage is not a date
    assert G.order_steps({0: [0], 1: [1], 2: [2], 3: [3]},
                         {0: t("T0"), 1: t("T0+P10D"), 2: t("T0 (postoperative)"), 3: t("T0+P6D")}
                         ) == [[0], [3], [1], [2]]


# --------------------------------------------------------------------------- #
# release: one stage per order
# --------------------------------------------------------------------------- #

def test_the_first_order_returns_the_initial_stage_only(tmp_path):
    env, ep, _ = staged_env(tmp_path)
    assert type(env) is G.StagedEnv and isinstance(ep, G.StagedEpisode)
    text, _, extras = order(env, "order_tests", CT)
    assert "Chest CT: Right lower lobe mass." in text
    assert "cavitated" not in text and "PLAN-SECRET" not in text
    assert extras["staged"] == {CT: {"stage": 1, "of": 2, "closed": False}}
    # still orderable, and the prompt says so
    assert refused(env, "order_tests", CT) is None
    assert S.render_used_line(env) == f"(none yet)\nLater results on record (order again for the next): order_tests: {CT}"


def test_ordering_again_returns_the_next_stage_then_the_item_closes(tmp_path):
    env, _, _ = staged_env(tmp_path)
    order(env, "order_tests", CT)
    text, _, extras = order(env, "order_tests", CT)
    assert "Chest CT (4 days after presentation; hospital day 4): The mass has cavitated." in text
    assert "Right lower lobe mass" not in text                    # an earlier stage is not served twice
    assert extras["staged"] == {CT: {"stage": 2, "of": 2, "closed": True}}
    err = refused(env, "order_tests", CT)
    assert err.startswith(f"already ordered: ['{CT}']; nothing later is on record")
    assert S.terse_reason(err) == "already done"
    assert S.render_used_line(env) == f"order_tests: {CT.lower()}"


def test_the_definitive_plan_is_never_released_however_often_an_item_is_ordered(tmp_path):
    env, ep, c = staged_env(tmp_path, hint=False)             # hint off: every item can be ordered to exhaustion
    seen = []
    for verb, menu in (("physical_examination", list(S.PE_MENU_MAP)), ("order_tests", list(S.test_pairs(c.menu)))):
        for item in menu:
            while refused(env, verb, item) is None:
                seen.append(env.execute(verb, [item])[0])
    everything = "\n".join(seen)
    assert "cavitated" in everything and "Leukocyte count normal." in everything      # later stages did come out
    for secret in SECRETS:
        assert secret not in everything, secret
    assert all(secret not in f"{r.name} {r.findings}" for r in ep.records for secret in SECRETS)


def test_later_stages_come_out_in_date_order(tmp_path):
    env, ep, _ = staged_env(tmp_path)
    assert [ep.stage_of[rids[0]] for rids in ep.steps[f"test:{CBC}".lower()]] == ["initial", "etiology_1",
                                                                                 "tx_response"]
    first, second, third = (order(env, "order_tests", CBC)[0] for _ in range(3))
    assert "Complete blood count: Leukocytosis." in first
    assert "Complete blood count (4 days after presentation; hospital day 4): Leukocytes falling." in second
    assert "Complete blood count (10 days after presentation; after antibiotics): Leukocyte count normal." in third
    assert refused(env, "order_tests", CBC).startswith("already ordered")


def test_one_action_can_advance_several_items_and_each_keeps_its_own_stage(tmp_path):
    env, _, _ = staged_env(tmp_path)
    order(env, "order_tests", CT)
    text, _, extras = order(env, "order_tests", CT, CBC, XR)
    assert "cavitated" in text and "Leukocytosis." in text and "falling" not in text
    assert f"{XR}: Not available in record." in text
    assert extras["staged"] == {CT: {"stage": 2, "of": 2, "closed": True},
                                CBC: {"stage": 1, "of": 3, "closed": False},
                                XR: {"stage": 0, "of": 0, "closed": True}}
    assert refused(env, "order_tests", XR).startswith("already ordered")      # nothing on record: final, as frozen
    assert refused(env, "order_tests", CBC) is None


def test_without_the_hint_a_repeat_is_how_the_doctor_finds_out(tmp_path):
    env, _, _ = staged_env(tmp_path, hint=False)
    order(env, "order_tests", CT)
    _, _, extras = order(env, "order_tests", CT)
    assert extras["staged"][CT] == {"stage": 2, "of": 2, "closed": False}      # last stage out, item still open
    assert "Later results" not in S.render_used_line(env)
    text, _, extras = order(env, "order_tests", CT)
    assert text.split("\n")[-1] == f"{CT}: {G.NO_LATER_LINE}"
    assert extras["staged"][CT] == {"stage": 0, "of": 2, "closed": True}
    assert refused(env, "order_tests", CT).startswith("already ordered")


def test_an_examination_and_its_order_spelling_are_one_item(tmp_path):
    env, _, _ = staged_env(tmp_path)
    text, _, extras = order(env, "physical_examination", "respiratory")
    assert "respiratory — Right lung base: Crackles." in text
    assert extras["staged"]["respiratory"] == {"stage": 1, "of": 1, "closed": True}
    assert refused(env, "order_tests", f"{S.PE_VIRTUAL_L1}/respiratory").startswith("already ordered")
    assert refused(env, "physical_examination", "respiratory").startswith("already examined")


def test_an_examination_with_no_site_is_filed_by_its_organ_system(tmp_path):
    _, ep, _ = staged_env(tmp_path)
    by_finding = {r.findings: r.category for r in ep.records if r.l1 == "Physical_Examination"}
    assert by_finding["No focal deficit."] == "Neurologic Examination"        # frozen bridge: General (no site named)
    assert by_finding["Pallor."] == "Skin Examination"
    assert by_finding["Crackles."] == "Respiratory Examination"
    assert by_finding["38.2 °C"] == "Vital Signs" and by_finding["Thin and fatigued."] == "General Examination"
    assert S.classify_pe("Neurologic", "") == "General Examination"


def test_an_episode_without_a_plan_is_served_as_frozen(tmp_path):
    """A hand-built sp_consult Episode (tests, viewers, replay) has no stages: everything at once, then closed."""
    G.install(order_level="pair")
    c = cfg(tmp_path)
    ep = S.Episode(pmcid="X", encounter_facts=[], patient_facts=[], fact_index={}, speaker_role="patient",
                   demographics="", records=[S.Record(l1="Imaging", category="Computed Tomography", name="CT a",
                                                      findings="one"),
                                             S.Record(l1="Imaging", category="Computed Tomography", name="CT b",
                                                      findings="two")])
    env = S.Env(c, ep)
    text, _, extras = order(env, "order_tests", CT)
    assert "CT a: one" in text and "CT b: two" in text
    assert extras["staged"] == {CT: {"stage": 1, "of": 1, "closed": True}}
    assert S.render_used_line(env) == f"order_tests: {CT.lower()}"


def test_the_staged_environment_needs_the_live_contract(tmp_path):
    G.install()
    c = cfg(tmp_path, prompt_contract=2)
    with pytest.raises(ValueError, match="prompt_contract 3"):
        S.Env(c, S.parse_profile(phase_row(), cfg(tmp_path)))


# --------------------------------------------------------------------------- #
# pictures: a later study's image, gate and report arrive with its stage
# --------------------------------------------------------------------------- #

def image_case(tmp_path: Path) -> tuple[dict, Path]:
    """Two figures on disk and an image index naming them; the pictured CT sits in the etiology phase."""
    for name in ("f1.png", "f2.png"):
        (tmp_path / name).write_bytes(PNG + name.encode())
    index = tmp_path / "index.jsonl"
    index.write_text(json.dumps({"pmcid": "PMC1", "images": [
        {"image_id": "PMC1_img_1", "order": 1, "label": "Figure 1", "category": "radiology", "local_path": "f1.png",
         "caption": "SOURCE-SECRET caption"},
        {"image_id": "PMC1_img_2", "order": 2, "label": "Figure 2", "category": "radiology", "local_path": "f2.png"},
        {"image_id": "PMC1_img_9", "order": 9, "category": "radiology", "local_path": "unused.png"}]}) + "\n",
        encoding="utf-8")
    row = phase_row()
    row["profile"]["Case_Profile"]["5_Etiology_Dx"][0]["Imaging_Etiology"] = [study(
        "Chest CT", "FIG1A shows a cavity; FIG2A–B show enlarged nodes.", "T0+P4D (hospital day 4)",
        media_evidence=[{"image_id": "PMC1_img_1", "panel_id": "FIG1A", "modality": "ct", "source_order": 1},
                        {"image_id": "PMC1_img_2", "panel_id": "FIG2A", "modality": "ct", "source_order": 2},
                        {"image_id": "PMC1_img_2", "panel_id": "FIG2B", "modality": "ct", "source_order": 3}])]
    return row, index


def test_a_later_study_brings_its_pictures_and_its_report_names_them(tmp_path):
    row, index = image_case(tmp_path)
    env, ep, _ = staged_env(tmp_path, row, image_index=index)
    assert [im["image_id"] for im in G.adapt_row(row, G.load_image_index(index))["images"]] == ["PMC1_img_1",
                                                                                             "PMC1_img_2"]
    # three panels, two figures served whole: two records, one report
    later = [ep.records[i] for i in ep.steps[f"test:{CT}".lower()][1]]
    assert [r.asset_id for r in later] == ["PMC1_img_1", "PMC1_img_2"]
    assert ep.panel_assets == {"FIG1A": "PMC1_img_1", "FIG2A": "PMC1_img_2", "FIG2B": "PMC1_img_2"}

    text, parts, extras = order(env, "order_tests", CT)
    assert "Right lower lobe mass." in text and not parts and not env.returned_assets
    dept = S.specialist_of("Imaging", "Computed Tomography")
    assert "no studies awaiting" in env.validate("consult_specialist", dept, "workup", 1, False, 1)

    text, parts, extras = order(env, "order_tests", CT)
    assert len(parts) == 2 and extras["images"] == 2 and extras["experts_expected"] == [dept]
    assert "[image IMG-1 attached" in text and "[image IMG-2 attached" in text
    assert "cavity" not in text                                # the report waits for the gate and the consult
    env.note_gate(env.returned_assets, "pass")
    report, _, released = env.execute("consult_specialist", dept)
    assert report.split("\n")[1:] == [
        "- Chest CT (4 days after presentation; hospital day 4) (Computed Tomography): "
        "IMG-1 shows a cavity; IMG-2 (A), IMG-2 (B) show enlarged nodes."]
    assert len(released["released"]) == 2 and "FIG" not in report


def test_a_study_whose_pictures_are_withheld_is_one_written_report(tmp_path):
    row, _ = image_case(tmp_path)
    env, ep, _ = staged_env(tmp_path, row)                    # no image index: nothing can be served
    assert len(ep.steps[f"test:{CT}".lower()][1]) == 1
    order(env, "order_tests", CT)
    text, parts, _ = order(env, "order_tests", CT)
    assert not parts
    assert text.split("\n")[1:] == [f"{CT} — Chest CT (4 days after presentation; hospital day 4): "
                                    "image 1A shows a cavity; image 2A, image 2B show enlarged nodes."]


def test_a_whole_figure_another_entry_also_cites_is_never_served(tmp_path):
    """Figure 1 holds the admission CT AND a follow-up CT filed under the definitive plan. Handing the figure over
    whole on the first order would show a result the doctor is never to see."""
    row, index = image_case(tmp_path)
    case = row["profile"]["Case_Profile"]
    case["2_Initial_Dx"]["Imaging_Initial"] = [study(
        "Chest CT", "FIG1A shows a mass.", media_evidence=[{"image_id": "PMC1_img_1", "panel_id": "FIG1A"}])]
    case["6_Definitive_Plan"]["Tx_Response_Followup"] = [study(
        "Chest CT", "PLAN-SECRET FIG1B is clear.", "T0+P3M",
        media_evidence=[{"image_id": "PMC1_img_1", "panel_id": "FIG1B"}])]
    case["5_Etiology_Dx"][0]["Imaging_Etiology"] = [study(
        "Chest CT", "FIG2A shows nodes.", "T0+P4D", media_evidence=[{"image_id": "PMC1_img_2", "panel_id": "FIG2A"}])]
    env, ep, _ = staged_env(tmp_path, row, image_index=index)
    assert [r.asset_id for r in ep.records if r.l1 == "Imaging"] == [None, "PMC1_img_2"]

    first, parts, _ = order(env, "order_tests", CT)
    assert not parts and first.endswith("Chest CT: image 1A shows a mass.")      # the written report, no plate
    second, parts, _ = order(env, "order_tests", CT)
    assert len(parts) == 1 and "[image IMG-1 attached" in second                 # figure 2 is this study's alone


def registry(tmp_path: Path, *rows: tuple[str, str, str]) -> Path:
    """A crop manifest: (image_id, panel label, file under tmp_path)."""
    import pandas as pd
    path = tmp_path / "panel_assets.parquet"
    pd.DataFrame([{"image_id": i, "panel_id": p, "panel_asset_id": f"{i}#{p}", "crop_path": c}
                  for i, p, c in rows]).to_parquet(path, index=False)
    return path


def test_an_unsegmented_figure_is_served_through_its_one_registry_row(tmp_path):
    row, index = image_case(tmp_path)
    # the extraction read both figures whole: no label on one, positions of its own making on the other
    row["profile"]["Case_Profile"]["5_Etiology_Dx"][0]["Imaging_Etiology"] = [study(
        "Chest CT", "A cavity is seen; FIG2_LEFT and FIG2_RIGHT show nodes.", "T0+P4D",
        media_evidence=[{"image_id": "PMC1_img_1"}, {"image_id": "PMC1_img_2", "panel_id": "FIG2_LEFT"},
                        {"image_id": "PMC1_img_2", "panel_id": "FIG2_RIGHT"}])]
    reg = registry(tmp_path, ("PMC1_img_1", "FIG1", "f1.png"), ("PMC1_img_2", "FIG2", "f2.png"))
    env, ep, c = staged_env(tmp_path, row, image_index=index, panel_assets=reg, panel_assets_dir=tmp_path,
                            panel_policy="crops_only")
    # the frozen lookup alone finds neither picture ...
    assert S.resolve_panel_asset(c, "PMC1_img_1", None)[2] == "no_panel_id"
    assert S.resolve_panel_asset(c, "PMC1_img_2", "FIG2_LEFT")[2] == "unbound"
    # ... the registry's one row per figure is the picture, and the audit counts it
    later = [ep.records[i] for i in ep.steps[f"test:{CT}".lower()][1]]
    assert [(r.asset_id, r.panel_status) for r in later] == [("PMC1_img_1#FIG1", "crop"), ("PMC1_img_2#FIG2", "crop")]
    flat = G.adapt_row(row, G.load_image_index(index))
    assert S.panel_coverage([flat], c)["by_status"] == {"crop": 3}
    assert G._BASE_IMAGED is not S.imaged_items

    order(env, "order_tests", CT)
    text, parts, extras = order(env, "order_tests", CT)
    assert len(parts) == 2
    env.note_gate(env.returned_assets, "pass")
    report = env.execute("consult_specialist", extras["experts_expected"][0])[0]
    assert report.endswith("A cavity is seen; IMG-2 (left) and IMG-2 (right) show nodes.")


@pytest.mark.parametrize("label, words", [
    ("FIG1A", "image 1A"), ("FIG3_TOP_LEFT", "image 3 top left"), ("FIG2-1", "image 2 1"),
    ("FIG1_ROW2_COL3", "image 1 row2 col3"), ("FIG4", "image 4")])
def test_plain_panel_words(label, words):
    assert G.plain_panel(label) == words


# --------------------------------------------------------------------------- #
# order level "test": the catalogue of tests inside a category
# --------------------------------------------------------------------------- #

def test_the_catalogue_lists_each_category_from_the_names_the_corpus_uses(tmp_path):
    cat = C.load(catalog_file(tmp_path))
    assert set(cat.data["pairs"]) == set(S.test_pairs(2))
    # CT names its site in 73 of 83 mentions, over several sites: ordered by site. The head CT is too rare to list.
    assert cat.tests(CT) == ["CT of chest / lungs", "CT of abdomen", "CT of other or unspecified region",
                             "High-resolution CT", C.OTHER]
    assert cat.tests(XR) == ["Radiography", C.OTHER]                  # every radiograph is of the chest: one test
    assert cat.tests(CBC) == ["Complete blood count", "Hemoglobin", C.OTHER]
    # "Immunoglobulin G" meets the lexicon's albumin rule first ("globulin"); filed under Immunology it is read
    # as what that category holds
    assert cat.tests("Laboratory/Immunology") == ["Serum immunoglobulins", C.OTHER]
    assert cat.tests("Laboratory/Clinical Chemistry") == ["Albumin / total protein", C.OTHER]
    assert cat.tests("Pathology/Histopathology") == [C.OTHER]         # nothing seen: the catch-all alone
    chest = cat.codes[(CT, "CT of chest / lungs")]
    assert (chest["system"], chest["code"], chest["site"], chest["n"]) == ("dcm", "CT", "Chest / lungs", 40)
    assert cat.codes[(CT, "CT of other or unspecified region")]["n"] == 13       # no site named, and the head CTs
    assert cat.codes[(CBC, "Complete blood count")]["code"] == "58410-2"
    # a concept every name of which is also another's only narrows it (here "CT scan" is all of "Unspecified imaging")
    assert cat.data["narrows"]["Imaging"] == {"High-resolution CT": ["CT"], "Unspecified imaging": ["CT"]}
    assert C.Catalog(json.loads(catalog_file(tmp_path).read_text(encoding="utf-8"))).sha == cat.sha


def test_a_study_is_named_by_its_category_its_concept_and_the_site_in_its_name(tmp_path):
    cat = C.load(catalog_file(tmp_path))

    def ct(name: str, test_type: str = "") -> str:
        return cat.name_test("Imaging", "Computed Tomography", name, test_type)
    assert ct("Chest CT") == "CT of chest / lungs"
    assert ct("Contrast-enhanced CT of the abdomen") == "CT of abdomen"
    assert ct("CT scan") == "CT of other or unspecified region"                  # no site stated
    assert ct("Head CT") == "CT of other or unspecified region"                  # a site too rare to be listed
    assert ct("High-resolution CT of the chest") == "High-resolution CT"         # the narrower concept keeps its name
    assert ct("Bone scan") == C.OTHER                                            # no concept of this category
    # the profile's test type names the test when the name names none; the site is the name's alone
    assert ct("Follow-up study", "Chest CT") == "CT of other or unspecified region"
    assert cat.name_test("Imaging", "Computed Radiography", "Chest radiograph") == "Radiography"
    assert cat.name_test("Laboratory", "Immunology", "Immunoglobulin G") == "Serum immunoglobulins"
    assert cat.name_test("Laboratory", "No Such Category", "Hemoglobin") == C.OTHER
    assert cat.rest_of(CT, "CT of chest / lungs") == "CT of other or unspecified region"
    assert cat.rest_of(CT, "High-resolution CT") is None and cat.rest_of(CT, "CT of other or unspecified region") is None

    def cts(name: str) -> list[str]:
        return cat.name_tests("Imaging", "Computed Tomography", name)
    # a name that states several listed sites is on the list under each of them; `name_test` is the first
    assert cts("CT of the chest and abdomen") == ["CT of chest / lungs", "CT of abdomen"]
    assert cts("Head and abdominal CT") == ["CT of abdomen"]                     # the head is not on the list
    assert cts("Head CT") == ["CT of other or unspecified region"] and cts("Bone scan") == [C.OTHER]
    # a name that is its test and nothing more states no site; one with a word of its own states something
    plain = {name: cat.unsited("Imaging", "Computed Tomography", name) for name in (
        "CT scan", "Contrast-enhanced CT", "Repeat CT", "Computed tomography (CT)", "Head CT", "Thigh CT", "Chest CT",
        "High-resolution CT of the chest", "Bone scan")}
    assert [name for name, yes in plain.items() if yes] == ["CT scan", "Contrast-enhanced CT", "Repeat CT",
                                                            "Computed tomography (CT)"]
    assert cat.unsited("Imaging", "Computed Tomography", "Follow-up study", "Chest CT")
    assert not cat.unsited("Imaging", "Computed Radiography", "Radiograph")      # radiography is one test here


def test_what_the_doctor_types_is_read_against_the_list(tmp_path):
    cat = C.load(catalog_file(tmp_path))
    assert cat.resolve(CT, "ct of CHEST/lungs") == "CT of chest / lungs"         # case and punctuation
    assert cat.resolve(CT, "chest CT") == "CT of chest / lungs"                  # the one name that holds every word
    assert cat.resolve(CT, "CT of abdomenn") == "CT of abdomen"                  # one close spelling
    assert cat.resolve(CT, "CT") is None                                         # four names hold it: no answer
    assert cat.resolve(CT, "MRI of brain") is None
    assert cat.resolve("Pathology/Histopathology", "other test in this category") == C.OTHER


def test_the_shipped_catalogue_covers_the_menu_and_its_own_example_parses():
    cat = C.load()
    assert set(cat.data["pairs"]) == set(S.test_pairs(2))
    for pair in S.test_pairs(2):
        tests = cat.tests(pair)
        assert tests[-1] == C.OTHER and len({C.canon(t) for t in tests}) == len(tests) <= 30, pair
        assert not any(C._FORBIDDEN.search(t) for t in tests), pair
    G.install()
    pa = S.parse_doctor_ex(_act(f"order_tests: {cat.example}"), 3, menu=2)
    assert pa.error is None and not pa.dropped and len(pa.payload) == 3
    assert all(G.split_item(x)[1] in cat.tests(G.split_item(x)[0]) for x in pa.payload)


# --------------------------------------------------------------------------- #
# order level "test": the order
# --------------------------------------------------------------------------- #

def test_a_test_level_order_is_parsed_into_category_and_test(tmp_path):
    G.install(catalog=catalog_file(tmp_path))

    def read(action: str) -> S.ParsedAction:
        return S.parse_doctor_ex(_act(action), 3, menu=2)
    pa = read(f"order_tests: {CT}: CT of chest / lungs, CT of abdomen; {CBC}: Complete blood count")
    assert (pa.error, pa.verb, pa.dropped, pa.normalized) == (None, "order_tests", (), ())
    assert pa.payload == [CHEST, ABDOMEN, BLOOD]
    # every item written in full, as the workup log prints an order back
    assert read(f"order_tests: {CHEST}, {ABDOMEN}, {BLOOD}").payload == [CHEST, ABDOMEN, BLOOD]
    # categories alone: the frozen parser's answer, untouched
    assert read(f"order_tests: {CT}, {CBC}").payload == [CT, CBC]
    assert read("order_tests: Complete blood count").payload == [CBC]             # a test's name leads to its category
    # other words for a listed test are read against the list, and the spelling goes on the ledger
    pa = read("order_tests: CT: chest ct")
    assert pa.payload == [CHEST] and set(pa.normalized) == {"item_l2_synonym", "test_spelling"}
    # a name its list does not hold is handed over as dropped, under its category
    pa = read(f"order_tests: {CT}: CT of the foot; {CBC}: Complete blood count")
    assert pa.payload == [BLOOD] and pa.dropped == (f"{CT}: CT of the foot",)
    # a category left without a test stands as the bare category — unless the order gives it a test elsewhere
    assert read(f"order_tests: {CT}: ; {CBC}: Complete blood count").payload == [CT, BLOOD]
    assert read(f"order_tests: {CHEST}; {CT}, {CBC}").payload == [CHEST, CBC]
    # an examination can still ride an order
    pa = read(f"order_tests: {ABDOMEN}, {S.PE_VIRTUAL_L1}/respiratory")
    assert pa.payload == [ABDOMEN, f"{S.PE_VIRTUAL_L1}/respiratory"] and "pe_in_order" in pa.normalized
    assert read(f"order_tests — {ABDOMEN}").payload == [ABDOMEN]
    assert read("physical_examination: respiratory").payload == ["respiratory"]


def test_only_the_tests_chosen_are_returned_each_with_its_own_stages(tmp_path):
    env, ep, _ = staged_env(tmp_path, site_row(), level="test")
    assert ep.order_level == "test" and env.catalog is not None
    assert sorted(set(ep.test_of.values())) == ["CT of abdomen", "CT of chest / lungs", "Complete blood count",
                                                "Hemoglobin"]
    text, _, extras = order(env, "order_tests", CHEST, BLOOD)
    assert f"{CHEST} — Chest CT: Right lower lobe mass." in text
    assert f"{BLOOD} — Complete blood count: Leukocytosis." in text
    assert all(later not in text for later in ("Normal liver", "Hemoglobin 9", "cavitated", "falling"))
    assert extras["staged"] == {CHEST: {"stage": 1, "of": 2, "closed": False},
                                BLOOD: {"stage": 1, "of": 3, "closed": False}}
    assert S.render_used_line(env) == ("(none yet)\nLater results on record (order again for the next): "
                                       f"order_tests: {CHEST}, {BLOOD}")
    # the other test of the category is an item of its own; the first one moves to its next stage
    text, _, extras = order(env, "order_tests", ABDOMEN, CHEST)
    assert f"{ABDOMEN} — Abdominal CT: Normal liver." in text and "The mass has cavitated." in text
    assert extras["staged"] == {ABDOMEN: {"stage": 1, "of": 1, "closed": True},
                                CHEST: {"stage": 2, "of": 2, "closed": True}}
    assert refused(env, "order_tests", ABDOMEN).startswith(f"already ordered: ['{ABDOMEN}']; nothing later is on record")
    # a test first obtained late in the case: its first order returns it, dated
    text, _, _ = order(env, "order_tests", HGB)
    assert f"{HGB} — Hemoglobin (4 days after presentation; hospital day 4): Hemoglobin 9 g/dL." in text
    # a test the case does not hold is final, as a category is in sp_consult
    text, _, extras = order(env, "order_tests", HRCT)
    assert text.split("\n")[-1] == f"{HRCT}: Not available in record."
    assert extras["staged"] == {HRCT: {"stage": 0, "of": 0, "closed": True}}
    assert refused(env, "order_tests", HRCT).startswith("already ordered")
    assert refused(env, "order_tests", BLOOD) is None


def test_an_order_is_checked_category_by_category(tmp_path):
    env, _, _ = staged_env(tmp_path, site_row(), level="test", rule_violation="forfeit")
    assert refused(env, "order_tests", CT).startswith(f"no test chosen under ['{CT}']; choose 1-3 tests of each")
    assert refused(env, "order_tests", CHEST, CT).startswith(f"no test chosen under ['{CT}']")      # never an item
    assert refused(env, "order_tests", f"{CT}: CT of the foot").startswith(f"unknown tests ['{CT}: CT of the foot']")
    assert refused(env, "order_tests", "Imaging/Nonsense: X").startswith("unknown test pairs ['Imaging/Nonsense']")
    assert refused(env, "order_tests") == "give 1-3 L1/L2 test pairs from the menu, e.g. Laboratory/Hematology"
    four = [f"{pair}: {C.OTHER}" for pair in (CT, XR, CBC, "Laboratory/Immunology")]
    assert refused(env, "order_tests", *four) == "at most 3 test categories per action"
    assert refused(env, "order_tests", *four[:3]) is None
    many = [CHEST, ABDOMEN, HRCT, f"{CT}: {C.OTHER}"]
    assert refused(env, "order_tests", *many) == f"at most 3 tests per category ({CT})"
    assert refused(env, "order_tests", *many[:3], BLOOD, HGB) is None            # 3 tests of one category, 2 of another
    # the strict environment refuses an order one of whose names the parser could not place
    err = env.validate("order_tests", [BLOOD], "workup", 1, False, 1, dropped=(f"{CT}: CT of the foot",))
    assert err == f"unknown test '{CT}: CT of the foot'; use the exact names on the list of its category"
    assert S.forfeit_class(err) == "rule" and S.forfeit_class(refused(env, "order_tests")) == "format"
    # an examination typed inside an order is still one
    assert refused(env, "order_tests", f"{S.PE_VIRTUAL_L1}/respiratory", CHEST) is None


def test_the_lenient_environment_runs_the_admissible_part_of_an_order(tmp_path):
    env, _, _ = staged_env(tmp_path, site_row(), level="test")
    order(env, "order_tests", ABDOMEN)                                           # one stage on record: closed
    items = [ABDOMEN, CT, CHEST, f"{CT}: CT of the foot", BLOOD, f"{XR}: Radiography", f"Laboratory/Immunology: {C.OTHER}",
             HRCT, UNSITED, f"{CT}: {C.OTHER}"]
    kept, notes = env.prepare_list("order_tests", items, dropped=(f"{CBC}: CBC", "Foo"))
    assert kept == [CHEST, BLOOD, f"{XR}: Radiography", HRCT, UNSITED]
    assert notes == [f"{ABDOMEN}: already ordered, skipped",
                     f"{CT}: no test chosen from its list, skipped",
                     f"{CT}: CT of the foot: not on the list, skipped",
                     f"at most 3 test categories per action: Laboratory/Immunology: {C.OTHER} not taken",
                     f"at most 3 tests per category: {CT}: {C.OTHER} not taken",
                     f"{CBC}: CBC: not on the list, skipped", "Foo: not on the menu, skipped"]
    assert env.validate("order_tests", kept, "workup", 1, False, 1) is None


def answered(item: str) -> str:
    """The line an order of a site gets when its test's unsited entry is returned in its place."""
    return (f"{item}: Not available in record. The record holds a study of this kind that does not state its region; "
            f"it is returned as {UNSITED}.")


def test_a_study_that_states_no_site_is_returned_as_what_it_is(tmp_path):
    env, ep, _ = staged_env(tmp_path, unsited_row(), level="test")
    assert f"test:{UNSITED}".lower() in ep.steps and f"test:{CHEST}".lower() not in ep.steps
    assert [ep.records[i].name.split(" (")[0] for i in sorted(ep.unsited)] == ["CT scan", "CT scan"]
    # the doctor asks for a CT of the abdomen; the record holds a CT and does not say of what. It is returned,
    # under the entry it is filed with: no study goes out under a region its own name does not state
    text, _, extras = order(env, "order_tests", ABDOMEN, HRCT)
    assert text.split("\n")[1:] == [answered(ABDOMEN), f"{UNSITED} — CT scan: Right lower lobe mass.",
                                    f"{HRCT}: Not available in record."]         # a test of its own, not a site of CT
    assert extras["ordered_items"] == [UNSITED, HRCT]                # what the integrity gate is told was ordered
    assert extras["staged"] == {UNSITED: {"stage": 1, "of": 2, "closed": False},
                                HRCT: {"stage": 0, "of": 0, "closed": True},
                                ABDOMEN: {"stage": 0, "of": 0, "closed": True, "answered_by": UNSITED}}
    assert refused(env, "order_tests", ABDOMEN).startswith(f"already ordered: ['{ABDOMEN}']")       # it was final
    assert S.render_used_line(env).endswith(f"Later results on record (order again for the next): order_tests: {UNSITED}")
    assert G.listing_notes(env, CT) == {"CT of abdomen": "already used", "High-resolution CT": "already used",
                                        "CT of other or unspecified region": "a later result is on record"}
    # the entry itself returns the next one; after that no site is answered any more
    text, _, extras = order(env, "order_tests", UNSITED)
    assert text.split("\n")[1:] == [f"{UNSITED} — CT scan (4 days after presentation; hospital day 4): "
                                    "The mass has cavitated."]
    assert extras["staged"] == {UNSITED: {"stage": 2, "of": 2, "closed": True}}
    text, _, extras = order(env, "order_tests", CHEST)
    assert text.split("\n")[1:] == [f"{CHEST}: Not available in record."]
    assert extras["staged"] == {CHEST: {"stage": 0, "of": 0, "closed": True}}


def test_one_unsited_study_answers_every_site_of_one_order_once(tmp_path):
    env, _, _ = staged_env(tmp_path, unsited_row(), level="test")
    text, _, extras = order(env, "order_tests", CHEST, BLOOD, ABDOMEN)
    lines = text.split("\n")[1:]
    assert lines[:3] == [answered(CHEST), answered(ABDOMEN), f"{UNSITED} — CT scan: Right lower lobe mass."]
    assert len(lines) == 4 and lines[3].startswith(f"{BLOOD} — Complete blood count: Leukocytosis.")
    assert extras["ordered_items"] == [UNSITED, BLOOD]
    assert extras["staged"][UNSITED] == {"stage": 1, "of": 2, "closed": False}
    assert extras["staged"][CHEST] == extras["staged"][ABDOMEN] == {"stage": 0, "of": 0, "closed": True,
                                                                    "answered_by": UNSITED}
    assert refused(env, "order_tests", CHEST).startswith("already ordered") and refused(env, "order_tests", UNSITED) is None


def test_a_site_ordered_beside_the_unsited_entry_is_not_answered_by_it(tmp_path):
    env, _, _ = staged_env(tmp_path, unsited_row(), level="test")
    text, _, extras = order(env, "order_tests", ABDOMEN, UNSITED)
    assert text.split("\n")[1:] == [f"{ABDOMEN}: Not available in record.", f"{UNSITED} — CT scan: Right lower lobe mass."]
    assert extras["staged"] == {ABDOMEN: {"stage": 0, "of": 0, "closed": True},
                                UNSITED: {"stage": 1, "of": 2, "closed": False}}


def test_only_a_name_that_states_nothing_answers_another_site(tmp_path):
    row = phase_row()
    case = row["profile"]["Case_Profile"]
    case["2_Initial_Dx"]["Imaging_Initial"] = [study("Head CT", "No hemorrhage."), study("CT scan", "Right lower lobe mass.")]
    case["5_Etiology_Dx"][0]["Imaging_Etiology"] = []
    env, ep, _ = staged_env(tmp_path, row, level="test")
    assert [ep.records[i].name for i in ep.unsited] == ["CT scan"]
    # the head CT states its region — not the one asked for, and not on the list: it stays where its name puts it
    text, _, extras = order(env, "order_tests", CHEST)
    assert text.split("\n")[1:] == [answered(CHEST), f"{UNSITED} — CT scan: Right lower lobe mass."]
    assert extras["staged"][UNSITED] == {"stage": 1, "of": 1, "closed": False}
    text, _, extras = order(env, "order_tests", ABDOMEN)
    assert text.split("\n")[1:] == [f"{ABDOMEN}: Not available in record."]
    text, _, extras = order(env, "order_tests", UNSITED)
    assert text.split("\n")[1:] == [f"{UNSITED} — Head CT: No hemorrhage."]
    assert extras["staged"] == {UNSITED: {"stage": 1, "of": 1, "closed": True}}


def test_a_site_the_case_holds_is_served_from_its_own_studies(tmp_path):
    row = site_row()
    row["profile"]["Case_Profile"]["5_Etiology_Dx"][0]["Imaging_Etiology"] = [study("CT scan", "The mass has cavitated.",
                                                                                 "T0+P4D (hospital day 4)")]
    env, _, _ = staged_env(tmp_path, row, level="test")
    text, _, extras = order(env, "order_tests", CHEST, ABDOMEN)
    assert "Right lower lobe mass." in text and "Normal liver." in text and "cavitated" not in text
    assert extras["staged"] == {CHEST: {"stage": 1, "of": 1, "closed": True}, ABDOMEN: {"stage": 1, "of": 1, "closed": True}}
    # the unsited CT of day 4 is not a later result of either: it is under the entry its name puts it in
    text, _, extras = order(env, "order_tests", f"{CT}: {C.OTHER}", UNSITED)
    assert text.split("\n")[1:] == [f"{CT}: {C.OTHER}: Not available in record.",
                                    f"{UNSITED} — CT scan (4 days after presentation; hospital day 4): "
                                    "The mass has cavitated."]
    assert extras["staged"][UNSITED] == {"stage": 1, "of": 1, "closed": True}


def both_row() -> dict:
    """`phase_row` whose day-4 CT is of two listed sites: "CT of the chest and abdomen"."""
    row = phase_row()
    row["profile"]["Case_Profile"]["5_Etiology_Dx"][0]["Imaging_Etiology"] = [study(
        "CT of the chest and abdomen", "The mass has cavitated; normal liver.", "T0+P4D (hospital day 4)")]
    return row


BOTH = "CT of the chest and abdomen (4 days after presentation; hospital day 4): The mass has cavitated; normal liver."


def test_a_study_of_several_sites_answers_each_and_is_returned_once(tmp_path):
    env, ep, _ = staged_env(tmp_path, both_row(), level="test")
    chest, abdomen = (ep.steps[f"test:{item}".lower()] for item in (CHEST, ABDOMEN))
    assert len(chest) == 2 and abdomen == [chest[1]]                 # one record, in the stages of both sites
    assert ep.later_of[chest[1][0]] == (f"test:{CHEST}".lower(), 1) and ep.records[chest[1][0]].name.count("(") == 1
    # ordered as the abdomen it is a CT of the abdomen: the name says so
    text, _, extras = order(env, "order_tests", ABDOMEN)
    assert text.split("\n")[1:] == [f"{ABDOMEN} — {BOTH}"]
    assert extras["staged"] == {ABDOMEN: {"stage": 1, "of": 1, "closed": True}}
    # ... and the chest has one study left, not two
    text, _, extras = order(env, "order_tests", CHEST)
    assert text.split("\n")[1:] == [f"{CHEST} — Chest CT: Right lower lobe mass."]
    assert extras["staged"] == {CHEST: {"stage": 1, "of": 2, "closed": True}}
    assert "Later results" not in S.render_used_line(env) and refused(env, "order_tests", CHEST).startswith("already ordered")


def test_a_site_left_open_closes_when_another_site_takes_its_study(tmp_path):
    env, _, _ = staged_env(tmp_path, both_row(), level="test")
    _, _, extras = order(env, "order_tests", CHEST)
    assert extras["staged"] == {CHEST: {"stage": 1, "of": 2, "closed": False}}
    assert S.render_used_line(env).endswith(f"order_tests: {CHEST}")
    text, _, _ = order(env, "order_tests", ABDOMEN)
    assert f"{ABDOMEN} — {BOTH}" in text
    assert "Later results" not in S.render_used_line(env)
    assert refused(env, "order_tests", CHEST).startswith(f"already ordered: ['{CHEST}']; nothing later is on record")
    assert G.listing_notes(env, CT) == {"CT of chest / lungs": "already used", "CT of abdomen": "already used"}


def test_another_site_of_a_study_already_returned_is_told_so(tmp_path):
    env, _, _ = staged_env(tmp_path, both_row(), level="test")
    order(env, "order_tests", CHEST)
    text, _, _ = order(env, "order_tests", CHEST)
    assert text.split("\n")[1:] == [f"{CHEST} — {BOTH}"]
    text, _, extras = order(env, "order_tests", ABDOMEN)
    assert text.split("\n")[1:] == [f"{ABDOMEN}: Same study as {CHEST}, already returned."]
    assert extras["staged"] == {ABDOMEN: {"stage": 0, "of": 1, "closed": True}}
    assert refused(env, "order_tests", ABDOMEN).startswith("already ordered")


def test_two_sites_of_one_study_in_one_order_and_with_the_hint_off(tmp_path):
    env, _, _ = staged_env(tmp_path, both_row(), level="test", hint=False)
    text, _, extras = order(env, "order_tests", ABDOMEN, CHEST)
    assert text.split("\n")[1:] == [f"{ABDOMEN} — {BOTH}", f"{CHEST} — Chest CT: Right lower lobe mass."]
    assert extras["staged"] == {ABDOMEN: {"stage": 1, "of": 1, "closed": False}, CHEST: {"stage": 1, "of": 2, "closed": False}}
    # hint off: an item is closed by the order that finds nothing new, and is told what it found
    text, _, extras = order(env, "order_tests", CHEST, ABDOMEN)
    assert text.split("\n")[1:] == [f"{CHEST}: {G.NO_LATER_LINE}", f"{ABDOMEN}: {G.NO_LATER_LINE}"]
    assert extras["staged"] == {CHEST: {"stage": 0, "of": 2, "closed": True}, ABDOMEN: {"stage": 0, "of": 1, "closed": True}}


def test_a_list_says_nothing_about_the_case(tmp_path):
    env, _, _ = staged_env(tmp_path, site_row(), level="test")
    cat = env.catalog
    assert G.listing_notes(env, CT) == {} and G.listing_notes(env, CBC) == {}
    fresh = G.render_listing(cat, [CT, CBC])
    assert fresh.split("\n") == [
        "Tests that can be ordered under the categories you named. The list of a category is the same for every "
        "patient: it does not say what this patient's record holds.",
        "", CT, "  - CT of chest / lungs", "  - CT of abdomen", "  - CT of other or unspecified region",
        "  - High-resolution CT", f"  - {C.OTHER}",
        "", CBC, "  - Complete blood count", "  - Hemoglobin", f"  - {C.OTHER}", "",
        "Nothing has been ordered yet. Choose 1-3 tests per category, by their exact names; a category you no longer "
        "want can be left out. Answer as before, with your <reasoning> and one <action> that names every test you "
        "order, in this form:",
        "<action>order_tests: Laboratory/Hematology: Complete blood count, Hemoglobin; "
        "Imaging/Computed Tomography: CT of chest / lungs</action>"]
    # what the doctor's own orders settled is all a later list adds
    order(env, "order_tests", CHEST, ABDOMEN)
    notes = {CT: G.listing_notes(env, CT)}
    assert notes == {CT: {"CT of chest / lungs": "a later result is on record", "CT of abdomen": "already used"}}
    later = G.render_listing(cat, [CT], notes, 2, 1, unlisted=[CBC], unknown=(f"{CT}: CT of the foot",))
    assert later.startswith("Tests that can be ordered under the category you named.")
    assert "  - CT of chest / lungs (a later result is on record)\n  - CT of abdomen (already used)\n" in later
    assert f"Not listed (at most 2 categories per action): {CBC}.\nNot recognised: {CT}: CT of the foot.\n" in later
    assert "Choose 1-1 tests per category" in later


def test_every_listed_test_can_be_ordered_to_exhaustion_without_a_hidden_result(tmp_path):
    env, ep, c = staged_env(tmp_path, site_row(), hint=False, level="test", catalog=None)      # the shipped catalogue
    seen = []
    for pair in S.test_pairs(c.menu):
        for test in env.catalog.tests(pair):
            item = f"{pair}: {test}"
            while refused(env, "order_tests", item) is None:
                seen.append(env.execute("order_tests", [item])[0])
    everything = "\n".join(seen)
    for served in ("Right lower lobe mass.", "The mass has cavitated.", "Normal liver.", "Leukocytosis.",
                   "Leukocytes falling.", "Leukocyte count normal.", "Hemoglobin 9 g/dL."):
        assert everything.count(served) == 1, served                 # every result reachable, none served twice
    for secret in SECRETS:
        assert secret not in everything, secret


# --------------------------------------------------------------------------- #
# the whole loop, a scripted doctor
# --------------------------------------------------------------------------- #

class _Doctor:
    model = "scripted"

    def __init__(self, script):
        self.script = list(script)
        self.prompts: list[str] = []
        self.calls: list[list[str]] = []          # every conversation it was handed, as text

    def complete(self, messages, pmcid, phase, step=None):
        said = [m["content"] if isinstance(m["content"], str) else m["content"][0]["text"] for m in messages]
        self.prompts.append(said[0])
        self.calls.append(said)
        return self.script.pop(0) if self.script else \
            "<reasoning>r</reasoning><action>final_diagnosis: lung abscess</action>"


class _Patient:
    model = "scripted"

    def complete(self, messages, pmcid, phase, step=None):
        return json.dumps({"answer": "ok", "used_fact_ids": [], "unknown_topics": []})


def _act(action: str) -> str:
    return f"<reasoning>r</reasoning><action>{action}</action>"


def test_an_episode_end_to_end(tmp_path):
    G.install(image_index=tmp_path / "no_index.jsonl", order_level="pair")
    c = cfg(tmp_path)
    doctor = _Doctor([_act("begin_workup"), _act(f"order_tests: {CT}"), _act(f"order_tests: {CT}"),
                      _act(f"order_tests: {CT}"), _act("final_diagnosis: lung abscess")])
    rec = S.run_episode(c, phase_row(), doctor, _Patient(), [])

    orders = [t for t in rec["turns"] if t["verb"] == "order_tests"]
    assert "Right lower lobe mass." in orders[0]["observation"] and "cavitated" not in orders[0]["observation"]
    assert orders[0]["staged"] == {CT: {"stage": 1, "of": 2, "closed": False}}
    assert "The mass has cavitated." in orders[1]["observation"]
    assert orders[1]["staged"] == {CT: {"stage": 2, "of": 2, "closed": True}}
    # the third order of a closed item is refused by the frozen validator: nothing is served, nothing is re-served
    assert len(orders) == 2 and [t["verb"] for t in rec["turns"]].count("final_diagnosis") == 1
    third = rec["turns"][3]
    assert third["verb"] != "order_tests" and "already ordered" in third["error"]
    assert "cavitated" not in str(third.get("observation")) and "mass" not in str(third.get("observation"))
    assert rec["final"]["diagnosis"] == "lung abscess"

    assert rec["meta"] == {"pmcid": "PMC1_P2", "harness": G.HARNESS_TAG, "source_pmcid": "PMC1"}
    assert rec["budgets"]["staged_release"] == "stage" and rec["budgets"]["later_hint"] is True
    assert rec["budgets"]["order_level"] == "pair" and "test_catalog" not in rec["budgets"]
    assert "test_listings" not in rec["metrics"] and all("test_listing" not in t for t in rec["turns"])
    assert rec["metrics"]["later_stages_on_record"] == 3            # CT: 1, blood count: 2
    assert rec["metrics"]["later_stages_released"] == 1

    workup = [p for p in doctor.prompts if "order_tests" in p]
    assert all("results follow the case chronology" in p for p in workup)
    assert all(G.FROZEN_RULE not in p for p in doctor.prompts)
    assert any(f"Later results on record (order again for the next): order_tests: {CT}" in p for p in workup)
    for secret in SECRETS:
        assert all(secret not in p for p in doctor.prompts), secret
        assert secret not in json.dumps(rec, ensure_ascii=False), secret


def test_naming_a_category_brings_its_list_and_the_choice_is_the_turn(tmp_path):
    path = catalog_file(tmp_path)
    G.install(image_index=tmp_path / "no_index.jsonl", catalog=path)
    c = cfg(tmp_path, validation_retries=1, rule_violation="forfeit")
    doctor = _Doctor([_act("begin_workup"),
                      _act(f"order_tests: {CT}, {CBC}"),                          # turn 2: two categories ...
                      _act(f"order_tests: {CT}: CT of chest / lungs; {CBC}: Complete blood count"),   # ... the choice
                      _act(f"order_tests: {CHEST}"),                              # turn 3: a test named outright
                      _act(f"order_tests: {CT}: CT of the foot"),                 # turn 4: not on the list -> the list
                      _act(f"order_tests: {CT}: MRI of the foot"),                #   still not: the loop refuses it
                      _act(f"order_tests: {ABDOMEN}"),                            #   the corrected order
                      _act("final_diagnosis: lung abscess")])
    rec = S.run_episode(c, site_row(), doctor, _Patient(), [])
    assert not doctor.script and getattr(G._LOCAL, "session", None) is None

    turns = rec["turns"]
    assert [t["verb"] for t in turns] == ["begin_workup", "order_tests", "order_tests", "order_tests", "final_diagnosis"]
    first, second, third = turns[1:4]
    # one order, one turn of the budget, whatever was shown on the way
    assert first["payload"] == [CHEST, BLOOD] and first["remaining"] == c.max_workup_turns - 1
    assert first["test_listing"] == [{"categories": [CT, CBC], "think": "r"}]
    assert "Chest CT: Right lower lobe mass." in first["observation"] and "Leukocytosis." in first["observation"]
    assert "Normal liver" not in first["observation"]              # the abdominal CT of the same category: not chosen
    assert first["staged"] == {CHEST: {"stage": 1, "of": 2, "closed": False}, BLOOD: {"stage": 1, "of": 3, "closed": False}}
    assert "test_listing" not in second and "The mass has cavitated." in second["observation"]
    assert third["payload"] == [ABDOMEN] and third["remaining"] == c.max_workup_turns - 3
    assert third["test_listing"] == [{"categories": [CT], "think": "r",
                                      "notes": {CT: {"CT of chest / lungs": "already used"}},
                                      "unknown": [f"{CT}: CT of the foot"]}]

    assert rec["budgets"]["order_level"] == "test" and rec["budgets"]["test_catalog"] == C.load(path).sha
    assert (rec["budgets"]["max_test_categories"], rec["budgets"]["max_tests_per_category"]) == (3, 3)
    assert rec["metrics"]["test_listings"] == 2 and rec["metrics"]["later_stages_released"] == 1

    # what the doctor was shown: the list inside the turn, the loop's refusal with the list still in view ...
    choice, refusal = doctor.calls[2], doctor.calls[6]
    assert len(choice) == 3 and choice[1] == _act(f"order_tests: {CT}, {CBC}")
    assert choice[2].startswith("Tests that can be ordered under the categories you named.")
    assert f"\n{CT}\n  - CT of chest / lungs\n  - CT of abdomen\n" in choice[2]
    assert len(refusal) == 5 and refusal[2].startswith("Tests that can be ordered under the category you named.")
    assert f"Not recognised: {CT}: CT of the foot." in refusal[2] and "(already used)" in refusal[2]
    assert refusal[4].startswith(f"Rejected: unknown test '{CT}: MRI of the foot'; use the exact names on the list")
    # ... and never afterwards: a list does not enter the workup log, the order does
    assert all("Tests that can be ordered" not in p for p in doctor.prompts)
    workup = [p for p in doctor.prompts if "<action>order_tests" in p]
    assert all("you are then shown, at no cost, the tests that can be ordered" in p for p in workup)
    assert f"order_tests: {CHEST}, {BLOOD}" in doctor.prompts[-1]
    for secret in SECRETS:
        assert all(secret not in said for call in doctor.calls for said in call), secret
        assert secret not in json.dumps(rec, ensure_ascii=False), secret


def test_the_integrity_gate_is_told_what_a_picture_was_returned_as(tmp_path):
    """A CT that states no region, with its picture, ordered as a CT of the abdomen. The gate compares the picture
    with what was ordered: it must be given the entry the study was returned under, not a region nobody stated."""
    row, index = image_case(tmp_path)
    case = row["profile"]["Case_Profile"]
    case["2_Initial_Dx"]["Imaging_Initial"] = [study(
        "CT scan", "FIG1A shows a mass.", media_evidence=[{"image_id": "PMC1_img_1", "panel_id": "FIG1A"}])]
    case["5_Etiology_Dx"][0]["Imaging_Etiology"] = []
    G.install(image_index=index, catalog=catalog_file(tmp_path))
    doctor = _Doctor([_act("begin_workup"), _act(f"order_tests: {ABDOMEN}"), _act("gate_verdict: pass"),
                      _act("final_diagnosis: lung abscess")])
    rec = S.run_episode(cfg(tmp_path), row, doctor, _Patient(), [])
    assert [t["verb"] for t in rec["turns"]] == ["begin_workup", "order_tests", "gate_verdict", "final_diagnosis"]
    ordered, gate = rec["turns"][1], rec["turns"][2]
    assert ordered["payload"] == [ABDOMEN] and ordered["images"] == 1
    assert ordered["observation"].split("\n")[1:] == [
        answered(ABDOMEN),
        f"{UNSITED} — CT scan: [image IMG-1 attached — integrity check next; once it passes, consult the matching "
        "specialist for the written interpretation]"]
    assert ordered["staged"][ABDOMEN]["answered_by"] == UNSITED
    assert gate["gate"]["verdict"] == "pass" and gate["gate"]["gt_mismatch"] is False
    check = next(p for p in doctor.prompts if p.startswith("EVIDENCE INTEGRITY CHECK"))
    assert f"\nYou ordered: {UNSITED}\n" in check and "CT of abdomen" not in check
    assert "Returned: IMG-1 (CT scan)" in check


class _Stateless:
    """Decides from what it is shown alone, so one instance can serve episodes on several threads: names a
    category, takes the first test of the list it is shown, then concludes."""
    model = "scripted"

    def complete(self, messages, pmcid, phase, step=None):
        last = messages[-1]["content"]
        last = last if isinstance(last, str) else last[0]["text"]
        if phase == "history":
            return _act("begin_workup")
        if last.startswith("Tests that can be ordered"):
            return _act(f"order_tests: {CT}: {last.split('  - ')[1].strip()}")
        return _act(f"order_tests: {CT}") if step == 2 else _act(f"final_diagnosis: {pmcid}")


def test_episodes_on_several_threads_each_keep_their_own_lists(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    G.install(image_index=tmp_path / "no_index.jsonl", catalog=catalog_file(tmp_path), max_categories=2, max_tests=1)
    c = cfg(tmp_path)
    rows = []
    for k in range(6):
        row = site_row()
        row["case_id"] = f"PMC1_P{k}"
        row["profile"]["Case_Profile"]["2_Initial_Dx"]["Imaging_Initial"][0]["Finding"] = f"Mass number {k}."
        rows.append(row)
    doctor = _Stateless()
    with ThreadPoolExecutor(max_workers=6) as pool:
        recs = list(pool.map(lambda row: S.run_episode(c, row, doctor, _Patient(), []), rows))
    for k, rec in enumerate(recs):
        order_turn = rec["turns"][1]
        assert rec["meta"]["pmcid"] == f"PMC1_P{k}" and rec["final"]["diagnosis"] == f"PMC1_P{k}"
        assert order_turn["payload"] == [CHEST] and order_turn["test_listing"] == [{"categories": [CT], "think": "r"}]
        assert f"Chest CT: Mass number {k}." in order_turn["observation"]
        assert (rec["budgets"]["max_test_categories"], rec["budgets"]["max_tests_per_category"]) == (2, 1)
        assert rec["metrics"]["test_listings"] == 1


# --------------------------------------------------------------------------- #
# the patch goes on and comes off
# --------------------------------------------------------------------------- #

NAMES = G.REBOUND


def test_install_and_uninstall_restore_every_frozen_surface():
    before = {n: getattr(S, n) for n in NAMES}
    c = S.Config(profiles=Path("p"), out=Path("o"), prompt_version=3, prompt_contract=3, menu_version=2)
    menu_before = S.workup_menu(c, 0, 0)
    assert not G.installed()

    G.install()                                                   # the default: order level "test", shipped catalogue
    assert G.installed() and S.Env is G.StagedEnv and S.parse_profile is G.parse_profile
    assert G.order_level() == "test" and G.order_caps() == (3, 3) and S.parse_doctor_ex is G.parse_doctor_ex
    assert G.FROZEN_RULE not in S.WORKUP_MENU_C3 and G.staged_rule(True, "test") in S.WORKUP_MENU_C3
    assert G.FROZEN_ORDER_LINE not in S.WORKUP_MENU_C3 and G.order_line(3, 3) in S.WORKUP_MENU_C3
    menu = S.workup_menu(c, 0, 0)
    assert "results follow the case chronology" in menu and "choose 1-3 of them per category" in menu
    assert "physical_examination: 1-4 examination categories" in menu           # the examination cap is its own
    with pytest.raises(RuntimeError, match="twice"):
        G.install()

    G.uninstall()
    assert all(getattr(S, n) is before[n] for n in NAMES)
    assert S.workup_menu(c, 0, 0) == menu_before
    assert G.order_level() == "pair" and G._catalog() is None
    G.uninstall()                                                 # idempotent


def test_order_level_pair_keeps_the_category_as_the_unit_of_an_order():
    frozen_parser = S.parse_doctor_ex
    G.install(order_level="pair")
    assert G.order_level() == "pair" and G._catalog() is None and S.parse_doctor_ex is frozen_parser
    assert G.FROZEN_ORDER_LINE in S.WORKUP_MENU_C3 and G.staged_rule(True) in S.WORKUP_MENU_C3
    G.uninstall()
    with pytest.raises(ValueError, match="order_level"):
        G.install(order_level="panel")
    with pytest.raises(ValueError, match="at least one"):
        G.install(max_tests=0)
    with pytest.raises(FileNotFoundError, match="order_catalog.py"):
        G.install(catalog="no_such_catalogue.json")
    assert not G.installed() and S.Env is not G.StagedEnv


def test_the_hint_free_rule_names_the_line_that_closes_an_item():
    G.install(later_hint=False)
    assert G.later_hint() is False
    assert f'"{G.NO_LATER_LINE}"' in S.WORKUP_MENU_C3 and G.staged_rule(False, "test") in S.WORKUP_MENU_C3
    assert S.WORKUP_MENU_C3.count("results come only from the case record") == 1


def test_install_refuses_a_menu_whose_rule_sentence_moved(monkeypatch):
    monkeypatch.setattr(S, "WORKUP_MENU_C3", S.WORKUP_MENU_C3.replace("never repeat a category", "do not repeat"))
    with pytest.raises(RuntimeError, match="repeat rule"):
        G.install()
    assert not G.installed() and S.Env is not G.StagedEnv


# --------------------------------------------------------------------------- #
# files in, files out
# --------------------------------------------------------------------------- #

def test_profiles_load_adapted_and_dump_in_a_shape_the_scorer_reads(tmp_path):
    src = tmp_path / "profiles_per_patient.jsonl"
    src.write_text(json.dumps(phase_row()) + "\n", encoding="utf-8")
    G.install(image_index=tmp_path / "no_index.jsonl")
    rows = S.load_profiles(src)
    assert [r["pmcid"] for r in rows] == ["PMC1_P2"] and "staged" in rows[0]

    c = cfg(tmp_path)
    plan = S.parse_profile(rows[0], c).steps
    for name in ("adapted.jsonl", "adapted.parquet"):
        G.dump_profiles(rows, tmp_path / name)
        back = G._BASE_LOAD(tmp_path / name)                      # the frozen loader, as score_records uses it
        assert [(r["pmcid"], r["diagnosis"], r["orpha_name"]) for r in back] == [
            ("PMC1_P2", "Lung abscess", "Rare lung abscess")]
        assert S.load_profiles(tmp_path / name)[0]["pmcid"] == "PMC1_P2"      # adapted rows pass through
        assert S.parse_profile(back[0], c).steps == plan


def test_main_strips_its_own_flags_and_hands_over(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(S, "main", lambda: seen.update(argv=list(sys.argv), hint=G.later_hint(), env=S.Env))
    monkeypatch.setattr(sys, "argv", ["staged_consult.py", "--no-later-hint", "--profiles", "x", "--out", "y",
                                      "--image-index", str(tmp_path / "i.jsonl"), "--limit", "2"])
    G.main()
    assert seen == {"argv": ["staged_consult.py", "--profiles", "x", "--out", "y", "--limit", "2"],
                    "hint": False, "env": G.StagedEnv}


def test_main_takes_the_order_level_the_catalogue_and_the_caps(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(S, "main", lambda: seen.update(
        argv=list(sys.argv), level=G.order_level(), caps=G.order_caps(), sha=G._catalog() and G._catalog().sha))
    path = catalog_file(tmp_path)
    monkeypatch.setattr(sys, "argv", ["staged_consult.py", "--test-catalog", str(path), "--max-categories", "2",
                                      "--max-tests", "1", "--profiles", "x", "--out", "y"])
    G.main()
    assert seen == {"argv": ["staged_consult.py", "--profiles", "x", "--out", "y"], "level": "test", "caps": (2, 1),
                    "sha": C.load(path).sha}
    assert "order_tests: 1-2 test categories" in S.WORKUP_MENU_C3 and "choose 1-1 of them" in S.WORKUP_MENU_C3
    G.uninstall()
    monkeypatch.setattr(sys, "argv", ["staged_consult.py", "--order-level", "pair", "--profiles", "x", "--out", "y"])
    G.main()
    assert (seen["level"], seen["sha"]) == ("pair", None)


def test_main_can_run_through_the_frozen_evaluation_contract(tmp_path, monkeypatch):
    import run_baseline
    seen = {}
    monkeypatch.setattr(run_baseline, "main", lambda argv: seen.update(argv=argv, env=S.Env) or 0)
    monkeypatch.setattr(sys, "argv", ["staged_consult.py", "--baseline", "--doctor-model", "m", "--profiles", "x",
                                      "--out", "y"])
    with pytest.raises(SystemExit) as done:
        G.main()
    assert done.value.code == 0
    assert seen == {"argv": ["--doctor-model", "m", "--profiles", "x", "--out", "y"], "env": G.StagedEnv}


def test_main_dump_profiles_writes_and_runs_nothing(tmp_path, monkeypatch, capsys):
    src = tmp_path / "in.jsonl"
    src.write_text(json.dumps(phase_row()) + "\n", encoding="utf-8")
    monkeypatch.setattr(S, "main", lambda: pytest.fail("no episode may run"))
    monkeypatch.setattr(sys, "argv", ["staged_consult.py", "--profiles", str(src), "--dump-profiles",
                                      str(tmp_path / "out.jsonl"), "--image-index", str(tmp_path / "none.jsonl")])
    G.main()
    assert "1 profiles" in capsys.readouterr().out
    assert json.loads((tmp_path / "out.jsonl").read_text(encoding="utf-8"))["pmcid"] == "PMC1_P2"


# --------------------------------------------------------------------------- #
# the course of the case: procedures and treatments, reported with the results that follow them
# --------------------------------------------------------------------------- #

CHEM = "Laboratory/Clinical Chemistry"
DAY10 = f"{CBC} — Complete blood count (10 days after presentation; after antibiotics): Leukocyte count normal."
DAY12 = f"{CHEM} — Serum albumin (12 days after presentation): Albumin 3.1 g/dL."


def albumin_row() -> dict:
    """`phase_row` plus a serum albumin the record holds only from day 12: after the drainage of day 5."""
    row = phase_row()
    row["profile"]["Case_Profile"]["4_Tx_Response"]["Lab_Response"].append(
        study("Serum albumin", "Albumin 3.1 g/dL.", "T0+P12D"))
    return row


def test_the_adapted_row_carries_the_course_the_doctor_may_be_told():
    staged = G.adapt_row(phase_row(), {})["staged"]
    assert staged["course"] == [{"name": "Percutaneous drainage", "details": "Pus drained.", "sample": "Pus",
                                 "timeline": "T0+P5D"}]
    assert staged["response"] == "Fever settled after drainage."
    # counted, never carried: the trial of a definitive-plan drug, the resection dated after every result, and the
    # two sentences of the response that name that drug or state the clinician's reasoning
    assert staged["withheld"] == {"definitive_drug": 1, "after_every_result": 1, "follow_up": 0, "after_workup": 0,
                                  "cancer_therapy": 0, "response_sentences": 2}


@pytest.mark.parametrize("name, timeline", [
    ("Adjuvant radiotherapy", ""),
    ("Repeat bronchoscopy", "T0+ (postoperative follow-up)"),
    ("Wedge resection", "T0+ (Definitive operation)"),
    ("Drain removal", "T0+ (after discharge)"),
])
def test_a_procedure_of_the_definitive_treatment_or_the_follow_up_is_withheld(name, timeline):
    row = phase_row()
    row["profile"]["Case_Profile"]["3_Intervention"]["Procedure"] = [
        {"Name": name, "Details": "Done.", "Timeline": timeline}]
    staged = G.adapt_row(row, {})["staged"]
    assert staged["course"] == [] and staged["withheld"]["follow_up"] == 1


@pytest.mark.parametrize("timeline", [
    "T0+ (after etiologic imaging)",
    "T0+ (after manometric confirmation)",
    "T0 (interventional catheterization after diagnostic angiography)",
    "T0+ (after staging CT)",
    "T0+ (after surgical pathology and treatment referral)",
])
def test_a_treatment_the_record_places_after_the_workup_is_withheld(timeline):
    row = phase_row()
    row["profile"]["Case_Profile"]["3_Intervention"]["Procedure"] = [
        {"Name": "Balloon dilatation", "Details": "Dilated to 30 mm.", "Timeline": timeline}]
    staged = G.adapt_row(row, {})["staged"]
    assert staged["course"] == [] and staged["withheld"]["after_workup"] == 1


@pytest.mark.parametrize("sample, timeline", [
    ("Lobe", "T0+ (after diagnostic bronchoscopy)"),            # what it took is examined afterwards: a result follows
    ("", "T0+ (after initial diagnostic evaluation)"),          # the initial workup is not the diagnosis
    ("", "T0+ (after the first biopsy result; before confirmation)"),
    ("", "T0+ (before the diagnostic biopsy)"),
    ("", "T0+ (after admission)"),
])
def test_a_procedure_inside_the_workup_stays(sample, timeline):
    row = phase_row()
    row["profile"]["Case_Profile"]["3_Intervention"]["Procedure"] = [
        {"Name": "Lobectomy", "Sample_Obtained": sample, "Details": "Done.", "Timeline": timeline}]
    staged = G.adapt_row(row, {})["staged"]
    assert [e["name"] for e in staged["course"]] == ["Lobectomy"] and staged["withheld"]["after_workup"] == 0


@pytest.mark.parametrize("name, timeline", [
    ("Postoperative radiotherapy", ""),
    ("Salvage chemotherapy administration", "T0+P4D"),
    ("Allogeneic stem cell transplant", "T0+ (after consolidation)"),
    ("Radical surgery", ""),
])
def test_cancer_treatment_that_took_no_sample_is_withheld(name, timeline):
    row = phase_row()
    row["profile"]["Case_Profile"]["3_Intervention"]["Procedure"] = [
        {"Name": name, "Details": "Given.", "Timeline": timeline}]
    staged = G.adapt_row(row, {})["staged"]
    assert staged["course"] == [] and staged["withheld"]["cancer_therapy"] == 1


@pytest.mark.parametrize("name, sample, timeline", [
    ("Radical nephrectomy", "Right kidney", ""),                # the specimen is examined afterwards
    ("Emergent empiric chemotherapy", "", "T0"),                # at presentation: where the case starts
])
def test_cancer_treatment_that_is_part_of_the_workup_stays(name, sample, timeline):
    row = phase_row()
    row["profile"]["Case_Profile"]["3_Intervention"]["Procedure"] = [
        {"Name": name, "Sample_Obtained": sample, "Details": "Done.", "Timeline": timeline}]
    staged = G.adapt_row(row, {})["staged"]
    assert [e["name"] for e in staged["course"]] == [name] and staged["withheld"]["cancer_therapy"] == 0


def test_the_response_to_cancer_treatment_is_dropped_from_the_response():
    row = phase_row()
    row["profile"]["Case_Profile"]["4_Tx_Response"]["Clinical_Response"] = (
        "Fever settled after drainage. The mass was stable after four cycles of chemotherapy.")
    staged = G.adapt_row(row, {})["staged"]
    assert staged["response"] == "Fever settled after drainage." and staged["withheld"]["response_sentences"] == 1


@pytest.mark.parametrize("name, timeline, said", [
    ("Adjuvant radiotherapy", "T0-P2Y", "Adjuvant radiotherapy (2 years before presentation): For a breast cancer."),
    ("Balloon dilatation", "T0- (after diagnostic manometry elsewhere)",
     "Balloon dilatation (before presentation; after diagnostic manometry elsewhere): For a breast cancer."),
])
def test_what_was_done_before_presentation_is_history_whatever_it_was(tmp_path, name, timeline, said):
    row = phase_row()
    row["profile"]["Case_Profile"]["3_Intervention"]["Procedure"] = [
        {"Name": name, "Details": "For a breast cancer.", "Timeline": timeline}]
    staged = G.adapt_row(row, {})["staged"]
    assert [e["name"] for e in staged["course"]] == [name]
    assert not any(staged["withheld"][k] for k in ("follow_up", "after_workup", "cancer_therapy", "definitive_drug"))
    _, ep, _ = staged_env(tmp_path, row)
    assert ep.prior == [said]


def test_what_followed_the_definitive_treatment_is_dropped_from_the_response():
    row = phase_row()
    row["profile"]["Case_Profile"]["4_Tx_Response"]["Clinical_Response"] = (
        "Fever settled after drainage. Adjuvant radiotherapy was tolerated. There was no recurrence at one year. "
        "At the first follow-up after the antibiotic trial the cough persisted.")
    staged = G.adapt_row(row, {})["staged"]
    # a follow-up visit inside the workup is the course of the case; what came after the definitive treatment is not
    assert staged["response"] == ("Fever settled after drainage. "
                                  "At the first follow-up after the antibiotic trial the cough persisted.")
    assert staged["withheld"]["response_sentences"] == 2


def test_notation_inside_a_finding_is_put_in_words():
    row = phase_row()
    row["profile"]["Case_Profile"]["2_Initial_Dx"]["Lab_Initial"].append(
        study("Viral sequencing", "Variant found in cerebrospinal fluid at T0 and T0+P8W.", Test_type="Molecular"))
    flat = G.adapt_row(row, {})
    assert [it["findings"] for it in flat["Laboratory_Test_Results"] if it["test_name"] == "Viral sequencing"] == [
        "Variant found in cerebrospinal fluid at presentation and 8 weeks after presentation."]


def test_a_result_obtained_after_a_procedure_comes_with_a_note_of_it(tmp_path):
    env, _, _ = staged_env(tmp_path)
    first, _, extras = order(env, "order_tests", CBC)
    assert "Leukocytosis." in first and "Case course" not in first and "course" not in extras     # the baseline
    second, _, extras = order(env, "order_tests", CBC)               # day 4: the drainage came on day 5
    assert "Leukocytes falling." in second and "Case course" not in second and "course" not in extras
    third, _, extras = order(env, "order_tests", CBC)                # day 10
    assert third.split("\n")[1:] == [DRAINAGE, RESPONSE, DAY10]
    assert extras["course"] == {"events": ["Percutaneous drainage"], "response": True}


def test_a_procedure_is_reported_once_with_the_first_result_that_follows_it(tmp_path):
    env, _, _ = staged_env(tmp_path, albumin_row())
    text, _, extras = order(env, "order_tests", CHEM)                # the first result of this test is already after it
    assert text.split("\n")[1:] == [DRAINAGE, RESPONSE, DAY12]
    assert extras["course"] == {"events": ["Percutaneous drainage"], "response": True}
    for _ in range(3):
        text, _, extras = order(env, "order_tests", CBC)
    assert text.split("\n")[1:] == [DAY10] and "course" not in extras


def test_a_note_sits_above_the_result_it_precedes(tmp_path):
    env, _, _ = staged_env(tmp_path, albumin_row())
    text, _, _ = order(env, "order_tests", CT, CHEM)
    assert text.split("\n")[1:] == [f"{CT} — Chest CT: Right lower lobe mass.", DRAINAGE, RESPONSE, DAY12]


def test_an_undated_procedure_is_placed_by_its_stage(tmp_path):
    row = phase_row()
    row["profile"]["Case_Profile"]["3_Intervention"]["Procedure"] = [
        {"Name": "Empiric antibiotics", "Details": "Ceftriaxone started", "Timeline": ""}]
    env, _, _ = staged_env(tmp_path, row)
    first, _, _ = order(env, "order_tests", CT)
    assert "Case course" not in first                                # the initial stage is the baseline
    second, _, _ = order(env, "order_tests", CT)                     # a later stage: after what section 3 holds
    assert second.split("\n")[1:] == [
        "[Case course before the result below — Empiric antibiotics: Ceftriaxone started.]", RESPONSE,
        f"{CT} — Chest CT (4 days after presentation; hospital day 4): The mass has cavitated."]


def test_a_dated_result_of_the_initial_stage_follows_a_procedure_dated_before_it(tmp_path):
    row = phase_row()
    case = row["profile"]["Case_Profile"]
    case["3_Intervention"]["Procedure"] = [{"Name": "Chest tube placement", "Details": "", "Timeline": "T0+P1D"},
                                           {"Name": "Thoracentesis", "Details": "", "Timeline": "T0+ (on the ward)"}]
    case["2_Initial_Dx"]["Lab_Initial"].append(study("Serum albumin", "Albumin 3.1 g/dL.", "T0+P2D"))
    env, _, _ = staged_env(tmp_path, row)
    text, _, extras = order(env, "order_tests", CHEM, CBC)
    # the tube of day 1 is before the albumin of day 2; an undated procedure is not placed inside the initial stage,
    # and the response waits for a result that follows everything that was done
    assert text.split("\n")[1:3] == [
        "[Case course before the result below — Chest tube placement (1 day after presentation)]",
        f"{CHEM} — Serum albumin (2 days after presentation): Albumin 3.1 g/dL."]
    assert "Thoracentesis" not in text and extras["course"] == {"events": ["Chest tube placement"], "response": False}


def test_the_later_results_line_says_which_of_them_follow_a_procedure(tmp_path):
    env, _, _ = staged_env(tmp_path)
    order(env, "order_tests", CBC)                                   # next on record: day 4, before the drainage
    assert S.render_used_line(env).endswith(f"order_tests: {CBC}")
    order(env, "order_tests", CBC)                                   # next: day 10, after it
    assert S.render_used_line(env).endswith(f"order_tests: {CBC}{AFTER}")


def test_a_list_marks_a_test_whose_next_result_follows_a_procedure(tmp_path):
    env, _, _ = staged_env(tmp_path, site_row(), level="test")
    order(env, "order_tests", BLOOD)
    assert G.listing_notes(env, CBC) == {"Complete blood count": "a later result is on record"}
    order(env, "order_tests", BLOOD)
    assert G.listing_notes(env, CBC) == {
        "Complete blood count": "a later result is on record, after a procedure or treatment"}


def test_notation_of_the_extraction_is_put_in_words():
    row = phase_row()
    case = row["profile"]["Case_Profile"]
    case["3_Intervention"]["Procedure"] = [{"Name": "Aspirin trial", "Details": "Started at T0+P1D.", "Timeline": "T0"}]
    case["4_Tx_Response"]["Clinical_Response"] = "T0+P2D (after the aspirin trial began): Headache relieved."
    staged = G.adapt_row(row, {})["staged"]
    assert staged["course"][0]["details"] == "Started at 1 day after presentation."
    assert staged["response"] == "2 days after presentation (after the aspirin trial began): Headache relieved."
    assert G.course_text(staged["course"][0]) == "Aspirin trial (at presentation): Started at 1 day after presentation."


# --------------------------------------------------------------------------- #
# records from before this presentation: listed from the first turn
# --------------------------------------------------------------------------- #

def prior_row() -> dict:
    """`phase_row` with records from before this presentation: a radiograph and a bronchoscopy of three months
    earlier, and a blood count of the year before, which the profile files under an etiology phase."""
    row = phase_row()
    case = row["profile"]["Case_Profile"]
    case["2_Initial_Dx"]["Imaging_Initial"].append(study("Chest radiograph", "Old apical scar.",
                                                         "T0-P3M (outside hospital)"))
    case["5_Etiology_Dx"][0]["Lab_Etiology"].append(study("Complete blood count", "Normal count.", "T0-P1Y"))
    case["3_Intervention"]["Procedure"].insert(0, {"Name": "Bronchoscopy", "Sample_Obtained": "",
                                                   "Details": "No endobronchial lesion.", "Timeline": "T0-P3M"})
    return row


PRIOR = ["- (records before this presentation) Complete blood count (1 year before presentation): Normal count.",
         "- (records before this presentation) Chest radiograph (3 months before presentation; outside hospital): "
         "Old apical scar.",
         "- (records before this presentation) Bronchoscopy (3 months before presentation): No endobronchial lesion."]


def test_records_from_before_presentation_are_listed_from_the_first_turn(tmp_path):
    env, ep, c = staged_env(tmp_path, prior_row())
    deck = S.new_deck(ep)
    assert S.render_facts(deck).split("\n") == ["- (demographics) 58-year-old woman", *PRIOR]
    assert [f["section"] for f in deck["known_facts"]] == ["Demographics"]      # not patient facts: recall untouched
    for prompt in (S.render_history_prompt(c, ep, deck, [], 0),
                   S.render_workup_prompt(c, ep, deck, [], 20, env=env),
                   S.render_conclude_prompt(c, ep, deck, [], env=env)):
        assert "\n".join(PRIOR) in prompt
    assert "Leukocytosis" not in S.render_facts(deck) and "cavitated" not in S.render_facts(deck)


def test_a_case_with_no_earlier_record_reads_as_before(tmp_path):
    _, ep, _ = staged_env(tmp_path)
    assert ep.prior == [] and S.render_facts(S.new_deck(ep)) == "- (demographics) 58-year-old woman"


def test_a_record_from_before_presentation_comes_with_the_first_order_of_its_test(tmp_path):
    env, ep, _ = staged_env(tmp_path, prior_row())
    assert len(ep.steps[f"test:{CBC}".lower()]) == 3                 # filed under an etiology phase; not a stage
    text, _, extras = order(env, "order_tests", CBC, XR)
    assert f"{CBC} — Complete blood count (1 year before presentation): Normal count." in text
    assert f"{XR} — Chest radiograph (3 months before presentation; outside hospital): Old apical scar." in text
    assert "Leukocytosis." in text and "Case course" not in text and "course" not in extras
    # a procedure of before presentation is history, not a step of this workup
    seen = [order(env, "order_tests", CBC)[0] for _ in range(2)]
    assert DRAINAGE in seen[1] and all("Bronchoscopy" not in s for s in seen)


def test_the_course_and_the_earlier_records_reach_every_prompt_of_an_episode(tmp_path):
    G.install(image_index=tmp_path / "no_index.jsonl", order_level="pair")
    doctor = _Doctor([_act("begin_workup"), _act(f"order_tests: {CBC}"), _act(f"order_tests: {CBC}"),
                      _act(f"order_tests: {CBC}"), _act("final_diagnosis: lung abscess")])
    rec = S.run_episode(cfg(tmp_path), prior_row(), doctor, _Patient(), [])
    orders = [t for t in rec["turns"] if t["verb"] == "order_tests"]
    assert ["course" in t for t in orders] == [False, False, True]
    assert orders[2]["course"] == {"events": ["Percutaneous drainage"], "response": True}
    assert orders[2]["observation"].split("\n")[1:] == [DRAINAGE, RESPONSE, DAY10]
    assert f"   {DRAINAGE}\n   {RESPONSE}\n" in doctor.prompts[-1]                # the workup log replays it
    assert all("\n".join(PRIOR) in p for p in doctor.prompts)                     # from the first question on
    assert any(f"order_tests: {CBC}{AFTER}" in p for p in doctor.prompts)
    assert rec["metrics"]["course_events_on_record"] == 1 and rec["metrics"]["course_events_reported"] == 1
    assert rec["metrics"]["prior_records"] == 3
    assert rec["budgets"]["course_notes"] is True and rec["budgets"]["prior_records"] == "upfront"
    for secret in SECRETS:
        assert all(secret not in p for p in doctor.prompts), secret
        assert secret not in json.dumps(rec, ensure_ascii=False), secret


# --------------------------------------------------------------------------- #
# what the doctor is told about it
# --------------------------------------------------------------------------- #

def test_the_rules_say_how_the_course_of_the_case_is_reported(tmp_path):
    c = cfg(tmp_path)
    frozen = S.workup_rules(c, 0), S.workup_rules(c, 1), S.workup_menu(c, 0, 0)
    G.install()
    full, brief, menu = S.workup_rules(c, 0), S.workup_rules(c, 1), S.workup_menu(c, 0, 0)
    assert full.startswith(G._STATE["WORKUP_RULES_FULL"]) and full != frozen[0]
    assert "COURSE OF THE CASE" in full and "you do not order them" in full
    assert "order the same test again" in full and "records before this presentation" in full
    assert "after a procedure or treatment" in brief and brief != frozen[1]
    assert "procedures and treatments" in menu and "a note of what was done before it" in menu
    assert menu.count("results come only from the case record") == 1
    G.uninstall()
    assert (S.workup_rules(c, 0), S.workup_rules(c, 1), S.workup_menu(c, 0, 0)) == frozen


# --------------------------------------------------------------------------- #
# gold: the patient's own diagnosis
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("article, own, answer, orpha, expected", [
    ("Lung abscess", None, "Lung abscess.", "Rare lung abscess", ("Lung abscess", "Rare lung abscess", "article")),
    # two patients, two diseases: each is graded on their own
    ("Mild Haemophilia A|Mild Haemophilia B", "Mild Haemophilia B", "Mild haemophilia B.",
     "Mild hemophilia A|Mild hemophilia B", ("Mild Haemophilia B", "Mild hemophilia B", "rarearena")),
    ("Complete Androgen Insensitivity Syndrome|XY gonadal dysgenesis", "XY gonadal dysgenesis", "Swyer syndrome.",
     "46,XY complete gonadal dysgenesis|Complete Androgen Insensitivity Syndrome",
     ("XY gonadal dysgenesis", "46,XY complete gonadal dysgenesis", "rarearena")),
    # a patient RareArena did not take, whose disease is neither of the article's: their own answer, no Orphanet name
    ("Diffuse Large B Cell Lymphoma|Follicular lymphoma, grade 3", None, "Lambda-restricted plasma cell neoplasm.",
     "Diffuse large B-cell lymphoma|Follicular lymphoma", ("Lambda-restricted plasma cell neoplasm.", "", "patient")),
    # one disease spelled twice
    ("Takotsubo Cardiomyopathy|takotsubo cardiomyopathy", "takotsubo cardiomyopathy", "Takotsubo cardiomyopathy.",
     "Takotsubo Cardiomyopathy|takotsubo cardiomyopathy",
     ("takotsubo cardiomyopathy", "Takotsubo Cardiomyopathy", "rarearena")),
])
def test_a_patient_is_graded_on_their_own_diagnosis(article, own, answer, orpha, expected):
    row = phase_row()
    row.update(gold_diagnosis_article=article, rarearena_diagnosis=own, orpha_name=orpha)
    row["profile"]["Gold_Answer"] = answer
    flat = G.adapt_row(row, {})
    assert (flat["diagnosis"], flat["orpha_name"], flat["staged"]["gold_source"]) == expected
