"""Order level "hospital": the doctor orders from a hospital order list, and an order returns what that order
would report — a panel its components, a single test its own value, a study the field it covers.

Offline — a hand-written catalogue, synthetic phase-tree profiles, a scripted doctor, no network.
Run from Eval/code:  python -m pytest tests/test_hospital_orders.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pytest                                 # noqa: E402

import hospital_catalog as H                 # noqa: E402
import sp_consult as S                       # noqa: E402
import staged_consult as G                   # noqa: E402
from test_staged_consult import (SECRETS, _Doctor, _Patient, _act, cfg, image_case, order, phase_row,  # noqa: E402
                                 refused, study)

HEM, ELEC = "Laboratory/Hematology", "Laboratory/Electrolytes and minerals"
CTS, FLOW = "Imaging/Computed tomography", "Laboratory/Flow cytometry and immunophenotyping"
CBC_DIFF, HGB, WBC = (f"{HEM}: Complete blood count with differential", f"{HEM}: Hemoglobin measurement",
                      f"{HEM}: White blood cell count")
BMP, SODIUM, POTASSIUM = f"{ELEC}: Basic metabolic panel", f"{ELEC}: Sodium", f"{ELEC}: Potassium"
CT_CHEST, CT_ABDOMEN, CT_CAP = f"{CTS}: CT — Chest", f"{CTS}: CT — Abdomen", f"{CTS}: CT — Chest / Abdomen / Pelvis"
CT_HEART = f"{CTS}: CT — Heart (cardiac structure, ECG-gated)"
SUBSETS = f"{FLOW}: Lymphocyte subsets: CD4/CD8"
OTHER_HEM = f"{HEM}: {H.OTHER}"

PAIRS = {
    HEM: ["Complete blood count with differential", "Hemoglobin measurement", "White blood cell count"],
    ELEC: ["Basic metabolic panel", "Sodium", "Potassium"],
    FLOW: ["Lymphocyte subsets: CD4/CD8"],
    CTS: ["CT — Chest", "CT — Abdomen", "CT — Chest / Abdomen / Pelvis", "CT — Heart (cardiac structure, ECG-gated)"],
}
# what each record name of the synthetic cases is returned by. "cover": the orders that report all of it;
# "extra": the orders that report part of it, which get it whole when it cannot be split into lines
RECORDS = {
    ("Laboratory", "Complete blood count"): {"cover": [CBC_DIFF], "extra": [HGB, WBC]},
    ("Laboratory", "Hemoglobin"): {"cover": [HGB, CBC_DIFF], "specific": True},
    ("Laboratory", "Serum electrolytes"): {"cover": [BMP], "extra": [SODIUM, POTASSIUM]},
    ("Laboratory", "Anti-X antibody"): {"cover": [OTHER_HEM]},
    ("Imaging", "Chest CT"): {"cover": [CT_CHEST, CT_CAP]},
}
ANALYTES = {"Leukocytes": [WBC, CBC_DIFF], "Hemoglobin": [HGB, CBC_DIFF], "Sodium": [SODIUM, BMP],
            "Potassium": [POTASSIUM, BMP]}


@pytest.fixture(autouse=True)
def _clean():
    G.uninstall()
    yield
    G.uninstall()


def hospital_file(tmp_path: Path, pairs: dict | None = None, records: dict | None = None) -> Path:
    """The synthetic catalogue, with the categories and record names a test adds to it."""
    path = tmp_path / "hospital.json"
    if not path.exists():
        data = {"schema": H.SCHEMA,
                "pairs": {pair: tests + [H.OTHER] for pair, tests in {**PAIRS, **(pairs or {})}.items()},
                "records": {H.record_key(l1, name): entry
                            for (l1, name), entry in {**RECORDS, **(records or {})}.items()},
                "analytes": {H.analyte_key("", analyte): items for analyte, items in ANALYTES.items()}}
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def hospital_env(tmp_path: Path, row: dict | None = None, hint: bool = True, **cfg_kw):
    G.install(later_hint=hint, image_index=tmp_path / "no_index.jsonl", order_level="hospital",
              catalog=hospital_file(tmp_path))
    c = cfg(tmp_path, **cfg_kw)
    ep = S.parse_profile(row or phase_row(), c)
    return S.Env(c, ep), ep, c


def with_tests(*, initial: list[dict] = (), day4: list[dict] = ()) -> dict:
    """`phase_row` plus laboratory tests at presentation and on hospital day 4."""
    row = phase_row()
    case = row["profile"]["Case_Profile"]
    case["2_Initial_Dx"]["Lab_Initial"] += list(initial)
    case["5_Etiology_Dx"][0]["Lab_Etiology"] += list(day4)
    return row


def electrolyte_row() -> dict:
    return with_tests(
        initial=[study("Serum electrolytes", "Hyponatremia with hypokalemia.", Results=[
            {"Analyte": "Sodium", "Value": "128", "Unit": "mmol/L", "Reference_Range": "135-145"},
            {"Analyte": "Potassium", "Value": "3.1", "Unit": "mmol/L"},
            {"Analyte": "Chloride", "Value": "90", "Unit": "mmol/L"}])],
        day4=[study("Serum electrolytes", "Sodium corrected.", "T0+P4D (hospital day 4)", Results=[
            {"Analyte": "Sodium", "Value": "137", "Unit": "mmol/L"}])])


ELECTROLYTES = ("Serum electrolytes: Hyponatremia with hypokalemia. Results: Sodium 128 mmol/L (reference 135-145); "
                "Potassium 3.1 mmol/L; Chloride 90 mmol/L.")
DAY4 = "Serum electrolytes (4 days after presentation; hospital day 4): Sodium corrected. Results: Sodium 137 mmol/L."


# --------------------------------------------------------------------------- #
# the catalogue
# --------------------------------------------------------------------------- #

def test_the_catalogue_lists_its_categories_and_reads_what_the_doctor_types(tmp_path):
    cat = H.load(hospital_file(tmp_path))
    assert cat.pairs == (HEM, ELEC, FLOW, CTS)
    assert cat.tests(HEM) == PAIRS[HEM] + [H.OTHER] and cat.tests("Imaging/Nonsense") == [H.OTHER]
    assert cat.resolve(CTS, "ct chest") == "CT — Chest"                           # case and punctuation aside
    assert cat.resolve(HEM, "hemoglobin") == "Hemoglobin measurement"            # the one name holding every word
    assert cat.resolve(CTS, "CT") is None and cat.resolve(CTS, "CT of the foot") is None
    assert cat.exact(CTS, "ct heart cardiac structure ecg gated") == "CT — Heart (cardiac structure, ECG-gated)"
    assert cat.exact(HEM, "hemoglobin") is None
    assert cat.example == f"{HEM}: {PAIRS[HEM][0]}, {PAIRS[HEM][1]}; {CTS}: {PAIRS[CTS][0]}"
    assert len(cat.sha) == 12 and cat.rest_of(CTS, "CT — Chest") is None


def test_a_record_is_looked_up_by_its_section_and_its_name(tmp_path):
    cat = H.load(hospital_file(tmp_path))
    assert cat.orders("Laboratory", "Complete blood count") == [CBC_DIFF, HGB, WBC]        # served whole
    assert cat.orders("Imaging", "Complete blood count") is None                            # another section
    assert cat.orders("Laboratory", "Never seen") is None                                   # not in the catalogue
    # one line of a report: the orders that report that value; a line nothing names goes with the report's own orders
    assert cat.line_orders("Laboratory", "Serum electrolytes", "Sodium") == [SODIUM, BMP]
    assert cat.line_orders("Laboratory", "Serum electrolytes", "Chloride") == [BMP]
    # a report named for ONE test: every line of it comes with that test, and a value with its own orders too
    assert cat.line_orders("Laboratory", "Hemoglobin", "MCV") == [HGB, CBC_DIFF]
    assert cat.line_orders("Laboratory", "Hemoglobin", "Sodium") == [HGB, CBC_DIFF, SODIUM, BMP]


def test_a_file_of_another_kind_is_refused(tmp_path):
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"schema": "order_catalog/1", "pairs": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="hospital_catalog/1"):
        H.load(path)


# --------------------------------------------------------------------------- #
# the profile adapter
# --------------------------------------------------------------------------- #

def test_the_adapted_row_keeps_each_measured_value_as_a_line_of_its_own():
    flat = G.adapt_row(electrolyte_row(), {}, lines=True)
    lab = flat["Laboratory_Test_Results"]
    electrolytes = next(it for it in lab if it["test_name"] == "Serum electrolytes")
    assert electrolytes["results"] == [
        {"analyte": "Sodium", "text": "Sodium 128 mmol/L (reference 135-145)"},
        {"analyte": "Potassium", "text": "Potassium 3.1 mmol/L"},
        {"analyte": "Chloride", "text": "Chloride 90 mmol/L"}]
    assert electrolytes["findings"] == ELECTROLYTES.partition(": ")[2]            # the report itself: as ever
    assert "results" not in next(it for it in lab if it["findings"] == "Leukocytes falling.")     # no value measured
    assert flat["staged"]["schema"] == G.PROFILE_SCHEMA_LINES
    # a value the sentence already states is left out of the report's "Results:", and is still a line
    stated = study("Hemoglobin", "Hemoglobin was 15 g/dL.", Results=[{"Analyte": "Hemoglobin", "Value": "15", "Unit": "g/dL"}])
    lab = G.adapt_row(with_tests(initial=[stated]), {}, lines=True)["Laboratory_Test_Results"]
    assert [(it["findings"], it["results"]) for it in lab if it["test_name"] == "Hemoglobin"] == [
        ("Hemoglobin was 15 g/dL.", [{"analyte": "Hemoglobin", "text": "Hemoglobin 15 g/dL"}])]


def test_the_other_order_levels_adapt_a_row_exactly_as_before():
    flat = G.adapt_row(electrolyte_row(), {})
    assert flat["staged"]["schema"] == G.PROFILE_SCHEMA
    assert all("results" not in it for it in flat["Laboratory_Test_Results"])
    assert G.adapt_row(electrolyte_row(), {}, lines=True) != flat


def test_a_row_adapted_without_its_measured_values_is_refused(tmp_path):
    flat = G.adapt_row(electrolyte_row(), {})
    G.install(image_index=tmp_path / "no_index.jsonl", order_level="hospital", catalog=hospital_file(tmp_path))
    with pytest.raises(ValueError, match="measured values"):
        S.parse_profile(flat, cfg(tmp_path))
    kept = G.adapt_row(electrolyte_row(), {}, lines=True)
    assert S.parse_profile(kept, cfg(tmp_path)).order_level == "hospital"         # ... and one adapted with them is read


def test_load_profiles_adapts_for_the_installed_level(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps(electrolyte_row()) + "\n", encoding="utf-8")
    G.install(image_index=tmp_path / "no_index.jsonl", order_level="hospital", catalog=hospital_file(tmp_path))
    assert [r["staged"]["schema"] for r in S.load_profiles(path)] == [G.PROFILE_SCHEMA_LINES]
    G.uninstall()
    G.install(image_index=tmp_path / "no_index.jsonl", order_level="pair")
    assert [r["staged"]["schema"] for r in S.load_profiles(path)] == [G.PROFILE_SCHEMA]


# --------------------------------------------------------------------------- #
# what an order returns
# --------------------------------------------------------------------------- #

def test_a_panel_returns_the_results_of_its_components(tmp_path):
    env, ep, _ = hospital_env(tmp_path, with_tests(initial=[study("Hemoglobin", "Hemoglobin 7.2 g/dL.")]))
    assert ep.order_level == "hospital" and env.catalog is not None
    text, _, extras = order(env, "order_tests", CBC_DIFF)
    assert (f"{CBC_DIFF} — Complete blood count: Leukocytosis. Results: Leukocytes 13,000 /mm³ "
            "(reference 4,000-10,000).") in text
    assert f"{CBC_DIFF} — Hemoglobin: Hemoglobin 7.2 g/dL." in text
    assert "falling" not in text and "normal" not in text                         # the later counts: later orders
    assert extras["staged"] == {CBC_DIFF: {"stage": 1, "of": 3, "closed": False}}


def test_a_single_test_returns_its_own_value_and_nothing_else_of_the_report(tmp_path):
    env, _, _ = hospital_env(tmp_path, electrolyte_row())
    text, _, extras = order(env, "order_tests", SODIUM)
    assert text.split("\n")[-1] == f"{SODIUM} — Serum electrolytes: Sodium 128 mmol/L (reference 135-145)."
    assert "Potassium" not in text and "Chloride" not in text and "Hyponatremia" not in text
    assert extras["staged"] == {SODIUM: {"stage": 1, "of": 2, "closed": False}}


def test_the_order_that_completes_a_report_returns_it_whole(tmp_path):
    env, _, _ = hospital_env(tmp_path, electrolyte_row())
    order(env, "order_tests", SODIUM)
    text, _, extras = order(env, "order_tests", BMP)                   # potassium, and the chloride no order names
    assert text.split("\n")[-1] == f"{BMP} — {ELECTROLYTES}"
    assert extras["staged"] == {BMP: {"stage": 1, "of": 2, "closed": False}}


def test_two_tests_of_one_report_in_one_order_each_return_their_line(tmp_path):
    env, _, _ = hospital_env(tmp_path, electrolyte_row())
    text, _, _ = order(env, "order_tests", SODIUM, POTASSIUM)
    assert text.split("\n")[-2:] == [f"{SODIUM} — Serum electrolytes: Sodium 128 mmol/L (reference 135-145).",
                                     f"{POTASSIUM} — Serum electrolytes: Potassium 3.1 mmol/L."]


def test_one_order_returns_one_time_point(tmp_path):
    env, _, _ = hospital_env(tmp_path, electrolyte_row())
    order(env, "order_tests", SODIUM)
    assert S.render_used_line(env) == f"(none yet)\nLater results on record (order again for the next): order_tests: {SODIUM}"
    text, _, extras = order(env, "order_tests", SODIUM)
    assert text.split("\n")[-1] == f"{SODIUM} — {DAY4}"
    assert extras["staged"] == {SODIUM: {"stage": 2, "of": 2, "closed": True}}
    assert refused(env, "order_tests", SODIUM).startswith(f"already ordered: ['{SODIUM}']; nothing later is on record")


def test_a_value_that_went_out_with_a_panel_is_not_returned_twice(tmp_path):
    env, _, _ = hospital_env(tmp_path, electrolyte_row())
    text, _, _ = order(env, "order_tests", BMP)
    assert text.split("\n")[-1] == f"{BMP} — {ELECTROLYTES}"
    # the single test moves on to the value the panel has not returned ...
    text, _, _ = order(env, "order_tests", SODIUM)
    assert text.split("\n")[-1] == f"{SODIUM} — {DAY4}"
    # ... and once nothing of a test is left, its order says where its values went
    text, _, extras = order(env, "order_tests", POTASSIUM)
    assert text.split("\n")[-1] == f"{POTASSIUM}: Same study as {BMP}, already returned."
    assert extras["staged"] == {POTASSIUM: {"stage": 0, "of": 1, "closed": True}}
    # the panel was left open for its day-4 value; the single test took it, so the panel is closed too
    assert refused(env, "order_tests", BMP).startswith(f"already ordered: ['{BMP}']; nothing later is on record")


def test_without_the_hint_a_repeat_of_an_emptied_panel_says_nothing_later_is_left(tmp_path):
    env, _, _ = hospital_env(tmp_path, electrolyte_row(), hint=False)
    order(env, "order_tests", BMP)
    order(env, "order_tests", SODIUM)
    text, _, extras = order(env, "order_tests", BMP)
    assert text.split("\n")[-1] == f"{BMP}: No later result in record."
    assert extras["staged"] == {BMP: {"stage": 0, "of": 2, "closed": True}}


def test_every_line_of_a_report_named_for_one_test_comes_with_that_test(tmp_path):
    row = with_tests(initial=[study("Hemoglobin", "Microcytic anemia.", Results=[
        {"Analyte": "Hemoglobin", "Value": "7.2", "Unit": "g/dL"}, {"Analyte": "MCV", "Value": "68", "Unit": "fL"}])])
    env, _, _ = hospital_env(tmp_path, row)
    text, _, _ = order(env, "order_tests", HGB)
    assert text.split("\n")[-1] == (f"{HGB} — Hemoglobin: Microcytic anemia. Results: Hemoglobin 7.2 g/dL; "
                                    "MCV 68 fL.")


def test_a_report_without_separate_values_is_returned_whole_to_an_order_of_one_of_its_components(tmp_path):
    env, _, _ = hospital_env(tmp_path)                                  # the day-4 blood count is one sentence
    text, _, extras = order(env, "order_tests", HGB)
    assert text.split("\n")[-1] == (f"{HGB} — Complete blood count (4 days after presentation; hospital day 4): "
                                    "Leukocytes falling.")
    assert extras["staged"] == {HGB: {"stage": 1, "of": 2, "closed": False}}
    # the blood count itself then holds only what is left of it
    text, _, extras = order(env, "order_tests", CBC_DIFF)
    assert "Leukocytosis." in text and "falling" not in text
    assert extras["staged"] == {CBC_DIFF: {"stage": 1, "of": 3, "closed": False}}


def test_a_study_is_returned_by_an_order_whose_field_contains_it(tmp_path):
    env, _, _ = hospital_env(tmp_path)
    text, _, _ = order(env, "order_tests", CT_CAP, CT_ABDOMEN)
    assert f"{CT_CAP} — Chest CT: Right lower lobe mass." in text
    assert text.split("\n")[-1] == f"{CT_ABDOMEN}: Not available in record."
    text, _, _ = order(env, "order_tests", CT_CHEST)                    # the chest CT of day 4: the next time point
    assert f"{CT_CHEST} — Chest CT (4 days after presentation; hospital day 4): The mass has cavitated." in text


def test_not_available_closes_that_test_and_no_other_of_its_category(tmp_path):
    env, _, _ = hospital_env(tmp_path)
    text, _, extras = order(env, "order_tests", POTASSIUM)
    assert text.split("\n")[-1] == f"{POTASSIUM}: Not available in record."
    assert extras["staged"] == {POTASSIUM: {"stage": 0, "of": 0, "closed": True}}
    assert refused(env, "order_tests", POTASSIUM).startswith("already ordered")
    assert refused(env, "order_tests", SODIUM, BMP) is None


def test_a_record_no_order_names_is_reached_through_the_last_entry_of_its_category(tmp_path):
    env, ep, _ = hospital_env(tmp_path, with_tests(initial=[study("Anti-X antibody", "Positive at 1:320.")]))
    text, _, _ = order(env, "order_tests", OTHER_HEM)
    assert text.split("\n")[-1] == f"{OTHER_HEM} — Anti-X antibody: Positive at 1:320."
    assert ep.unlinked == []


def test_a_record_the_catalogue_has_never_seen_is_counted_not_served(tmp_path):
    env, ep, _ = hospital_env(tmp_path, with_tests(initial=[study("Serum rhubarb", "Raised.")]))
    assert [ep.records[rid].name for rid in ep.unlinked] == ["Serum rhubarb"]
    text, _, _ = order(env, "order_tests", OTHER_HEM, CBC_DIFF)
    assert "rhubarb" not in text


def test_the_later_results_line_and_the_lists_follow_what_is_left_of_an_order(tmp_path):
    env, _, _ = hospital_env(tmp_path, electrolyte_row())
    order(env, "order_tests", BMP)
    assert G.listing_notes(env, ELEC) == {"Basic metabolic panel": "a later result is on record"}
    order(env, "order_tests", SODIUM)                                   # takes the day-4 value: the panel has none left
    assert G.listing_notes(env, ELEC) == {"Basic metabolic panel": "already used", "Sodium": "already used"}
    assert "Later results on record" not in S.render_used_line(env)


def test_a_result_obtained_after_a_procedure_comes_with_a_note_of_it(tmp_path):
    row = with_tests(day4=[], initial=[])
    case = row["profile"]["Case_Profile"]
    case["4_Tx_Response"]["Lab_Response"] = [study("Serum electrolytes", "After drainage.", "T0+P10D", Results=[
        {"Analyte": "Sodium", "Value": "140", "Unit": "mmol/L"}, {"Analyte": "Potassium", "Value": "4.0", "Unit": "mmol/L"}])]
    env, _, _ = hospital_env(tmp_path, row)
    text, _, extras = order(env, "order_tests", SODIUM)
    lines = text.split("\n")
    assert lines[-1] == f"{SODIUM} — Serum electrolytes (10 days after presentation): Sodium 140 mmol/L."
    assert lines[-3].startswith("[Case course before the result below — Percutaneous drainage")
    assert extras["course"] == {"events": ["Percutaneous drainage"], "response": True}


# --------------------------------------------------------------------------- #
# the order
# --------------------------------------------------------------------------- #

def test_the_menu_is_the_catalogue_s_categories_and_uninstall_puts_the_frozen_menu_back(tmp_path):
    frozen = S.test_pairs(2)
    G.install(order_level="hospital", catalog=hospital_file(tmp_path))
    assert S.test_pairs(2) == (HEM, ELEC, FLOW, CTS) and G.order_level() == "hospital"
    menu = S.workup_menu(cfg(tmp_path))
    assert "  Laboratory: Hematology, Electrolytes and minerals, Flow cytometry and immunophenotyping\n" in menu
    assert "  Imaging: Computed tomography\n" in menu and "Clinical Chemistry" not in menu
    assert "e.g. order_tests: Laboratory/Hematology, Imaging/Computed tomography</action>" in menu
    G.uninstall()
    assert S.test_pairs(2) == frozen


def test_the_rule_says_what_an_order_returns_and_what_not_available_closes():
    rule = G.staged_rule(True, "hospital")
    assert ('an order returns what that order reports — a panel the results of its components, a single test its own '
            'value, an imaging or pathology order the studies of the region or site it names — under the name the '
            'record gives the result') in rule
    assert ('"Not available in record." is final for that test only: other tests of its category can still be '
            'ordered;') in rule
    assert '"Not available in record." is final;' not in rule
    assert G.prompt_sha(True, "hospital") != G.prompt_sha(True, "test")
    assert G.staged_rule(True, "test").endswith('results come only from the case record and "Not available in '
                                                'record." is final;')


def test_names_that_hold_a_comma_or_a_colon_are_read_whole(tmp_path):
    G.install(order_level="hospital", catalog=hospital_file(tmp_path))

    def read(action: str) -> S.ParsedAction:
        return S.parse_doctor_ex(_act(action), 3, menu=2)
    pa = read(f"order_tests: {CTS}: CT — Heart (cardiac structure, ECG-gated), CT — Chest; "
              f"{FLOW}: Lymphocyte subsets: CD4/CD8; {HEM}: Hemoglobin measurement")
    assert (pa.error, pa.dropped, pa.normalized) == (None, (), ())
    assert pa.payload == [CT_HEART, CT_CHEST, SUBSETS, HGB]
    # every item written in full, as the workup log prints an order back
    assert read(f"order_tests: {CT_HEART}, {CT_CHEST}, {SUBSETS}, {HGB}").payload == [CT_HEART, CT_CHEST, SUBSETS, HGB]
    assert read(f"order_tests: {CTS}, {HEM}").payload == [CTS, HEM]                # categories alone: to be listed
    pa = read(f"order_tests: {CTS}: CT of the foot, CT — Chest")
    assert pa.payload == [CT_CHEST] and pa.dropped == (f"{CTS}: CT of the foot",)


def test_an_order_is_checked_against_the_catalogue(tmp_path):
    env, _, _ = hospital_env(tmp_path, rule_violation="forfeit")
    assert refused(env, "order_tests", HEM).startswith(f"no test chosen under ['{HEM}']; choose 1-3 tests of each")
    assert refused(env, "order_tests", f"{HEM}: Ferritin").startswith(f"unknown tests ['{HEM}: Ferritin']")
    assert refused(env, "order_tests", "Laboratory/Clinical Chemistry: X").startswith(
        "unknown test pairs ['Laboratory/Clinical Chemistry']")                    # a category of the frozen menu
    assert refused(env, "order_tests", CT_CHEST, CT_ABDOMEN, CT_CAP, CT_HEART) == f"at most 3 tests per category ({CTS})"
    assert refused(env, "order_tests", SUBSETS, CT_HEART, HGB) is None
    assert refused(env, "order_tests", SUBSETS, CT_HEART, HGB, SODIUM) == "at most 3 test categories per action"


def test_an_episode_end_to_end(tmp_path):
    path = hospital_file(tmp_path)
    G.install(image_index=tmp_path / "no_index.jsonl", order_level="hospital", catalog=path)
    c = cfg(tmp_path, validation_retries=1, rule_violation="forfeit")
    doctor = _Doctor([_act("begin_workup"),
                      _act(f"order_tests: {ELEC}, {CTS}"),                                    # two categories ...
                      _act(f"order_tests: {ELEC}: Sodium; {CTS}: CT — Heart (cardiac structure, ECG-gated), "
                           "CT — Chest / Abdomen / Pelvis"),                                # ... and the choice
                      _act(f"order_tests: {BMP}"),
                      _act("final_diagnosis: lung abscess")])
    rec = S.run_episode(c, electrolyte_row(), doctor, _Patient(), [])
    assert not doctor.script and getattr(G._LOCAL, "session", None) is None
    turns = rec["turns"]
    assert [t["verb"] for t in turns] == ["begin_workup", "order_tests", "order_tests", "final_diagnosis"]
    first, second = turns[1:3]
    assert first["payload"] == [SODIUM, CT_HEART, CT_CAP]
    assert first["test_listing"] == [{"categories": [ELEC, CTS], "think": "r"}]
    assert f"{SODIUM} — Serum electrolytes: Sodium 128 mmol/L (reference 135-145)." in first["observation"]
    assert f"{CT_HEART}: Not available in record." in first["observation"]
    assert f"{CT_CAP} — Chest CT: Right lower lobe mass." in first["observation"]
    assert first["staged"] == {SODIUM: {"stage": 1, "of": 2, "closed": False},
                               CT_HEART: {"stage": 0, "of": 0, "closed": True},
                               CT_CAP: {"stage": 1, "of": 2, "closed": False}}
    assert f"{BMP} — {ELECTROLYTES}" in second["observation"]
    listing = doctor.calls[2][2]
    assert listing.startswith("Tests that can be ordered under the categories you named.")
    assert f"\n{ELEC}\n  - Basic metabolic panel\n  - Sodium\n  - Potassium\n  - {H.OTHER}\n" in listing
    assert f"<action>order_tests: {H.load(path).example}</action>" in listing

    assert rec["budgets"]["order_level"] == "hospital" and rec["budgets"]["test_catalog"] == H.load(path).sha
    assert rec["budgets"]["staged_rule_sha"] == G.prompt_sha(True, "hospital")
    assert (rec["budgets"]["max_test_categories"], rec["budgets"]["max_tests_per_category"]) == (3, 3)
    assert rec["metrics"]["test_listings"] == 1 and rec["metrics"]["unlinked_records"] == 0
    workup = [p for p in doctor.prompts if "<action>order_tests" in p]
    assert workup and all("an order returns what that order reports" in p for p in workup)
    assert all("  Laboratory: Hematology, Electrolytes and minerals" in p for p in workup)
    for secret in SECRETS:
        assert all(secret not in said for call in doctor.calls for said in call), secret
        assert secret not in json.dumps(rec, ensure_ascii=False), secret


# --------------------------------------------------------------------------- #
# the integrity gate: what it is told was ordered
# --------------------------------------------------------------------------- #

RADS = "Imaging/Radiography"
OTHER_CT, OTHER_RADS = f"{CTS}: {H.OTHER}", f"{RADS}: {H.OTHER}"
# a CT of chest and abdomen: the order of both returns all of it, an order of either holds part of it
THORACOABDOMINAL = {"cover": [CT_CAP], "extra": [CT_CHEST, CT_ABDOMEN]}


def gated(tmp_path: Path, name: str, typed: str, entry: dict, pairs: dict | None = None, figures: int = 1,
          **cfg_kw) -> tuple[dict, list[str]]:
    """One study called `name`, of `figures` pictures, ordered as `typed`: the order's turn, and the integrity
    checks that follow it."""
    row, index = image_case(tmp_path)
    case = row["profile"]["Case_Profile"]
    case["2_Initial_Dx"]["Imaging_Initial"] = [study(
        name, "FIG1A shows a mass.",
        media_evidence=[{"image_id": f"PMC1_img_{n}", "panel_id": f"FIG{n}A"} for n in range(1, figures + 1)])]
    case["5_Etiology_Dx"][0]["Imaging_Etiology"] = []
    G.install(image_index=index, order_level="hospital",
              catalog=hospital_file(tmp_path, pairs, {("Imaging", name): entry}))
    doctor = _Doctor([_act("begin_workup"), _act(f"order_tests: {typed}")] + [_act("gate_verdict: pass")] * figures)
    rec = S.run_episode(cfg(tmp_path, **cfg_kw), row, doctor, _Patient(), [])
    checks = [p for p in doctor.prompts if p.startswith("EVIDENCE INTEGRITY CHECK")]
    assert rec["turns"][1]["verb"] == "order_tests" and checks
    assert all(t["gate"]["gt_mismatch"] is False for t in rec["turns"] if t["verb"] == "gate_verdict")
    return rec["turns"][1], checks


def test_the_integrity_gate_is_told_the_category_ordered_not_a_field_the_study_does_not_state(tmp_path):
    """A CT of chest and abdomen, with its picture, ordered as a CT of the abdomen: the order holds part of the
    study and returns it whole. The gate compares the picture with what it is told was ordered — the category,
    which is the gate prompt's own word — and with the study's name; never with the abdomen, which this picture
    need not show."""
    ordered, (check,) = gated(tmp_path, "Thoracoabdominal CT", CT_ABDOMEN, THORACOABDOMINAL)
    assert ordered["payload"] == [CT_ABDOMEN] and ordered["images"] == 1
    assert ordered["observation"].split("\n")[1:] == [
        f"{CT_ABDOMEN} — Thoracoabdominal CT: [image IMG-1 attached — integrity check next; once it passes, consult "
        "the matching specialist for the written interpretation]"]
    assert f"\nYou ordered: {CTS}\n" in check and "Abdomen" not in check
    assert "Returned: IMG-1 (Thoracoabdominal CT)" in check


def test_the_pictures_of_an_order_that_are_checked_in_a_later_batch_are_told_the_same(tmp_path):
    _, checks = gated(tmp_path, "Thoracoabdominal CT", CT_ABDOMEN, THORACOABDOMINAL, figures=2,
                      deliver_mode=S.DELIVER_CHUNKED, deliver_chunk=1, max_batches_per_order=2)
    assert [check.split("\n")[3] for check in checks] == [f"You ordered: {CTS} (batch 1 of 2)",
                                                          f"You ordered: {CTS} (batch 2 of 2)"]


def test_a_picture_the_last_line_of_its_one_category_returns_is_named_to_the_gate_by_that_category(tmp_path):
    _, (check,) = gated(tmp_path, "Bone age study", OTHER_CT, {"cover": [OTHER_CT]})
    assert f"\nYou ordered: {CTS}\n" in check and "Returned: IMG-1 (Bone age study)" in check


def test_a_picture_the_last_line_of_several_categories_returns_is_named_to_the_gate_by_its_section(tmp_path):
    """A clinical photograph: no category of the list is for it, and the last line of each returns it. Ordered
    under computed tomography it is no CT, and the gate is not told that a CT was ordered."""
    _, (check,) = gated(tmp_path, "Oral clinical photography", OTHER_CT, {"cover": [OTHER_CT, OTHER_RADS]},
                        pairs={RADS: ["Radiography — Chest"]})
    assert "\nYou ordered: Imaging\n" in check and "Computed tomography" not in check
    assert "Returned: IMG-1 (Oral clinical photography)" in check


def test_main_takes_the_hospital_level_and_its_catalogue(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(S, "main", lambda: seen.update(argv=list(sys.argv), level=G.order_level(), sha=G._catalog().sha))
    path = hospital_file(tmp_path)
    monkeypatch.setattr(sys, "argv", ["staged_consult.py", "--order-level", "hospital", "--test-catalog", str(path),
                                      "--profiles", "p.jsonl"])
    G.main()
    assert seen == {"argv": ["staged_consult.py", "--profiles", "p.jsonl"], "level": "hospital",
                    "sha": H.load(path).sha}
