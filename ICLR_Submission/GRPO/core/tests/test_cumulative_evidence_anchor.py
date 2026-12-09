"""The two acquisition permutations, budget, and public delivery boundaries."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sp_consult as sc


def environment(tmp_path, patient="001"):
    config = sc.Config(
        profiles=tmp_path / "chart",
        out=tmp_path,
        integrity_check=False,
        anchor_mode=sc.ANCHOR_V9,
        max_workup_turns=8,
        prompt_version=3,
        prompt_contract=3,
        corrupt_rate=0,
    )
    eye = next(iter(sc.PE_MENU_MAP["eyes"]))
    records = [
        sc.Record("Physical_Examination", eye, "Eyes", "Conjunctival pallor", event_id="E01"),
        sc.Record("Laboratory", "Hematology", "Hemoglobin", "9.2 g/dL", event_id="E02"),
        sc.Record("Laboratory", "Hematology", "MCV", "72 fL", event_id="E03"),
        sc.Record("Laboratory", "General Laboratory Testing", "Ferritin", "5 ng/mL", event_id="E04"),
        sc.Record("Pathology", "Histopathology", "Biopsy", "Not available in record.", event_id="E08"),
        sc.Record("Laboratory", "Immunology", "Antibodies", "Negative"),
    ]
    ep = sc.Episode("PMC1", [], [], {}, "patient", "", records, patient_case_id=patient)
    return sc.Env(config, ep)


def key(env, used):
    return sc.anchor_key("workup", {}, env, 0, used, None, sc.ANCHOR_V9)


def test_v9_history_arms_share_the_original_workup_state(tmp_path):
    env = environment(tmp_path)
    env.opening_history_ids = frozenset({"DEM-01"})
    first = {"known_facts": [{"fact_id": "DEM-01"}, {"fact_id": "HPI-01"}]}
    second = {"known_facts": [{"fact_id": "DEM-01"}, {"fact_id": "HPI-02"}]}
    before = key(env, 0)
    env.execute("order_tests", ["Laboratory/Hematology"])
    after = key(env, 1)
    assert before != after and key(env, 0) != after
    for mode in sc.HISTORY_STUDY_MODES:
        if mode.startswith("v9_"):
            arm = mode.split("_history_", 1)[1]
            for deck in (first, second):
                history = sc.anchor_key("history", deck, env, 1, 0, None, mode)
                assert history == sc.anchor_key("history", deck, env, 1, 0, None, f"v8_history_{arm}")
                assert sc.anchor_key("workup", deck, env, 1, 1, None, mode) == after
                assert sc.anchor_key("conclude", deck, env, 1, 1, None, mode) == sc.anchor_key(
                    "conclude", deck, env, 1, 1, None, sc.ANCHOR_V9)


def test_four_rollouts_share_two_pre_action_states(tmp_path):
    cbc = ("order_tests", ["Laboratory/Hematology"])
    ferritin = ("order_tests", ["Laboratory/General Laboratory Testing"])
    exam = ("physical_examination", ["eyes"])
    states = []
    for actions in ((cbc, ferritin), (ferritin, cbc), (cbc, exam), (exam, cbc)):
        env = environment(tmp_path)
        for action in actions:
            env.execute(*action)
        states.append((key(env, 2), env.acquired_result_ids()))
    assert states[0] == states[1] and states[2] == states[3] and states[0] != states[2]
    assert [v[0] for v in states[0][1]] == ["event/E02", "event/E03", "event/E04"]
    assert [v[0] for v in states[2][1]] == ["event/E01", "event/E02", "event/E03"]
    assert key(env, 3) != states[3][0]
    other = environment(tmp_path, patient="002")
    other.execute(*exam)
    other.execute(*cbc)
    assert key(other, 2) != states[3][0]


def test_legacy_ids_are_local_and_only_public_findings_enter(tmp_path):
    env = environment(tmp_path)
    env.execute("order_tests", ["Pathology/Histopathology"])
    assert env.acquired_result_ids() == []
    env.execute("order_tests", ["Laboratory/Immunology"])
    observed = env.acquired_result_ids()
    assert observed == [("row/5", -1)]
    env.execute("order_tests", ["Laboratory/Immunology"])
    assert env.acquired_result_ids() == observed
    other = environment(tmp_path)
    other.ep.records[5].findings = "Positive"
    other.execute("order_tests", ["Laboratory/Immunology"])
    assert key(other, 2) != key(env, 2)


def test_independently_released_panel_results(tmp_path):
    env = environment(tmp_path)

    class PanelEpisode(sc.Episode):
        pass

    ep = PanelEpisode("PMC1", [], [], {}, "patient", "", env.ep.records)
    ep.lines = {1: ["Hemoglobin 9.2 g/dL", "MCV 72 fL"]}
    env.ep = ep
    env.text_result_ids.add(1)
    env.units_out = {(1, 0): "Hemoglobin"}
    early = key(env, 1)
    assert env.acquired_result_ids() == [("event/E02", 0)]
    env.units_out = {(1, 1): "MCV"}
    assert key(env, 1) != early
    env.units_out[(1, 0)] = "Hemoglobin"
    assert env.acquired_result_ids() == [("event/E02", 0), ("event/E02", 1)]
