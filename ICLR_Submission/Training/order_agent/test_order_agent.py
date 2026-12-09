import pytest

from order_agent import EXAM, RETURN, TEST, action_aliases, decide, explicit_decision, features, pick
from train import Menu, episode_decisions


ECG = TEST + "Physiologic/Cardiac rhythm testing: 12-lead electrocardiogram"


@pytest.fixture(scope="module")
def menu():
    return Menu()


def test_only_earlier_observations_reach_model(menu):
    ep = {"meta": {"pmcid": "case"}, "opening": {"answer": "PUBLIC_COMPLAINT"}, "final": "PRIVATE_ANSWER",
          "turns": [
              {"turn": 1, "phase": "workup", "think": "Check vital signs.", "verb": "physical_examination",
               "payload": ["vital signs"], "observation": "vital signs — Pulse: EARLIER_RESULT"},
              {"turn": 2, "phase": "workup", "think": "I will obtain a 12-lead ECG.", "verb": "order_tests",
               "payload": ["Physiologic/ECG"], "observation": "Physiologic/ECG — Electrocardiogram: CURRENT_RESULT"},
              {"turn": 3, "phase": "workup", "think": "The rhythm question is answered.", "verb": "final_diagnosis",
               "payload": "PRIVATE_ANSWER", "remaining": 1}]}
    a, b, c = list(episode_decisions(ep, menu, {}))
    assert b.preferred == [ECG] and c.preferred == [RETURN]
    assert a.state["workup"] == []
    assert "EARLIER_RESULT" in str(b.state) and "CURRENT_RESULT" not in str(b.state)
    assert "CURRENT_RESULT" in str(c.state) and "PRIVATE_ANSWER" not in str(c.state)
    ep["turns"][1]["observation"] = ep["turns"][1]["observation"].replace("CURRENT_RESULT", "DIFFERENT_RESULT")
    assert features(b.state) == features(list(episode_decisions(ep, menu, {}))[1].state)


def test_unreported_order_and_forced_final_do_not_become_stop_labels(menu):
    ep = {"meta": {"pmcid": "case"}, "opening": {"answer": "Palpitations."}, "turns": [
        {"turn": 1, "phase": "workup", "think": "I will obtain an ECG.", "verb": "order_tests",
         "payload": ["Laboratory/Hematology"], "observation": "Laboratory/Hematology: Not available in record."},
        {"turn": 2, "phase": "workup", "think": "Time limit reached.", "verb": "final_diagnosis", "remaining": 0}]}
    assert list(episode_decisions(ep, menu, {})) == []
    example, = episode_decisions(ep, menu, {}, add_explicit=True)
    assert example.preferred == [ECG] and example.label_source == "explicit_request"
    reviewed, = episode_decisions(ep, menu, {("case", 1): {"preferred": [ECG], "rejected": [RETURN]}})
    assert reviewed.preferred == [ECG] and reviewed.rejected == [RETURN]


def test_order_ledger_repeat_and_pending(menu):
    def choose(reason, workup):
        return decide([0, 2, 1, 1], [RETURN, ECG], {"reasoning": reason, "workup": workup}, 0, menu.request_names)
    original = "I will obtain an ECG."
    repeat = "I will repeat the ECG because a new episode has just started."
    assert choose(original, []) == ECG
    assert choose(original, [{"completed": [ECG], "result": "A tracing is already reported."}]) == RETURN
    assert choose(original, [{"unavailable": [ECG]}]) == RETURN
    assert choose(repeat, [{"pending": [ECG]}]) == RETURN
    assert choose(repeat, [{"pending": [ECG]}, {"completed": [ECG]}]) == ECG
    assert choose("I will repeat the ECG.", [{"completed": [ECG]}]) == RETURN
    assert choose("No further testing is needed.", []) == RETURN


def test_catalog_granularity_and_deferral(menu):
    family = TEST + "Laboratory/Hematology"
    state = {"reasoning": "I will order a CBC."}
    assert decide([0, 2, 1, 1], [RETURN, ECG], state, 0, menu.request_names, category_only=True) == family
    assert decide([0, 2, 1, 1], [RETURN, ECG], state, 0, menu.request_names) == RETURN
    assert explicit_decision("Perform a focused neurologic examination.", menu.request_names)[0] == EXAM + "neurologic"
    assert explicit_decision("I will order ECG and TSH.", menu.request_names)[0] is None
    assert explicit_decision("If symptoms recur, I will order an ECG.", menu.request_names)[0] == RETURN
    assert explicit_decision("Order an ECG. If symptoms recur, obtain a TTE.", menu.request_names)[0] == ECG
    assert explicit_decision("I will order an ECG to see if the rhythm has changed.", menu.request_names)[0] == ECG
    assert explicit_decision("Do not repeat the ECG.", menu.request_names)[0] == RETURN
    assert action_aliases(TEST + "Laboratory/Flow cytometry: Lymphocyte subsets: CD4/CD8") == {
        "lymphocyte subsets cd4 cd8"}


def test_separate_acquisition_and_order_type_decisions():
    actions = [RETURN, ECG, EXAM + "neurologic"]
    assert pick([0, 3, 8, -1, 1], actions, set(), 0) == RETURN
    assert pick([0, 3, 8, 1, 1], actions, set(), 0) == ECG
    assert pick([0, 3, 8, 1, -1], actions, set(), 0) == EXAM + "neurologic"
    assert pick([0, 3, 8, 1, 1], actions, {ECG}, 0) == RETURN
    assert decide([0, 3, 8, -1, 1], actions, {"reasoning": "I will order an ECG."},
                  0, {"ecg": ECG}) == RETURN
