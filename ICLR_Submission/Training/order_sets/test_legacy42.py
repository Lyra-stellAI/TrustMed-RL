import pytest
import torch

from context_inputs import ClinicalText
from legacy42_data import CAPS, build_menu
from legacy42_ledger import NativeLedger
from legacy42_model import LegacyMediumOrderAgent
from reasoning_labels import PlanLabels
from tool_catalog import PE, simulator_response


@pytest.fixture(scope="module")
def native():
    menu, terms, _, legacy = build_menu()
    actions = [r["action"] for r in menu]
    label = PlanLabels(menu, terms)
    label.text = ClinicalText(actions, legacy).reasoning
    return menu, label


def test_native_catalog_matches_each_simulator_argument(native):
    import sp_consult as sim
    menu, _ = native
    assert {r["argument"] for r in menu if r["function"] == "order_tests"} == set(sim.test_pairs(2))
    assert {r["argument"] for r in menu if r["function"] == "physical_examination"} == set(sim.PE_ORDER_NAMES)
    assert len(menu) == 63
    for r in menu:
        assert r["description"] and r["argument"]


def test_native_repeat_guard_counts_acknowledgements_before_current_turn():
    histology = "Pathology/Histopathology"
    radiography = "Imaging/Computed Radiography"
    skin = PE + "skin"
    urine = "Laboratory/Urinalysis"
    mapper = NativeLedger([histology, radiography, skin, urine], {"Pathology/Microscopy": [histology]})
    turns = [
        {"turn": 1, "verb": "order_tests", "payload": ["Pathology/Microscopy", radiography],
         "observation": "Pathology/Microscopy — Tissue: finding.\n" + radiography + ": Not available in record."},
        {"turn": 2, "verb": "physical_examination", "payload": ["skin"],
         "observation": "skin — Skin: normal.\neyes — Eyes: normal."},
        {"turn": 3, "verb": "order_tests", "payload": [urine], "observation": urine + ": Already ordered."},
        {"turn": 4, "verb": "order_tests", "payload": [urine], "observation": urine + ": Accepted.", "noop": True},
        {"turn": 5, "verb": "order_tests", "payload": [urine], "observation": urine + ": Accepted.", "error": True},
        {"turn": 6, "verb": "order_tests", "payload": [urine], "observation": urine + ": Accepted."},
        {"turn": 7},
    ]
    snapshots = mapper.ledger(list(reversed(turns)), {1, 2, 6, 7})
    assert snapshots[1][1] == set()
    assert snapshots[2][1] == {histology, radiography}
    assert snapshots[6][0] == [{"turn": 1, "actions": sorted([histology, radiography])}, {"turn": 2, "actions": [skin]}]
    assert snapshots[7][1] == {histology, radiography, skin, urine}


def test_explicit_multiple_and_generic_restatement(native):
    _, label = native
    text = ("I will order blood cultures, CBC, urinalysis and a chest radiograph. "
            "Therefore ordering these baseline labs plus chest x-ray is the single best next action.")
    ref = label(text)
    assert set(ref["target"]) == {"Laboratory/Hematology", "Laboratory/Microbiology",
                                 "Laboratory/Urinalysis", "Imaging/Computed Radiography"}
    assert all(text[e["start"]:e["end"]] == e["quote"] for e in ref["evidence"])
    assert label("Therefore I will request ophthalmic physiologic diagnostic testing plus conjunctival impression cytology.")["target"] == [
        "Pathology/Cytopathology", "Physiologic/Ophthalmic Examination and Testing"]
    assert label("I will order a CBC now. If this is abnormal, consider a CT.")["target"] == ["Laboratory/Hematology"]
    assert label("I will ask the patient about prior symptoms.")["target"] == []


def test_native_tool_calls_split_without_losing_selected_items(native):
    import sp_consult as sim
    menu, _ = native
    actions = [r["action"] for r in menu]
    selected = actions[:6] + [a for a in actions if a.startswith(PE)][:5]
    agent = LegacyMediumOrderAgent.__new__(LegacyMediumOrderAgent)
    agent.catalog = menu
    agent.cfg = {"threshold": .5, "call_caps": CAPS, "actions": actions}
    agent.probabilities = lambda row: torch.tensor([.5 if a in selected else .49 for a in actions])
    out = agent.choose({"reasoning": "Choose the current plan."})
    assert len(out["order_probabilities"]) == 63
    calls = out["tool_calls"]
    assert [len(next(iter(c["arguments"].values()))) for c in calls] == [4, 2, 4, 1]
    served = []
    for c in calls:
        parsed = sim.parse_doctor_ex(simulator_response("Choose the current plan.", c), contract=3, menu=2)
        assert not parsed.error and not parsed.dropped and parsed.verb == c["name"]
        served.extend([PE+a if parsed.verb=="physical_examination" else a for a in parsed.payload])
    assert served == selected
