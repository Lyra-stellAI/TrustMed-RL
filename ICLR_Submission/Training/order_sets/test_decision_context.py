import torch

from decision_context import ClinicalHash, combine
from tool_selector import encode


def test_history_and_results_survive_long_reasoning_and_have_distinct_features():
    encoder = ClinicalHash(["Laboratory/Hematology"], [])
    reasoning = "history " * 250 + "Obtain a complete blood count."
    row = {"turn": 7, "reasoning": reasoning,
           "prior_history": [{"turn": 0, "answer": "Earlier fever."}],
           "prior_workup": [{"turn": 2, "result": "Earlier fever."}]}
    full, texts = encoder.transform([row])
    base = encode([reasoning], "decision", "cpu")
    assert texts == [reasoning.strip()]
    assert torch.equal(combine(full, 0, 0), base)
    assert not torch.equal(full[1], full[2])
    assert not torch.equal(combine(full, .35, .35), combine(full, 0, .35))
    assert not torch.equal(combine(full, .35, .35), combine(full, .35, 0))
    empty, _ = encoder.transform([{"reasoning": reasoning}])
    assert torch.equal(combine(empty, .35, .35), base)


def test_labels_and_orders_ignored_and_only_earlier_events_are_visible():
    encoder = ClinicalHash(["Laboratory/Hematology"], ["Imaging/Computed Radiography"])
    row = {"turn": 4, "reasoning": "Clarify the next test.",
           "prior_history": [{"turn": 1, "answer": "My symptoms started yesterday."}],
           "prior_workup": [{"turn": 2, "result": "Temperature was 38 C."}]}
    actual = dict(row, target=["Laboratory/Hematology"], tool_calls=["anything"], actual_action="anything",
                  prior_history=[*row["prior_history"], {"turn": 5, "answer": "Later."}],
                  prior_workup=[dict(row["prior_workup"][0], orders=["Imaging/Computed Radiography"]),
                                {"turn": 4, "result": "Current turn result."}])
    clean, _ = encoder.transform([row])
    changed, _ = encoder.transform([actual])
    for a, b in zip(clean, changed):
        assert torch.equal(a, b)
