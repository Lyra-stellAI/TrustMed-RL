import numpy as np

from doctor_action_data import proposed_action
from doctor_action_model import ActionFeatures, action_skip_features, explicit_orders, limit_orders, parse_proposal
from action_skip_rules import corrected_scores


def test_pre_execution_source_keeps_over_budget_and_rejected_requests():
    step = {"raw": "<reasoning>x</reasoning><action>physical_examination: eyes, skin, ears, neck</action>",
            "payload": ["eyes", "skin", "ears"], "verb": "invalid", "observation": "ignored"}
    assert proposed_action(step) == ("physical_examination: eyes, skin, ears, neck", "raw")
    assert proposed_action({**step, "doctor_raw": "<action>order_tests: Imaging/Ultrasound</action>"})[0].endswith("Ultrasound")
    assert proposed_action({**step, "doctor_raw": "no action tag"}) == (None, "no_action_tag")
    assert proposed_action({"verb": "order_tests", "payload": ["eyes"]}) == (None, "no_doctor_text")


def test_category_sets_depend_on_the_menu_used_by_the_doctor():
    ids = ["Imaging/Computed tomography", "Imaging/CT angiography", "Physical examination/eyes"]
    menu = [{"action": a, "aliases": [], "examples": []} for a in ids]
    encoder = ActionFeatures(menu, {"imaging/computed tomography": ids[:2]})
    raw = ["order_tests: Imaging/Computed Tomography", "physical_exam: eyes"]
    _, old = encoder.encode(raw, "legacy")
    _, new = encoder.encode(raw, "native")
    assert old[0, :, 1].tolist() == [1, 1, 0] and old[0, :, 2].tolist() == [.5, .5, 0]
    assert new[0, :, 0].tolist() == [1, 0, 0] and old[1, :, 0].tolist() == [0, 0, 1]
    assert parse_proposal("order_tests — Imaging/Ultrasound") == ("order_tests", "Imaging/Ultrasound")


def test_joint_budget_deduplicates_by_mask_and_breaks_ties_in_menu_order():
    selected = np.array([[1, 1, 0, 1, 1], [0, 0, 0, 0, 0], [0, 1, 0, 0, 0]], bool)
    scores = np.array([[.9, .7, .99, .7, .8], [.2]*5, [.1]*5])
    assert limit_orders(selected, scores).tolist() == [[True, True, False, False, True], [False]*5,
                                                      [False, True, False, False, False]]


def test_exclusive_skip_reads_the_original_proposal_and_preserves_the_ledger():
    names = ["Imaging/Ultrasonography", "Imaging/Radiography", "Physical examination/eyes", "Physical examination/skin"]
    encoder = ActionFeatures([{"action": a, "aliases": [], "examples": []} for a in names], {})
    verbs, signals = encoder.encode(["order_tests: Imaging/Ultrasonography", "physical_examination: eyes"], "native")
    p = np.array([[.7, .45, .1, .03]]*2, dtype=np.float32)
    seen = np.array([[0, 1, 0, 0]]*2, bool)
    x, named, eligible = action_skip_features(p, seen, ["Consider the next step."]*2, encoder, verbs, signals)
    assert (x[0] != x[1]).any() and named[0,0] and named[1,2] and not eligible[:,1].any()
    cut = np.array([.4, .4, .6, .6])
    setting = {"mode": "independent", "skip_threshold": .5, "relative": .8}
    assert explicit_orders(p, cut, eligible, named, np.array([.5,.49]), setting).tolist() == [[False]*4, [True,False,False,False]]


def test_type_only_blocks_item_names_and_counts_from_skip_rescue_and_rsi():
    actions = ["Imaging/Radiography", "Imaging/Ultrasonography", "Physical examination/skin", "Physical examination/eyes"]
    enc = ActionFeatures([{"action": a, "aliases": [], "examples": []} for a in actions], {})
    verbs, signals = enc.encode(["order_tests", "order_tests: Imaging/Radiography",
                                 "order_tests: Imaging/Ultrasonography, eyes, skin", "physical_examination: eyes"],
                                "native", include_items=False)
    assert signals is None and verbs.tolist() == ["order_tests"]*3 + ["physical_examination"]
    p = np.full((4,4), .4, dtype=np.float32)
    texts = ["Consider the next step."]*4
    gate, named, eligible = action_skip_features(p, np.zeros_like(p, bool), texts, enc, verbs, signals)
    np.testing.assert_array_equal(gate[:3], np.repeat(gate[:1], 3, axis=0))
    assert (gate[3] != gate[0]).any() and not named.any()
    rules = [{"action": "Skip", "term": "proposal|verb|order_tests", "weight": -1.},
             {"action": actions[0], "term": "proposal|unique|Imaging/Radiography", "weight": 1.}]
    q, ps = corrected_scores(p, np.full(4, .5, dtype=np.float32), texts, verbs, signals, eligible, actions, rules)
    np.testing.assert_array_equal(q, p)
    assert ps[0] == ps[1] == ps[2] < .5 and ps[3] == .5


def test_rsi_can_update_the_skip_score_without_changing_an_unrelated_item_or_turn():
    actions = ["Imaging/Ultrasonography", "Imaging/Radiography"]
    p = np.array([[.7,.4],[.7,.4]], dtype=np.float32)
    ps = np.array([.6,.6], dtype=np.float32)
    signals = np.zeros((2,2,5), dtype=np.float32)
    signals[0,0,0] = 1
    term = "proposal|unique|Imaging/Ultrasonography"
    rules = [{"action":"Skip", "term":term, "weight":-1.}, {"action":actions[0], "term":term, "weight":.5}]
    q, corrected = corrected_scores(p, ps, ["Proceed."]*2, ["order_tests"]*2, signals, np.ones_like(p, bool), actions, rules)
    assert q[0,0] > p[0,0] and corrected[0] < .5
    np.testing.assert_array_equal(q[1], p[1])
    np.testing.assert_array_equal(q[:,1], p[:,1])
    assert corrected[1] == ps[1]
