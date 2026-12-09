import numpy as np

from explicit_skip import decide, medical_options, requested_objects, restore_requests
from skip_result_evidence import materialized, observed


def test_implicit_skip_uses_only_eligible_categories_and_family_cutoffs_before_joint_cap():
    from compare_full_skip_decoding import implicit_orders
    cutoffs = np.array([.4, .4, .6, .6, .4])
    scores = np.array([[.39, .99, .59, .30, .2], [.40, .41, .60, .95, .51], [.40, .1, .60, .20, .1]])
    eligible = np.ones_like(scores, dtype=bool)
    eligible[0,1] = False
    expected = [[False]*5, [False,False,True,True,True], [True,False,True,False,False]]
    assert implicit_orders(scores, eligible, cutoffs).tolist() == expected


def test_gate_can_restore_two_intended_tests_below_the_regular_cut():
    p = np.array([[.35, .29, .97], [.35, .29, .97], [.35, .29, .97]])
    eligible = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 0]], bool)
    named = np.array([[1, 1, 0]]*3, bool)
    ordinary, rescue = medical_options(p, eligible, named, np.array([.63, .63, .5]), .8)
    assert not ordinary.any()
    setting = {"mode": "independent", "skip_threshold": .5}
    selected = decide(ordinary, rescue, np.array([.1, .5, .1]), setting)
    assert selected.tolist() == [[True, True, False], [False]*3, [False]*3]


def test_rescue_only_keeps_previously_selected_categories():
    regular = np.array([[1, 0], [0, 0]], bool)
    rescue = np.array([[0, 1], [0, 1]], bool)
    prob = np.array([.9, .1])
    assert decide(regular, rescue, prob, {"mode": "independent", "skip_threshold": .5}).tolist() == [[False]*2, [False, True]]
    assert decide(regular, rescue, prob, {"mode": "rescue_only", "skip_threshold": .5}).tolist() == [[True, False], [False, True]]


def test_only_affirmative_new_orders_in_the_final_plan_qualify():
    objects = requested_objects("A CT is an alternative. I will order ultrasound (high-yield here) "
                                "and a radiograph (to assess the area) to exclude a fracture.")
    assert "ultrasound" in objects and "radiograph" in objects
    assert "CT" not in objects and "fracture" not in objects
    for statement in ("If fever persists, I will order a CBC.", "I will order a CBC if the fever persists.",
                      "We should review the prior CT.", "Could a radiograph be informative?",
                      "We should order a CBC rather than a radiograph.", "No further tests are indicated."):
        assert not requested_objects(statement)


def test_explicit_request_rescue_keeps_existing_sets_and_prior_order_exclusions():
    selected = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=bool)
    eligible = np.array([[1, 1, 1], [1, 1, 0], [1, 1, 1]], dtype=bool)
    named = np.array([[1, 1, 1], [1, 1, 1], [0, 0, 0]], dtype=bool)
    scores = np.array([[.65, .42, .37], [.31, .34, .55], [.55, .02, .45]])
    recovered = restore_requests(selected, eligible, named, scores, np.array([.63, .63, .5]), .4)
    assert recovered.tolist() == [[True, False, False], [True, True, False], [False]*3]


def test_observations_keep_normal_findings_and_attached_images():
    assert materialized("Normal heart sounds.") and not materialized("(no findings text)")
    step = {"verb": "physical_examination", "payload": ["general", "skin", "eyes", "vital signs"],
            "observation": "general — General appearance: Alert.\nskin — Lesion: [image IMG-1 attached — check next]\n"
                           "eyes — Fundus: [image pending — delivered later]\nvital signs: Not available in record.\n"
                           "eyes — Fundus (post-treatment — after surgery): Clear.\n"
                           "abdomen — Abdomen: Soft."}
    assert [(a, n) for a,n,_ in observed(step)] == [("general", "General appearance"), ("skin", "Lesion")]
