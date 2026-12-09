import json

import numpy as np
import pytest
import torch

from context_inputs import ClinicalText
from rlcd_model import COMMON_DIM, ROUTER_DIM, VIEW_DIM, VIEWS, marginal
from semantic_router import GLOBAL_DIM, LOCAL_DIM, SemanticSelector, mention_features
from semantic_states import episode_states, export, packet
from semantic_supervision import blended_label, decision_loss, targets, view_scores
from tool_selector import CatalogTerms
from train_semantic_router import clinical_calibration, clinical_gold, load_training


MRI = "Imaging/Magnetic resonance imaging"
MENU = [{"action": MRI, "aliases": ["MRI"], "examples": []}]


def test_local_representation_separates_discourse_and_is_candidate_specific():
    terms = CatalogTerms(MENU + [{"action": "Laboratory/Hematology", "aliases": ["CBC"], "examples": []}], True)
    texts = ["MRI is indicated to confirm the diagnosis.", "MRI has already been performed.",
             "MRI may be considered if CT is inconclusive.", "MRI is unlikely to provide additional diagnostic value."]
    local = [mention_features(s, terms) for s in texts]
    assert len({a[0].tobytes() for a in local}) == 4
    assert all(not a[1].any() for a in local)
    assert not np.array_equal(mention_features("Order CBC; defer MRI.", terms)[0], local[0][0])


def test_unknown_is_masked_per_target_and_teacher_blends_only_where_known():
    row = {"row_id": "r", "state_sha256": "h", "intent_target": [MRI], "intent_complete": False,
           "actual_action": ["other"], "target": ["other"]}
    ann = {"r": {"state_sha256": "h", "annotator": "teacher", "intent": {MRI: {"teacher": .4, "alpha": .25}},
                 "clinical": {"other": {"teacher": .7}}, "tools": {MRI: {"conditional": .2}}}}
    y = targets([row], ann, [MRI, "other"])
    assert y["intent"][0, 0] == pytest.approx(.85) and y["intent"][0, 1].isnan()
    assert y["clinical"][0, 1] == pytest.approx(.7) and y["clinical"][0, 0].isnan()
    assert y["tools"].isfinite().sum() == 1 and y["global"].isnan().all()
    assert blended_label({"gold": 0, "teacher": .8, "alpha": .25}) == pytest.approx(.2)
    assert blended_label({"teacher": .4, "alpha": 0}) is None
    with pytest.raises(ValueError):
        targets([{**row, "state_sha256": "changed"}], ann, [MRI, "other"])
    with pytest.raises(ValueError):
        blended_label({"teacher": 1.2})


def test_exact_routing_matches_analytic_gradient_and_ignores_unknowns_and_invalid_views():
    logits = torch.tensor([[[1., -8.], [-1., 8.], [3., 1.]]], requires_grad=True)
    actor = torch.tensor([[.2, -.3, 1.]], requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    lp = actor.masked_fill(~valid, -1e9).log_softmax(-1)
    y = {"intent": torch.tensor([[.75, torch.nan]]), "clinical": torch.full((1, 2), torch.nan)}
    clinical = torch.zeros_like(logits, requires_grad=True)
    out = {"intent": logits, "clinical": clinical, "log_policy": lp}
    score, _ = view_scores(logits, y["intent"], .5)
    loss = decision_loss(out, y, valid, routing="exact", brier_weight=.5, kl_weight=0.)
    loss.backward()
    pi = lp.detach().exp()
    torch.testing.assert_close(actor.grad, .3*pi*(score.detach()-(pi*score.detach()).sum(1, keepdim=True)))
    assert not logits.grad[:, :, 1].any() and not logits.grad[:, 2].any()
    assert clinical.grad is None or not clinical.grad.any()


def test_new_intent_residual_starts_at_reference_for_every_view():
    net = SemanticSelector(3)
    b = {"common": torch.randn(2, 3, COMMON_DIM), "semantic_text": torch.randn(2, GLOBAL_DIM),
         "semantic_local": torch.randn(2, 3, LOCAL_DIM), "view": torch.randn(2, len(VIEWS), 3, VIEW_DIM),
         "valid": torch.tensor([[1,1,0,1,0,0], [1,1,1,1,1,1]], dtype=torch.bool),
         "router": torch.randn(2, len(VIEWS), ROUTER_DIM)}
    z, lp = net.base(b)
    out = net(b)
    torch.testing.assert_close(z, out["intent"])
    torch.testing.assert_close(marginal(z, lp), marginal(out["intent"], out["log_policy"]))
    assert out["global"].shape == (2,8) and out["tools"].shape == (2,3,6)


def test_pair_reduction_matches_flattened_bce_on_known_coordinates():
    logits = torch.tensor([[[2., -2., .5]], [[-3., 5., 8.]]], requires_grad=True)
    y = torch.tensor([[1., 0., 1.], [1., torch.nan, torch.nan]])
    outputs = {"intent": logits, "clinical": torch.zeros_like(logits), "log_policy": torch.zeros(2,1)}
    loss = decision_loss(outputs, {"intent": y, "clinical": torch.full_like(y, torch.nan)}, torch.ones(2,1, dtype=torch.bool),
                         routing="exact", brier_weight=.5, kl_weight=0., reduction="known_pairs")
    loss.backward()
    flat = logits.detach()[:,0].clone().requires_grad_()
    mask = y.isfinite()
    reference = torch.nn.functional.binary_cross_entropy_with_logits(flat[mask], y[mask]) + .5 * (flat[mask].sigmoid() - y[mask]).square().mean()
    reference.backward()
    torch.testing.assert_close(flat.grad, logits.grad[:,0])


def test_teacher_packet_excludes_future_and_harness_decisions(tmp_path):
    clean = ClinicalText([MRI])
    row = {"row_id": "r", "pmcid": "case", "turn": 2, "reasoning": "Order MRI. <action>order_tests: CT</action>",
           "prior_orders": [{"turn": 2, "actions": ["future"]}],
           "prior_workup": [{"turn": 1, "result": "Prior finding.\nStatus (post-treatment — at discharge): future."},
                            {"turn": 2, "result": "future"}], "prior_history": [], "final": "future"}
    item = packet(row, clean)
    assert "future" not in json.dumps(item) and "order_tests" not in item["reasoning"]
    entry = tmp_path / "order_entry.jsonl"
    entry.write_text(json.dumps({"pmcid": "case", "visited_state": row, "router_sha256": "sha",
                                 "intent_probabilities": {MRI: 1.}, "names": ["future"]}) + "\n", encoding="utf-8")
    dest = tmp_path / "teacher.jsonl"
    assert export(entry, MENU, "round1", dest, order_entries=True) == {"states": 1}
    result = json.loads(dest.read_text(encoding="utf-8"))
    assert result["state_sha256"] == item["state_sha256"] and "intent_probabilities" not in result
    assert export(entry, MENU, "round1", dest, order_entries=True) == {"states": 1}
    changed = dest.read_bytes() + b"\n"
    dest.write_bytes(changed)
    with pytest.raises(ValueError, match="different visited-state export"):
        export(entry, MENU, "round1", dest, order_entries=True)
    assert dest.read_bytes() == changed


def test_episode_recovery_contains_only_previous_observations_and_original_doctor_reasoning():
    ep = {"meta": {"pmcid": "P_alias", "source_pmcid": "P"}, "opening": {"answer": "pain"}, "turns": [
        {"turn": 1, "verb": "order_tests", "phase": "workup", "think": "Order MRI.", "observation": "Result unavailable."},
        {"turn": 2, "verb": "order_tests", "phase": "workup", "think": "rewritten", "doctor_raw": "<think>Reassess the prior order.</think>", "observation": "future"}],
          "final": "future"}
    class Ledger:
        def ledger(self, turns, wanted):
            return {1: ([], set(), set()), 2: ([{"turn": 1, "actions": [MRI]}], set(), set())}
    rows = list(episode_states(ep, "run", ClinicalText([MRI]), Ledger()))
    assert all(r["pmcid"] == "P" for r in rows)
    assert rows[0]["prior_orders"] == [] and rows[0]["prior_workup"] == []
    assert rows[1]["reasoning"] == "Reassess the prior order." and rows[1]["prior_orders"][0]["actions"] == [MRI]
    assert "unavailable" in str(rows[1]["prior_workup"]).lower() and "future" not in json.dumps(rows)


def test_duplicate_visited_annotation_augments_original_and_rejects_heldout(tmp_path):
    clean = ClinicalText([MRI])
    original = {"row_id": "old", "pmcid": "training-patient", "turn": 2, "reasoning": "Order MRI.",
                "intent_target": [MRI], "intent_complete": False}
    (tmp_path / "train.jsonl").write_text(json.dumps(original)+"\n", encoding="utf-8")
    visit = packet({**original, "row_id": "replay"}, clean)
    ann = {"replay": {"row_id": "replay", "state_sha256": visit["state_sha256"], "annotator": "teacher",
                      "clinical": {MRI: {"teacher": .4}}}}
    base, extra, _, dup, aggregated = load_training(tmp_path, ann, {"replay": visit}, clean, MENU, 1)
    assert len(base) == 1 and not extra and dup == 1
    assert targets(base, aggregated, [MRI])["clinical"][0,0] == pytest.approx(.4)
    with pytest.raises(ValueError, match="outside the training split"):
        load_training(tmp_path, {}, {"replay": {**visit, "pmcid": "held-out"}}, clean, MENU, 1)


def test_clinical_calibration_uses_reviewed_gold_and_visible_support_only():
    clean = ClinicalText([MRI])
    rows = [packet({"row_id": str(i), "pmcid": str(i), "turn": 1, "reasoning": "Order MRI."}, clean) for i in range(4)]
    ann = {r["row_id"]: {"annotator": "reviewer", "state_sha256": r["state_sha256"],
           "clinical": {MRI: {"gold": y}, "other": {"teacher": .1}}} for r, y in zip(rows, (0, 1, 0, 1))}
    gold = clinical_gold(rows, ann, clean, [MRI, "other"])
    assert gold.isfinite().sum() == 4
    p = torch.tensor([[.25, .3], [.45, .2], [.5, .4], [.85, .1]])
    transform, _, n = clinical_calibration(p, gold, [4, 0])
    assert n == 4 and transform["slope"] > 0
    _, _, n = clinical_calibration(p, gold, [0, 4])
    assert n == 0


def test_unplanned_clinical_score_cannot_create_an_order():
    from semantic_router import SemanticOrderAgent
    agent = SemanticOrderAgent.__new__(SemanticOrderAgent)
    agent.cfg = {"actions": [MRI], "threshold": .5, "clinical_calibration": "unfitted"}
    agent.catalog = [{**MENU[0], "function": "order_tests", "argument": MRI}]
    agent.estimates = lambda row: (torch.tensor([.1]), {"clinical_probabilities": {MRI: .99}})
    chosen = agent.choose("Review current evidence.")
    assert chosen["clinical_probabilities"][MRI] == .99 and chosen["tool_calls"] == []


def test_test_cutoff_includes_equal_scores_and_preserves_the_exam_cutoff():
    from semantic_router import SemanticOrderAgent
    from tool_catalog import PE

    exam = PE + "Skin"
    agent = SemanticOrderAgent.__new__(SemanticOrderAgent)
    agent.cfg = {"actions": [MRI, exam], "threshold": .52, "clinical_calibration": "unfitted"}
    agent.catalog = [{"action": MRI, "function": "order_tests", "argument": MRI},
                     {"action": exam, "function": "physical_examination", "argument": "Skin"}]
    agent.estimates = lambda row: (torch.tensor([.5, .51]), {"clinical_probabilities": {}})
    assert agent.choose("Order MRI.")["tool_calls"] == []
    agent.cfg["test_threshold"] = .5
    decision = agent.choose("Order MRI.")
    assert decision["test_categories"] == [MRI] and decision["physical_examinations"] == []


def test_no_readable_reasoning_preserves_null_clinical_scores():
    from types import SimpleNamespace
    from semantic_router import SemanticOrderAgent
    agent = SemanticOrderAgent.__new__(SemanticOrderAgent)
    agent.cfg = {"actions": [MRI], "threshold": .5, "clinical_calibration": "unfitted"}
    agent.catalog = MENU
    agent.encoder = SimpleNamespace(clinical=SimpleNamespace(clean=ClinicalText([MRI])))
    chosen = agent.choose("...")
    assert chosen["clinical_probabilities"] == {MRI: None}
    assert chosen["order_probabilities"] == {MRI: 0.} and chosen["tool_calls"] == []


def test_semantic_action_readout_preserves_other_families_and_empty_reasoning():
    from doctor_action_model import ActionFeatures, VERBS
    from semantic_router import SemanticOrderAgent, intent_probability

    exam = "Physical examination/skin"
    coefs = np.zeros((2, 2 + len(VERBS) + 5), np.float32)
    coefs[:, 2 + len(VERBS)] = 5
    affine = {"slope": 1., "intercept": 0.}
    head = {"mode": "full", "coefs": coefs.tolist(), "legacy_crosswalk": {}, "test_cut": .5, "exam_cut": .62,
            "test_affine": affine, "exam_affine": affine}
    agent = SemanticOrderAgent.__new__(SemanticOrderAgent)
    agent.cfg = {"actions": [MRI, exam], "tools": MENU + [{"action": exam, "aliases": [], "examples": []}],
                 "threshold": .62, "test_threshold": .5, "affine": affine, "rules": [], "doctor_action_head": head}
    agent.action_encoder = ActionFeatures.for_readout(agent.cfg)
    raw = torch.tensor([[.25, .35]] * 4)
    texts = ["Assess the available evidence."] * 3 + ["..."]
    rows = [{}, {"doctor_action": "order_tests: " + MRI}, {"doctor_action": "physical_examination: skin"},
            {"doctor_action": "order_tests: " + MRI}]
    base = intent_probability(raw, texts, agent.cfg)
    actual = agent._intent_probabilities(raw, texts, rows)
    assert torch.equal(actual[0], base[0]) and torch.equal(actual[3], torch.zeros(2))
    assert actual[1,0] > .95 and actual[1,1] == base[1,1]
    assert actual[2,1] > .95 and actual[2,0] == base[2,0]
