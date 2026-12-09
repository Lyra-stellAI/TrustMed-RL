import json

import numpy as np
import pytest
import torch

from rsi_feedback import crossfit_logits


def test_held_patient_labels_cannot_affect_archive_or_new_visit_logits():
    gen = torch.Generator().manual_seed(15)
    q = torch.randn(6, 8, generator=gen)
    q = torch.cat((q, q[:1]))
    catalog = torch.randn(2, 8, generator=gen)
    m = torch.zeros(7, 2, 3)
    labels = torch.tensor([[1., 0.], [0., 1.]] * 3)
    complete = torch.ones(6, dtype=torch.bool)
    folds = np.array([0, 1, 2, 0, 1, 2, 0])
    scores = crossfit_logits(q, m, catalog, labels, complete, folds, "cpu", epochs=1)
    modified = labels.clone()
    modified[[0, 3]] = 1. - modified[[0, 3]]
    other = crossfit_logits(q, m, catalog, modified, complete, folds, "cpu", epochs=1)
    torch.testing.assert_close(scores[[0, 3, 6]], other[[0, 3, 6]], rtol=0., atol=0.)
    torch.testing.assert_close(scores[0], scores[6])
    assert not torch.allclose(scores[1], other[1])


def test_archived_scores_bind_to_the_exact_state_and_ordered_menu(tmp_path):
    from semantic_crossfit import aligned_logits
    from rsi_feedback import case_bucket
    rows = [{"row_id": i, "pmcid": i, "state_sha256": h} for i, h in [("first", "xaa"), ("second", "xbb")]]
    path = tmp_path / "fold.npz"
    meta = {"parent_sha256": "parent", "train_sha256": "train", "actions": ["A", "B"], "folds": 3}
    np.savez(path, logits=[[1., 2.], [3., 4.]], row_id=["first", "second"], state_sha256=["xaa", "xbb"],
             metadata=json.dumps(meta), fold=[case_bucket(r["pmcid"], "rsi-training-v1", 3) for r in rows])
    raw = aligned_logits(path, rows[::-1], ["A", "B"], "parent", "train")
    np.testing.assert_array_equal(raw, [[3., 4.], [1., 2.]])
    with pytest.raises(ValueError, match="state"):
        aligned_logits(path, [{**rows[0], "state_sha256": "changed"}], ["A", "B"], "parent", "train")
    with pytest.raises(ValueError, match="catalog|menu"):
        aligned_logits(path, rows, ["B", "A"], "parent", "train")


def test_encoder_pairs_each_minibatch_with_its_own_fold_scores():
    from train_semantic_router import encode_rows
    class Reader:
        def batch(self, rows, raw):
            return {"common": torch.tensor(raw[:, 0]) + torch.tensor(rows)}
    rows = list(range(130))
    raw = np.arange(130, dtype=np.float32)[:, None] * 2
    out = encode_rows(rows, Reader(), raw=raw)
    torch.testing.assert_close(out["common"], torch.arange(130).float()*3)
    with pytest.raises(ValueError):
        encode_rows(rows, Reader(), raw=raw[:128])


def test_local_correction_can_only_change_a_named_tool_and_zero_is_exact_identity():
    from semantic_mention import adjust, mention_pairs
    from tool_selector import CatalogTerms
    terms = CatalogTerms([{"action": "Imaging/MRI", "aliases": ["MRI"], "examples": []},
                          {"action": "Imaging/CT", "aliases": ["CT"], "examples": []}], True)
    ix, col, ctx = mention_pairs(["Defer MRI.", "Already performed MRI. Repeat MRI now.", "Review the history."], terms)
    assert ix.tolist() == [0, 1] and col.tolist() == [0, 0] and not torch.equal(ctx[0], ctx[1])
    p = torch.tensor([[.8, .4], [.7, .6], [.3, .5]])
    delta = torch.tensor([-2., 1.])
    out = adjust(p, ix, col, delta, 1.)
    assert out[0, 0] < .5 and out[1, 0] > .7
    assert torch.equal(p[:,1], out[:,1]) and torch.equal(p[2], out[2])
    assert torch.equal(p, adjust(p, ix, col, delta, 0.))


def test_serving_applies_the_mention_residual_to_original_view_probabilities():
    from semantic_router import SemanticOrderAgent, SemanticSelector, GLOBAL_DIM, LOCAL_DIM
    from rlcd_model import COMMON_DIM, ROUTER_DIM, VIEW_DIM, VIEWS, marginal
    from rlcd_refinement import MediumSelector
    from semantic_mention import MentionReadout
    from tool_selector import CatalogTerms
    agent = SemanticOrderAgent.__new__(SemanticOrderAgent)
    from types import SimpleNamespace
    menu = [{"action": "Imaging/MRI", "aliases": ["MRI"], "examples": []},
            {"action": "Imaging/CT", "aliases": ["CT"], "examples": []}]
    agent.encoder = SimpleNamespace(terms=CatalogTerms(menu, True))
    agent.cfg = {"mention_weight": .5}
    agent.reference = MediumSelector(2)
    agent.mention = MentionReadout(2)
    torch.nn.init.constant_(agent.mention.score[-1].bias, 2.)
    b = {"common": torch.randn(1,2,COMMON_DIM), "view": torch.randn(1,len(VIEWS),2,VIEW_DIM),
         "router": torch.randn(1,len(VIEWS),ROUTER_DIM), "valid": torch.ones(1,len(VIEWS),dtype=torch.bool),
         "semantic_local": torch.zeros(1,2,LOCAL_DIM), "semantic_text": torch.zeros(1,GLOBAL_DIM)}
    sim = SemanticSelector(2)(b)
    raw, z, lp = agent.intent_views(b, sim, ["MRI is indicated."])
    base_z, base_lp = agent.reference(b)
    ref = marginal(base_z, base_lp)
    torch.testing.assert_close(lp, base_lp)
    torch.testing.assert_close(z, base_z)
    assert raw[0,0] > ref[0,0] and torch.equal(raw[:,1], ref[:,1])


def test_failed_promotion_restores_reference_cutoff_as_well_as_probabilities():
    from recover_semantic_router import select_setting
    y = torch.tensor([[1.,0.], [1.,0.], [1.,0.]])
    base = torch.tensor([[.7,.2], [.71,.19], [.72,.18]])
    cand = torch.tensor([[.95,.03], [.9,.1], [.1,.9]])
    weights = {0.:base, 1.:cand}
    groups = np.array(["probability", "threshold", "promotion"])
    selected = select_setting(weights, y, groups, {"orders_cap":1,"extra_orders_cap":0,"turns":1}, .52)
    assert selected["fitted_weight"] == 1. and selected["weight"] == 0. and selected["threshold"] == .52


def test_fold_cache_rejects_a_real_state_assigned_to_another_patient_fold(tmp_path):
    from semantic_crossfit import aligned_logits
    from rsi_feedback import case_bucket
    row = {"row_id":"a", "pmcid":"patient-a", "state_sha256":"123"}
    wrong = (case_bucket(row["pmcid"], "rsi-training-v1", 3) + 1) % 3
    f = tmp_path/"wrong.npz"
    np.savez(f, logits=[[1.]], row_id=["a"], state_sha256=["123"], fold=[wrong],
             metadata=json.dumps({"parent_sha256":"p","train_sha256":"t","actions":["MRI"],"folds":3}))
    with pytest.raises(ValueError, match="patient fold"):
        aligned_logits(f,[row],["MRI"],"p","t")


def test_repeat_metrics_use_past_orders_and_known_current_intent():
    from train_semantic_router import metrics
    tools = ["MRI", "CT", "CBC", "EEG"]
    ledger = [{"turn": 1, "actions": tools[:3]}, {"turn": 2, "actions": ["EEG"]}]
    row = {"pmcid": "case", "row_id": "complete", "turn": 2, "prior_orders": ledger,
           "intent_complete": True, "intent_target": ["MRI", "CBC"]}
    partial = {**row, "row_id": "partial", "intent_complete": False, "intent_target": ["CBC"]}
    p = torch.tensor([[.9, .8, .2, .7], [.95, .95, .95, .95]])
    result = metrics(p, [row, partial], tools, .5)
    assert result["previously_ordered_selections"] == 2
    assert result["previously_ordered_extras"] == 1
    assert result["previously_ordered_misses"] == 1
    assert result["intended_repeats"] == 2
