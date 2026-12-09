"""Regressions for availability, pre-action timing and independent-rollout contrast."""
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

GRPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GRPO / "tools"))
import anchor_rollouts as ar
import search_anchor_keys as search


def sample_chart():
    c = object.__new__(ar.Chart)
    lab = SimpleNamespace(rid=0, name="Assay", findings="Detected", l1="Laboratory", category="Hematology")
    image_a = SimpleNamespace(rid=1, name="CT", findings="First finding", l1="Imaging", category="Tomography", asset_id="imgA")
    image_b = SimpleNamespace(rid=2, name="CT", findings="Other finding", l1="Imaging", category="Tomography", asset_id="imgB")
    c.ep = SimpleNamespace(records=[lab, image_a, image_b], patient_facts=[],
                           fact_index={"H1": {"section": "history", "atomic_fact": "Pain"}})
    c.rubric = None
    c.by_result = {"assay: detected": [lab]}
    c.by_name = {"ct": [image_a, image_b]}
    c.assets = {0: set(), 1: {"imgA#1"}, 2: {"imgB#2"}}
    c.concepts, c.tokens = {}, {}
    c.facts_tags, c.result_tags, c.major_available = {"H1": (0, 1)}, {0: (1, 0)}, 1
    return c


def test_pre_action_orders_results_and_delayed_report():
    chart, audit, ids = sample_chart(), Counter(), defaultdict(dict)
    state = ar.VisitState({"budgets": {"max_workup_turns": 6}, "opening": {}}, chart)
    initial = state.snapshot("history", ids)
    state.observe({"phase": "history", "verb": "ask", "new_fact_ids": ["H1"]}, audit)
    assert initial["facts_n"] == 0 and state.snapshot("history", ids)["facts_n"] == 1
    empty = state.snapshot("workup", ids)
    items = ["Laboratory/Hematology", "Laboratory/Genetics", "Imaging/Tomography"]
    state.observe({"phase": "workup", "verb": "order_tests", "payload": items,
                   "observation": "Laboratory/Hematology — Assay: Detected\nLaboratory/Genetics: Not available in record.\n"
                                  "Imaging/Tomography — CT: [image pending for later delivery]"}, audit)
    ordered = state.snapshot("workup", ids)
    assert empty["o0"] == empty["w0"] == 0
    assert ordered["o0"] == ordered["o2"] == 1  # Two lab items in the same accepted turn count once.
    assert ordered["w0"] == 1 and ordered["h2"] == ordered["unread"] == 0

    state.observe({"phase": "gate", "verb": "gate_verdict", "gate": {"batch": {
        "ordered": items, "delivery_obs": "Imaging/Tomography — CT: [image IMG-2 attached]",
        "records": [["imgB#2", "CT"]]}}}, audit)
    pictured = state.snapshot("workup", ids)
    assert pictured["unread"] == pictured["h2"] == 1 and pictured["reports"] == pictured["w2"] == 0
    state.observe({"phase": "workup", "verb": "consult_specialist", "released": [{"rid": 2, "name": "CT"}]}, audit)
    read = state.snapshot("workup", ids)
    assert read["reports"] == read["w2"] == read["h2"] == 1 and read["unread"] == 0
    assert state.delivered_rids == {0, 2} and audit["pictures_joined_to_batch"] == 1
    assert state.clinical_observation()[1:] == (1, 1, 1)


def test_mixed_exam_and_unproductive_order():
    chart, audit, ids = sample_chart(), Counter(), defaultdict(dict)
    state = ar.VisitState({"budgets": {"max_workup_turns": 4}}, chart)
    state.observe({"phase": "workup", "verb": "order_tests", "payload": ["Physical Examination/skin", "Imaging/CT"],
                   "observation": "Physical Examination/skin: Not available in record.\nImaging/CT: Not available in record."}, audit)
    assert ar.action_kind({"verb": "order_tests", "payload": ["Physical Examination/skin"]}) == ar.action_kind(
        {"verb": "physical_examination", "payload": ["skin"]})
    row = state.snapshot("workup", ids)
    assert row["o4"] == row["o2"] == 1 and row["h4"] == row["h2"] == 0


def test_weighted_jaccard_and_empty_observations():
    visit, observation = np.zeros(3, np.int64), np.arange(3)
    bank = dict(public=np.array([[1], [3], [0]], np.uint64), defining=np.array([[1], [0], [0]], np.uint64),
                major=np.array([[1], [3], [0]], np.uint64), available=np.array([4, 4, 4]))
    sim, offset, col = search.clinical_lookup(visit, observation, bank)
    assert sim[offset[0]+col[1]] == pytest.approx((1+.25)/(2+15+.5))
    assert sim[offset[0]+col[2]] == 0 and sim[offset[2]+col[2]] == 1


def test_history_candidate_counts_only_public_facts_across_bitset_words():
    frame = pd.DataFrame(np.zeros((3, 11), dtype=np.int64), columns=[
        "asks", "hist1", "hist2", "history", "findings", "ordered", "unread", "unknown", "searched", "left", "facts_n"])
    frame["observation"] = [1, 2, 0]
    # Feature construction needs only public bits. Even an extra word or a case with zero facts is valid.
    bank = {"public": np.array([[0, 0], [0, 1], [5, 2]], dtype=np.uint64)}
    features = search.feature_values(frame, "history", bank)
    assert features["clinicalFactsExact"].tolist() == [1, 3, 0]
    assert features["clinicalFacts2"].tolist() == [1, 2, 0]
    assert features["clinicalFactsBand"].tolist() == [1, 2, 0]


def test_extra_clinical_field_must_improve_on_the_mandatory_key():
    dev = pd.DataFrame({"candidate": ["phase only", "orders1", "budget"],
                        "selectable": [False, True, False], "components": [0, 1, 1],
                        "score": [0.61, 0.609, 0.99]})
    assert search.rank(dev).candidate.tolist() == ["phase only", "orders1"]
    dev.loc[1, "score"] = 0.61
    assert search.rank(dev).iloc[0].candidate == "phase only"
    dev.loc[1, "score"] = 0.62
    assert search.rank(dev).iloc[0].candidate == "orders1"


def metrics(roll, actions, rewards, *, visits=None, legal=None):
    n = len(roll)
    arr = np.asarray
    visit = arr(visits if visits is not None else [0]*n)
    is_legal = arr(legal if legal is not None else [1]*n)
    zero = np.zeros(n, np.int64)
    # Identical clinical observations within each visit.
    raw = search.evaluate(np.argsort(visit, kind="stable"), visit, zero, arr(roll), arr(actions), is_legal, arr(rewards),
                          arr(rewards), zero, zero, zero, zero, np.array([1.], np.float32), zero, zero)
    return search.summarize(raw[0])


def test_siblings_and_opportunities_require_an_independent_legal_contrast():
    assert metrics([0, 0], [1, 2], [0., 1.])["sibling_share"] == 0
    assert metrics([0, 1], [1, 2], [0., 1.], visits=[0, 1])["signal_share"] == 0
    assert metrics([0, 1], [1, 1], [0., 1.])["signal_share"] == 0
    assert metrics([0, 1], [1, 2], [.9, .9])["signal_share"] == 0
    assert metrics([0, 1], [1, 2], [.9, 1.], legal=[0, 1])["signal_share"] == 0
    real = metrics([0, 1], [1, 2], [.9, 1.])
    assert real["signal_share"] == real["matched_signal_share"] == real["score"] == 1


def test_oracle_fields_never_enter_a_candidate():
    for phase in search.PHASES:
        candidates = search.candidates(phase)
        assert search.BASELINE[phase] in candidates and () in candidates
        assert not search.clinical_candidate(phase, ())
        for parts in candidates:
            assert not set(parts) & {"observation", "terminal", "return", "action", "legal", "roll", "fold", "outcome"}
            for part in parts:
                assert search.describe(part)
