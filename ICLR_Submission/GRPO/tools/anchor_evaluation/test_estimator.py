"""Regressions for repeated steps, candidate-independent reference support and RAC denominators."""

from types import SimpleNamespace

import numpy as np
from estimator import candidate_moments, reference
from numpy.testing import assert_allclose
from prepare import capability, sft, supplemental
from replay import tally


def group(returns, roll, defining=None, caps=None, budget=None, known=None):
    n = len(roll)
    zero = np.zeros(n, np.int64)
    bounds = np.array([0, n])
    values = np.array(returns).reshape(n, 1)
    roll = np.asarray(roll)
    d = zero if defining is None else np.array(defining)
    known = np.ones(n, np.bool_) if known is None else np.array(known)
    cap = zero if caps is None else np.array(caps)
    remaining = zero if budget is None else np.array(budget)
    out = reference(
        bounds,
        roll,
        d,
        np.ones(n * n),
        np.arange(n) * n,
        np.arange(n),
        known,
        cap,
        remaining,
        zero,
        zero,
        values,
        0.75,
        1,
    )
    actual = candidate_moments(np.arange(n), bounds, roll, values, zero, d, out[-2], out[-1])
    return out, actual


def test_training_counts_steps_but_reference_counts_other_trajectories():
    ref, actual = group([1.0, 1.0, 0.2, 0.2, 0.2, 0.8], [0, 0, 1, 1, 1, 2])
    support, mean, scale = ref[:3]
    assert support[0] == 2
    assert_allclose(mean[0], 0.5)
    assert_allclose(scale[0], np.std([0.2, 0.8], ddof=1) + 1e-6)
    assert_allclose(actual[0][0], 3.4 / 6)
    assert_allclose(actual[2][0], 1.4 / 4)
    assert_allclose(actual[5], 1)


def test_history_and_future_return_do_not_enter_comparability():
    a, _ = group(
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0, 1, 2, 3, 4],
        defining=[0, 0, 1, 0, 0],
        caps=[0, 0, 0, 1, 0],
        budget=[0, 0, 0, 0, 4],
    )
    b, _ = group(
        [1.0, 2.0, 3.0, 4.0, 5.0],
        [0, 1, 2, 3, 4],
        defining=[0, 0, 1, 0, 0],
        caps=[0, 0, 0, 1, 0],
        budget=[0, 0, 0, 0, 4],
    )
    assert a[0][0] == 1
    np.testing.assert_array_equal(a[-1], b[-1])
    c, _ = group([0.0, 1.0], [0, 1], known=[False, False])
    assert c[0].sum() == 0


def test_single_trajectory_can_receive_real_step_signal_without_reference():
    ref, actual = group([0.4, 1.0], [0, 0])
    assert not ref[0].any()
    assert (np.abs(actual[1]) > 0.05).all()
    assert np.isnan(actual[2]).all()


def test_rac_uses_all_decisions_and_counts_silent_predictions():
    step = np.array([1.0, -1.0, 0.0, 2.0, 1.0])
    ref = np.array([1.0, 1.0, 1.0, 1.0, np.nan])
    zeros = np.zeros(5)
    stats = tally(
        step,
        zeros,
        ref,
        zeros,
        np.array([2, 2, 2, 2, 0]),
        2,
        zeros,
        zeros,
        np.full(5, 5),
        np.full(5, 2),
        zeros,
        zeros,
        np.zeros(5, np.int8),
        np.ones(5, bool),
        True,
    )
    assert stats["aligned"].sum() == 2
    assert stats["valid"].sum() == 4
    assert stats["actual_zero"].sum() == 1
    assert stats["decisions"].sum() == 5


def test_conclude_and_history_capabilities_use_the_archived_contract():
    cfg = SimpleNamespace(
        max_asks=2,
        min_asks=1,
        max_workup_turns=5,
        min_workup_actions=1,
        allow_history_final=True,
        prompt_contract=3,
        search_url="x",
        max_searches=1,
        allow_defer=True,
    )
    assert capability("history", 0, 0, 0, cfg, [])[0] == 1
    assert capability("history", 2, 0, 0, cfg, [])[0] == (2 | 16)
    assert capability("conclude", 2, 5, 0, cfg, [])[0] == (16 | 32)


def test_current_answer_and_future_observation_cannot_change_current_anchor(monkeypatch):
    from copy import deepcopy

    cfg = SimpleNamespace(
        max_asks=2,
        min_asks=0,
        max_workup_turns=4,
        min_workup_actions=0,
        allow_history_final=True,
        prompt_contract=3,
        search_url=None,
        max_searches=0,
        allow_defer=True,
    )
    rec = {
        "opening": {"answer": "initial history"},
        "budgets": {},
        "turns": [
            {
                "turn": 1,
                "phase": "history",
                "verb": "ask",
                "payload": "question",
                "patient": {"answer": "answer one"},
                "raw": "reasoning A",
            },
            {"turn": 2, "phase": "history", "verb": "begin_workup", "payload": None},
        ],
    }

    def export(r, *args, **kwargs):
        prompts = [r["opening"]["answer"], r["opening"]["answer"] + r["turns"][0]["patient"]["answer"]]
        return [
            {"turn": t["turn"], "phase": t["phase"], "images": [], "prompt": p}
            for t, p in zip(r["turns"], prompts)
        ]

    monkeypatch.setattr(sft, "export_episode", export)
    other = deepcopy(rec)
    other["turns"][0].update(patient={"answer": "answer two"}, raw="reasoning B")
    a, b = list(supplemental(rec, {}, cfg, True)), list(supplemental(other, {}, cfg, True))
    for field in ("context", "latest"):
        assert a[0][field] == b[0][field]
        assert a[1][field] != b[1][field]
