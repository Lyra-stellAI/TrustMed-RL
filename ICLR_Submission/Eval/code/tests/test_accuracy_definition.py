"""Exact / strict / lenient accuracy, paper definition (2026-09-19).

m = gt_count, n = pred_count, F / C / P = FULL / CORE / PARTIAL one-to-one matched pairs:
    Acc_exact = 1{F = m = n}   Acc_strict = 1{F = m}   Acc_lenient = 1{F + C = m}
exact <= strict <= lenient; strict and lenient permit unmatched predictions.
Both scorers of the canon (the eval's score_judge_result and the reward-side
compute_diagnosis_reward) must implement it identically.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from diagnostic_eval_accuracy import (_unreachable_detail, aggregate_case_scores,  # noqa: E402
                                      score_judge_result)
from Reward import compute_diagnosis_reward  # noqa: E402

SCORERS = [score_judge_result, compute_diagnosis_reward]
KEYS = ("acc_exact", "acc_strict", "acc_lenient")

#        m  n  F  C  P    exact strict lenient
TABLE = [(1, 1, 1, 0, 0, (1, 1, 1)),
         (1, 2, 1, 0, 0, (0, 1, 1)),      # an extra prediction: not exact, still strict
         (1, 1, 0, 1, 0, (0, 0, 1)),
         (1, 3, 0, 1, 0, (0, 0, 1)),      # CORE + two extras: lenient holds
         (2, 2, 1, 1, 0, (0, 0, 1)),
         (2, 1, 1, 0, 0, (0, 0, 0)),      # one ground-truth condition missed
         (1, 1, 0, 0, 1, (0, 0, 0)),      # PARTIAL never counts
         (2, 3, 2, 0, 0, (0, 1, 1)),
         (2, 2, 2, 0, 0, (1, 1, 1)),
         (1, 1, 0, 0, 0, (0, 0, 0)),
         (0, 0, 0, 0, 0, (1, 1, 1))]      # the indicators verbatim: F = m = n = 0


def _jr(m, n, F, C, P):
    return {"gt_count": m, "pred_count": n,
            "matches": [{"level": lv} for lv in ["full"] * F + ["core"] * C + ["partial"] * P]}


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("m,n,F,C,P,want", TABLE)
def test_definition_table(scorer, m, n, F, C, P, want):
    d = scorer(_jr(m, n, F, C, P), return_details=True)
    assert tuple(int(d[k]) for k in KEYS) == want


def _grid():
    for m in range(0, 4):
        for n in range(0, 5):
            for F in range(0, min(m, n) + 1):
                for C in range(0, min(m, n) - F + 1):
                    for P in range(0, min(m, n) - F - C + 1):
                        yield m, n, F, C, P


def test_formulas_monotone_and_scorers_agree_on_a_grid():
    for m, n, F, C, P in _grid():
        a = score_judge_result(_jr(m, n, F, C, P), return_details=True)
        b = compute_diagnosis_reward(_jr(m, n, F, C, P), return_details=True)
        assert a["acc_exact"] == float(F == m == n)
        assert a["acc_strict"] == float(F == m)
        assert a["acc_lenient"] == float(F + C == m)
        assert a["acc_exact"] <= a["acc_strict"] <= a["acc_lenient"]
        for k in KEYS + ("t_reward",):
            assert a[k] == b[k], (k, m, n, F, C, P)


def test_unreachable_and_aggregate_carry_exact():
    assert _unreachable_detail()["acc_exact"] == 0.0
    js = [score_judge_result(_jr(1, 1, 1, 0, 0), return_details=True),
          score_judge_result(_jr(1, 2, 1, 0, 0), return_details=True),
          score_judge_result(_jr(1, 2, 1, 0, 0), return_details=True)]
    for j in js:
        j.setdefault("graded_acc", j["acc"])
    agg = aggregate_case_scores(js)
    assert agg["acc_exact"] == 0 and agg["acc_strict"] == 1 and agg["acc_exact_positive_votes"] == 1
