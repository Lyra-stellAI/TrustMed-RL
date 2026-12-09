import numpy as np
import torch

from train_precision_rsi import high_precision_cut, rank_at_budget


def test_precision_target_uses_both_case_groups_and_keeps_score_ties_together():
    tests = np.array([True])
    values = torch.tensor([.9, .9, .8, .9, .8, .8])
    pack = {"seen": torch.zeros(6, 1, dtype=torch.bool), "present": torch.ones(6, dtype=torch.bool),
            "y": torch.tensor([[1], [1], [1], [1], [1], [0]], dtype=torch.bool),
            "partition": ["threshold"] * 3 + ["promotion"] * 3}
    z = torch.logit(values)[:, None].numpy()
    found = high_precision_cut(z, pack, tests)
    assert .8 < found["test_threshold"] <= .9
    assert [r["selected"] for r in found["development"].values()] == [2, 1]
    pack["seen"][3] = True
    assert high_precision_cut(z, pack, tests) is None


def test_equal_volume_ranking_reports_actual_hits_and_averages_ties():
    result = rank_at_budget(np.array([.9, .8, .8, .2]), np.array([True, False, True, False]), 3)
    assert result["hits"] == 2 and result["precision_at_baseline_order_count"] == 2/3
    assert np.isclose(result["average_precision"], (1 + 2/3) / 2)
