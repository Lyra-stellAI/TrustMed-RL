from types import SimpleNamespace

import numpy as np
import pytest
import torch

from rlcd_model import COMMON_DIM, ROUTER_DIM, VIEW_DIM, VIEWS
from rlcd_refinement import MediumSelector, add_rules, calibrated, to_margin
from rlcd_rsi import development_partitions, mine, probability_fit, promote
from rsi_learning import PhraseIndex


def test_medium_can_use_visible_scores_of_other_tools_and_ignores_target():
    net = MediumSelector(3).eval()
    v = len(VIEWS)
    batch = {"common":torch.zeros(1,3,COMMON_DIM),"view":torch.zeros(1,v,3,VIEW_DIM),
             "router":torch.zeros(1,v,ROUTER_DIM),"valid":torch.ones(1,v,dtype=torch.bool)}
    with torch.no_grad():
        first, last = net.coorders[0], net.coorders[-1]
        first.weight.zero_()
        first.bias.zero_()
        first.weight[0,1] = 3.
        last.weight[0,0] = 2.
        before,_ = net(batch)
        batch["common"][0,1,0] = 1.
        after,lp = net(batch)
        poisoned,other = net({**batch,"target":["hidden"],"actual_action":"hidden"})
    assert torch.all(after[:,:,0] > before[:,:,0])
    torch.testing.assert_close(after,poisoned)
    torch.testing.assert_close(lp,other)


def test_rules_need_recurring_errors_and_agreement_on_separate_fitting_cases():
    n = 12
    index = SimpleNamespace(terms=["end|cbc"],posts={"end|cbc":np.arange(n,dtype=np.int32)},
                            matrix=torch.ones(1,n).to_sparse_csr())
    margin = np.zeros((n,1),dtype=np.float32)
    y = np.ones((n,1),dtype=bool)
    selected = np.zeros_like(y)
    discovery = np.arange(n)<8
    def proposal(cases):
        return mine(margin,y,selected,index,cases,discovery,["CBC"],set(),0)[0]
    rule, = proposal(np.arange(n))
    assert rule["error_cases"]==8 and rule["weight"]>0.
    assert proposal(np.zeros(n,dtype=int))==[]
    y[~discovery] = False
    assert proposal(np.arange(n))==[]


def test_post_marginal_correction_precedes_calibration_and_is_action_specific():
    p = torch.tensor([[.25,.75],[.25,.75]])
    index = PhraseIndex(["Order CBC.","Ask about fever."],{"end|cbc"})
    m = to_margin(p)
    adjusted = add_rules(m,index,[{"term":"end|cbc","action":"CBC","weight":1.}],["CBC","CT"])
    expected = torch.logit(p)
    expected[0,0] += 1.
    torch.testing.assert_close(calibrated(adjusted,{"slope":.8,"intercept":.1}),(expected*.8+.1).sigmoid())
    np.testing.assert_allclose(m,torch.logit(p).numpy())


def test_probability_cut_and_promotion_must_be_case_disjoint():
    rows = [{"pmcid":f"case{i}","source":"RL"} for i in range(60)]
    cut = torch.arange(60)>=40
    cache = {"prob_fit":~cut,"cut_fit":cut}
    parts = development_partitions(rows,cache)
    assert sum(int(m.sum()) for m in parts.values())==60
    rows[-1] = dict(rows[0])
    with pytest.raises(ValueError,match="separate cases"):
        development_partitions(rows,cache)


def test_case_cross_validated_calibration_preserves_an_already_calibrated_forecast():
    p = torch.tensor([[.25,.75]]).repeat(12,1)
    y = torch.tensor([[1.,0.],[0.,1.],[0.,1.],[0.,1.]]).repeat(3,1)
    margin = to_margin(p)
    params, cv = probability_fit(margin,y,np.repeat(np.arange(3),4))
    torch.testing.assert_close(calibrated(margin,params),p,atol=1e-4,rtol=0)
    assert len(cv["cv_brier"])==3


def test_promotion_needs_better_probabilities_and_preserves_both_errors_and_multi_sets():
    old = {"brier":.01,"fp":3,"fn":4,"multi_exact_count":2}
    better = {**old,"brier":.009}
    assert promote(old,better)
    for change in ({"fp":4},{"fn":5},{"multi_exact_count":1},{"brier":.01}):
        assert not promote(old,{**better,**change})
