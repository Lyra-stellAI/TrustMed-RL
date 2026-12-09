import numpy as np
import torch

from rlcd_evaluate import calibration_scores
from rlcd_model import COMMON_DIM, ROUTER_DIM, VIEW_DIM, VIEWS, CalibratedSelector, evidence_views, marginal
from rlcd_train import budget_cut, objective, route_losses


def test_reward_scores_individual_views_even_when_their_average_agrees():
    y = torch.ones((1,1))
    mixed = torch.logit(torch.tensor([[[.1],[.9]]]))
    consistent = torch.zeros_like(mixed)
    lp = torch.full((1,2),-np.log(2))
    torch.testing.assert_close(marginal(mixed,lp),marginal(consistent,lp))
    assert route_losses(mixed,y).mean()>route_losses(consistent,y).mean()


def test_leave_one_out_routes_updates_toward_the_better_reward():
    logits = torch.zeros((1,2),requires_grad=True)
    losses = torch.tensor([[4.,1.]],requires_grad=True)
    draws = torch.tensor([[0,1,0,1]])
    loss,_ = objective(losses,logits.log_softmax(1),torch.ones_like(logits,dtype=torch.bool),"rlcd",draws)
    loss.backward()
    assert logits.grad[0,0]>0 and logits.grad[0,1]<0
    torch.testing.assert_close(losses.grad,torch.tensor([[.5,.5]]))
    logits.grad.zero_()
    equal,_ = objective(torch.ones((1,2)),logits.log_softmax(1),torch.ones_like(logits,dtype=torch.bool),"rlcd",draws)
    equal.backward()
    torch.testing.assert_close(logits.grad,torch.zeros_like(logits))


def test_masks_empty_and_duplicate_views_and_permits_multiple_tools():
    text = "Obtain a blood count."
    _,valid = evidence_views(text,[(0,"fatigue"),(1,"fatigue")])
    assert valid==[True,True,False,False,True,False]
    a, v = 3,len(VIEWS)
    net = CalibratedSelector(a)
    batch = {"valid":torch.tensor([valid]),"common":torch.zeros(1,a,COMMON_DIM),
             "view":torch.zeros(1,v,a,VIEW_DIM),"router":torch.zeros(1,v,ROUTER_DIM)}
    _,lp = net(batch)
    assert (lp.exp()[~batch["valid"]]==0).all()
    z = torch.tensor([5.,5.,-5.]).expand(1,v,a)
    assert (marginal(z,lp)>=.5).tolist()==[[True,True,False]]
    assert (marginal(torch.full_like(z,-5.),lp)<.5).all()


def test_operating_point_observes_both_caps_without_splitting_ties():
    p = torch.tensor([[.9,.8],[.8,.2]])
    y = torch.tensor([[1,0],[1,0]],dtype=torch.bool)
    constrained = budget_cut(p,y,2,1)
    assert constrained["orders"]==1 and constrained["extra_orders"]==0
    assert budget_cut(p,y,4,0)["orders"]==1
    assert budget_cut(p,y,4,1)["orders"]==3
    assert budget_cut(p,torch.zeros_like(y),0,0)["orders"]==0


def test_reliability_bins_weight_all_observations_including_endpoints():
    m = calibration_scores(np.array([0.,.25,.25,1.]),np.array([0,1,0,1]),bins=4)
    assert m["brier"]==.15625 and m["ece"]==.125
    assert sum(b["n"] for b in m["bins"])==4
    assert m["bins"][1]["observed"]==.5
