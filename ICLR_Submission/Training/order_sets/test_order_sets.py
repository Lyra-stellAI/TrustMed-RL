import pytest
import torch

from build import Mapper, collect_episode
from experiment import OrderSetAgent, state_fields
from objective import set_loss


@pytest.fixture(scope="module")
def mapper():
    return Mapper()


def test_joint_positives_unknown_negatives_and_empty_set():
    z=torch.zeros(3,4,requires_grad=True)
    y=torch.tensor([[1.,1.,0.,0.],[1.,0.,0.,0.],[0.,0.,0.,0.]])
    c=torch.tensor([True,False,True])
    loss=set_loss(z,y,c)
    perm=[2,0,3,1]
    torch.testing.assert_close(loss,set_loss(z[:,perm],y[:,perm],c))
    loss.backward()
    assert (z.grad[0,:2]<0).all() and (z.grad[0,2:]>0).all()
    assert z.grad[1,0]<0 and not z.grad[1,1:].any()
    assert (z.grad[2]>0).all()


def test_result_visibility_and_conjunctive_plan(mapper):
    turns=[dict(turn=1,phase="workup",verb="order_tests",payload=["Physiologic/Cardiovascular Physiologic Testing"],
                think="I will order an ECG and a chest x-ray.",observation="Result released after this decision."),
           dict(turn=2,phase="workup",verb="consult_specialist",payload="radiology",think="Interpret the existing film.")]
    episode={"meta":{"pmcid":"EXAMPLE"},"opening":{"answer":"Opening history."},"turns":turns}
    (first,_),(second,_)=list(collect_episode(episode,mapper))
    assert first["target"]==["Imaging/Radiography","Physiologic/Cardiac rhythm testing"] and first["complete"]
    assert first["prior_workup"]==[]
    assert second["target"]==[] and second["prior_workup"][0]["result"]==turns[0]["observation"]


@pytest.mark.parametrize("plan",["If the patient worsens, I will order an ECG.","I will order an ECG or an echo."])
def test_conditional_or_alternative_is_not_a_required_bundle(mapper,plan):
    t={"verb":"order_tests","payload":["Physiologic/Cardiovascular Physiologic Testing"],"think":plan}
    assert mapper.reference(t,{"result":""}) is None


def test_prior_workup_compatibility():
    canonical={"reasoning":"Assess now.","prior_workup":[{"orders":["a"],"result":"b"}]}
    previous={"reasoning":"Assess now.","workup":[{"requested":["a"],"result":"b"}]}
    assert state_fields(canonical)==state_fields(previous)


def test_unverified_openjev_weights_are_rejected(tmp_path):
    path=tmp_path/"bad.pt"
    torch.save({"config":{"arm":"openjev"}},path)
    with pytest.raises(ValueError,match="verification"):
        OrderSetAgent(path,device="cpu")


def test_explicit_omitted_order_and_ambiguous_repeat(mapper):
    from build_sft_rl import NamedRequests
    checker=NamedRequests(mapper)
    row={"reasoning":"The next action is to order Laboratory/Immunology (ANA) and Laboratory/Hematology (CBC).",
         "prior_workup":[],"target":["Laboratory/Hematology"],"unresolved":[],"complete":True}
    checker.apply(row,"order_tests",["Laboratory/Hematology"])
    assert row["complete"] and "Laboratory/Immunology and autoantibodies" in row["target"]
    row.update(prior_workup=[{"orders":["order_tests: Laboratory/Immunology"]}],target=["Laboratory/Hematology"])
    checker.apply(row,"order_tests",["Laboratory/Hematology"])
    assert not row["complete"] and row["target"]==["Laboratory/Hematology"] and row["unresolved"]
