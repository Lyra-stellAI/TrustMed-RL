import pytest
import torch

from context_inputs import ClinicalText
from large_rsi_calibration import compose
from large_rsi_model import BINS, LargeSelector, bag_ids, text_batch
from large_rsi_train import seed_rank
from rlcd_model import COMMON_DIM, ROUTER_DIM, VIEW_DIM, VIEWS
from rlcd_refinement import MediumSelector


def test_chronological_hashes_only_consume_observable_state():
    clinical = ClinicalText(["Laboratory/Hematology", "Physical examination/general"])
    row = {"turn": 12, "reasoning": "Order a CBC now.",
           "prior_history": [{"turn": i,"answer": f"history {i}"} for i in range(11) if i != 3],
           "prior_workup": [{"turn":3,"result":"low hemoglobin"}]}
    original = text_batch([row],clinical)
    # Opening answer, last available result, five latest events, current reasoning.
    assert original["event_kind"][0].tolist() == [1,2,1,1,1,1,1,4,0,0]
    poison = {**row,"target":["other"],"actual_action":"hidden","tool_calls":["hidden"],
              "prior_workup":[*row["prior_workup"],{"turn":12,"result":"later cytology"}],
              "prior_history":[*row["prior_history"],{"turn":13,"answer":"future answer"}]}
    assert all(torch.equal(a,text_batch([poison],clinical)[k]) for k,a in original.items())
    changed = text_batch([{**row,"prior_workup":[{"turn":3,"result":"elevated glucose"}]}],clinical)
    assert not torch.equal(changed["word_ids"],original["word_ids"])
    assert original["word_ids"].max() <= BINS


@pytest.mark.parametrize("n",[63,103])
def test_large_head_uses_gru_state_and_right_padding_cannot_change_a_decision(n):
    torch.manual_seed(41)
    model = LargeSelector(n).eval()
    assert sum(p.numel() for p in model.parameters()) > 100*sum(p.numel() for p in MediumSelector(n).parameters())
    text = text_batch([{"reasoning":"Request a CBC","prior_workup":"Test result available."}],ClinicalText([]))
    b = {**text,"common":torch.zeros(1,n,COMMON_DIM),"view":torch.zeros(1,len(VIEWS),n,VIEW_DIM),
         "router":torch.zeros(1,len(VIEWS),ROUTER_DIM),"valid":torch.ones(1,len(VIEWS),dtype=torch.bool)}
    with torch.no_grad():
        model.text_readout.weight.normal_(0,.1)
        z,pi = model(b)
        assert z.shape == (1,len(VIEWS),n)
        assert torch.allclose(pi.exp().sum(1),torch.ones(1))
        b["word_ids"][b["event_kind"]==0] = 123
        torch.testing.assert_close(z,model(b)[0])
        b["word_ids"][0,0] = 456
        assert not torch.allclose(z,model(b)[0])


def test_integer_hashes_and_development_selection_are_deterministic():
    terms = [str(i) for i in range(200)]
    assert len(bag_ids(terms)) == 127
    assert bag_ids(terms) == bag_ids(terms.copy())
    records = [{"seed":s,"gate":{"brier":b,"fp":fp,"fn":6}} for s,b,fp in
               ((41,.002,8),(73,.001,11),(101,.001,9))]
    assert min(records,key=seed_rank)["seed"] == 101


def test_calibrated_rules_round_trip_to_raw_log_odds():
    first = {"slope":.41,"intercept":-.27}
    post = {"slope":1.16,"intercept":.12}
    rules = [{"term":"end|cbc","action":"Laboratory/Hematology","weight":.32}]
    final, adjusted = compose(first,post,rules)
    z = torch.tensor([-12.,-.5,.3,7.])
    expected = ((z*first["slope"]+first["intercept"]+rules[0]["weight"])*post["slope"]+post["intercept"]).sigmoid()
    actual = ((z+adjusted[0]["weight"])*final["slope"]+final["intercept"]).sigmoid()
    torch.testing.assert_close(actual,expected)
