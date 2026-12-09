import json

import numpy as np
import torch

import rsi
from experiment import read_json
from rsi_learning import promotion, rates, tune_cutoff, weights
from rsi_operating import fhalf_cut
from rsi_policy import empty_policy, pair_features, score_prob


MENU = [{"action":a, "aliases":[name], "examples":[], "description":name}
        for a,name in (("Laboratory/Hematology","blood count"),("Laboratory/Urine studies","urinalysis"))]


def test_partial_negatives_never_contribute_and_errors_get_more_weight():
    y = np.asarray([[1,0,0],[1,0,0],[1,0,0]], dtype=bool)
    w = weights(np.asarray([[-2.,2.,-2.],[2.,-2.,-2.],[-2.,2.,-2.]]), y,
                np.asarray([True,True,False]), .5)
    assert w[2,0] > 0 and not w[2,1:].any()
    assert w[0,0] > w[1,0] and w[0,1] > w[1,1]


def test_exact_threshold_respects_ties_and_reference_budget():
    p = np.asarray([[.9,.8],[.8,.1],[.999,.999]], dtype=np.float32)
    y = np.asarray([[1,0],[1,0],[0,1]], dtype=bool)
    complete = np.asarray([True,True,False])
    parent = rates(p,y,complete,.85)
    cut = tune_cutoff(p,y,complete,parent)
    assert np.array_equal(p[complete]>=cut, p[complete]>=.85)
    p = score_prob(np.ones((2,2), dtype=np.float32)*100).numpy()
    empty = np.zeros_like(p, dtype=bool)
    complete = np.ones(2, dtype=bool)
    cut = tune_cutoff(p,empty,complete,{"fp":0,"fn":0})
    assert 0 < cut < 1 and not (p>=cut).any()


def test_gate_preserves_errors_and_multiple_orders():
    parent = {"f1":.70,"fp":20,"fn":23,"multi_exact":.30,"partial_recall":.77}
    better = dict(parent,f1=.72,fp=18,fn=22,multi_exact=.32)
    assert promotion(parent,better)
    for change in ({"f1":.7001},{"fp":21},{"fn":24},{"multi_exact":.29},{"partial_recall":.75}):
        assert not promotion(parent,dict(better,**change))


def test_precision_cutoff_obeys_parent_budget_and_only_tightens():
    scores = np.array([[.95,.88],[.84,.7],[.6,.2]],dtype=np.float32)
    y = np.array([[1,1],[0,1],[0,0]],dtype=bool)
    cut = fhalf_cut(scores,y,.6,2)
    assert cut >= .6 and (scores>=cut).sum() == 2
    assert (scores[0]>=cut).all()


def test_pair_features_ignore_current_and_future_results_and_offline_labels():
    row = {"turn":3,"reasoning":"Obtain a blood count.","prior_history":[{"turn":0,"answer":"Fatigue."}],
           "prior_workup":[{"turn":2,"result":"Urinalysis with protein."}]}
    altered = dict(row,actual_action="secret",target=["secret"],decision_quote="secret",
                   prior_history=[*row["prior_history"],{"turn":3,"answer":"blood count"}],
                   prior_workup=[dict(row["prior_workup"][0],orders=["secret"]),{"turn":4,"result":"blood count"}])
    x, txt = pair_features([row,altered],np.zeros((2,2),dtype=np.float32),MENU)
    np.testing.assert_array_equal(x[0],x[1])
    assert txt[0] == txt[1]


def test_runner_resumes_rolls_back_and_never_opens_official_validation(tmp_path, monkeypatch):
    data, out = tmp_path/"data", tmp_path/"run"
    data.mkdir()
    out.mkdir()
    actions = [r["action"] for r in MENU]
    def dump(path, obj):
        path.write_text(json.dumps(obj), encoding="utf-8")
    dump(data/"tool_catalog.json",MENU)
    dump(data/"experiment_splits.json",{"files":{"train":"t","calibration":"c","rl_validation":"MUST_NOT_OPEN"}})
    id_lists = {}
    for group, filename in (("train","t"),("calibration","c")):
        rows = [{"row_id":group+str(i),"pmcid":group+str(i),"turn":2,"reasoning":"alpha now" if i%2==0 else "wait",
                 "target":actions[:1] if i%2==0 else [],"complete":True,"prior_history":[],"prior_workup":[]} for i in range(24)]
        (data/filename).write_text("\n".join(map(json.dumps,rows)),encoding="utf-8")
        id_lists[group] = [r["row_id"] for r in rows]
    p = tmp_path/"parent.pt"
    torch.save({"config":{"mode":"reasoning_tools","encoder":"decision","input_format":"clinical_hash_v1",
                          "actions":actions,"tools":MENU,"threshold":.5}},p)
    z = np.zeros((24,2),dtype=np.float32)-2
    np.savez(out/"feedback.npz",train=z,calibration=z,train_ids=id_lists["train"],calibration_ids=id_lists["calibration"],
             tuning=(np.arange(24)//2)%2==0)
    monkeypatch.setattr(rsi,"prepare",lambda *args:{"cache_sha256":"fixture"})
    seen = []
    def proposals(policy,*args,**kwargs):
        seen.append(len(policy["rules"]))
        rule = {"term":"tail|alpha","action":actions[0],"weight":4.}
        new = empty_policy()
        new["rules"] = [rule]
        return new, ([] if policy["rules"] else [dict(rule,error_cases=12)]), .7
    monkeypatch.setattr(rsi,"propose",proposals)
    first = rsi.run(data,p,out,1,1,torch.device("cpu"))
    assert first["champion"]["generation"] == 1
    second = rsi.run(data,p,out,4,1,torch.device("cpu"))
    assert first["champion"] == second["champion"]
    assert [t["accepted"] for t in read_json(out/"run.json")["rounds"]] == [True,False]
    assert rsi.run(data,p,out,4,1,torch.device("cpu")) == second and seen == [0,1]
