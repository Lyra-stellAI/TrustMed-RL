"""Fit a native medium model and its full-proposal explicit Skip head with all RSI disabled."""
from collections import Counter

import numpy as np
import torch

from action_skip_ab import EXAM_CUT, SETTING, TEST_CUT, decisions, rule_counts, score
from compare_doctor_action import fit_category_head
from compare_skip_choices import fit_skip_classifier
from decision_context import digest
from doctor_action_model import CAP, ActionFeatures, action_skip_features
from legacy42_full_skip_data import DATA, NATIVE, OUT, SOURCE, WEIGHTS
from rlcd_data import KEYS, save_pt
from rlcd_model import EvidenceEncoder
from rlcd_refine_heads import load_pt
from rlcd_refinement import MediumSelector, calibrated, to_margin
from rlcd_train import PROTOCOL, cpu_state, fit, fit_affine, predict
from rsi_feedback import run_lock
from skip_order_data import read, records, write
from skip_order_features import medical_targets, partition
from skip_order_model import ledger_mask
from tool_selector import WORDS


SEED = 73


def cached_features(group, rows, actions, parent_receipt):
    original_ids = [r["row_id"] for r in records(SOURCE/(group+".jsonl")) if r["complete"]]
    assert len(set(original_ids))==len(original_ids)
    index = {rid:i for i,rid in enumerate(original_ids)}
    ix = [index[r["row_id"]] for r in rows]
    saved = load_pt(NATIVE/"work"/("features_"+group+".pt"))
    assert saved["inputs"]==parent_receipt
    cached = saved["data"]
    assert len(cached["y"])==len(original_ids)
    data = {k:cached[k][ix] for k in (*KEYS,"y")}
    torch.testing.assert_close(data["y"].bool(),medical_targets(rows,actions,"intent_target"))
    return data


def action_data(rows, base, encoder, clinical, group):
    texts = [clinical.clean.reasoning(r["reasoning"]).strip() for r in rows]
    present = np.array([bool(WORDS.search(t.lower())) for t in texts])
    p = base.copy()
    p[~present] = 0
    seen = ledger_mask(rows,encoder.actions).numpy()
    verbs,signals = encoder.encode([r["doctor_action"] for r in rows],"legacy")
    gate_x,named,eligible = action_skip_features(p,seen,texts,encoder,verbs,signals)
    assert np.array_equal(eligible,~seen & present[:,None])
    y = medical_targets(rows,encoder.actions,"target").numpy()
    assert not (y & seen).any()
    return {"base":p,"texts":texts,"verbs":verbs,"signals":signals,"tests":encoder.tests,"actions":encoder.actions,
            "gate_x":gate_x,"named":named,"eligible":eligible,"y":y,
            "part":np.array([partition(r,group) for r in rows])}


def train():
    inventory = read(DATA/"development.json")
    selection = OUT/"selection.json"
    inputs = {"development":digest(DATA/"development.json"),"menu":digest(DATA/"tool_catalog.json"),
              "crosswalk":digest(DATA/"legacy_crosswalk.json"),
              "supervised_parent":digest(NATIVE/"work/native_parent.pt"),
              "training_features":digest(NATIVE/"work/features_train.pt"),
              "development_features":digest(NATIVE/"work/features_calibration.pt")}
    for group in ("train","calibration"):
        assert inventory["splits"][group]["sha256"]==digest(DATA/(group+".jsonl"))
    if selection.exists():
        old = read(selection)
        if old["inputs"]!=inputs or digest(WEIGHTS)!=old["checkpoint_sha256"]:
            raise ValueError("The existing run has different inputs or weights.")
        print("Verified existing frozen checkpoint",WEIGHTS,flush=True)
        return
    menu, cross = read(DATA/"tool_catalog.json"),read(DATA/"legacy_crosswalk.json")
    encoder = ActionFeatures(menu,cross)
    actions = encoder.actions
    assert encoder.tests.sum()==42 and (~encoder.tests).sum()==21
    saved = load_pt(NATIVE/"work/native_parent.pt")
    parent = saved["parent"]
    assert saved["inputs"]["data"]==inventory["source_manifest_sha256"]
    assert parent["config"]["actions"]==actions and parent["config"]["tools"]==menu
    policy=parent["config"]["rsi_policy"]
    assert not policy["rules"] and not any(policy["shared"])
    assert len(saved["folds"])==3 and all(f["held_cases"]>0 for f in saved["folds"])
    clinical = EvidenceEncoder(parent).clinical
    train_rows,dev_rows = (list(records(DATA/(g+".jsonl"))) for g in ("train","calibration"))
    train_cases={r["pmcid"] for r in train_rows}
    dev_cases={r["pmcid"] for r in dev_rows}
    assert not train_cases & dev_cases and {r["source"] for r in dev_rows}=={"RL"}
    train_features=cached_features("train",train_rows,actions,saved["inputs"])
    dev_features=cached_features("calibration",dev_rows,actions,saved["inputs"])
    del saved
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    net = MediumSelector(len(actions)).to(device)
    tensors={k:v.to(device) for k,v in train_features.items()}
    logs={}
    for stage,seed,epochs in (("stage1",SEED,PROTOCOL["warmup_epochs"]),
                              ("rlcd",SEED+10000,PROTOCOL["continuation_epochs"])):
        print("Training",stage,epochs,"epochs on",len(train_rows),"SFT/RL turns",flush=True)
        logs[stage]=fit(net,tensors,stage,seed,epochs)
        print("Completed",stage,logs[stage][-1],flush=True)
    del tensors
    train_raw = predict(net,train_features,device)[0]
    dev_raw = predict(net,dev_features,device)[0]
    del train_features,dev_features
    cp = np.array([partition(r,"calibration")=="probability" for r in dev_rows])
    valid_dev = (~ledger_mask(dev_rows,actions)) & torch.tensor(
        [bool(WORDS.search(clinical.clean.reasoning(r["reasoning"]).lower())) for r in dev_rows])[:,None]
    affine = fit_affine(dev_raw[cp][valid_dev[cp]],medical_targets(dev_rows,actions,"target")[cp][valid_dev[cp]])
    train_inputs,dev = [action_data(rows,calibrated(to_margin(p),affine).numpy(),encoder,clinical,g)
                        for rows,p,g in ((train_rows,train_raw,"train"),(dev_rows,dev_raw,"calibration"))]
    tag = train_inputs["verbs"]!=""
    masks = {k:dev["part"]==k for k in ("probability","threshold","promotion")}
    group_cases={k:{r["pmcid"] for r,on in zip(dev_rows,v) if on} for k,v in masks.items()}
    assert all(group_cases[a].isdisjoint(group_cases[b]) for a in group_cases for b in group_cases if a!=b)
    assert masks["probability"].sum()==cp.sum() and sum(int(v.sum()) for v in masks.values())==len(dev_rows)
    print("Training full-proposal category and explicit Skip heads on",int(tag.sum()),"original actions",flush=True)
    head,category_log,_ = fit_category_head("full",train_inputs,dev,cross,train_inputs["eligible"],dev["eligible"])
    head.update(test_cut=TEST_CUT,exam_cut=EXAM_CUT,only_if_empty=False)
    gate = fit_skip_classifier(train_inputs["gate_x"][tag],torch.from_numpy(~train_inputs["y"][tag].any(1)),
                               dev["gate_x"][cp],torch.from_numpy(~dev["y"][cp].any(1)))
    gate.update(uses_doctor_action=True,setting=dict(SETTING))
    cfg = {"arm":"legacy42_medium_full_no_rsi","mode":"legacy42_medium_rlcd","size":"medium","menu_version":2,
           "seed":SEED,"actions":actions,"tools":menu,"rules":[],"affine":affine,"threshold":EXAM_CUT,
           "test_threshold":TEST_CUT,"doctor_action_head":head,"explicit_skip":gate}
    model={"config":{"arm":"medium_legacy42_full_explicit_skip_rsi_off_cap3","mode":"skip_order_guard",
                     "menu_version":2,"total_order_cap":CAP},"original":{"config":cfg,"parent":parent,
                     "state_dict":cpu_state(net)}}
    corrections = rule_counts(model)
    assert not any(corrections.values()) and not head.get("joint_rsi_rules")
    q,ps = score(dev,head,gate)
    chosen = decisions(dev,q,ps,head,SETTING)
    assert chosen.sum(1).max()<=CAP and not (chosen & ~dev["eligible"]).any()
    save_pt(WEIGHTS,model)
    write(selection,{"inputs":inputs,"checkpoint_sha256":digest(WEIGHTS),"device":str(device),"seed":SEED,
          "menu":{"tests":42,"exams":21},"training_turns":len(train_rows),"training_patients":len(train_cases),
          "training_sources":dict(Counter(r["source"] for r in train_rows)),
          "action_head_turns":int(tag.sum()),"action_head_patients":len({r["pmcid"] for r,v in zip(train_rows,tag) if v}),
          "action_head_sources":dict(Counter(r["source"] for r,v in zip(train_rows,tag) if v)),
          "development_turns":len(dev_rows),"development_patients":len(dev_cases),
          "development_partitions":{k:{"turns":int(v.sum()),"cases":len(group_cases[k]),
                  "exact_sets":int((chosen[v]==dev["y"][v]).all(1).sum())} for k,v in masks.items()},
          "clinical_encoder_folds":3,"medium_parameters":sum(p.numel() for p in net.parameters()),
          "full_head_effective_coefficients":int(np.asarray(head["coefs"]).size),"skip_features":gate["weights"].numel(),
          "medium_epochs":logs,"full_head_training":category_log,"no_rsi":{**corrections,"joint_rules":0},
          "medium_affine":affine,"family_affine":{k:head[k] for k in ("test_affine","exam_affine")},
          "skip_affine":gate["affine"],"frozen_before_validation":True,
          "settings":{"test_cut":TEST_CUT,"exam_cut":EXAM_CUT,"total_cap":CAP,**SETTING}})
    print("Frozen",WEIGHTS,flush=True)


if __name__=="__main__":
    torch.set_num_threads(3)
    with run_lock(OUT):
        train()
