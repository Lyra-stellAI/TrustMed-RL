"""Score frozen policies on paired RL turns, including Skip and categories only partly repeated."""
import json
from collections import Counter

import numpy as np
import torch

from decision_context import digest
from experiment import OrderSetAgent
from rlcd_refine_heads import load_pt
from rlcd_refinement import add_rules
from rsi_learning import PhraseIndex
from skip_order_data import DATA, OUT, ROOT, SKIP, read, records, write
from skip_order_features import PARENT, WORK
from skip_order_model import SkipSelector, calibrated_scores, decode, indices
from skip_order_train import margins, scope_data
from tool_catalog import PE, tool_calls


GROUPS = ("rl_validation","rl_validation_extended")
EXAMPLE = "rl_validation_extended-s1-global_step_256-332-t18"


def rate(n,d):
    return float(n)/d if d else None


def metrics(pred,y,seen,kinds,actions):
    exact = (pred==y).all(1)
    pskip = ~pred.any(1)
    skip = ~y.any(1)
    tp,fp,fn = (int(m.sum()) for m in (pred&y,pred&~y,~pred&y))
    def subgroup(mask):
        return {"n":int(mask.sum()),"correct":int(exact[mask].sum()),"exact":rate(exact[mask].sum(),int(mask.sum()))}
    out = {"n":len(y),"correct":int(exact.sum()),"exact":float(exact.mean()),
        "micro_f1":rate(2*tp,2*tp+fp+fn) or 0.,"tp":tp,"extra":fp,"missed":fn,
        "predicted_skip":int(pskip.sum()),"target_skip":int(skip.sum()),
        "skip_precision":rate((pskip&skip).sum(),int(pskip.sum())),"skip_recall":rate((pskip&skip).sum(),int(skip.sum())),
        "false_skips":int((pskip&~skip).sum()),"repeat_orders":int((pred&seen).sum()),
        "multilabel":subgroup(y.sum(1)>1),"orders_needed":subgroup(~skip)}
    out["kinds"] = {k:subgroup(kinds==k) for k in sorted(set(kinds))}
    for scope in ("tests","exams"):
        ix = indices(actions,scope)
        sy,sp = y[:,ix],pred[:,ix]
        eq = (sy==sp).all(1)
        nonempty = sy.any(1)
        tp,fp,fn = (int(m.sum()) for m in (sy&sp,~sy&sp,sy&~sp))
        out[scope] = {"exact":float(eq.mean()),"active_rows":int(nonempty.sum()),
            "active_exact":float(eq[nonempty].mean()),"micro_f1":rate(2*tp,2*tp+fp+fn) or 0.}
    return out


def paired(a,b,y,cases):
    delta = (a==y).all(1).astype(float)-(b==y).all(1)
    names,ix = np.unique(cases,return_inverse=True)
    sums,counts = np.bincount(ix,weights=delta),np.bincount(ix)
    rng = np.random.default_rng(20261205)
    choices = rng.integers(len(names),size=(5000,len(names)))
    draws = sums[choices].sum(1)/counts[choices].sum(1)
    return {"delta_exact":float(delta.mean()),"paired_case_bootstrap_ci95":np.quantile(draws,[.025,.975]).tolist()}


def calibration(p,y):
    p,y = p.flatten(),y.flatten()
    idx = np.minimum(14,(15*p).astype(int))
    return {"brier":float(np.mean((p-y)**2)),
            "ece15":float(np.abs(np.bincount(idx,weights=p-y,minlength=15)).sum()/len(y))}


def old_predictions(group,ids,seen):
    archive = ROOT/"analysis/order_tools_large_rsi_20261205/menu82/release"
    sel = read(archive/"selection.json")
    seed = sel["selected_seed"]
    medium = sel["medium_comparator"]
    desc = {"old_medium":(str(medium["seed"])+"_medium_rsi",medium["threshold"]),
            "old_large":(str(seed)+"_large_rsi",sel["models"][str(seed)+"_rsi"]["threshold"])}
    pred = {}
    with np.load(archive/"scores.npz",allow_pickle=False) as f:
        order = {a:i for i,a in enumerate(f[group+"_ids"])}
        rows = [order[a] for a in ids]
        for key,(name,threshold) in desc.items():
            p = f[group+"_"+name][rows] >= threshold
            pred[key] = p
            pred[key+"_masked"] = p & ~seen
    return pred


def evaluate(device):
    selected = read(OUT/"selection.json")
    parent = load_pt(PARENT)["parent"]
    actions = parent["config"]["actions"]
    sets = [{r["pmcid"] for r in records(DATA/(g+".jsonl"))} for g in ("train","calibration",*GROUPS)]
    if any(a&b for i,a in enumerate(sets) for b in sets[i+1:]):
        raise ValueError("Patients overlap across training, development or RL validation sets.")
    summary = {"selection_sha256":digest(OUT/"selection.json"),"patient_overlap":0,"groups":{}}
    encoded = {}
    for group in GROUPS:
        data = load_pt(WORK/(group+".pt"))
        feat = read(WORK/(group+"_features.json"))
        if feat["data_sha256"]!=digest(DATA/(group+".jsonl")) or feat["cache_sha256"]!=digest(WORK/(group+".pt")):
            raise ValueError("Validation data changed")
        rows = [r for r in records(DATA/(group+".jsonl")) if r["complete"]]
        ids = data["row_id"]
        if ids!=[r["row_id"] for r in rows] or set(data["source"])!={"RL"}:
            raise ValueError("Expected aligned RL validation rows.")
        y, seen = data["y"].numpy(),data["seen"].numpy()
        kinds = np.array(data["kind"])
        all_pred, all_prob = {}, {}
        result = {"cases":len(set(data["pmcid"])),"rows":len(rows),"kinds":dict(Counter(data["kind"])),
                  "models":{},"coverage":read(DATA/(group+"_summary.json")),"pairs":{}}
        for arm,rec in selected["models"].items():
            dest = OUT/rec["file"]
            if digest(dest)!=rec["sha256"]:
                raise ValueError("Frozen weights changed.")
            ck = load_pt(dest)
            size = ck["config"]["size"]
            pred_sub,probs_sub,skips = [], [], {}
            for h in ck["heads"]:
                scope = h["scope"]
                ix = indices(actions,scope)
                scoped = scope_data(data,ix,size)
                net = SkipSelector(size,len(ix)).to(device)
                net.load_state_dict(h["state"])
                m = margins(net,scoped,np.arange(len(rows)),device)
                if h["rules"]:
                    ph = PhraseIndex(data["reasoning"],{r["term"] for r in h["rules"]})
                    m = add_rules(m,ph,h["rules"],[actions[j] for j in ix]+[SKIP])
                p = calibrated_scores(m,scoped["seen"],h)
                pred_sub.append(decode(p,h["threshold"]))
                probs_sub.append(p[:,:-1])
                skips[scope] = calibration(p[:,-1],~y[:,ix].any(1))
                encoded[group+"_"+arm+"_"+scope+"_pskip"] = p[:,-1]
            prob = np.column_stack(probs_sub)
            pred = np.column_stack(pred_sub)
            if (pred & seen).any() or (prob[seen]!=0).any():
                raise ValueError("A previously attempted category was reselected.")
            all_pred[arm],all_prob[arm] = pred,prob
            result["models"][arm] = {**metrics(pred,y,seen,kinds,actions),
                            "medical_calibration":calibration(prob,y),"head_skip_calibration":skips}
            agent = OrderSetAgent(dest,device)
            tests = {0,len(rows)//2,len(rows)-1}
            if EXAMPLE in ids:
                tests.add(ids.index(EXAMPLE))
            for i in tests:
                r = rows[i]
                response = agent.choose(r)
                expected = [a for a,v in zip(actions,pred[i]) if v]
                assert response["decision_actions"]==(expected or [SKIP])
                assert response["tool_calls"]==tool_calls(expected,parent["config"]["tools"])
                public = np.array([response["order_probabilities"][a] for a in actions])
                np.testing.assert_allclose(public,prob[i],atol=8e-5,rtol=6e-4)
                if r["row_id"]==EXAMPLE:
                    state = {k:r[k] for k in ("turn","prior_orders","prior_history","prior_workup","reasoning")}
                    write(OUT/"example_state.json",state)
                    expected = agent.choose(state)
                    poisoned = {**state,"target":["unused"],"actual_action":"unused",
                        "prior_orders":[*state["prior_orders"],{"turn":r["turn"],"actions":actions}],
                        "prior_workup":[*state["prior_workup"],{"turn":r["turn"]+1,"result":"future"}]}
                    assert expected==agent.choose(poisoned)
                    case = result.setdefault("example",{"row_id":EXAMPLE,"turn":r["turn"],"pmcid":r["pmcid"],
                                    "origin":r["origin"],"intent":r["intent_target"],"target":r["target"],
                                    "prior_orders":r["prior_orders"],"predictions":{}})
                    case["predictions"][arm] = {"actions":expected["decision_actions"],"heads":expected["heads"]}
            print(group,arm,result["models"][arm]["exact"],flush=True)
        baseline = {**old_predictions(group,ids,seen),"always_skip":np.zeros_like(y)}
        result["baselines"] = {name:metrics(pred,y,seen,kinds,actions) for name,pred in baseline.items()}
        for i,(a,ap) in enumerate(all_pred.items()):
            for b,bp in list(all_pred.items())[i+1:]:
                result["pairs"][a+" - "+b] = paired(ap,bp,y,data["pmcid"])
            result["pairs"][a+" - old_medium_masked"] = paired(ap,baseline["old_medium_masked"],y,data["pmcid"])
        summary["groups"][group] = result
        encoded[group+"_ids"] = np.asarray(ids)
        for name,p in all_prob.items():
            encoded[group+"_"+name] = p
        dst = OUT/(group+"_predictions.jsonl")
        with dst.with_suffix(".part").open("w",encoding="utf-8") as f:
            for i,r in enumerate(rows):
                choices = {k:[a for a,v in zip(actions,pred[i]) if v] or [SKIP] for k,pred in all_pred.items()}
                f.write(json.dumps({"row_id":r["row_id"],"pmcid":r["pmcid"],"turn":r["turn"],"kind":r["kind"],
                    "intent":r["intent_target"],"already_ordered":r["repeat_removed"],"target":r["target"],
                    "predictions":choices},ensure_ascii=False)+"\n")
        dst.with_suffix(".part").replace(dst)
    np.savez_compressed(OUT/"scores.npz",**encoded)
    write(OUT/"metrics.json",summary)


if __name__=="__main__":
    torch.set_num_threads(3)
    evaluate(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
