"""Compare test selections with known doctor requests and actually returned results on fixed validation turns."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiment import write_json
from finetune_mimic_decision import predict
from mimic_decision_model import ChartDecisionPolicy
from skip_order_data import SKIP, records
from tool_catalog import PE


FIELDS = ("selections", "available_Y", "hits_Y", "hits_with_result", "hits_with_new_result", "all_new_results")


def ratios(x):
    chosen, target, hit, found, new, all_new = np.moveaxis(x.astype(float), -1, 0)
    def divide(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
    return {"Y_precision":divide(hit,chosen),"Y_recall":divide(hit,target),
            "result_given_hit":divide(found,hit),"new_given_hit":divide(new,hit),
            "new_per_selection":divide(all_new,chosen)}


def run(args):
    torch.set_num_threads(4)
    proof = {r["row_id"]: r for r in records(args.evidence)}
    models = {arm:ChartDecisionPolicy(args.models/(arm+".pt")) for arm in ("scratch","mimic")}
    config = models["mimic"].cfg
    actions = config["actions"]
    index = {a:j for j,a in enumerate(actions)}
    tests = np.array([not a.startswith(PE) for a in actions])
    groups = json.loads((args.native/"groups.json").read_text())
    methods = ["scratch","mimic","released_a4"]
    all_counts = {k:{m:[] for m in methods} for k in ("threshold","top3_joint")}
    origins, people, matched = [], [], set()
    for group in ("rl_validation","rl_validation_extended"):
        data = torch.load(args.native/(group+".pt"),map_location="cpu",weights_only=True)
        raw = [r for r in records(args.data/(group+".jsonl")) if r["intent_complete"]]
        if len(raw) != len(data["y"]):
            raise ValueError("Cached and original validation counts differ")
        ix, rows = [], []
        for i,r in enumerate(raw):
            e = proof.get(r["row_id"])
            if e is None:
                continue
            if (e["pmcid"], e["turn"], e["split"]) != (r["pmcid"], r["turn"], group) or not r["complete"]:
                raise ValueError("Mismatched case, turn, split or incomplete Y")
            if set(e["Y82"]) != set(r["target"])-{SKIP}:
                raise ValueError("Historical Y disagrees with the native target")
            if {index[a] for a in r["intent_target"]} != set(data["y"][i].nonzero().flatten().tolist()):
                raise ValueError("Cached native intent rows are misaligned")
            matched.add(r["row_id"])
            ix.append(i)
            rows.append(e)
        p = {m:predict(model.net,data,model.tools,model.device)[ix].numpy() for m,model in models.items()}
        p["released_a4"] = data["a4"][ix].numpy()
        known = {}
        for key in ("Y82","patient82","new82"):
            mask = np.zeros((len(rows),len(actions)),bool)
            for i,r in enumerate(rows):
                mask[i,[index[a] for a in r[key]]] = True
            known[key] = mask & tests
        y, result, new = (known[k] for k in ("Y82","patient82","new82"))
        if (new & ~result).any():
            raise ValueError("New results must also have patient-specific evidence")
        origins.extend([group]*len(rows))
        people.extend(r["pmcid"] for r in rows)
        for m in methods:
            if m == "released_a4":
                test_cut, exam_cut = groups["a4_thresholds"]
            else:
                cfg = models[m].cfg
                test_cut, exam_cut = cfg["test_threshold"], cfg["threshold"]
            pick = p[m] >= np.where(tests,test_cut,exam_cut)
            order = np.argsort(-np.where(pick,p[m],-1),axis=1,kind="stable")[:, :3]
            top = np.zeros_like(pick)
            np.put_along_axis(top,order,True,axis=1)
            for mode,mask in (("threshold",pick),("top3_joint",pick & top)):
                pred = mask & tests
                hit = pred & y
                measures = (pred,y,hit,hit & result,hit & new,pred & new)
                all_counts[mode][m].append(np.stack([v.sum(1) for v in measures],1))
    if len(matched) != len(proof):
        raise ValueError("Some historical audited turns do not appear in the native held-out data")
    cases, reverse = np.unique(people,return_inverse=True)
    rng = np.random.default_rng(41)
    strata = [np.unique(reverse[np.asarray(origins)==g]) for g in sorted(set(origins))]
    samples = np.concatenate([rng.choice(s,(4000,len(s))) for s in strata],axis=1)
    report = {"patients":len(cases),"audited_turns":len(matched),"counts":{},"paired_differences":{}}
    for mode, methods_counts in all_counts.items():
        estimates, bootstrap = {}, {}
        for m,chunks in methods_counts.items():
            a = np.concatenate(chunks)
            by_case = np.zeros((len(cases),len(FIELDS)),np.int64)
            np.add.at(by_case,reverse,a)
            total = by_case.sum(0)
            estimates[m] = {**dict(zip(FIELDS,total.tolist())),**{k:float(v) for k,v in ratios(total).items()},
                            "patients_with_any_hit":int((by_case[:,2]>0).sum())}
            bootstrap[m] = ratios(by_case[samples].sum(1))
        report["counts"][mode] = estimates
        report["paired_differences"][mode] = {m:{
            k:np.nanpercentile(bootstrap["mimic"][k]-bootstrap[m][k],[2.5,97.5]).tolist()
            for k in bootstrap[m]} for m in ("scratch","released_a4")}
    args.out.parent.mkdir(parents=True,exist_ok=True)
    write_json(args.out,report)
    print("Validated",len(proof),"medical turns in",len(cases),"cases")
    print(json.dumps(report["counts"]["threshold"]),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models","native","data","evidence","out"):
        p.add_argument("--"+name,type=Path,required=True)
    run(p.parse_args())
