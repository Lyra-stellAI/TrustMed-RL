"""Fit OOF error corrections in comparable log-odds units and package the final large policies."""
import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from decision_context import ClinicalHash, digest
from experiment import labelled, read_json, write_json
from large_rsi_crossfit import result_dir as oof_dir
from large_rsi_model import LargeSelector
from large_rsi_train import SEEDS, Menu, check_artifacts, development_rows, probabilities, read_turns, seed_rank
from rlcd_data import save_pt
from rlcd_refine_heads import PROTOCOL, load_pt
from rlcd_refinement import add_rules, calibrated, to_margin
from rlcd_rsi import development_partitions, mine, operating_point, promote
from rlcd_train import fit_affine
from rsi_feedback import case_bucket, run_lock
from rsi_learning import PhraseIndex


SCALES = (1., .5, .25)


def result_dir(menu):
    return menu.out / "release"


def compose(first, second, rules):
    # Convert rules fitted after the first affine back into raw-network log odds for normal serving.
    a = first["slope"]
    return ({"slope":second["slope"]*a,"intercept":second["slope"]*first["intercept"]+second["intercept"]},
            [{**r,"weight":r["weight"]/a} for r in rules])


def cross_calibrate(oof, y, fold):
    m = to_margin(oof)
    out = np.empty_like(m)
    params = []
    for k in range(3):
        selected = fold==k
        affine = fit_affine(oof[~selected],y[~selected])
        out[selected] = m[selected]*affine["slope"]+affine["intercept"]
        params.append(affine)
    return out, params


def updates(tm, cm, y, cy, indexes, discovery, cid, actions, groups, folds, budget, base):
    first = base["affine"]
    cm = cm*first["slope"]+first["intercept"]
    incumbent = {**base,"affine":{"slope":1.,"intercept":0.}}
    rules, rounds, tried, stalls = [], [], set(), 0
    for number in range(1,PROTOCOL["max_rounds"]+1):
        current = calibrated(tm,incumbent["affine"]).numpy()>=incumbent["threshold"]
        props, inspected = mine(tm,y,current,indexes[0],cid,discovery,actions,tried,stalls)
        tried.update(inspected)
        if not props:
            break
        candidates, good = [], []
        for scale in SCALES:
            part = [{**r,"weight":scale*r["weight"]} for r in props]
            point = operating_point(add_rules(cm,indexes[1],part,actions),cy,groups,folds,budget)
            accepted = promote(incumbent["gate"],point["gate"])
            candidates.append({"scale":scale,"gate":point["gate"],"eligible":accepted})
            if accepted:
                good.append((point["gate"]["brier"],part,point))
        record = {"round":number,"proposals":len(props),"prior_gate":incumbent["gate"],"candidates":candidates,
                  "accepted":bool(good)}
        if good:
            _, keep, incumbent = min(good,key=lambda x:x[0])
            tm = add_rules(tm,indexes[0],keep,actions)
            cm = add_rules(cm,indexes[1],keep,actions)
            rules.extend(keep)
            record["rules"] = keep
            stalls = 0
        else:
            stalls += 1
        rounds.append(record)
        if stalls>=PROTOCOL["rejection_patience"]:
            break
    affine, effective = compose(first,incumbent["affine"],rules)
    return {k:incumbent[k] for k in ("threshold","gate","cv","decision")}|{"affine":affine},effective,rounds


def freeze(menu, device):
    prev_dir, out = oof_dir(menu),result_dir(menu)
    prev = read_json(prev_dir/"selection.json")
    if prev["inputs"]!=menu.provenance() or prev["rsi_feedback"]["initial"]!=digest(menu.out/"selection.json"):
        raise ValueError("The original OOF run or training data changed.")
    check_artifacts(prev_dir,prev["models"].values())
    protocol = {"inputs":digest(prev_dir/"selection.json"),"implementation":digest(Path(__file__)),
                "scales":list(SCALES),"acceptance":"Brier improves by at least 1e-6, FP and FN cannot increase, multi-exact cannot drop"}
    if (out/"selection.json").exists():
        saved = read_json(out/"selection.json")
        if saved["calibrated_feedback"]!=protocol:
            raise ValueError("Frozen release uses a different correction recipe.")
        check_artifacts(out,[*saved["models"].values(),saved["published"]])
        return saved
    (out/"models").mkdir(parents=True,exist_ok=True)
    train = [{k:r[k] for k in ("pmcid","row_id","target","reasoning","complete")} for r in read_turns(menu.export)]
    y, complete = labelled(train,menu.actions)
    if not complete.all():
        raise ValueError("Expected fully observed target sets.")
    base_ck = load_pt(prev_dir/prev["models"]["41_base"]["file"])
    clinical = ClinicalHash(menu.actions,base_ck["parent"]["config"]["legacy_arguments"]).clean
    del base_ck
    cal,val = development_rows(menu,"calibration",clinical)
    cy = val["y"].float()
    names, cid = np.unique([r["pmcid"] for r in train],return_inverse=True)
    train_folds = np.array([case_bucket(c,"rsi-training-v1",3) for c in names])[cid]
    discovery = np.array([case_bucket(c,"rlcd-rsi-discovery-1",3)!=0 for c in names])[cid]
    prob = np.array([case_bucket(r["pmcid"],"rsi-calibration-v1",2)==0 for r in cal])
    rl = np.array([r["source"]=="RL" for r in cal])
    groups = development_partitions(cal,{"prob_fit":torch.from_numpy(prob),"cut_fit":torch.from_numpy(~prob & rl)})
    folds = np.asarray([case_bucket(r["pmcid"],"rlcd-rsi-affine-1",3) for r in cal])
    index = PhraseIndex([clinical.reasoning(r["reasoning"]).strip() for r in train])
    ci = PhraseIndex([clinical.reasoning(r["reasoning"]).strip() for r in cal],set(index.terms))
    models,audits = {},{}
    for seed in SEEDS:
        ledger = out/f"seed_{seed}.json"
        prior_ledger = prev_dir/ledger.name
        if digest(prior_ledger)!=prev["seed_ledgers"][ledger.name]:
            raise ValueError("Changed held-patient prediction ledger.")
        if ledger.exists():
            saved = read_json(ledger)
            if saved["inputs"]!=protocol:
                raise ValueError("Incomplete calibrated run uses different inputs.")
            check_artifacts(out,saved["models"].values())
        else:
            oof = torch.full_like(y,float("nan"))
            for f in read_json(prior_ledger)["folds"]:
                k = f["fold"]
                file = prev_dir/"work"/f"seed{seed}_fold{k}.pt"
                if digest(file)!=f["prediction_sha256"]:
                    raise ValueError("OOF prediction checksum changed.")
                fold = load_pt(file)
                ids = fold["held"]
                if not np.array_equal(ids.numpy(),np.flatnonzero(train_folds==k)):
                    raise ValueError("Mismatched held-case fold.")
                oof[ids] = fold["probability"]
            if not torch.isfinite(oof).all():
                raise ValueError("Missing OOF probability.")
            tm, scales = cross_calibrate(oof,y,train_folds)
            base = dict(prev["models"][f"{seed}_base"])
            current = prev["models"][f"{seed}_rsi"]
            ck = load_pt(prev_dir/base["file"])
            net = LargeSelector(len(menu.actions)).to(device)
            net.load_state_dict(ck["state_dict"])
            cm = to_margin(probabilities(net,val,device))
            setting,rules,rounds = updates(tm,cm,y.bool().numpy(),cy,(index,ci),discovery,cid,menu.actions,
                                          groups,folds,prev["budget"],base)
            keep = promote(current["gate"],setting["gate"])
            file = f"models/large_rsi_seed{seed}.pt"
            if keep:
                ck["config"].update(arm=f"large_{menu.n}_rsi",affine=setting["affine"],threshold=setting["threshold"],
                    rules=[{k:r[k] for k in ("term","action","weight")} for r in rules],feedback="calibrated_patient_out_of_fold")
                save_pt(out/file,ck)
                rec = {"seed":seed,"rule_count":len(rules),"rounds_accepted":sum(r["accepted"] for r in rounds),**setting}
                # Verify that the serialized single-stage serving transform equals the training-space transform.
                pre = base["affine"]
                raw_rules = ck["config"]["rules"]
                norm = add_rules(cm*pre["slope"]+pre["intercept"],ci,[{**r,"weight":pre["slope"]*r["weight"]} for r in raw_rules],menu.actions)
                post_slope = setting["affine"]["slope"]/pre["slope"]
                post = {"slope":post_slope,"intercept":setting["affine"]["intercept"]-post_slope*pre["intercept"]}
                torch.testing.assert_close(calibrated(norm,post),calibrated(add_rules(cm,ci,raw_rules,menu.actions),setting["affine"]),
                                           rtol=2e-5,atol=2e-6)
            else:
                shutil.copyfile(prev_dir/current["file"],out/file)
                rec = dict(current)
            rec.update(file=file,sha256=digest(out/file),rule_scale="calibrated" if keep else "original")
            # The previous and release directories are siblings, so their original neural control has the same relative path.
            saved = {"inputs":protocol,"cross_calibration":scales,"rounds":rounds,"candidate_gate":setting["gate"],
                     "previous_gate":current["gate"],"promoted":keep,"models":{f"{seed}_base":base,f"{seed}_rsi":rec}}
            write_json(ledger,saved)
            print(menu.n,seed,"calibrated RSI promoted",keep,"retained rules",rec["rule_count"],flush=True)
        models.update(saved["models"])
        audits[ledger.name]=digest(ledger)
    selected = min((models[f"{s}_rsi"] for s in SEEDS),key=seed_rank)
    file = "models/large_rsi.pt"
    tmp = (out/file).with_suffix(".part")
    shutil.copyfile(out/selected["file"],tmp)
    tmp.replace(out/file)
    result = {**prev,"models":models,"selected_seed":selected["seed"],"seed_ledgers":audits,
              "published":{"file":file,"sha256":digest(out/file)},"calibrated_feedback":protocol}
    write_json(out/"selection.json",result)
    print(menu.n,"final seed",selected["seed"],"threshold",selected["threshold"],"rules",selected["rule_count"],flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--menu",choices=(42,82),type=int,required=True)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    torch.set_num_threads(2)
    menu=Menu(args.menu)
    with run_lock(result_dir(menu)):
        freeze(menu,torch.device(args.device))
