"""Evaluate the already frozen order policies on RL validation and the blind text review."""
import argparse
from pathlib import Path

import numpy as np
import torch

from decision_context import digest
from experiment import OrderSetAgent, evaluate, read_json, write_json
from report_context_gru import paired_f1
from rlcd_data import DATA, OUT, encode_rows, parent_path, read_rows
from rlcd_model import CalibratedSelector, EvidenceEncoder, affine
from rlcd_train import predict
from rsi_evaluate import cases_in
from rsi_feedback import run_lock
from tool_catalog import tool_calls


def calibration_scores(p, y, bins=15):
    p = np.asarray(p,dtype=np.float64).ravel()
    y = np.asarray(y,dtype=bool).ravel()
    bounded = p.clip(1e-7,1-1e-7)
    b = np.minimum((p*bins).astype(int),bins-1)
    n = np.bincount(b,minlength=bins)
    pred = np.bincount(b,weights=p,minlength=bins)
    obs = np.bincount(b,weights=y,minlength=bins)
    return {"brier":float(np.mean((p-y)**2)),
            "nll":float(-np.mean(np.where(y,np.log(bounded),np.log1p(-bounded)))),
            "ece":float(np.abs(pred-obs).sum()/len(p)),"prevalence":float(y.mean()),
            "mean_probability":float(p.mean()),
            "bins":[{"lower":i/bins,"upper":(i+1)/bins,"n":int(n[i]),
                     "predicted":float(pred[i]/n[i]) if n[i] else None,
                     "observed":float(obs[i]/n[i]) if n[i] else None} for i in range(bins)]}


def paired_brier(y, p, other, cases):
    d = ((p.astype(np.float64)-y)**2-(other.astype(np.float64)-y)**2).mean(1)
    groups,ix = np.unique(cases,return_inverse=True)
    sample = np.random.default_rng(41).integers(len(groups),size=(2000,len(groups)))
    delta = np.bincount(ix,weights=d)[sample].sum(1)/np.bincount(ix)[sample].sum(1)
    return {"difference":float(d.mean()),"ci95":np.quantile(delta,[.025,.975]).tolist()}


def evaluate_all(device):
    frozen = read_json(OUT/"selection.json")
    for filename,sha in frozen["weights"].items():
        if digest(OUT/filename)!=sha:
            raise ValueError(f"Changed frozen weights in {filename}")
    inp = frozen["inputs"]["data"]
    splits = read_json(DATA/"experiment_splits.json")["files"]
    development = set()
    for g in ("train","calibration"):
        if digest(DATA/splits[g])!=inp[g]:
            raise ValueError(f"Development source changed: {g}")
        development.update(cases_in(DATA/splits[g]))
    if digest(parent_path())!=inp["parent"] or digest(DATA/"tool_catalog.json")!=inp["catalog"]:
        raise ValueError("Parent or catalog changed")
    groups = ("rl_validation","rl_validation_extended","reasoning_review")
    cases = {g:cases_in(DATA/splits[g]) for g in groups}
    if (any(development & s for s in cases.values()) or cases[groups[0]] & cases[groups[1]]
            or not cases["reasoning_review"]<=cases["rl_validation"]):
        raise ValueError("Unexpected overlap between evaluation and development cases.")
    parent = torch.load(parent_path(),weights_only=True,map_location="cpu")
    encoder = EvidenceEncoder(parent)
    serving = OrderSetAgent(OUT/"models/rlcd.pt","cpu")
    actions = encoder.actions
    protocol = frozen["inputs"]["protocol"]
    primary = protocol["primary_seed"]
    seeds = {s:torch.load(OUT/f"models/seed_{s}.pt",weights_only=True,map_location="cpu") for s in protocol["seeds"]}
    net = CalibratedSelector(len(actions)).to(device)
    records = {"frozen_sha256":digest(OUT/"selection.json"),"groups":{},"serving_checks":[]}
    scores, examples = {}, {}
    for g in groups:
        rows = read_rows(g)
        data = encode_rows(rows,encoder)
        full = data["complete"].numpy()
        cases_full = np.array([r["pmcid"] for r in rows])[full]
        ref = data["y"][full].numpy()
        base = data["parent"].float().sigmoid().clamp(1e-7,1-1e-7)
        top = np.argsort(-base[full].numpy(),axis=1,kind="stable")[:,:5]
        top_y = np.take_along_axis(ref,top,axis=1)
        group = {"rows":len(rows),"cases":len(cases[g]),"complete_cases":len(set(cases_full)),
                 "positive_categories":int(ref.any(0).sum()),"sha256":digest(DATA/splits[g]),"models":{}}
        records["groups"][g] = group
        scores[g+"_ids"] = np.array([r["row_id"] for r in rows])
        full_probs, full_pred = {}, {}
        def record(key,raw,setting,route_nll=None,kl=None):
            p = raw if key=="rsi_deployed" else affine(raw,**setting["affine"])
            out = evaluate(p,data["y"],data["complete"],setting["threshold"],actions)
            prob = p[full].numpy()
            selected = prob>=setting["threshold"]
            out.update(all_tools=calibration_scores(prob,ref),
                       fixed_top5=calibration_scores(np.take_along_axis(prob,top,axis=1),top_y),
                       raw_all_tools=calibration_scores(raw[full].numpy(),ref),
                       selected_mean_probability=float(prob[selected].mean()) if selected.any() else None,
                       threshold=setting["threshold"])
            if route_nll is not None:
                out.update(raw_expected_per_route_nll=float(route_nll[full].mean()),
                           router_kl_to_uniform=float(kl[full].mean()))
            group["models"][key] = out
            full_probs[key], full_pred[key] = prob, selected
            if key.startswith(str(primary)+"_") or key.startswith("rsi_"):
                scores[g+"_"+key] = p.numpy()
            return p
        for key in ("rsi_deployed","rsi_platt"):
            record(key,base,frozen["parameters"][key])
        for seed,seed_ck in seeds.items():
            for arm,state in seed_ck["states"].items():
                net.load_state_dict(state)
                raw,rn,kl = predict(net,data,device)
                record(f"{seed}_{arm}",raw,frozen["parameters"][str(seed)][arm],rn,kl)
        key = f"{primary}_rlcd"
        group["paired"] = {}
        for other in ("rsi_deployed","rsi_platt",f"{primary}_stage1",f"{primary}_readout",f"{primary}_exact"):
            group["paired"][other] = {
                "brier":paired_brier(ref,full_probs[key],full_probs[other],cases_full),
                "top5_brier":paired_brier(top_y,np.take_along_axis(full_probs[key],top,axis=1),
                                          np.take_along_axis(full_probs[other],top,axis=1),cases_full),
                "f1_ci95":paired_f1(ref,full_pred[key],full_pred[other],cases_full)}
        p = scores[g+"_"+key]
        selected = p>=serving.cfg["threshold"]
        checks = np.unique(np.r_[np.linspace(0,len(rows)-1,6).astype(int),
                                np.flatnonzero(selected.sum(1)>1)[:1],np.flatnonzero(selected.sum(1)==0)[:1]])
        for i in checks.tolist():
            row = rows[i]
            predicted = serving.choose(row)
            served = np.array(list(predicted["order_probabilities"].values()))
            np.testing.assert_allclose(served,p[i],rtol=4e-4,atol=4e-5)
            assert predicted["tool_calls"]==tool_calls([a for a,t in zip(actions,selected[i]) if t],encoder.menu)
            poison = dict(row,target=[],complete=False,actual_action="irrelevant",tool_calls=["irrelevant"],
                          prior_history=[*row["prior_history"],{"turn":row["turn"]+1,"answer":"future answer"}],
                          prior_workup=[*row["prior_workup"],{"turn":row["turn"],"result":"unavailable result"}])
            assert serving.choose(poison)==predicted
            records["serving_checks"].append({"split":g,"row_id":row["row_id"]})
        if g=="rl_validation":
            for name,mask in (("multi_correct",full & (selected.sum(1)>1) & (selected==data["y"].numpy()).all(1)),
                              ("intent_error",full & (selected!=data["y"].numpy()).any(1))):
                ni = np.flatnonzero(mask)
                if len(ni):
                    r = rows[int(ni[0])]
                    examples[name] = {**r,"prediction":serving.choose(r)}
        met = group["models"][key]
        print(g,len(rows),"complete F1",met["complete"]["micro_f1"],"Brier",met["all_tools"]["brier"],flush=True)
    with (OUT/"scores.part").open("wb") as stream:
        np.savez_compressed(stream,**scores)
    (OUT/"scores.part").replace(OUT/"scores.npz")
    write_json(OUT/"metrics.json",records)
    write_json(OUT/"example_predictions.json",examples)
    from rlcd_report import write_report
    write_report(OUT,read_json(OUT/"preparation.json"),frozen,records)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cpu",choices=("cuda","cpu"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    with run_lock(OUT):
        evaluate_all(torch.device(args.device))
