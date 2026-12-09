"""Mine and fit large-model RSI corrections from predictions on held-out training patients."""
import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from decision_context import ClinicalHash, digest
from experiment import read_json, write_json
from large_rsi_model import LargeSelector
from large_rsi_train import (SEEDS, Menu, check_artifacts, development_rows, fit_stage, probabilities, seed_rank)
from rlcd_data import save_pt
from rlcd_refine_heads import load_pt
from rlcd_rsi import development_partitions, improve
from rsi_feedback import case_bucket, run_lock
from rsi_learning import PhraseIndex


def result_dir(menu):
    return menu.out / "crossfit"


def heldout_scores(menu, data, folds, cases, seed, device, fingerprints):
    """Each auxiliary GRU is freshly initialized and never sees the held fold's target rows."""
    result = torch.full(data["y"].shape, float("nan"))
    audits = []
    for k in range(3):
        fit_idx, held_idx = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        if not len(held_idx) or set(cases[fit_idx]) & set(cases[held_idx]):
            raise ValueError("Fold has overlapping or missing patients.")
        file = result_dir(menu) / "work" / f"seed{seed}_fold{k}.pt"
        if file.is_file():
            rec = load_pt(file)
            if fingerprints != rec["inputs"] or not np.array_equal(held_idx,rec["held"].numpy()):
                raise ValueError("Changed fold or data for cached predictions.")
        else:
            init_seed = seed + 5_000 + 100_003*k
            torch.manual_seed(init_seed)
            net = LargeSelector(len(menu.actions)).to(device)
            fit_ids = torch.tensor(fit_idx,device=device)
            subset = {key:x.index_select(0,fit_ids) for key,x in data.items()}
            print(f"Fitting {menu.n}+21 OOF seed {seed} fold {k+1}/3, held out {len(held_idx)} rows",flush=True)
            warm = fit_stage(net,subset,"stage1",init_seed)
            rlcd = fit_stage(net,subset,"rlcd",init_seed+10000)
            del subset
            ids = torch.tensor(held_idx,device=device)
            p = probabilities(net,{key:x.index_select(0,ids) for key,x in data.items()},device)
            if not torch.isfinite(p).all():
                raise ValueError("Nonfinite held-out predictions.")
            rec = {"inputs":fingerprints,"held":torch.from_numpy(held_idx),"probability":p,
                   "audit":{"fold":k,"init_seed":init_seed,"fit_rows":len(fit_idx),"held_rows":len(held_idx),
                            "fit_cases":len(set(cases[fit_idx])),"held_cases":len(set(cases[held_idx])),
                            "warmup":warm,"rlcd":rlcd}}
            save_pt(file,rec)
            del net
        result[held_idx] = rec["probability"]
        audits.append({**rec["audit"],"prediction_sha256":digest(file)})
    if not torch.isfinite(result).all():
        raise ValueError("Some training rows have no held-patient prediction.")
    return result, audits


def freeze(menu, device):
    out = result_dir(menu)
    initial = read_json(menu.out / "selection.json")
    if initial["inputs"] != menu.provenance():
        raise ValueError("Development inputs or initial head have changed.")
    check_artifacts(menu.out,initial["models"].values())
    inputs = {"initial":digest(menu.out/"selection.json"),"rsi_trainer":digest(Path(__file__)),
              "fold_salt":"rsi-training-v1","folds":3,"feedback":"patient-out-of-fold large neural predictions"}
    if (out/"selection.json").exists():
        saved = read_json(out/"selection.json")
        if saved["rsi_feedback"] != inputs:
            raise ValueError("A frozen RSI experiment uses different inputs.")
        check_artifacts(out,[*saved["models"].values(),saved["published"]])
        return saved
    (out/"models").mkdir(exist_ok=True,parents=True)
    (out/"work").mkdir(exist_ok=True)
    ck0 = load_pt(menu.out / initial["models"]["41_base"]["file"])
    clinical = ClinicalHash(menu.actions,ck0["parent"]["config"]["legacy_arguments"]).clean
    del ck0
    train, data = development_rows(menu,"train",clinical)
    cal, val = development_rows(menu,"calibration",clinical)
    y = data["y"].numpy()
    cy = val["y"].float()
    data = {k:v.to(device) for k,v in data.items()}
    cases = np.array([r["pmcid"] for r in train])
    names, cid = np.unique(cases,return_inverse=True)
    if set(names) & {r["pmcid"] for r in cal}:
        raise ValueError("Training and calibration share patients.")
    full_folds = np.array([case_bucket(c,inputs["fold_salt"],3) for c in names])[cid]
    discovery = np.array([case_bucket(c,"rlcd-rsi-discovery-1",3)!=0 for c in names])[cid]
    prob = np.array([case_bucket(r["pmcid"],"rsi-calibration-v1",2)==0 for r in cal])
    rl = np.array([r["source"]=="RL" for r in cal])
    groups = development_partitions(cal,{"prob_fit":torch.from_numpy(prob),"cut_fit":torch.from_numpy(~prob & rl)})
    folds = np.asarray([case_bucket(r["pmcid"],"rlcd-rsi-affine-1",3) for r in cal])
    index = PhraseIndex([clinical.reasoning(r["reasoning"]).strip() for r in train])
    cal_index = PhraseIndex([clinical.reasoning(r["reasoning"]).strip() for r in cal],set(index.terms))
    models, audits = {}, {}
    for seed in SEEDS:
        ledger = out / f"seed_{seed}.json"
        if ledger.exists():
            saved = read_json(ledger)
            if saved["inputs"] != inputs:
                raise ValueError("Seed ledger belongs to a different experiment.")
            check_artifacts(out,saved["models"].values())
        else:
            oof, fold_audits = heldout_scores(menu,data,full_folds,cases,seed,device,inputs)
            base = dict(initial["models"][f"{seed}_base"])
            ck = load_pt(menu.out/base["file"])
            net = LargeSelector(len(menu.actions)).to(device)
            net.load_state_dict(ck["state_dict"])
            held = probabilities(net,val,device)
            start, finish, rules, rounds = improve({"train":oof,"cal":held},train,y,cy,(index,cal_index),
                                                  discovery,cid,menu.actions,groups,folds,initial["budget"])
            if not np.isclose(start["threshold"],base["threshold"],atol=1e-6,rtol=0):
                raise ValueError("Uncorrected large baseline changed before patient-out-of-fold RSI.")
            base["file"] = "../"+base["file"]
            rel = f"models/large_rsi_seed{seed}.pt"
            ck["config"].update(arm=f"large_{menu.n}_rsi",threshold=finish["threshold"],affine=finish["affine"],
                rules=[{k:r[k] for k in ("term","action","weight")} for r in rules],feedback="patient_out_of_fold")
            save_pt(out/rel,ck)
            rsi = {"file":rel,"sha256":digest(out/rel),"seed":seed,"rule_count":len(rules),
                   "rounds_accepted":sum(r["accepted"] for r in rounds),**finish}
            saved = {"inputs":inputs,"folds":fold_audits,"rounds":rounds,"models":{f"{seed}_base":base,f"{seed}_rsi":rsi}}
            write_json(ledger,saved)
            del ck, net, oof
        models.update(saved["models"])
        audits[ledger.name] = digest(ledger)
    selected = min((models[f"{s}_rsi"] for s in SEEDS),key=seed_rank)
    rel = "models/large_rsi.pt"
    temp = (out/rel).with_suffix(".part")
    shutil.copyfile(out/selected["file"],temp)
    temp.replace(out/rel)
    result = {**initial,"rsi_feedback":inputs,"models":models,"seed_ledgers":audits,"selected_seed":selected["seed"],
              "published":{"file":rel,"sha256":digest(out/rel)}}
    write_json(out/"selection.json",result)
    print(f"Frozen patient-out-of-fold RSI {menu.n}+21 seed {selected['seed']}, threshold {selected['threshold']:.8f}, "
          f"{selected['rounds_accepted']} accepted rounds, {selected['rule_count']} rules",flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--menu",choices=(42,82),type=int,required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    menu = Menu(args.menu)
    with run_lock(result_dir(menu)):
        freeze(menu,torch.device(args.device))
