"""Score paired frozen policies on GiGPO validation turns and independently reviewed plans."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from build_sft_rl import OLD, OUT
from build import Mapper, PE, write_json

ARMS=("decision","bert","smollm","qwen","openjev")
DISPLAY={"decision":"Decision model","bert":"BiomedBERT","smollm":"SmolLM2-360M","qwen":"Qwen3-0.6B","openjev":"OpenJev Flash 9B"}
PRIMARY="rl_validation"
EXTENDED="rl_validation_extended"
REVIEW="rl_intent_review"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def csv_file(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def references(group,actions):
    keys,cases,targets,complete,flagged,sources=[],[],[],[],[],[]
    with (OUT/(group+".jsonl")).open(encoding="utf-8") as f:
        for line in f:
            r=json.loads(line)
            keys.append(r["row_id"]);cases.append(r["pmcid"]);targets.append(r["target"])
            complete.append(r["complete"]);flagged.append(r.get("origin",{}).get("flagged_corruption",False))
            sources.append(r["source"])
    assert len(set(keys))==len(keys)
    index={a:i for i,a in enumerate(actions)}
    y=np.zeros((len(keys),len(actions)),dtype=bool)
    for i,t in enumerate(targets):
        y[i,[index[a] for a in t]]=True
    return {"ids":np.asarray(keys),"patients":np.asarray(cases),"y":y,"complete":np.asarray(complete),
            "flagged":np.asarray(flagged),"sources":sources}


def ratio(a,b):
    return float(a/b) if b else None


def measure(yy,pp):
    tp=np.sum(yy&pp);fp=np.sum(~yy&pp);fn=np.sum(yy&~pp)
    exact=np.all(yy==pp,axis=1)
    multi=yy.sum(1)>1
    empty=~yy.any(1)
    return {"complete":len(yy),"tp":int(tp),"extra":int(fp),"missed":int(fn),"micro_f1":ratio(2*tp,2*tp+fp+fn),
            "precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),"exact_set":ratio(exact.sum(),len(yy)),
            "extras_per_turn":ratio(fp,len(yy)),"misses_per_turn":ratio(fn,len(yy)),
            "mean_selected":ratio(pp.sum(),len(yy)),"mean_reference":ratio(yy.sum(),len(yy)),
            "multi":int(multi.sum()),"multi_exact":ratio(exact[multi].sum(),multi.sum()),
            "multi_all_required":ratio(np.all((~yy|pp)[multi],axis=1).sum(),multi.sum()),
            "empty":int(empty.sum()),"empty_exact":ratio(exact[empty].sum(),empty.sum())}


def grade(ref,pred,keep):
    full=keep&ref["complete"];part=keep&~ref["complete"]
    d=measure(ref["y"][full],pred[full])
    return {"patients":len(np.unique(ref["patients"][keep])),"turns":int(keep.sum()),**d,
            "partial":int(part.sum()),"partial_positive_recall":ratio((pred[part]&ref["y"][part]).sum(),ref["y"][part].sum())}


def cutoff(prob,ref,budget=None):
    y=ref["y"][ref["complete"]]
    p=prob[ref["complete"]]
    thresholds=np.arange(1,100 if budget is None else 1001)/(100 if budget is None else 1000)
    positives=np.sort(p[y]); negatives=np.sort(p[~y])
    # Match torch's threshold comparison at the actual dtype of the model output.
    tp=len(positives)-np.searchsorted(positives,thresholds.astype(p.dtype))
    fp=len(negatives)-np.searchsorted(negatives,thresholds.astype(p.dtype))
    if budget is None:
        f1=2*tp/np.maximum(1,len(positives)+tp+fp)
        i=max(range(len(tp)),key=lambda j:(f1[j],-abs(len(positives)-tp[j]-fp[j]),j))
    else:
        i=max((j for j in range(len(tp)) if fp[j]<=budget),key=lambda j:(tp[j],-fp[j],j))
    return float(thresholds[i])


def paired_delta(ref,pred_old,pred_new,keep):
    keep=keep&ref["complete"]
    y=ref["y"][keep]
    patients,idx=np.unique(ref["patients"][keep],return_inverse=True)
    def cluster(pp):
        pp=pp[keep]
        return np.column_stack([np.bincount(idx,weights=a.sum(1),minlength=len(patients))
                                for a in (y&pp,~y&pp,y&~pp)])
    old,new=cluster(pred_old),cluster(pred_new)
    def f1(c):
        return 2*c[...,0]/np.maximum(1,2*c[...,0]+c[...,1]+c[...,2])
    draws=np.random.default_rng(923).integers(len(patients),size=(2000,len(patients)))
    delta=f1(new[draws].sum(1))-f1(old[draws].sum(1))
    return {"complete_label_patients":len(patients),"delta_f1":float(f1(new.sum(0))-f1(old.sum(0))),
            "lower_95":float(np.quantile(delta,.025)),"upper_95":float(np.quantile(delta,.975))}


def audit_checks(refs,actions):
    audit,weak=refs[REVIEW],refs[PRIMARY]
    ix={k:i for i,k in enumerate(weak["ids"])}
    matched=[(i,ix[k]) for i,k in enumerate(audit["ids"]) if k in ix]
    full=[(a,w) for a,w in matched if audit["complete"][a] and weak["complete"][w]]
    out={"sampled":len(audit["ids"]),"review_complete":int(audit["complete"].sum()),"automatic_labels_present":len(matched)}
    a,w=zip(*full)
    out["both_complete"]=measure(audit["y"][list(a)],weak["y"][list(w)])
    ledger={d["row_id"]:d for d in read(OUT/"audit_logged_actions.json")}
    mapper=Mapper();ai={a:i for i,a in enumerate(actions)}
    keep=np.zeros(len(audit["ids"]),dtype=bool)
    selections=np.zeros_like(audit["y"])
    for i,key in enumerate(audit["ids"]):
        record=ledger[key];verb=record["verb"];chosen=set()
        if not audit["complete"][i]:
            continue
        for item in record["payload"] if verb in ("order_tests","physical_examination") else []:
            if verb=="physical_examination":
                opts={PE+item}
            elif item.casefold().startswith("physical examination/"):
                opts={s for s in actions if s.casefold()==item.casefold()}
            else:
                opts=mapper.pool.get(item.casefold(),set())
            if len(opts)!=1 or not opts<=ai.keys():
                break
            chosen.update(opts)
        else:
            keep[i]=True
            selections[i,[ai[a] for a in chosen]]=True
    out["logged_doctor_on_unambiguous_menu"]=grade(audit,selections,keep)
    return out,keep


def run():
    actions=read(OUT/"actions.json")
    config=read(OUT/"experiment_splits.json")
    summary=read(OUT/"dataset_summary.json")
    assert all(sha(OUT/(g+".jsonl"))==v for g,v in summary["sha256"].items())
    names=["calibration",*config["evaluation"]]
    refs={s:references(s,actions) for s in names}
    split=read(OUT/"case_splits.json")
    sets={s:set(v) for s,v in split["included"].items()}
    for i,g in enumerate(sets):
        assert all(not sets[g]&sets[t] for t in list(sets)[i+1:])
    old_exposed=split["old_fit_or_tune"]
    audit,audit_comparable=audit_checks(refs,actions)
    rows,intervals,categories=[],[],[]
    mc=OUT/"models"
    cal=refs["calibration"]
    with np.load(mc/"decision_scores.npz") as scores:
        threshold=read(OLD/"decision_conservative.json")["threshold"]
        budget=int(((scores["calibration_old"][cal["complete"]]>=threshold)&~cal["y"][cal["complete"]]).sum())
    calibrations={}
    for arm in ARMS:
        info=read(mc/(arm+"_metrics.json"))
        assert sha(OLD/"models"/(arm+".pt"))==info["old_checkpoint_sha256"]
        checkpoint=torch.load(mc/(arm+".pt"),map_location="cpu",weights_only=True)
        cfg=checkpoint["config"]
        assert cfg["actions"]==actions and cfg["train_sha256"]==summary["sha256"]["train"]
        assert cfg["arm"]==arm and cfg["threshold"]==info["threshold"]
        if arm=="openjev":
            assert cfg["verified_text_tensors"]==426
        del checkpoint,cfg
        with np.load(mc/(arm+"_scores.npz")) as ps:
            assert all(np.array_equal(ps[s+"_ids"],refs[s]["ids"]) for s in names)
            cut={}
            for variant in ("old","new"):
                p=ps["calibration_"+variant]
                cut[variant]={"native":float(info["threshold" if variant=="new" else "old_threshold"]),
                              "calibrated_f1":cutoff(p,cal),"matched_extra_budget":cutoff(p,cal,budget)}
            assert abs(cut["new"]["native"]-cut["new"]["calibrated_f1"])<1e-8
            calibrations[arm]=cut
            for s,ref in refs.items():
                all_rows=np.ones(len(ref["ids"]),dtype=bool)
                masks={"all":all_rows}
                if s!="calibration":
                    masks["unseen_by_both"]=~np.isin(ref["patients"],old_exposed)
                if s in (PRIMARY,EXTENDED):
                    masks.update(clean=~ref["flagged"],flagged=ref["flagged"])
                elif s==REVIEW:
                    masks["direct_doctor_comparable"]=audit_comparable
                for mode in ("native","calibrated_f1","matched_extra_budget"):
                    pair={}
                    for variant in ("old","new"):
                        t=cut[variant][mode]
                        pred=ps[s+"_"+variant]>=t
                        pair[variant]=pred
                        for cohort,mask in masks.items():
                            if cohort in ("all","clean","flagged","direct_doctor_comparable") and variant=="old" and s!="calibration":
                                continue
                            metrics=grade(ref,pred,mask)
                            if mode=="native" and cohort=="all" and variant=="new":
                                training_run=info["splits"][s]["complete"]
                                assert (metrics["tp"],metrics["extra"],metrics["missed"])==(
                                    training_run["true_positives"],training_run["extra_orders"],training_run["missed_orders"])
                            rows.append({"split":s,"cohort":cohort,"model":arm,"training":variant,
                                         "cutoff_method":mode,"threshold":t,**metrics})
                        if variant=="new" and mode=="calibrated_f1" and s in (PRIMARY,EXTENDED):
                            yy=ref["y"][ref["complete"]];pp=pred[ref["complete"]]
                            for j,a in enumerate(actions):
                                categories.append({"split":s,"model":arm,"action":a,"reference":int(yy[:,j].sum()),
                                    "correct":int((yy[:,j]&pp[:,j]).sum()),"extra":int((~yy[:,j]&pp[:,j]).sum()),
                                    "missed":int((yy[:,j]&~pp[:,j]).sum())})
                    if s in (PRIMARY,EXTENDED) and mode=="calibrated_f1":
                        intervals.append({"split":s,"model":arm,**paired_delta(ref,pair["old"],pair["new"],masks["unseen_by_both"])})
                if s=="calibration" and arm=="decision":
                    ccut=cut["new"]["matched_extra_budget"]
                    counts=grade(ref,ps[s+"_new"]>=ccut,all_rows)
                    write_json(OUT/"decision_conservative.json",{"arm":arm,"threshold":ccut,"checkpoint_sha256":sha(mc/(arm+".pt")),
                               "calibration_extra_order_budget":budget,"calibration_extra_orders":counts["extra"],
                               "calibration_true_positives":counts["tp"],"calibration_complete_turns":counts["complete"],
                               "criterion":"Maximize true positives on a 0.001 cutoff grid under the original conservative decision model's extra-order count on mixed calibration."})
    csv_file(OUT/"comparison.csv",rows)
    csv_file(OUT/"paired_confidence_intervals.csv",intervals)
    csv_file(OUT/"validation_by_category.csv",categories)
    write_json(OUT/"calibrated_thresholds.json",{"calibration_extra_order_budget":budget,"models":calibrations})
    write_json(OUT/"label_audit.json",audit)
    return rows,intervals,audit


def report(rows,intervals,audit):
    lookup={(r["split"],r["cohort"],r["model"],r["training"],r["cutoff_method"]):r for r in rows}
    def row(s,arm,version="new",scope="all",mode="calibrated_f1"):
        return lookup[s,scope,arm,version,mode]
    def table(headers,data):
        return ["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |",
                *["| "+" | ".join(map(str,line))+" |" for line in data]]
    def f(v):
        return "—" if v is None else f"{v:.3f}"
    ci={(r["split"],r["model"]):r for r in intervals}
    choice=max(ARMS,key=lambda arm:row("calibration",arm)["micro_f1"])
    performance=[]
    for arm in ARMS:
        old=row(PRIMARY,arm,"old","unseen_by_both")
        new=row(PRIMARY,arm,scope="unseen_by_both")
        interval=ci[PRIMARY,arm]
        performance.append([DISPLAY[arm],f(old["micro_f1"]),f(new["micro_f1"]),f(interval["delta_f1"]),
            f(interval["lower_95"])+" to "+f(interval["upper_95"]),f(old["extras_per_turn"])+" / "+f(new["extras_per_turn"]),
            f(old["misses_per_turn"])+" / "+f(new["misses_per_turn"]),
            f(row(EXTENDED,arm,"old","unseen_by_both")["micro_f1"])+" / "+f(row(EXTENDED,arm,scope="unseen_by_both")["micro_f1"])])
    kept=row(PRIMARY,choice,scope="unseen_by_both")
    ext=row(EXTENDED,choice,scope="unseen_by_both")
    lines=["# Set-valued order prediction on held-out RL rollouts","",
        "The target is agreement with the doctor's immediate plan at the current state. Its clinical necessity has not been independently adjudicated. The selector was trained by supervised set prediction on 30,049 SFT and RL turns. The frozen SFT-only weights from the earlier run were evaluated on the same RL turns. [Data and target definitions](dataset.md)","",
        "## Effect of including RL trajectories","",
        f"The paired standard evaluation covers {kept['patients']} case reports and {kept['turns']:,} labeled turns. Of these, {ci[PRIMARY,choice]['complete_label_patients']} patients supply the {kept['complete']:,} complete sets used for micro-F1. The paired extended evaluation covers {ext['patients']} case reports and {ext['complete']:,} complete sets. Both policies' thresholds were selected by micro-F1 on the same separate mixed calibration set. The intervals use 2,000 paired resamples of whole case reports. Extra and missed orders count category differences against the complete reference. Old / new gives SFT-only followed by SFT + RL.","",
        *table(["Model","SFT-only F1","SFT + RL F1","Difference","95% interval","Extra orders/turn, old / new",
                "Missed orders/turn, old / new","Extended F1, old / new"],performance),"",
        "Five SFT fitting cases were also removed to protect the new held-out populations. The new builder masks some conflicts between explicit requests and previous orders. These changes and the RL trajectories contribute to this comparison. [All cohorts, thresholds and raw counts](comparison.csv) · [Paired intervals](paired_confidence_intervals.csv)","",
        "## All official standard validation cases","",
        "Both step-256 policy seeds cover all 192 official task variants across 120 held-out patients. There are 2,319 automatically labeled turns, with 1,367 complete and 952 partial. Precision, recall, exact set and multi-order coverage use complete rows. Partial recall counts confirmed positives alone. The extended validation contains a separate 311 cases and 5,996 labeled turns. This offline replay measures one-turn agreement under the original doctor's saved history. Measuring changes in downstream diagnosis requires new closed-loop episodes.","",
        *table(["Model","Precision","Recall","Micro-F1","Exact set","Multi-order sets with every member","Partial recall","Extended micro-F1"],
               [[DISPLAY[a],*[f(row(PRIMARY,a)[k]) for k in ("precision","recall","micro_f1","exact_set","multi_all_required","partial_positive_recall")],f(row(EXTENDED,a)["micro_f1"])] for a in ARMS]),"",
        f"{DISPLAY[choice]} had the highest micro-F1 on calibration ({f(row('calibration',choice)['micro_f1'])}). Its full standard validation predictions average {f(row(PRIMARY,choice)['mean_selected'])} selected categories per complete turn, against {f(row(PRIMARY,choice)['mean_reference'])} in the reference. [Per-category counts](validation_by_category.csv)","",
        "## Comparison under the same calibration extra-order budget","",
        "The conservative cutoff is selected from 0.001 through 1.000 in steps of 0.001. Among those cutoffs it recovers the most confirmed calibration orders while keeping extras at or below the count of the original conservative decision policy on mixed calibration. The measured validation extra-order rate can differ. Both columns below use patients unseen by either fit or calibration.","",
        *table(["Model","Extra/turn, old / new","Missed/turn, old / new","Precision, old / new","Recall, old / new","Exact set, old / new"],
            [[DISPLAY[a],*[f(row(PRIMARY,a,"old","unseen_by_both","matched_extra_budget")[k])+" / "+f(row(PRIMARY,a,"new","unseen_by_both","matched_extra_budget")[k]) for k in ("extras_per_turn","misses_per_turn","precision","recall","exact_set")]] for a in ARMS]),"",
        "The downloadable decision checkpoint accepts the conservative configuration as an optional operating point. [Decision checkpoint](models/decision.pt) · [Conservative cutoff](decision_conservative.json) · [All calibrated thresholds](calibrated_thresholds.json)","",
        "## Independent check of the target","",
        f"A blinded assistant review covered {audit['sampled']} standard validation patients. It used only pre-order text. The reviewer resolved an exact set on {audit['review_complete']} turns. Automatic labels existed on {audit['automatic_labels_present']} of all reviewed turns. Both the reviewer and builder marked {audit['both_complete']['complete']} complete, with exact agreement on {round(audit['both_complete']['exact_set']*audit['both_complete']['complete'])}. The rules missed {audit['both_complete']['missed']} explicit items and added {audit['both_complete']['extra']} across that subset. These are assistant interpretations of intent. [Reviewed sets and rationales](rl_intent_review.jsonl) · [Audit counts](label_audit.json)","",
        *table(["Model","Reviewed complete turns","Reviewed F1","Reviewed exact set","F1 on direct doctor comparison"],
          [[DISPLAY[a],row(REVIEW,a)["complete"],f(row(REVIEW,a)["micro_f1"]),f(row(REVIEW,a)["exact_set"]),f(row(REVIEW,a,scope="direct_doctor_comparable")["micro_f1"])] for a in ARMS]),"",
        f"The logged RL doctor reached F1 {f(audit['logged_doctor_on_unambiguous_menu']['micro_f1'])} on the {audit['logged_doctor_on_unambiguous_menu']['complete']} complete reviewed turns where every logged action could be projected unambiguously into today's menu. The review stratified by order type and is too small for a population-level clinical comparison.","",
        "## Reproducibility","",
        "The decision model trains a weighted word-feature encoder and a 103-output head. BiomedBERT, SmolLM2-360M and Qwen3-0.6B train a set head and try rank-8 attention adapters in the final two blocks. OpenJev Flash 9B uses its frozen text tower and a trained set head. All models use the same masked, category-group-balanced loss and count penalty. Checkpoint selection and threshold fitting use calibration only. [Model code](../../ICLR_Submission/Training/order_sets/experiment.py) · [Loss](../../ICLR_Submission/Training/order_sets/objective.py)","",
        "The score archives associate every prediction with its original rollout and turn ID. The source check reproduced all 41,337 supervised rows in the four splits from the original saved pre-order histories, reasoning and actions. [Source verification](provenance_verification.json) · [Evaluation code](../../ICLR_Submission/Training/order_sets/evaluate_sft_rl.py)"]
    receipts=[read(p) for p in OUT.glob("rental*.json")]
    if receipts and all(r.get("release_confirmed") for r in receipts):
        price=sum(r["estimated_compute_and_disk_usd"] for r in receipts)
        lines.extend(["",f"GPU rental release was verified. The estimated compute and disk charge was ${price:.2f}. The provider's final invoice can also include data transfer. [Rental receipt](rental.json)"])
    (OUT/"results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    report(*run())
