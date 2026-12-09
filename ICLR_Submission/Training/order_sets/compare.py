"""Reproduce comparisons against the previous policy and the original doctor."""
import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch

from experiment import OrderSetAgent, dataset, evaluate, labelled, read_json, write_json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DATA=ROOT/"analysis/order_sets_20261203"
OUT=DATA/"models"
sys.path.insert(0,str(HERE.parent/"order_agent"))
from order_agent import OrderAgent
from train import Menu


def from_sets(rows,orders,actions):
    ix={a:i for i,a in enumerate(actions)}
    p=torch.zeros((len(rows),len(actions)))
    for i,r in enumerate(rows):
        p[i,[ix[a] for a in orders[(r["pmcid"],r["turn"])]]]=1
    return evaluate(p,*labelled(rows,actions),.5,actions)


def previous_orders(rows,agent,menu):
    orders={}
    for r in rows:
        history=[]
        for step in r["prior_workup"]:
            req=step["orders"]
            if req:
                v=req[0].split(": ",1)[0]
                history.append(menu.release({"verb":v,"payload":[x.split(": ",1)[1] for x in req],
                                             "observation":step["result"]}))
            else:
                history.append({"result":step["result"]})
        a=agent.choose({"history":r["history"],"workup":history,"reasoning":r["reasoning"]},category_only=True)
        orders[(r["pmcid"],r["turn"])]=[("Physical examination/" if a["verb"]=="physical_examination" else "")+x
                                        for x in a["payload"]]
    return orders


def old_policy(groups,actions):
    agent=OrderAgent(ROOT/"analysis/order_agent_20261203/order_agent.pt")
    menu=Menu()
    results={s:from_sets(groups[s],previous_orders(groups[s],agent,menu),actions) for s in ("test","intent_review")}
    write_json(OUT/"previous_single_action_metrics.json",{"splits":results})


def doctor_subset(rows):
    # These old category names have a direct current equivalent in this audit.
    # Split/overlapping buckets cannot establish what specific order was selected.
    exact={"Physiologic/Echocardiography":"Imaging/Echocardiography",
           "Pathology/Surgical Pathology":"Pathology/Surgical pathology",
           "Pathology/Cytopathology":"Pathology/Cytopathology",
           "Pathology/Special Stains and Histochemistry":"Pathology/Special stains"}
    ledger={(x["pmcid"],x["turn"]):x for x in read_json(DATA/"audit_logged_actions.json")}
    kept,orders=[],{}
    for r in rows:
        if not r["complete"]:
            continue
        key=r["pmcid"],r["turn"]
        d=ledger[key]
        if d["verb"]=="order_tests":
            if not all(x in exact for x in d["payload"]):
                continue
            o=[exact[x] for x in d["payload"]]
        elif d["verb"]=="physical_examination":
            o=["Physical examination/"+x for x in d["payload"]]
        else:
            o=[]
        kept.append(r)
        orders[key]=o
    return kept,orders


def pred_file(p):
    with p.open(encoding="utf-8") as f:
        return {(r["pmcid"],r["turn"]):r["orders"] for r in map(json.loads,f)}


def development_replay():
    # These are 20 runs of ONE development case, outside the frozen test sample.
    prior=read_json(ROOT/"analysis/order_agent_20261203/first_order_replay.json")
    exp=ROOT/"ICLR_Submission/Eval/runs/staged_hospital_1023/cat_workup_20261202/sessions"
    agent=OrderSetAgent(OUT/"decision.pt","cpu")
    cutoff=DATA/"decision_conservative.json"
    conservative=OrderSetAgent(OUT/"decision.pt","cpu",cutoff) if cutoff.exists() else None
    rows=[]
    for old in prior["rows"]:
        with (exp/old["session"]/"trajectories.jsonl").open(encoding="utf-8") as f:
            e=json.loads(next(f))
        history=[e["opening"]["answer"]]
        workup=[]
        for t in e["turns"]:
            if t["turn"]==old["turn"]:
                state={"history":"\n".join(history),"prior_workup":workup,"reasoning":t["think"]}
                pred=agent.choose(state)
                rows.append({"session":old["session"],"turn":t["turn"],"mentioned":old["rhythm_mentioned_in_closing_reasoning"],
                             "doctor":old["doctor"],"decision":pred})
                if conservative:
                    rows[-1]["conservative"]=conservative.choose(state)
                break
            if t["verb"]=="ask":
                history.extend((t["payload"],(t.get("patient") or {}).get("answer","")))
            elif t.get("observation"):
                req=[t["verb"]+": "+a for a in t["payload"]] if t["verb"] in {"order_tests","physical_examination"} else []
                workup.append({"orders":req,"result":t["observation"]})
    focused=[r for r in rows if r["mentioned"]]
    cat="Physiologic/Cardiac rhythm testing"
    write_json(DATA/"development_ecg_replay.json",{"pmcid":prior["patients"][0],"runs":len(rows),"mentioned":len(focused),
        "doctor_selected":sum(cat in r["doctor"] for r in focused),
        "decision_selected":sum(cat in r["decision"]["test_categories"] for r in focused),
        "conservative_selected":sum(cat in r["conservative"]["test_categories"] for r in focused) if conservative else None,
        "mean_doctor_count":sum(len(r["doctor"]) for r in focused)/len(focused),
        "mean_conservative_count":sum(sum(map(len,r["conservative"].values())) for r in focused)/len(focused) if conservative else None,
        "mean_decision_count":sum(sum(len(x) for x in r["decision"].values()) for r in focused)/len(focused),"rows":rows})


DISPLAY={"previous_single_action":"Earlier single-action policy","decision":"CPU decision model","bert":"BiomedBERT",
         "smollm":"SmolLM2-360M","qwen":"Qwen3-0.6B","openjev":"OpenJev Flash 9B","logged_doctor":"Original doctor"}


def report(models,direct):
    lines=["# Diagnostic order set comparison","",
           "Each prediction covers a single turn and can select any of the 82 test categories and 21 exam systems. The reference is a set of categories to order at that turn.","",
           "## Frozen test","",
           "The fixed sample covered 256 frozen articles. Of these, 242 supplied 1,860 usable turns. The table uses the 1,230 complete references. The remaining 630 support recall of confirmed positives only. All thresholds in this table were selected on the separate calibration split.","",
           "| Model | Item precision | Item recall | Item F1 | Exact set | Required bundle recovered¹ | Extras/turn | Misses/turn |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name,m in models.items():
        x=m["splits"]["test"]["complete"]
        lines.append(f"| {DISPLAY[name]} | {x['micro_precision']:.3f} | {x['micro_recall']:.3f} | {x['micro_f1']:.3f} | {x['exact_set']:.3f} | {x['multi_all_required_recall']:.3f} | {x['extras_per_turn']:.3f} | {x['misses_per_turn']:.3f} |")
    lines.extend(["","¹ On the 459 multi-action complete turns, every required member must be present. Exact set additionally requires zero extras.","",
                  "## Blinded intent review","",
                  "The assistant annotated 28 separate articles from their pre-action state, without the logged choice or any model prediction. Nineteen targets were fully specified. These judgments assess agreement with the doctor's stated plan. Clinical necessity has no independent clinician reference.","",
                  "| Model | Item F1 | Exact set | Extras/turn | Misses/turn |","|---|---:|---:|---:|---:|"])
    for name,m in models.items():
        x=m["splits"]["intent_review"]["complete"]
        lines.append(f"| {DISPLAY[name]} | {x['micro_f1']:.3f} | {x['exact_set']:.3f} | {x['extras_per_turn']:.3f} | {x['misses_per_turn']:.3f} |")
    lines.extend(["","The historical doctor and all set agents can be compared directly on 14 of the 19 fully reviewed turns. This subset includes cases with unambiguous category mappings and emphasizes exams and handbacks.","",
                  "| Model | Exact sets out of 14 | Extras/turn | Misses/turn |","|---|---:|---:|---:|"])
    for name,x in direct.items():
        lines.append(f"| {DISPLAY[name]} | {round(x['exact_set']*x['n'])} | {x['extras_per_turn']:.3f} | {x['misses_per_turn']:.3f} |")
    extra=DATA/"operating_point_comparison.json"
    if extra.exists():
        o=read_json(extra)
        lines.extend(["","## Additional frozen sample for the CPU operating point","",
                      "The extra-order budget uses the earlier policy's measured calibration extras. Its cutoff was fixed before opening the next 128 articles in the frozen sampling order. Of these, 122 yielded 938 usable turns with 614 complete references.","",
                      "| Policy | Threshold | Item F1 | Exact set | Extras/turn | Misses/turn |","|---|---:|---:|---:|---:|---:|"])
        for key,title,t in (("previous_single","Earlier single-action policy","original"),("decision_f1","CPU decision model","0.710"),
                            ("decision_extra_budget","CPU decision model, lower order count",f"{o['policy']['threshold']:.3f}")):
            x=o["results"]["additional_test"][key]["complete"]
            lines.append(f"| {title} | {t} | {x['micro_f1']:.3f} | {x['exact_set']:.3f} | {x['extras_per_turn']:.3f} | {x['misses_per_turn']:.3f} |")
    replay=DATA/"development_ecg_replay.json"
    if replay.exists():
        r=read_json(replay)
        lines.extend(["","## Repeated development case","",
                      f"On {r['pmcid']}, 19 of 20 original-prompt runs mentioned ECG near the end of the first test decision. The doctor selected cardiac rhythm testing in {r['doctor_selected']}/19. The CPU set model selected it in {r['decision_selected']}/19 and averaged {r['mean_decision_count']:.2f} total actions versus the doctor's {r['mean_doctor_count']:.2f}."])
        if r.get("conservative_selected") is not None:
            lines.append(f"The more conservative cutoff selected rhythm testing in {r['conservative_selected']}/19, averaging {r['mean_conservative_count']:.2f} actions. All 20 trajectories share one patient.")
    lines.extend(["","## How to read the results","",
                  "The automatic references come mainly from simulated plans and historical orders. Unresolved requests are masked or excluded. Exact and extra-order rates on the automatic references measure agreement with those labels. The smaller intent review checks for errors that this construction can hide. A single named test category can cover several distinct tests, and the training set contains positive examples for 69 of the 103 menu actions.",""])
    (DATA/"results.md").write_text("\n".join(lines),encoding="utf-8")


def summarize():
    actions=read_json(DATA/"actions.json")
    groups=dataset(DATA)
    metrics={}
    all_metrics={}
    rows,logged=doctor_subset(groups["intent_review"])
    metrics["logged_doctor"]=from_sets(rows,logged,actions)["complete"]
    for name in ("previous_single_action","decision","bert","smollm","qwen","openjev"):
        p=OUT/(name+"_metrics.json")
        if not p.exists():
            continue
        d=read_json(p)
        if name=="openjev" and not d.get("verified_text_tensors"):
            continue
        all_metrics[name]=d
        predictions=OUT/(name+"_intent_review.jsonl")
        if predictions.exists():
            metrics[name]=from_sets(rows,pred_file(predictions),actions)["complete"]
    write_json(DATA/"direct_doctor_comparison.json",{"fully_mappable_reviewed_turns":[[r["pmcid"],r["turn"]] for r in rows],
        "rationale":"Complete intent labels with directly comparable logged categories. This subset emphasizes exams and handbacks.",
        "results":metrics})
    supports=read_json(DATA/"summary.json")["positive_support_by_action"]
    with (DATA/"action_coverage.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["action","train_positive_turns","calibration_positive_turns","validation_positive_turns","test_positive_turns"])
        writer.writerows([[a,*[supports[s].get(a,0) for s in ("train","calibration","validation","test")]] for a in actions])
    columns=["model","split","n","micro_precision","micro_recall","micro_f1","macro_f1_supported","exact_set",
             "reference_per_turn","predicted_per_turn","extras_per_turn","misses_per_turn","multi_rows","multi_all_required_recall",
             "multi_exact_set","correct_empty_set","partial_rows","partial_positive_recall"]
    with (DATA/"comparison.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction="ignore")
        writer.writeheader()
        for name,model in all_metrics.items():
            for s,result in model["splits"].items():
                writer.writerow(dict(model=name,split=s,**result["complete"],partial_rows=result["partial_rows"],
                                     partial_positive_recall=result["partial_positive_recall"]))
    # Preserve per-action support and errors. Unknown labels never enter false-positive counts.
    with (DATA/"test_by_action.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["model","action","support_complete_rows","true_positive","extra","missed"])
        for name in all_metrics:
            p=OUT/(name+"_test.jsonl")
            if not p.exists():
                continue
            predictions=pred_file(p)
            tp,fp,fn=Counter(),Counter(),Counter()
            for r in groups["test"]:
                if r["complete"]:
                    ref=set(r["target"])
                    pred=set(predictions[(r["pmcid"],r["turn"])])
                    tp.update(pred&ref)
                    fp.update(pred-ref)
                    fn.update(ref-pred)
            writer.writerows([[name,a,tp[a]+fn[a],tp[a],fp[a],fn[a]] for a in actions])
    report(all_metrics,metrics)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous",action="store_true")
    parser.add_argument("--development-replay",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.previous:
        old_policy(dataset(DATA),read_json(DATA/"actions.json"))
    if args.development_replay:
        development_replay()
    summarize()
