"""Calibrate a decision-model cutoff to a measured extra-order budget and test on fresh articles."""
import hashlib
import json
from pathlib import Path

import torch

from build import DEV_CASE, ICLR, TEST_DOCTOR, TEST_SIZE, Mapper, collect_episode, digest
from compare import DATA, OUT, ROOT, OrderAgent, from_sets, previous_orders, doctor_subset
from experiment import OrderSetAgent, dataset, evaluate, labelled, read_json, scores, sparse_vectorize, write_json


def probabilities(agent,rows):
    return scores(agent.model,sparse_vectorize(rows,agent.cfg["vocab"],agent.cfg["idf"]),agent.device)


def next_sample(mapper):
    frozen=set((ICLR/"split/test_pmcids.FROZEN.txt").read_text(encoding="utf-8-sig").split())
    ranked=sorted(frozen-{DEV_CASE},key=lambda p:digest("order-sets-frozen-v1|"+p))
    selected=set(ranked[TEST_SIZE:TEST_SIZE+128])
    assert not selected.intersection(read_json(DATA/"splits.json")["sampled_test_articles"])
    p=ICLR/f"Eval/runs/baselines_v2bank/{TEST_DOCTOR}/pass0/clean/trajectories.jsonl"
    rows=[]
    seen=set()
    with p.open(encoding="utf-8") as stream:
        for line in stream:
            e=json.loads(line)
            pmc=e["meta"]["pmcid"]
            if pmc in selected:
                assert pmc not in seen
                seen.add(pmc)
                if not e.get("corruption"):
                    rows.extend(r for r,_ in collect_episode(e,mapper) if "target" in r)
    assert seen==selected
    with (DATA/"additional_test.jsonl").open("w",encoding="utf-8",newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    return rows,sorted(seen)


def run():
    torch.set_num_threads(3)
    ck=OUT/"decision.pt"
    agent=OrderSetAgent(ck,"cpu")
    old=OrderAgent(ROOT/"analysis/order_agent_20261203/order_agent.pt")
    mapper=Mapper()
    groups=dataset(DATA)
    actions=agent.cfg["actions"]
    cal=groups["calibration"]
    logged=previous_orders(cal,old,mapper.old)
    old_cal=from_sets(cal,logged,actions)["complete"]
    pcal=probabilities(agent,cal)
    y,complete=labelled(cal,actions)
    yy=y[complete].bool()
    pp=pcal[complete]
    best=(-1,-len(yy)*len(actions),0.)
    for i in range(1,1001):
        t=i/1000
        pred=pp.ge(t)
        fp=int((pred&~yy).sum())
        if fp<=old_cal["extra_orders"]:
            best=max(best,(int((pred&yy).sum()),-fp,t))
    cut=best[-1]
    cfg={"arm":"decision","threshold":cut,"criterion":"Maximize calibration true positives subject to no more extra orders than the previous single-action policy; break ties toward fewer extras and then a higher cutoff.",
         "calibration_complete_turns":old_cal["n"],"calibration_extra_order_budget":old_cal["extra_orders"],
         "calibration_extra_orders":-best[1],"calibration_true_positives":best[0],
         "checkpoint_sha256":hashlib.sha256(ck.read_bytes()).hexdigest(),"train_sha256":agent.cfg["train_sha256"]}
    write_json(DATA/"decision_conservative.json",cfg)
    # Lock the cutoff before reading or deriving any turn of the additional test sample.
    fresh,pmcs=next_sample(mapper)
    comparable,_=doctor_subset(groups["intent_review"])
    data={"calibration":cal,"original_test":groups["test"],"intent_review":groups["intent_review"],
          "direct_doctor_subset":comparable,"additional_test":fresh}
    results={}
    for s,rows in data.items():
        p=pcal if s=="calibration" else probabilities(agent,rows)
        y,c=labelled(rows,actions)
        former=logged if s=="calibration" else previous_orders(rows,old,mapper.old)
        results[s]={"previous_single":from_sets(rows,former,actions),"decision_f1":evaluate(p,y,c,agent.cfg["threshold"],actions),
                    "decision_extra_budget":evaluate(p,y,c,cut,actions)}
    write_json(DATA/"operating_point_comparison.json",{"additional_frozen_sample":pmcs,
            "additional_articles_with_labels":len({r["pmcid"] for r in fresh}),"additional_turns":len(fresh),
            "policy":cfg,"results":results})


if __name__=="__main__":
    run()
