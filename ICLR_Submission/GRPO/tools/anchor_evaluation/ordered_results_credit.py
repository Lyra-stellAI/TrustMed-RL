"""Re-form anchor groups and re-score only orders with a confirmed returned result."""
import argparse
import json

import numpy as np
import pandas as pd

from estimator import EPS, FLOOR, Production, factor
from event_credit_replay import candidates, distinct_rollouts, isolate_unknown
from ordered_results_extract import EVENT_RUN, IHC, OUT, PRIOR, ROOT, SEEDS
from workup_anchors import get_data, other_action

ID = ["visit","roll","ordinal"]
COUNT = ["n","unknown","one_step","one_roll","cross","exact","material","alt","alt_mat","pos","neg","zero"]


def options(frame, mode):
    if mode == "orders":
        variants = candidates(frame)
        return {k: (variants[k][0],variants[k][1]) for k in ("v8","all_events","event_supported")}
    focus = mode == "ihc"
    valid = ~(frame.last_ihc_bad if focus else frame.last_bad).to_numpy()
    recent = frame.last_ihc if focus else frame["last"]
    band = np.select([frame.budget <= 0,frame.budget <= 2],[0,1],default=2)
    operational = factor(frame.visit,frame.capabilities,frame.pending,frame.unread,band)
    exact_recent = factor(operational, recent)
    exact_all = factor(exact_recent,frame.all_events)
    valid_all = valid & ~frame.bad_all.to_numpy()
    return {"same_return": (isolate_unknown(exact_recent,valid),valid),
            "same_return_and_history": (isolate_unknown(exact_all,valid_all),valid_all)}


def score(stem, frame, cohort, mode, order_choices, packed):
    frame = frame.reset_index(drop=True)
    splits = np.where(frame.fold == 0,"holdout","development")
    roll = frame["roll"].to_numpy()
    action = factor(frame.returned_categories) if order_choices else frame.action.to_numpy()
    checkpoints = frame.checkpoint.unique()
    check = frame.checkpoint.isin(checkpoints[[0,len(checkpoints)//2,-1]]).to_numpy()
    trainer = Production(ROOT/"verl-agent", frame[check])
    rtg = frame.rtg.to_numpy()
    good_all = np.ones(len(frame),bool)
    for key,(ids,known) in options(frame,mode).items():
        ng = int(ids.max())+1
        size = np.bincount(ids,minlength=ng)
        nr = distinct_rollouts(ids,roll,good_all)
        mean = np.bincount(ids,weights=rtg,minlength=ng)/size
        diff = rtg-mean[ids]
        sd = np.sqrt(np.bincount(ids,weights=diff**2,minlength=ng)/np.maximum(1,size-1))
        raw = diff/(np.maximum(FLOOR,sd[ids])+EPS)
        error = float(np.max(np.abs(raw[check]-trainer.step(ids[check],rtg[check]))))
        if error > 1e-5 or not np.isfinite(error):
            raise ValueError(f"Trainer and offline advantage disagree on {stem}/{cohort}/{key}: {error}")
        cross = known & (nr[ids]>=2)
        adv = np.where(cross,raw,0.)
        mt = abs(adv)>.05
        alt = other_action(ids,roll,action,frame.legal.to_numpy(),ng) & known
        full = frame.all_events.to_numpy()
        mins = np.full(ng,full.max()+1,dtype=full.dtype)
        maxs = np.full(ng,-1,dtype=full.dtype)
        np.minimum.at(mins,ids,full)
        np.maximum.at(maxs,ids,full)
        unknown_history = np.bincount(ids,weights=frame.bad_all.to_numpy(),minlength=ng)>0
        exact = cross & ((mins==maxs) & ~unknown_history)[ids]
        cols = dict(n=1,unknown=~known,one_step=known & (size[ids]==1),one_roll=known & (nr[ids]==1),cross=cross,
                    exact=exact,material=mt,alt=alt,alt_mat=alt & mt,pos=adv>1e-6,neg=adv< -1e-6,zero=abs(adv)<=1e-6)
        t = pd.DataFrame(cols).assign(split=splits)
        metadata = dict(stem=stem,cohort=cohort,key=key)
        packed["credit"].append(t.groupby("split",as_index=False)[COUNT].sum().assign(**metadata))
        idx = np.unique(ids,return_index=True)[1]
        h = pd.DataFrame(dict(steps=size,rollouts=nr,known=known[idx],split=splits[idx]))
        freq = h[h.known].value_counts(["split","steps","rollouts"],sort=False).rename("groups").reset_index()
        freq["decisions"] = freq.steps*freq.groups
        assert freq.decisions.sum()==known.sum() and (cross|~mt).all() and (nr<=9).all()
        packed["sizes"].append(freq.assign(**metadata))
        packed["errors"].append(dict(**metadata,maximum_abs_error=error))
        if stem=="gigpo-1":
            s = (frame.visit==1086) & frame["roll"].isin([5,8])
            ex = frame.loc[s,["visit","roll","turn","verb","held","last_n","last_ihc_n","rtg","dx_label",
                              "returned_categories","direct","delayed","ihc_returned"]].copy()
            if len(ex):
                ex["group"],ex["group_steps"],ex["group_rollouts"] = ids[s],size[ids[s]],nr[ids[s]]
                ex["group_mean"],ex["advantage"],ex["different_choice"] = mean[ids[s]],adv[s],alt[s]
                packed["example"].append(ex.assign(**metadata))


def run(stem):
    orders = pd.read_parquet(OUT/f"{stem}-orders.parquet")
    receipts = pd.read_parquet(OUT/f"{stem}-receipts.parquet")
    steps = pd.read_parquet(OUT/f"{stem}-steps.parquet")
    verbs = pd.read_parquet(EVENT_RUN/f"{stem}-events.parquet",columns=[*ID,"turn","verb"])
    f = get_data(stem,PRIOR/"features").drop(columns="written_mask")
    f = f.merge(steps,on=ID,how="left",validate="1:1").merge(verbs,on=[*ID,"turn"],how="left",validate="1:1")
    f = f.merge(orders,on=[*ID,"turn","verb"],how="left",validate="1:1")
    assert len(f)==len(steps) and f.verb.notna().all() and f["items"].notna().sum()==len(orders)
    matched = f.returned_items.fillna(0)>0
    if (orders.direct+orders.delayed).sum()!=len(receipts) or not (orders.returned_items<=orders["items"]).all():
        raise ValueError("Order-receipt ledger mismatch")
    pairs = receipts.drop_duplicates([*ID,"ordered_item"])
    assert len(pairs)==orders.returned_items.sum() and (receipts.receipt_turn>=receipts.order_turn).all()
    assert np.array_equal(matched.to_numpy(),(f.direct.fillna(0)+f.delayed.fillna(0)>0).to_numpy())

    episodes = pd.read_parquet(PRIOR/"features"/f"{stem}-episodes.parquet",columns=["visit","roll","case","task","outcome",
                                   "diagnosis_score","decisions","order_actions","test_items","exam_items"])
    u = orders.assign(completed=orders.returned_items>0, direct_order=orders.direct>0,
                      delayed_only=(orders.direct==0)&(orders.delayed>0),any_delayed=orders.delayed>0,
                      both_test_exam=(orders.returned_exams>0)&(orders.returned_items>orders.returned_exams),
                      completed_test=orders.returned_items>orders.returned_exams, completed_exam=orders.returned_exams>0,
                      returned_tests=orders.returned_items-orders.returned_exams,
                      image_only=(orders.images>0)&(orders.returned_items==0), empty=(orders.images==0)&(orders.returned_items==0),
                      partial=(orders.returned_items>0)&(orders.returned_items<orders["items"]),
                      full=orders.returned_items==orders["items"])
    sums = ["completed","direct_order","delayed_only","any_delayed","completed_test","completed_exam","both_test_exam",
            "returned_items","returned_tests","returned_exams","image_only","empty","partial","full",
            "ihc_requested","ihc_returned","direct","delayed"]
    totals = u.groupby(["visit","roll"],as_index=False)[sums].sum()
    ep = episodes.merge(totals,on=["visit","roll"],how="left",validate="1:1")
    ep[sums]=ep[sums].fillna(0).astype(int)
    assert np.array_equal(ep.order_actions,ep.completed+ep["empty"]+ep.image_only)
    ep.to_parquet(OUT/f"{stem}-flow.parquet",index=False)
    packed = {k:[] for k in ["credit","sizes","example","errors"]}
    score(stem,f[matched],"completed_order","orders",True,packed)
    after = f.last_n>0
    score(stem,f[after],"first_decision_after_report","recent",False,packed)
    score(stem,f[after & matched],"next_completed_order_after_report","recent",True,packed)
    score(stem,f[f.last_ihc_n>0],"first_decision_after_ihc_report","ihc",False,packed)
    for part in ["credit","sizes","example"]:
        if packed[part]:
            pd.concat(packed[part],ignore_index=True).to_parquet(OUT/f"{stem}-{part}.parquet",index=False)
    (OUT/f"{stem}-checks.json").write_text(json.dumps(packed["errors"],indent=2))
    if stem=="gigpo-1":
        receipts[receipts.visit.eq(1086)&receipts["roll"].isin([5,8])].to_csv(OUT/"example_order_receipts.csv",index=False)
    print(stem,"completed orders",int(matched.sum()),"first decisions after reports",int(after.sum()),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems",nargs="+",default=SEEDS)
    args=parser.parse_args()
    for selected in args.stems:
        run(selected)
