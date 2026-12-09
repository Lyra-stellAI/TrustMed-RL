"""Compare deployable, pre-action workup anchors on the three GiGPO runs."""
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit

from estimator import EPS, FLOOR, Production, boundaries, candidate_moments, clinical_reference, factor
from event_credit_replay import isolate_unknown, split_with_peers, tally_frame
from ordered_results_extract import OUT as ORDERS, PRIOR, ROOT
from workup_anchors import get_data, other_action, sign, v8_signature

OUT = ROOT / "analysis/gigpo_receipt_anchors_20261208"
STEMS = ["gigpo-1", "gigpo-2", "gigpo-3"]
ID = ["visit", "roll", "ordinal"]
CLASSES = ["laboratory", "pathology", "imaging", "physiologic", "physical examination"]
NAMES = ["v8", "receipt_only", "receipt_ops", "receipt_classes", "receipt_counts",
         "receipt_previous", "receipt_all", "receipt_adaptive", "counts_only", "classes_ops", "counts_ops",
         "shared_event_ops", "shared_event_classes", "shared_event_counts"]
BUNDLE = NAMES[2:8]
SHARED = BUNDLE + NAMES[11:]
RULE = ("Choose on development patients only, separately for whole-bundle and at-least-one-exact-event matching. "
        "Both families also require identical action opportunities. Among candidates with acquired-defining mismatch no higher than v8 "
        "on the same cohort, maximize the share of completed next orders with another rollout choosing different "
        "productive categories and local advantage direction agreeing with the independent clinical reference. "
        "Break exact ties by the declared candidate order. If none pass the mismatch condition, report this and "
        "give the lowest-mismatch candidate. Evaluate later visits to the last returned bundle separately.")
METRICS = {
    "peer": ("cross", "n"), "three_rollouts": ("three", "n"), "alt_material": ("alt_mat", "n"),
    "supported_reference": ("ref_n", "n"), "aligned_choice": ("alt_ref", "n"),
    "opposed_choice": ("alt_opp", "n"), "defining_mismatch": ("mismatch", "quality_n"),
    "comparable_peers": ("purity", "quality_n"), "order_peer": ("order_cross", "orders"),
    "order_choice": ("order_mat", "orders"), "order_aligned_choice": ("order_ref", "orders"),
    "order_opposed_choice": ("order_opp", "orders"), "order_ref_coverage": ("order_evaluable", "orders"),
    "order_aligned_if_three": ("order_ref_three", "orders"), "order_sign_agreement": ("order_ref", "order_signed"),
    "unbound": ("unknown", "n"), "single_rollout": ("one_roll", "n"),
}


def bundle_tokens(returns, f, stride_r, stride_t):
    """Identify every printed requisition/event pair in each unambiguous returned bundle."""
    rc = returns.visit.to_numpy(dtype=np.int64)*stride_r + returns["roll"].to_numpy()
    fc = f.visit.to_numpy(dtype=np.int64)*stride_r + f["roll"].to_numpy()
    target = np.searchsorted(fc*stride_t+f.turn.to_numpy(), rc*stride_t+returns.receipt_turn.to_numpy(), side="right")
    use = (target<len(f)) & (rc==fc[target.clip(max=len(f)-1)])
    s = returns.loc[use,["visit","roll","ordered_item","event_ids"]].assign(row=target[use])
    if not f.fresh.to_numpy()[s.row].all():
        raise ValueError("Public return linked to a step without a new report")
    s = s.explode("event_ids").dropna(subset="event_ids")
    s = s.drop_duplicates(["visit","roll","event_ids"], keep="first")
    s = s[~f.last_bad.to_numpy()[s.row]].copy()
    s["bundle"] = f["last"].to_numpy()[s.row]
    terms = pd.MultiIndex.from_frame(s[["ordered_item","event_ids"]])
    s["token"] = terms.factorize(sort=True)[0]
    expected = f.loc[f.fresh & ~f.last_bad,"last_n"]
    actual = s.groupby("row").token.nunique().reindex(expected.index,fill_value=0)
    np.testing.assert_array_equal(actual,expected)
    table = s[["bundle","token","ordered_item","event_ids"]].drop_duplicates()
    width = table.groupby("bundle").size()
    np.testing.assert_array_equal(width.reindex(f.loc[expected.index,"last"]),expected)
    return table


def observations(stem):
    f = get_data(stem, PRIOR/"features").drop(columns="written_mask")
    steps = pd.read_parquet(ORDERS/f"{stem}-steps.parquet")
    f = f.merge(steps, on=ID, how="left", validate="1:1")
    if len(f) != len(steps) or f.held.isna().any():
        raise ValueError("Could not align confirmed pre-action observations")
    orders = pd.read_parquet(ORDERS/f"{stem}-orders.parquet", columns=[*ID, "turn", "returned_categories"])
    f = f.merge(orders, on=[*ID,"turn"], how="left", validate="1:1").sort_values(ID, ignore_index=True)
    fresh = f.last_n > 0
    keys = [f.visit, f["roll"]]
    latest_pos = pd.Series(f.index, index=f.index).where(fresh).groupby(keys, sort=False).ffill().fillna(-1).astype(int)
    if not np.array_equal(latest_pos >= 0, f.held > 0):
        raise ValueError("Held result without a preceding receipt")
    last_pos = latest_pos.clip(lower=0)
    f["bundle"] = f["last"].to_numpy()[last_pos]
    f["bundle_bad"] = f.last_bad.to_numpy()[last_pos]
    earlier = f.loc[fresh, [*ID,"last","last_bad"]].copy()
    prev = earlier.groupby(["visit","roll"], sort=False)[["last","last_bad"]].shift()
    f["prev_bundle"], f["prev_bad"] = -1, False
    f.loc[fresh,"prev_bundle"] = prev["last"].fillna(-1).astype(int)
    f.loc[fresh,"prev_bad"] = prev["last_bad"].eq(True)
    for name in ("prev_bundle","prev_bad"):
        f[name] = f[name].to_numpy()[last_pos]
    f["fresh"] = fresh
    f["split"] = np.where(f.fold==0, "holdout", "development")
    f["order_choice"] = factor(f.returned_categories.fillna(""))
    f["completed"] = f.returned_categories.fillna("").ne("")

    # Count only public, substantive, newly delivered lines. The current turn's output
    # belongs to the next state, including when an older order is interpreted now.
    rec = pd.read_parquet(ORDERS/f"{stem}-receipts.parquet", columns=["visit","roll","receipt_turn","ordered_item","event_ids"])
    rec["kind"] = rec.ordered_item.str.split("/",n=1).str[0]
    counts = rec.groupby(["visit","roll","receipt_turn","kind"]).size().unstack(fill_value=0).reindex(columns=CLASSES)
    if counts.isna().any().any() or counts.sum().sum() != len(rec):
        raise ValueError("Unrecognized completed investigation class")
    counts = counts.groupby(level=["visit","roll"]).cumsum().reset_index()
    stride_t = max(int(counts.receipt_turn.max()), int(f.turn.max())) + 2
    stride_r = int(f["roll"].max()) + 1
    rc = counts.visit.to_numpy(dtype=np.int64)*stride_r + counts["roll"].to_numpy()
    fc = f.visit.to_numpy(dtype=np.int64)*stride_r + f["roll"].to_numpy()
    times = rc * stride_t + counts.receipt_turn.to_numpy()
    if not np.all(times[1:] > times[:-1]):
        raise ValueError("Receipt sequence is out of order")
    pos = np.searchsorted(times, fc*stride_t+f.turn.to_numpy(), side="left")-1
    valid = (pos>=0) & (rc[pos.clip(min=0)]==fc)
    values = np.zeros((len(f),len(CLASSES)),dtype=np.int32)
    values[valid] = counts[CLASSES].to_numpy()[pos[valid]]
    np.testing.assert_array_equal((values>0).astype(int) @ (1<<np.arange(5)), f.written_mask)
    f["class_counts"] = np.minimum(values,3) @ (4**np.arange(5))
    return f,bundle_tokens(rec,f,stride_r,stride_t)


def shared_result(f, opportunities, known, terms):
    states = pd.DataFrame({"op":opportunities,"bundle":f.bundle.to_numpy(),"roll":f["roll"].to_numpy()})
    held = states[known].drop_duplicates().merge(terms,on="bundle",validate="m:m")
    votes = held.drop_duplicates(["op","roll","token"]).groupby(["op","token"]).size().rename("votes")
    options = held[["op","bundle","token"]].drop_duplicates().join(votes,on=["op","token"])
    keep = options.sort_values(["op","bundle","votes","token"],ascending=[True,True,False,True]).drop_duplicates(["op","bundle"])
    chosen = states.merge(keep[["op","bundle","token"]],on=["op","bundle"],how="left",sort=False,validate="m:1")
    if chosen.loc[known,"token"].isna().any():
        raise ValueError("A proven report lacks a representative observed event")
    return chosen.token.fillna(-1).to_numpy(dtype=np.int64)


def candidates(f, terms):
    row_valid = np.ones(len(f),bool)
    known = ~f.bundle_bad.to_numpy()
    roll, visit = f["roll"].to_numpy(), f.visit.to_numpy()
    band = np.select([f.budget<=0,f.budget<=2],[0,1],default=2)
    receipt = factor(visit,f.bundle)
    ops = factor(visit,f.capabilities,f.pending,f.unread,band)
    base = factor(receipt,ops)
    full_known = ~f.bad_all.to_numpy() & known
    level = split_with_peers(base,f.written_mask,row_valid,known,roll)
    level = split_with_peers(level,f.class_counts,row_valid,known,roll)
    level = split_with_peers(level,f.all_events,full_known,known,roll)
    shared = factor(ops,shared_result(f,ops,known,terms))
    raw = {
        "v8": (factor(visit,v8_signature(f)),row_valid), "receipt_only": (receipt,known), "receipt_ops": (base,known),
        "receipt_classes": (factor(base,f.written_mask),known), "receipt_counts": (factor(base,f.class_counts),known),
        "receipt_previous": (factor(base,f.prev_bundle),known & ~f.prev_bad.to_numpy()),
        "receipt_all": (factor(base,f.all_events),full_known), "receipt_adaptive": (level,known),
        "counts_only": (factor(visit,f.class_counts,f.unread),row_valid),
        "classes_ops": (factor(ops,f.written_mask),row_valid), "counts_ops": (factor(ops,f.class_counts),row_valid),
        "shared_event_ops": (shared,known), "shared_event_classes": (factor(shared,f.written_mask),known),
        "shared_event_counts": (factor(shared,f.class_counts),known),
    }
    return {key:(isolate_unknown(ids,good),good) for key,(ids,good) in raw.items()}


@njit(cache=True)
def peer_quality(order, bounds, roll, rubric, defining, starts, ptr, pairs):
    # Each other rollout contributes one vote even if it repeated the same state.
    mismatch = np.zeros(len(roll))
    purity = np.zeros(len(roll))
    for low, high in zip(bounds[:-1],bounds[1:]):
        indices = order[low:high]
        counts = np.bincount(roll[indices],minlength=10)
        others = (counts>0).sum()-1
        if not others:
            continue
        for i in indices:
            if not rubric[i]:
                continue
            for j in indices:
                if roll[i] != roll[j]:
                    weight = 1.0 / (counts[roll[j]] * others)
                    mismatch[i] += weight * (defining[i] != defining[j])
                    purity[i] += weight * pairs[ptr[i]+j-starts[i]]
    return mismatch,purity


def evaluate(stem, stage, frame, bank, terms, audit):
    f = frame.reset_index(drop=True)
    rtg = f.rtg.to_numpy()[:,None].copy()
    results, starts, defining = clinical_reference(f,bank,rtg)
    support, center, scale, ptr, pairs = results
    ref = sign(((rtg-center)/scale)[:,0])
    ref_valid = (support>=2) & (ref!=0)
    roll = f["roll"].to_numpy()
    rubric = f.has_rubric.to_numpy()
    legal = f.legal.to_numpy()
    completed = f.completed.to_numpy()
    checkpoints = np.sort(f.checkpoint.unique())
    sample = f.checkpoint.isin(checkpoints[[0,len(checkpoints)//2,-1]]).to_numpy()
    trainer = Production(ROOT/"verl-agent",f[sample])
    ledger = []
    for key,(ids,known) in candidates(f,terms).items():
        order = np.argsort(ids,kind="stable")
        bounds = boundaries(ids[order])
        _,raw,_,_,nr,_,_ = candidate_moments(order,bounds,roll,rtg,starts,defining,ptr,pairs)
        raw = raw[:,0]
        error = float(np.max(abs(raw[sample]-trainer.step(ids[sample],rtg[sample,0]))))
        if not np.isfinite(error) or error>1e-5:
            raise ValueError(f"GiGPO step normalization check failed for {stem}/{stage}/{key}")
        audit["max_error"] = max(audit["max_error"],error)
        audit["checks"] += 1
        cross = known & (nr>=2)
        three = known & (nr>=3)
        local = sign(np.where(cross,raw,0.))
        material = local!=0
        alt = known & other_action(ids,roll,f.action.to_numpy(),legal,len(bounds)-1)
        order_alt = known & other_action(ids,roll,f.order_choice.to_numpy(),legal & completed,len(bounds)-1)
        if np.any(order_alt & (~completed | ~cross)):
            raise ValueError("Productive alternatives must come from another rollout's actual order")
        aligned = material & ref_valid & (ref==local)
        opposed = material & ref_valid & (ref==-local)
        mismatch,purity = peer_quality(order,bounds,roll,rubric,defining,starts,ptr,pairs)
        quality = cross & rubric
        stats = dict(n=np.ones(len(f)),unknown=~known,one_roll=known & ~cross,cross=cross,three=three,
                     ref_n=ref_valid,alt_mat=alt & material,alt_ref=alt & aligned,alt_opp=alt & opposed,
                     quality_n=quality,mismatch=np.where(quality,mismatch,0),purity=np.where(quality,purity,0),
                     orders=completed,order_cross=completed & cross,order_mat=order_alt & material,
                     order_evaluable=completed & ref_valid,order_ref=order_alt & aligned,order_opp=order_alt & opposed,
                     order_signed=order_alt & material & ref_valid,order_ref_three=order_alt & aligned & three)
        ledger.append(tally_frame(f[["case","split"]],stats,key).assign(stage=stage,stem=stem))
    return pd.concat(ledger,ignore_index=True)


def replay(stem):
    f,terms = observations(stem)
    bank = dict(np.load(PRIOR/"features"/f"{stem}-observations.npz"))
    audit = dict(n=len(f),before=int((f.held==0).sum()),fresh=int(f.fresh.sum()),
                 carried=int(((f.held>0)&~f.fresh).sum()),max_error=0.,checks=0)
    if audit["n"] != audit["before"]+audit["fresh"]+audit["carried"]:
        raise ValueError("Workup accounting mismatch")
    parts = [evaluate(stem,"fresh",f[f.fresh],bank,terms,audit),evaluate(stem,"carried",f[(f.held>0)&~f.fresh],bank,terms,audit)]
    pd.concat(parts,ignore_index=True).to_parquet(OUT/f"{stem}-patients.parquet",index=False)
    (OUT/f"{stem}-validation.json").write_text(json.dumps(audit,indent=2))
    print(stem,audit,flush=True)


def rates(cases, by):
    counts = sorted({x for pair in METRICS.values() for x in pair})
    group = cases.groupby(by,sort=False)
    vals = group[counts].sum()
    vals["patients"] = group.case.nunique()
    for k,(a,b) in METRICS.items():
        vals[k] = vals[a]/vals[b].replace(0,np.nan)
    return vals.reset_index()


def choose(dev, eligible):
    result = {}
    for stage,block in dev.groupby("stage"):
        part = block.set_index("key")
        accepted = [k for k in eligible if part.loc[k,"defining_mismatch"]<=part.loc["v8","defining_mismatch"]]
        if accepted:
            chosen = max(accepted,key=lambda k:part.loc[k,"order_aligned_choice"])
        else:
            chosen = min(eligible,key=lambda k:part.loc[k,"defining_mismatch"])
        result[stage] = dict(chosen=chosen,feasible=accepted)
    return result


def intervals(cases, comparisons):
    rng = np.random.default_rng(20261208)
    fields = ["peer","alt_material","order_choice","order_aligned_choice","defining_mismatch","order_opposed_choice"]
    reports = []
    for stage,block in cases.groupby("stage"):
        by_case = block.groupby(["case","key"])[sorted({c for k in fields for c in METRICS[k]})].sum()
        n = by_case.index.get_level_values("case").nunique()
        weights = rng.multinomial(n,np.full(n,1/n),size=2000).astype(float)
        sims = {c:weights @ by_case[c].unstack().reindex(columns=NAMES).to_numpy() for c in by_case.columns}
        point = by_case.groupby("key").sum().reindex(NAMES)
        for metric in fields:
            num,den=METRICS[metric]
            arr=sims[num]/sims[den]
            pt=point[num]/point[den]
            for pick,comp in comparisons[stage]:
                delta=100*(arr[:,NAMES.index(pick)]-arr[:,NAMES.index(comp)])
                low,high=np.quantile(delta,[.025,.975])
                reports.append(dict(stage=stage,key=pick,comparator=comp,metric=metric,patients=n,
                                    difference_pp=100*(pt[pick]-pt[comp]),low_pp=low,high_pp=high))
    pd.DataFrame(reports).to_csv(OUT/"heldout_intervals.csv",index=False)


def summarize():
    cases=pd.concat([pd.read_parquet(OUT/f"{stem}-patients.parquet") for stem in STEMS],ignore_index=True)
    dev=rates(cases[cases.split=="development"],["stage","key"])
    bundle=choose(dev,BUNDLE)
    shared=choose(dev,SHARED)
    groups=choose(dev,["v8","counts_only","classes_ops","counts_ops",*SHARED])
    choices=dict(rule=RULE,bundle=bundle,shared=shared,all_observations=groups)
    (OUT/"selection.json").write_text(json.dumps(choices,indent=2))
    full=rates(cases,["split","stage","key"])
    pooled=rates(cases,["stage","key"]).assign(split="all")
    pd.concat([full,pooled],ignore_index=True).to_csv(OUT/"anchor_metrics.csv",index=False)
    rates(cases,["split","stage","stem","key"]).to_csv(OUT/"by_seed.csv",index=False)
    comparisons={}
    for stage in shared:
        picks=list(dict.fromkeys([bundle[stage]["chosen"],shared[stage]["chosen"],groups[stage]["chosen"]]))
        comparators=list(dict.fromkeys(["v8","receipt_ops","receipt_all",*picks]))
        comparisons[stage]=[(p,c) for p in picks for c in comparators if p!=c]
    intervals(cases[cases.split=="holdout"],comparisons)
    # Match previously published estimates that used all first decisions after a receipt.
    earlier=pd.read_csv(ORDERS/"step_credit.csv")
    for split in ["development","holdout"]:
        for k,old_key in [("receipt_ops","same_return"),("receipt_all","same_return_and_history")]:
            now=full.query("split==@split and stage=='fresh' and key==@k").iloc[0]
            old=earlier.query("split==@split and source=='gigpo' and cohort=='first_decision_after_report' and key==@old_key").iloc[0]
            np.testing.assert_array_equal([now.n,now.cross,now.alt_mat],[old.n,old.cross,old.alt_mat])
    print(json.dumps(choices),flush=True)


def support_audit():
    hist, interpretations, examples = [], [], []
    audit_keys = ["v8","receipt_ops","receipt_classes","receipt_all","shared_event_classes","shared_event_counts"]
    for stem in STEMS:
        f,terms = observations(stem)
        f=f[f.fresh].reset_index(drop=True)
        roll=f["roll"].to_numpy()
        for key,(ids,known) in candidates(f,terms).items():
            if key not in audit_keys:
                continue
            table=pd.DataFrame({"group":ids,"roll":roll,"known":known,"split":f.split,
                                "ihc":f.last_ihc,"unclear_ihc":f.last_ihc_bad})
            valid=table[table.known]
            group=valid.groupby("group").agg(split=("split","first"),steps=("roll","size"),rollouts=("roll","nunique"),
                                              targets=("ihc","nunique"),unclear=("unclear_ihc","max"))
            counts=group.value_counts(["split","steps","rollouts"],sort=False).rename("groups").reset_index()
            counts["decisions"]=counts.groups*counts.steps
            hist.append(counts.assign(key=key,stem=stem))
            target=table[f.last_ihc_n>0].join(group[["rollouts","targets","unclear"]],on="group")
            peer=target.known & (target.rollouts>=2)
            consistent=peer & (target.targets==1) & target.unclear.eq(False)
            summary=target.assign(n=1,peer=peer,uniform_target=consistent).groupby("split")[["n","peer","uniform_target"]].sum()
            interpretations.append(summary.reset_index().assign(key=key,stem=stem))

        # Pick the first pair within this published case that shares one returned result
        # and chose different productive orders. Diagnosis and returns do not select the pair.
        q=f[f.case=="PMC4144218"].sort_values(["visit","roll","ordinal"]).reset_index(drop=True)
        if not len(q):
            continue
        sets=candidates(q,terms)
        ids,known=sets["shared_event_counts"]
        ops=factor(q.visit,q.capabilities,q.pending,q.unread,np.select([q.budget<=0,q.budget<=2],[0,1],default=2))
        rep=shared_result(q,ops,known,terms)
        labels=terms.drop_duplicates("token").set_index("token")
        bundles=terms.sort_values(["bundle","token"]).groupby("bundle").event_ids.agg(lambda x:",".join(x)).to_dict()
        actions=q.assign(group=ids,chosen=rep)[q.completed & q.legal & known]
        chosen_pair=None
        for _,g in actions.groupby("group",sort=False):
            for i,a in g.iterrows():
                other=g[(g["roll"]!=a["roll"]) & (g.returned_categories!=a.returned_categories)]
                if len(other):
                    differing=other[other.bundle!=a.bundle]
                    if len(differing):
                        chosen_pair=[i,differing.index[0]]
                        break
                    if chosen_pair is None:
                        chosen_pair=[i,other.index[0]]
            if chosen_pair and q.loc[chosen_pair,"bundle"].nunique()>1:
                break
        if chosen_pair:
            raw=pd.read_csv(PRIOR/"observation_anchor_example.csv").query("stem==@stem").rename(columns={"rollout":"roll"})
            e=actions.loc[chosen_pair].copy()
            e["representative_event"]=e.chosen.map(labels.event_ids)
            e["representative_category"]=e.chosen.map(labels.ordered_item)
            e["latest_result_ids"]=e.bundle.map(bundles)
            group=q.loc[ids==e.group.iloc[0]]
            e["group_decisions"]=len(group)
            e["group_rollouts"]=group["roll"].nunique()
            e["group_mean_return"]=group.rtg.mean()
            e["step_advantage"]=(e.rtg-group.rtg.mean())/(max(FLOOR,group.rtg.std(ddof=1))+EPS)
            for j,name in enumerate(CLASSES):
                e[name]=(e.class_counts//(4**j))%4
            keep=["visit","roll","turn","case","representative_event","representative_category","latest_result_ids",
                  *CLASSES,"pending","unread","budget","capabilities","returned_categories","group_decisions","group_rollouts",
                  "rtg","group_mean_return","step_advantage"]
            e=e[keep].merge(raw[["visit","roll","turn","request"]],on=["visit","roll","turn"],validate="1:1")
            examples.append(e.assign(stem=stem))
    h=pd.concat(hist,ignore_index=True).groupby(["key","split","steps","rollouts"],as_index=False)[["groups","decisions"]].sum()
    h.to_csv(OUT/"fresh_group_sizes.csv",index=False)
    t=pd.concat(interpretations,ignore_index=True).groupby(["key","split"],as_index=False)[["n","peer","uniform_target"]].sum()
    t["uniform_per_peer"]=t.uniform_target/t.peer
    t.to_csv(OUT/"ihc_identity_audit.csv",index=False)
    if examples:
        pd.concat(examples,ignore_index=True).to_csv(OUT/"worked_example.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stems",nargs="+",default=STEMS)
    parser.add_argument("--summarize-only",action="store_true")
    parser.add_argument("--audit-only",action="store_true")
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if not args.summarize_only and not args.audit_only:
        for stem in args.stems:
            replay(stem)
    if args.summarize_only or (args.stems==STEMS and not args.audit_only):
        summarize()
    if args.audit_only or (args.stems==STEMS and not args.summarize_only):
        support_audit()
