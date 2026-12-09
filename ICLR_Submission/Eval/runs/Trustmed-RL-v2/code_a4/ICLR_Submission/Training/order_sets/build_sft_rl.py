"""Build patient-disjoint SFT + GiGPO workup sets with original policy rollout provenance."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from build import ACQUIRE, CONDITIONAL, DISQUALIFY, ICLR, RATIONALE, Mapper, collect_episode, digest, normalized, write_json

ROOT = ICLR.parent
OLD = ROOT / "analysis/order_sets_20261203"
OUT = ROOT / "analysis/order_sets_sft_rl_20261203"
PACK = ICLR / "GRPO/data"
RUNS = ROOT / "runs/hf_telemetry_v7_seed1_seed2"
SEEDS = {1: RUNS/"hf_seed1_v7_8B", 2: RUNS/"gigpo-seed2-v7"}
SPLITS = ("train", "calibration", "rl_validation", "rl_validation_extended")
FINAL_STEP = 256
ORDER_REQUEST = re.compile(r"(?:\b(?:is to|will|should|next action[: ]+|therefore)\s+|^)(?:order|obtain|request)\s+",re.I)


class NamedRequests:
    def __init__(self,mapper):
        self.mapper=mapper
        names=sorted(mapper.pool,key=len,reverse=True)
        self.bucket=re.compile(r"(?<!\w)(?:"+"|".join(re.escape(name) for name in names)+r")(?!\w)",re.I)

    def apply(self,row,verb,payload):
        if verb!="order_tests":
            return
        logged={s.casefold() for s in payload}
        previous={x.split(": ",1)[1].casefold() for s in row["prior_workup"] for x in s["orders"] if x.startswith("order_tests: ")}
        for clause in reversed(re.split(r"[.!?;\n]+",row["reasoning"][-1900:])):
            m=ORDER_REQUEST.search(clause.strip())
            if not m:
                continue
            clause=clause.strip()
            scope=RATIONALE.split(clause[m.end():],maxsplit=1)[0]
            if DISQUALIFY.search(clause[:m.end()]) or CONDITIONAL.search(clause[:m.start()]):
                continue
            matches=list(self.bucket.finditer(scope))
            if not matches:
                continue
            if CONDITIONAL.search(scope) or re.search(r"\bor\b",scope,re.I):
                return
            positive=set(row.get("target",[]))
            unknown=list(row.get("unresolved",[]))
            changed=False
            for i,match in enumerate(matches):
                name=match[0].casefold()
                if name in logged:
                    continue
                context=scope[match.end():matches[i+1].start() if i+1<len(matches) else len(scope)]
                pool=self.mapper.pool[name]
                candidates=pool if len(pool)==1 else {a for a in pool if self.mapper.matchers[a].search(normalized(context))}
                if candidates and candidates<=positive:
                    continue
                if name in previous or not candidates:
                    unknown.append("Explicit unlogged request: "+match[0])
                else:
                    positive.update(candidates)
                changed=True
            if changed and positive:
                row.update(target=sorted(positive),complete=bool(row.get("complete") and not unknown),
                           unresolved=sorted(set(unknown)),source="explicit_plan_and_order_disagreement")
            return


def lines(path):
    with path.open("rb") as f:
        for n, data in enumerate(f, 1):
            yield n, json.loads(data)


def records(path):
    with path.open("rb") as f:
        n = 0
        while True:
            offset = f.tell()
            data = f.readline()
            if not data:
                break
            n += 1
            yield n, offset, json.loads(data)


def taskset(name):
    return {(r["pmcid"], r["task_kind"]) for _, r in lines(PACK/(name+".jsonl"))}


def write_rows(path, rows):
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",",":"))+"\n")
    tmp.replace(path)


def freeze_review():
    packet=json.loads((OUT/"audit_inputs.json").read_bytes())
    annotation_file=Path(__file__).with_name("rl_intent_review.tsv")
    with annotation_file.open(encoding="utf-8",newline="") as f:
        annotations={r["row_id"]:r for r in csv.DictReader(f,delimiter="\t")}
    assert set(annotations)=={r["row_id"] for r in packet}
    menu=set(json.loads((OUT/"actions.json").read_bytes()))
    for row in packet:
        label=annotations[row["row_id"]]
        target=sorted(label["targets"].split("|") if label["targets"] else [])
        assert set(target)<=menu and len(target)==len(set(target))
        row.update(target=target,complete=bool(int(label["complete"])),source="blinded_assistant_plan_review",
                   annotation_reason=label["rationale"])
        assert row["complete"] or target
    write_rows(OUT/"rl_intent_review.jsonl",packet)
    config=json.loads((OUT/"experiment_splits.json").read_bytes())
    config["files"]["rl_intent_review"]="rl_intent_review.jsonl"
    if "rl_intent_review" not in config["evaluation"]:
        config["evaluation"].append("rl_intent_review")
    write_json(OUT/"experiment_splits.json",config)


def state_hash(r):
    parts = [r["reasoning"], r["history"], r["prior_workup"]]
    data = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",",":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def eligible_action(t):
    return (t.get("phase")=="workup" and bool(t.get("think")) and not t.get("fallback") and
            (t["verb"] in ACQUIRE|{"consult_specialist"} or
             (t["verb"] in {"final_diagnosis","defer_to_human"} and t.get("remaining",0)>0)))


def origins(path, n, e, seed):
    m=e["meta"]
    extended = path.parents[1].name == f"global_step_{FINAL_STEP}"
    return {"kind":"RL", "run":f"GiGPO-v7-seed{seed}", "policy_seed":seed,
            "global_step":FINAL_STEP if extended else m["global_step"], "logged_step":m["global_step"],
            "flagged_corruption":bool(e.get("corruption")),
            "generation":m.get("run_generation",0),"rollout_idx":m.get("rollout_idx"),"attempt":m.get("attempt"),
            "task_kind":m["task_kind"], "episode_file":path.relative_to(ROOT).as_posix(), "episode_line":n}


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    ref=Mapper()
    requests=NamedRequests(ref)
    old=json.loads((OLD/"splits.json").read_bytes())["included_articles"]
    official={k:taskset(v) for k,v in (("train","rl_train"),("rl_validation","rl_val"),
                                        ("rl_validation_extended","rl_val_extended"))}
    hold={k:{p for p,t in official[k]} for k in ("rl_validation","rl_validation_extended")}
    frozen=set((ICLR/"split/test_pmcids.FROZEN.txt").read_text(encoding="utf-8-sig").split())
    withheld=hold["rl_validation"]|hold["rl_validation_extended"]|frozen
    assert not hold["rl_validation"] & hold["rl_validation_extended"]
    assert not {p for p,_ in official["train"]}&(hold["rl_validation"]|hold["rl_validation_extended"])
    old_sft_val=set(json.loads((ICLR/"split/sft_v1/split_manifest.json").read_bytes())["val_pmcids"])
    old_tune=set(old["calibration"])
    old_fit=set(old["train"])
    # Preserve the original SFT fit/calibration assignment for shared patients, including
    # patients whose SFT trace supplied no supervised workup turn.
    sft_train_ids={r["pmcid"] for _,r in lines(ICLR/"split/sft_v1/sft_train.jsonl")}
    def group_for(pmc):
        bucket=int(digest(pmc)[:8],16)%10 if pmc in sft_train_ids else int(digest("order-rl-cal-v1|"+pmc)[:8],16)%10
        return "calibration" if bucket==0 else "train"

    with (OLD/"training_provenance.csv").open(encoding="utf-8",newline="") as f:
        lineage={(r["pmcid"],int(r["turn"])):r for r in csv.DictReader(f)}
    sft_turns={}
    for path in sorted((ICLR/"split/sft_v1/records").glob("kept_*.jsonl")):
        for n,e in lines(path):
            pmc=e["meta"]["pmcid"]
            if pmc in (old_tune|old_fit) and pmc not in withheld:
                for t in e["turns"]:
                    sft_turns[pmc,t["turn"]]=(path,n,t["verb"],t.get("payload"))
    sets={s:{} for s in SPLITS}
    conflicting=defaultdict(set)
    stats=defaultdict(Counter)
    source_stats=defaultdict(Counter)
    audit_candidates=defaultdict(dict)
    logs={}
    def add(group,r):
        key=state_hash(r)
        existing=sets[group].get(key)
        if key in conflicting[group]:
            return
        if existing is not None:
            if existing["target"]!=r["target"]:
                del sets[group][key]
                conflicting[group].add(key)
                stats[group]["conflicting_public_states"]+=1
            elif r["complete"] and not existing["complete"]:
                sets[group][key]=r
                stats[group]["identical_states_merged"]+=1
            else:
                stats[group]["identical_states_merged"]+=1
            return
        sets[group][key]=r

    for group in ("train","calibration"):
        for n,r in lines(OLD/(group+".jsonl")):
            if r["pmcid"] in withheld:
                stats[group]["sft_rows_excluded_by_heldout_case"]+=1
                continue
            assert group_for(r["pmcid"])==group
            p=lineage.get((r["pmcid"],r["turn"]))
            path,source_line,verb,payload=sft_turns[r["pmcid"],r["turn"]]
            requests.apply(r,verb,payload)
            r.update(row_id=f"sft-{r['pmcid']}-{r['turn']}",origin={"kind":"SFT","previous_split":group,
                "source_row":n,"source_file":(OLD/(group+".jsonl")).relative_to(ROOT).as_posix(),
                "episode_file":path.relative_to(ROOT).as_posix(),"episode_line":source_line},
                logged_verb=verb,logged_payload=payload)
            if p:
                r["origin"].update(doctor_model=p["doctor_model"],episode_file="ICLR_Submission/split/sft_v1/records/"+p["episode_file"],
                                   episode_line=int(p["episode_line"]),sft_export_line=int(p["sft_jsonl_line"]))
            add(group,r)

    # Select a reproducible genuine rollout per seed and patient. This allows all of that
    # rollout's eligible turns while limiting repetition from the nine-policy-sample groups.
    chosen={}
    for seed,base in SEEDS.items():
        subdirs=["telemetry","telemetry_c256"] if seed==1 else ["telemetry"]
        for sub in subdirs:
            path=base/sub/"episodes/trajectories.jsonl"
            counter=source_stats[path.relative_to(ROOT).as_posix()]
            for n,off,e in records(path):
                m=e["meta"];pmc=m["pmcid"]
                counter["logged_episodes"]+=1
                if (pmc,m["task_kind"]) not in official["train"] or pmc in withheld or pmc in old_sft_val:
                    counter["outside_eligible_fit_pool"]+=1
                    continue
                if e.get("corruption"):
                    counter["flagged_corruption"]+=1
                    continue
                if not any(eligible_action(t) for t in e["turns"]):
                    continue
                counter["has_workup_decision"]+=1
                rank=digest(f"order-rl-episode-v1|{seed}|{sub}|{pmc}|{m['global_step']}|{m.get('rollout_idx')}|{n}")
                key=(seed,pmc)
                if key in chosen and chosen[key][0]<=rank:
                    continue
                if any("target" in r for r,_ in collect_episode(e,ref)):
                    chosen[key]=(rank,path,n,off)
            print("Scanned",path.relative_to(ROOT),counter["logged_episodes"],"episodes",flush=True)

    def extract(group,path,n,e,seed):
        o=origins(path,n,e,seed)
        pmc=e["meta"]["pmcid"]
        stats[group]["selected_rl_episodes"]+=1
        for r,(verb,payload) in collect_episode(e,ref):
            requests.apply(r,verb,payload)
            turn=r["turn"]
            r["row_id"]=f"{group}-s{seed}-{path.parents[1].name}-{n}-t{turn}"
            r["origin"]=o
            r["logged_verb"]=verb
            r["logged_payload"]=payload
            if group=="rl_validation" and (verb in ACQUIRE or verb=="consult_specialist" or
                                           (verb in {"final_diagnosis","defer_to_human"} and r.get("source")=="logged_handback")):
                kind=verb if verb in ACQUIRE else "handback"
                aud= audit_candidates[kind]
                rank=digest("rlv7-blind-v1|"+r["row_id"])
                if pmc not in aud or rank<aud[pmc][0]:
                    aud[pmc]=(rank,{k:r[k] for k in ("row_id","pmcid","turn","reasoning","history","prior_workup")})
                    logs[r["row_id"]]=(verb,payload)
            if "target" in r:
                add(group,r)
            else:
                stats[group]["unresolved_or_ineligible_selected_turns"]+=1

    by_path=defaultdict(list)
    for (seed,pmc),(_,path,n,offset) in chosen.items():
        by_path[path].append((offset,n,seed,pmc))
    for path,entries in by_path.items():
        with path.open("rb") as f:
            for offset,n,seed,pmc in sorted(entries):
                f.seek(offset);e=json.loads(f.readline())
                assert e["meta"]["pmcid"]==pmc and not e.get("corruption")
                extract(group_for(pmc),path,n,e,seed)
    covered={}
    for group in ("rl_validation","rl_validation_extended"):
        for seed,base in SEEDS.items():
            if group=="rl_validation":
                sub="telemetry_c256" if seed==1 else "telemetry"
                path=base/sub/"episodes/trajectories_val.jsonl"
            else:
                path=base/"telemetry/valB_local/global_step_256/episodes/trajectories_val.jsonl"
            seen=Counter()
            for n,e in lines(path):
                m=e["meta"]
                if group=="rl_validation" and m["global_step"]!=FINAL_STEP:
                    continue
                if group=="rl_validation_extended" and m["global_step"] not in (0,FINAL_STEP):
                    raise ValueError(f"Unexpected offline validation step {m['global_step']} in {path}")
                key=(m["pmcid"],m["task_kind"])
                if key not in official[group]:
                    raise ValueError(f"Foreign validation task {key} in {path}")
                seen[key]+=1
                stats[group]["logged_validation_episodes"]+=1
                if e.get("corruption"):
                    stats[group]["flagged_corruption"]+=1
                extract(group,path,n,e,seed)
            if set(seen)!=official[group] or any(n!=1 for n in seen.values()):
                raise ValueError(f"Validation manifest coverage mismatch in {path}: {len(seen)}/{len(official[group])}")
            covered[f"{group}_seed{seed}"]={"tasks":len(seen),"cases":len({p for p,_ in seen}),"episodes":sum(seen.values())}

    article_sets={k:{r["pmcid"] for r in v.values()} for k,v in sets.items()}
    for i,k in enumerate(SPLITS):
        for kk in SPLITS[i+1:]:
            assert not article_sets[k]&article_sets[kk] and not sets[k].keys()&sets[kk].keys()
    assert not (article_sets["train"]|article_sets["calibration"])&withheld
    support,sha,preview={}, {}, []
    for group in SPLITS:
        rows=list(sets[group].values())
        rows.sort(key=lambda r:(r["origin"]["kind"]!="SFT",r["row_id"]))
        write_rows(OUT/(group+".jsonl"),rows)
        with (OUT/(group+".jsonl")).open("rb") as f: sha[group]=hashlib.file_digest(f,"sha256").hexdigest()
        d=stats[group]
        d.update(articles=len(article_sets[group]),rows=len(rows),complete=sum(x["complete"] for x in rows),
                 partial=sum(not x["complete"] for x in rows),empty=sum(not x["target"] for x in rows),
                 multiple=sum(len(x["target"])>1 for x in rows))
        c=Counter(a for r in rows for a in r["target"]);support[group]=dict(c);d["supported_actions"]=len(c)
        for typ in ("RL","SFT"):
            rr=[r for r in rows if r["origin"]["kind"]==typ]
            d[typ+"_rows"]=len(rr);d[typ+"_cases"]=len({r["pmcid"] for r in rr})
        if group=="train":
            sample=[r for r in rows if r["origin"]["kind"]=="RL"]
            def pick(pred):
                return min((r for r in sample if pred(r)),key=lambda r:digest("rl-preview|"+r["row_id"]))
            preview=[next(r for r in rows if r["pmcid"]=="PMC5177716" and r["turn"]==11),
                     pick(lambda r:r["logged_verb"]=="order_tests" and r["complete"] and len(r["target"])>1),
                     pick(lambda r:r["logged_verb"]=="physical_examination" and r["complete"] and len(r["target"])>1),
                     pick(lambda r:r["logged_verb"]=="order_tests" and not r["complete"]),
                     pick(lambda r:not r["target"])]
    packet=[];log_rows=[];articles=set()
    for kind,limit in (("order_tests",16),("physical_examination",8),("handback",4)):
        n=0
        for rank,r in sorted(audit_candidates[kind].values(),key=lambda x:x[0]):
            if r["pmcid"] in articles:continue
            packet.append(r);articles.add(r["pmcid"]);n+=1
            v,p=logs[r["row_id"]];log_rows.append({"row_id":r["row_id"],"verb":v,"payload":p})
            if n==limit:break
    packet.sort(key=lambda r:digest("shuffle-rl-audit|"+r["row_id"]))
    write_json(OUT/"audit_inputs.json",packet)
    write_json(OUT/"audit_logged_actions.json",log_rows)
    write_json(OUT/"actions.json",ref.actions)
    write_json(OUT/"training_preview.json",preview)
    split_cfg={"files":{g:g+".jsonl" for g in SPLITS},"evaluation":["rl_validation","rl_validation_extended"]}
    write_json(OUT/"experiment_splits.json",split_cfg)
    write_json(OUT/"case_splits.json",{"included":{s:sorted(x) for s,x in article_sets.items()},
        "official_validation":{s:sorted(x) for s,x in hold.items()},"old_fit_or_tune":sorted(old_fit|old_tune),
        "old_validation_overlap":{s:sorted(x&(old_fit|old_tune)) for s,x in hold.items()}})
    write_json(OUT/"dataset_summary.json",{"by_split":dict(stats),"source_scans":dict(source_stats),
        "checkpoint_step":FINAL_STEP,"official_validation_coverage":covered,"sha256":sha,"positive_support":support,
        "audit_rows":len(packet),"selected_rl_training_encounters_before_calibration_split":len(chosen)})
    print(json.dumps(dict(stats)),flush=True)


if __name__=="__main__":
    main()
    freeze_review()
