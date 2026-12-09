"""Verify row-level provenance against the original saved turns and export a searchable label index."""
import csv
import hashlib
import json
from collections import Counter,defaultdict

from build import Mapper, PE, PE_ORDER_NAMES, collect_episode, write_json
from build_sft_rl import NamedRequests, OUT, ROOT, SPLITS, lines, state_hash


def verify_menu():
    actions=json.loads((OUT/"actions.json").read_bytes())
    tests={a for a in actions if not a.startswith(PE)}
    exams=[a[len(PE):] for a in actions if a.startswith(PE)]
    assert len(tests)==82 and exams==list(PE_ORDER_NAMES) and len(exams)==21
    sources=["artifacts/hospital_order_catalog_v6_20261124/L1_L2_names_only.csv",
             "artifacts/hospital_order_catalog_v6_20261124/targeted_review_02_20261125/L1_L2_L3_names_only.csv",
             "ICLR_Submission/Eval/runs/staged_hospital_1023/data/coarse_list.csv",
             "ICLR_Submission/Eval/runs/staged_hospital_1023/data/coarse_list_8ad12ef1030b.csv"]
    checks=[]
    for filename in sources:
        path=ROOT/filename
        with path.open(encoding="utf-8-sig",newline="") as f:
            pairs={r["L1"]+"/"+r["L2"] for r in csv.DictReader(f)}
        assert pairs==tests,(filename,tests-pairs,pairs-tests)
        checks.append({"relative_source":filename,"unique_pairs":len(pairs),"identical_to_training":True,
                       "sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
    write_json(OUT/"catalog_verification.json",{"l1_l2_pairs":len(tests),"physical_exams":len(exams),
               "top_level_counts":dict(sorted(Counter(a.split("/")[0] for a in tests).items())),
               "level_of_prediction":"L1/L2 test category or physical examination system",
               "item_names_used_for_mapping":"Simulator default hospital_catalog.json and legacy aliases",
               "menu_sha256":hashlib.sha256((OUT/"actions.json").read_bytes()).hexdigest(),"sources":checks})


def export_training_labels():
    from experiment import labelled
    rows=json.loads((OUT/"training_preview.json").read_bytes())
    actions=json.loads((OUT/"actions.json").read_bytes())
    y,complete=labelled(rows,actions)
    mask=y.bool() | complete[:,None]
    examples=[]
    for i,r in enumerate(rows):
        indices=y[i].nonzero().flatten().tolist()
        assert {actions[j] for j in indices}==set(r["target"])
        examples.append({**r,"positive_indices_zero_based":indices,"multi_hot_target":y[i].int().tolist(),
                         "loss_mask":mask[i].int().tolist()})
    write_json(OUT/"decision_training_labels.json",{"actions_in_vector_order":actions,
        "mask_convention":"1 contributes to the per-category loss. 0 is unknown and is ignored.",
        "examples":examples})


def main():
    verify_menu()
    mapper=Mapper()
    requests=NamedRequests(mapper)
    cases={}
    states={}
    raw=defaultdict(lambda:defaultdict(dict))
    counts=Counter()
    tmp=OUT/"training_index.csv.tmp"
    fields=["training_row","row_id","pmcid","turn","source","global_step","episode_file","episode_line",
            "logged_verb","logged_payload","target","complete","unresolved","label_rule"]
    with tmp.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for split in SPLITS:
            cases[split]=set()
            states[split]=set()
            for n,r in lines(OUT/(split+".jsonl")):
                o=r["origin"]
                state=state_hash(r)
                assert state not in states[split] and all(s["turn"]<r["turn"] for s in r["prior_workup"])
                states[split].add(state);cases[split].add(r["pmcid"])
                origin_turns=raw[o["episode_file"]][o["episode_line"]]
                assert r["turn"] not in origin_turns
                origin_turns[r["turn"]]=(r["pmcid"],state,r["target"],r["complete"],split)
                if split=="train":
                    writer.writerow(dict(training_row=n,row_id=r["row_id"],pmcid=r["pmcid"],turn=r["turn"],
                        source=o["kind"],global_step=o.get("global_step"),episode_file=o["episode_file"],episode_line=o["episode_line"],
                        logged_verb=r["logged_verb"],logged_payload=json.dumps(r["logged_payload"],ensure_ascii=False),
                        target=" | ".join(r["target"]),complete=r["complete"],unresolved=" | ".join(r["unresolved"]),label_rule=r["source"]))
    for i,g in enumerate(SPLITS):
        assert all(not cases[g]&cases[h] and not states[g]&states[h] for h in SPLITS[i+1:])
    for file,episodes in raw.items():
        with (ROOT/file).open("rb") as f:
            for i,line in enumerate(f,1):
                if i not in episodes:
                    continue
                e=json.loads(line)
                rows=episodes.pop(i)
                for r,(v,payload) in collect_episode(e,mapper):
                    if r["turn"] not in rows:
                        continue
                    pmc,state,labels,complete,split=rows.pop(r["turn"])
                    requests.apply(r,v,payload)
                    assert (r["pmcid"],state_hash(r),r["target"],r["complete"])==(pmc,state,labels,complete),(file,i,r["turn"])
                    counts[split]+=1
                assert not rows
                if not episodes:
                    break
        assert not episodes
    tmp.replace(OUT/"training_index.csv")
    summary=json.loads((OUT/"dataset_summary.json").read_bytes())
    assert all(counts[s]==summary["by_split"][s]["rows"] for s in SPLITS)
    review=OUT/"rl_intent_review.jsonl"
    with review.open("rb") as f:
        audit_sha=hashlib.file_digest(f,"sha256").hexdigest()
    write_json(OUT/"provenance_verification.json",{"matched_pre_action_states_and_targets":dict(counts),
               "sources_checked":len(raw),"shared_cases_across_fitting_and_evaluation":0,
               "shared_public_states_across_splits":0,"blinded_review_sha256":audit_sha})
    export_training_labels()
    print(dict(counts),flush=True)


if __name__=="__main__":
    main()
