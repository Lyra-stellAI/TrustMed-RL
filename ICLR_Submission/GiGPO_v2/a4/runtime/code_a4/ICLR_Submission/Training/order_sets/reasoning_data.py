"""Project SFT and RL trajectories to reasoning before constructing any order label."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from build_sft_rl import FINAL_STEP, ICLR, PACK, ROOT, SEEDS, SPLITS, digest, lines, records, taskset, write_json, write_rows

OUT = ROOT / "analysis/order_tools_reasoning_20261203"
INPUT = OUT / "reasonings"


def public_turns(episode):
    """The only turn fields that ever cross the extraction boundary."""
    for t in episode["turns"]:
        if t.get("phase") == "workup" and isinstance(t.get("think"), str) and t["think"].strip():
            yield t["turn"], t["think"]


def extract():
    INPUT.mkdir(parents=True, exist_ok=True)
    manifests = {s:taskset(n) for s,n in (("train","rl_train"), ("rl_validation","rl_val"), ("rl_validation_extended","rl_val_extended"))}
    hold = {p for s in SPLITS[2:] for p,_ in manifests[s]}
    frozen = set((ICLR/"split/test_pmcids.FROZEN.txt").read_text(encoding="utf-8-sig").split())
    sft_validation = set(json.loads((ICLR/"split/sft_v1/split_manifest.json").read_bytes())["val_pmcids"])
    sft_ids = {r["pmcid"] for _,r in lines(ICLR/"split/sft_v1/sft_train.jsonl")}
    deny = hold | frozen | sft_validation
    rows = {g:[] for g in SPLITS}
    counts = Counter()
    def group(p):
        salt = "" if p in sft_ids else "order-rl-cal-v1|"
        return "calibration" if int(digest(salt+p)[:8],16)%10==0 else "train"
    def add(g, e, path, n, seed):
        p = e["meta"]["pmcid"]
        kind = "RL" if seed else "SFT"
        origin = {"source":kind, "seed":seed, "episode_file":path.relative_to(ROOT).as_posix(), "episode_line":n}
        for turn,reasoning in public_turns(e):
            rid = f"sft-{p}-{turn}" if not seed else f"{g}-s{seed}-{path.parents[1].name}-{n}-t{turn}"
            rows[g].append({"row_id":rid,"pmcid":p,"turn":turn,"origin":origin,"reasoning":reasoning})
        counts[g+"_episodes_"+kind]+=1
    for path in sorted((ICLR/"split/sft_v1/records").glob("kept_*.jsonl")):
        for n,e in lines(path):
            p=e["meta"]["pmcid"]
            if p in sft_ids and p not in deny:
                add(group(p),e,path,n,0)
    chosen={}
    for seed,base in SEEDS.items():
        for folder in (("telemetry","telemetry_c256") if seed==1 else ("telemetry",)):
            path=base/folder/"episodes/trajectories.jsonl"
            for n,offset,e in records(path):
                m=e["meta"]; p=m["pmcid"]
                counts["rl_episodes_scanned"]+=1
                if (p,m["task_kind"]) not in manifests["train"] or p in deny:
                    continue
                rank=digest(f"reasoning-tools-episode|{seed}|{folder}|{p}|{n}")
                key=(seed,p)
                if key not in chosen or rank<chosen[key][0]:
                    chosen[key]=(rank,path,offset,n)
            print("Scanned",seed,folder,flush=True)
    by_path=defaultdict(list)
    for (seed,p),(_,path,offset,n) in chosen.items():
        by_path[path].append((offset,n,seed,p))
    for path,selected in by_path.items():
        with path.open("rb") as f:
            for offset,n,seed,p in sorted(selected):
                f.seek(offset); e=json.loads(f.readline())
                assert e["meta"]["pmcid"]==p
                add(group(p),e,path,n,seed)
    for g in SPLITS[2:]:
        for seed,base in SEEDS.items():
            at="telemetry_c256" if seed==1 else "telemetry"
            path=(base/at/"episodes/trajectories_val.jsonl" if g=="rl_validation" else
                  base/"telemetry/valB_local/global_step_256/episodes/trajectories_val.jsonl")
            seen=Counter()
            for n,e in lines(path):
                m=e["meta"]
                if g=="rl_validation" and m["global_step"]!=FINAL_STEP: continue
                if g=="rl_validation_extended": assert m["global_step"] in (0,FINAL_STEP)
                seen[m["pmcid"],m["task_kind"]]+=1
                add(g,e,path,n,seed)
            assert set(seen)==manifests[g] and all(n==1 for n in seen.values())
    patients={s:{r["pmcid"] for r in rs} for s,rs in rows.items()}
    for i,s in enumerate(SPLITS):
        assert all(not (patients[s]&patients[t]) for t in SPLITS[i+1:])
    for s,rs in rows.items():
        write_rows(INPUT/(s+".jsonl"),rs)
        counts[s+"_raw_turns"]=len(rs)
    write_json(OUT/"extraction.json",{"counts":dict(counts),"patients":{s:sorted(ps) for s,ps in patients.items()},
               "episode_sampling":"One hash-selected training rollout per seed and case before inspecting the turns.",
               "official_validation_tasks":{s:len(manifests[s]) for s in SPLITS[2:]}})
    print(dict(counts),flush=True)


if __name__ == "__main__":
    extract()
