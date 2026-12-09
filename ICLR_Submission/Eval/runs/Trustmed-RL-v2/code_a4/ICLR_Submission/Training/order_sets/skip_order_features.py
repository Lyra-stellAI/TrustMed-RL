"""Cache causal features and verify alignment with the patient-cross-fitted parent scores."""
import argparse
import numpy as np
import torch

from decision_context import ClinicalHash, digest
from large_rsi_model import LargeEvidenceEncoder, text_batch
from rlcd_data import KEYS, OUT as OLD, save_pt
from rlcd_refine_heads import OUT as REFINED, load_pt
from rsi_feedback import case_bucket
from skip_order_data import DATA, OUT, SKIP, SOURCE, read, records, write
from skip_order_model import ledger_mask


PARENT = REFINED/"models/medium_rsi_seed73.pt"
WORK = OUT/"work"


def partition(row,group):
    case = row["pmcid"]
    if group=="train":
        return "feedback" if case_bucket(case,"skip-feedback-v1",5)==0 else "neural"
    if group=="calibration":
        if row["origin"]["source"]!="RL":
            return "unused_sft_dev"
        if case_bucket(case,"rsi-calibration-v1",2)!=0:
            return "threshold"
        return "promotion" if case_bucket(case,"rlcd-rsi-promotion-1",2) else "probability"
    return "validation"


def medical_targets(rows,actions,key):
    index = {a:j for j,a in enumerate(actions)}
    y = np.zeros((len(rows),len(actions)),bool)
    for i,r in enumerate(rows):
        for a in r[key]:
            if a!=SKIP:
                y[i,index[a]] = True
    return torch.from_numpy(y)


def prepare(group, device):
    rows = [r for r in records(DATA/(group+".jsonl")) if r["intent_complete"]]
    cols = [i for i,r in enumerate(rows) if r["complete"]]
    selected = [rows[i] for i in cols]
    parent = load_pt(PARENT)["parent"]
    actions = parent["config"]["actions"]
    if actions != [t["action"] for t in read(SOURCE/"tool_catalog.json")]:
        raise ValueError("Unexpected parent menu.")
    if group in ("train","calibration"):
        manifest = read(OLD/"preparation.json")
        cache_path = OLD/("prepared_"+group+".pt")
        if digest(cache_path)!=manifest["cache_hashes"][cache_path.name] or digest(SOURCE/(group+".jsonl"))!=manifest["inputs"][group]:
            raise ValueError("Frozen evidence provenance changed.")
        cache = load_pt(cache_path)
        if not torch.equal(medical_targets(rows,actions,"intent_target"),cache["y"]):
            raise ValueError("Original target order does not align with cached evidence.")
        pack = {k:cache[k][cols] for k in (*KEYS,"parent")}
        del cache
        clean = ClinicalHash(actions,parent["config"]["legacy_arguments"]).clean
        batches = [text_batch(selected[i:i+192],clean) for i in range(0,len(selected),192)]
    else:
        encoder = LargeEvidenceEncoder(parent,device)
        batches = [encoder.batch(selected[i:i+128]) for i in range(0,len(selected),128)]
        pack = {}
    pack.update({k:torch.cat([x[k] for x in batches]) for k in batches[0]})
    seen = ledger_mask(selected,actions)
    y = medical_targets(selected,actions,"target")
    if (y & seen).any():
        raise ValueError("Repeated category found in new orders.")
    pack.update(seen=seen,y=y)
    for key in ("row_id","pmcid","reasoning","kind"):
        pack[key] = [r[key] for r in selected]
    pack["partition"] = [partition(r,group) for r in selected]
    pack["source"] = [r["origin"]["source"] for r in selected]
    cases = {name:{r["pmcid"] for r,s in zip(selected,pack["partition"]) if s==name} for name in set(pack["partition"])}
    checked = [c for n,c in cases.items() if n!="unused_sft_dev"]
    if any(a & b for i,a in enumerate(checked) for b in checked[i+1:]):
        raise ValueError("Patient partitions overlap.")
    dest = WORK/(group+".pt")
    save_pt(dest,pack)
    write(WORK/(group+"_features.json"),{"data_sha256":digest(DATA/(group+".jsonl")),
        "cache_sha256":digest(dest),"partitions":{n:{"rows":pack["partition"].count(n),"cases":len(c)} for n,c in cases.items()}})
    print("Prepared",group,len(selected),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("groups",nargs="+")
    args=cli.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3)
    for grp in args.groups:
        prepare(grp,torch.device("cuda" if torch.cuda.is_available() else "cpu"))
