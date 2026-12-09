"""Pretrain shared pair representations on all source test/exam identities, then native chart days."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from decision_context import event_vector
from experiment import write_json
from tool_catalog import HERE
from tool_selector import encode
from train_mimic_decision import initialize, save, train


def digest(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(1<<20),b""):
            h.update(buf)
    return h.hexdigest()


SOURCE_NAMES={"labs":"clinical laboratory tests","micro":"microbiology assays","exam":"bedside observations and tests",
              "poe":"provider diagnostic orders","procedures":"coded hospital diagnostic procedures","hcpcs":"billed diagnostic procedures",
              "omr":"outpatient measurements","icu_procedures":"ICU diagnostic procedures","icu_output":"bedside output measurements",
              "icu_datetime":"dated assessments","notes":"documented inpatient examinations and diagnostic workup"}


def context_vectors(source,device):
    bands=("under 18","18 to 34","35 to 49","50 to 64","65 to 79","80 or above")
    setting=("without linked admission","inpatient","inpatient with intensive care documented the previous day")
    prior=("no earlier record","one earlier recorded day","two or more earlier recorded days")
    features=[]
    for age in bands:
        for sex in ("Male","Female"):
            h=event_vector(0,f"{sex} patient, age {age}.")
            for location in setting:
                for earlier in prior:
                    w=event_vector(1,f"{location}, {earlier}. {SOURCE_NAMES[source]}.")
                    features.append(.65*(h+w))
    return torch.from_numpy(np.stack(features)).to(device)


def grouped_loss(logits,pos,total):
    # Exactly the sum over the underlying binary observations, including the Brier variance term.
    p=logits.sigmoid()
    return (pos*F.softplus(-logits)+(total-pos)*F.softplus(logits)+.5*(pos*(1-p).square()+(total-pos)*p.square())).sum()


def catalogue_examples(actions,device):
    terms={}
    with (HERE/"tool_descriptions.tsv").open(encoding="utf-8",newline="") as f:
        for row in csv.DictReader(f,delimiter="\t"):
            j=actions.index(row["action"])
            for term in [row["action"],*row["request_aliases"].split("|")]:
                if term.strip():
                    terms.setdefault(term.strip().lower(),set()).add(j)
    unique=[(term,next(iter(owners))) for term,owners in terms.items() if len(owners)==1]
    x=encode([t for t,_ in unique],"decision","cpu").to(device)
    ids=torch.tensor([i for _,i in unique],device=device)
    y=F.one_hot(ids,num_classes=len(actions)).float()
    n=y.sum(0).long().cpu().tolist()
    if not all(n): raise ValueError("Missing catalog identification examples")
    return x,y,dict(zip(actions,n))


def auxiliary(root,catalog,out,device,epochs):
    aux=root/"auxiliary"
    manifest=json.loads((aux/"manifest.json").read_bytes())
    torch.set_num_threads(4)
    torch.manual_seed(41)
    torch.set_float32_matmul_precision("high")
    model,tools,cfg=initialize(catalog,device)
    cfg["pretraining_corpus"]={"release":"MIMIC-IV 3.1","source_vocabulary":"all observed diagnostic source codes",
                               "note_supervision":"documented inpatient test and examination categories",
                               "aux_manifest_sha256":digest(aux/"manifest.json")}
    heads={}
    audit={}
    for name,description in manifest["sources"].items():
        if not description["codes"]:
            continue
        with np.load(aux/(name+".npz")) as d:
            positive_count=int(d["positive"].sum())
            pos=torch.as_tensor(d["positive"],device=device,dtype=torch.float32)
            total=torch.as_tensor(d["opportunities"],device=device,dtype=torch.float32).expand_as(pos)
            active=d["raw_index"]
        texts=json.loads((aux/(name+".json")).read_bytes())
        if len(texts)!=len(active) or not pos.sum(0).gt(0).all() or not (pos<=total).all():
            raise ValueError("Invalid raw or documentation supervision in "+name)
        t=tools[active.tolist()] if name=="notes" else encode(texts,"decision","cpu").to(device)
        prior=((pos.sum(0)+.5)/(total.sum(0)+1)).clamp(1e-8,1.-1e-7).logit()
        exposure=total.double().sum().item()
        heads[name]=(context_vectors(name,device),t,pos,total,prior,exposure)
        audit[name]={"categories":len(active),"positives_per_epoch":positive_count,
                     "exposures_per_epoch":round(exposure)}
    cx,cy,catalog_counts=catalogue_examples(cfg["actions"],device)
    before=model.pair.tool[1].weight.detach().clone()
    opt=torch.optim.AdamW(model.pair.parameters(),lr=.00045,weight_decay=.005)
    history=[]
    for epoch in range(epochs):
        loss_sum=0.
        # Identify catalogued requests separately from learning whether a patient had a procedure.
        opt.zero_grad(set_to_none=True)
        cz=model.pair(cx,tools,torch.zeros(1,len(tools),3,device=device))
        positive=F.softplus(-cz)+.5*(1-cz.sigmoid()).square()
        negative=F.softplus(cz)+.5*cz.sigmoid().square()
        lexical=.5*((positive*cy).sum()/cy.sum()+(negative*(1-cy)).sum()/(1-cy).sum())
        lexical.backward()
        torch.nn.utils.clip_grad_norm_(model.pair.parameters(),5.)
        opt.step()
        for name in np.random.default_rng(41+epoch).permutation(list(heads)):
            x,t,pos,total,offset,exposure=heads[name]
            opt.zero_grad(set_to_none=True)
            for start in range(0,len(t),256):
                ix=slice(start,min(start+256,len(t)))
                score=model.pair(x,t[ix],torch.zeros(1,len(t[ix]),3,device=device))+offset[ix]
                obj=grouped_loss(score,pos[:,ix],total[:,ix])/exposure
                obj.backward()
                loss_sum+=obj.detach().item()
            torch.nn.utils.clip_grad_norm_(model.pair.parameters(),5.)
            opt.step()
        history.append(loss_sum/len(heads))
        if not math.isfinite(history[-1]): raise FloatingPointError("Nonfinite full-vocabulary loss")
        print("All source codes and note categories, epoch",epoch+1,"proper loss",round(history[-1],6),flush=True)
    delta=(model.pair.tool[1].weight.detach()-before).norm().item()
    if not delta>0: raise ValueError("Tool encoder did not update")
    report={"stages":audit,"epochs":epochs,"mean_proper_loss":history,"tool_weight_change_l2":delta,
            "catalog_only_phrases_per_native_category":catalog_counts,
            "aux_manifest_sha256":digest(aux/"manifest.json"),"source_vocab_size":sum(v["categories"] for k,v in audit.items() if k!="notes")}
    save(out/"source_codes.pt",{"config":cfg,"state_dict":model.cpu().state_dict(),"tool_vectors":tools.cpu(),"training":report})
    write_json(out/"source_codes.json",report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("catalog",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--batch",type=int,default=2048)
    p.add_argument("--epochs",type=int,default=8)
    p.add_argument("--native",type=Path,help="Follow pretraining with the existing patient-disjoint TrustMed fine-tune")
    args=p.parse_args()
    device=torch.device(args.device)
    out=args.root/"models"
    out.mkdir(parents=True,exist_ok=True)
    lock={"auxiliary":digest(args.root/"auxiliary/manifest.json"),"states":digest(args.root/"states/manifest.json"),
          "catalog":digest(args.catalog),"aux_epochs":args.epochs,"batch":args.batch}
    path=out/"training_inputs.json"
    if path.exists() and json.loads(path.read_bytes())!=lock: raise ValueError("Output belongs to a different training corpus")
    write_json(path,lock)
    if not (out/"source_codes.pt").is_file():
        auxiliary(args.root,args.catalog,out,device,args.epochs)
    train(args.root/"states",out,args.catalog,device,args.batch,out/"source_codes.pt")
    if args.native:
        from finetune_mimic_decision import run
        run(argparse.Namespace(native=args.native,catalog=args.catalog,pretrained=out/"rlcd.pt",out=out/"transfer",
                               epochs=12,device=args.device,arms=("mimic",)))


if __name__=="__main__":
    main()
