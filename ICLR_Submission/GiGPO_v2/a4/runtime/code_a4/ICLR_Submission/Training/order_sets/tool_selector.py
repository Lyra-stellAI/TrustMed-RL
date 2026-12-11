"""Fit and serve a multi-label compatibility model over reasoning and candidate tools."""
import argparse
import hashlib
import json
import random
import re
import time
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiment import MODELS, SEED, backbone, dataset, encode_batch, evaluate, labelled, read_json, write_json
from objective import set_loss
from reasoning_text import ReasoningText
from tool_catalog import PE, simulator_action, tool_calls, tool_text

WORDS=re.compile(r"[a-z0-9]+")
EXAMPLES={"sft-PMC5177716-11","train-s1-telemetry-27-t6"}

@lru_cache(maxsize=131072)
def feature_hash(term):
    return zlib.crc32(term.encode("utf-8")) & 4095


def signed_bag(words, prefix=""):
    buckets=[feature_hash(prefix+w) for w in words]
    buckets.extend(feature_hash(prefix+a+" "+b) for a,b in zip(words,words[1:]))
    counts=np.bincount(buckets,minlength=4096)
    return counts[:2048]-counts[2048:]


def encode(texts,name,device,encoder=None):
    if not all(isinstance(s,str) for s in texts):
        raise TypeError("Each encoder input must be a string")
    if name=="decision":
        out=np.empty((len(texts),2048),dtype=np.float32)
        for j,s in enumerate(texts):
            words=WORDS.findall(s.lower())[-220:]
            words=words+words[-65:]+words[-30:]
            values=signed_bag(words)
            out[j]=values/max(1.,np.linalg.norm(values))
        return torch.from_numpy(out)
    tok,base=encoder
    sequences=[]
    for start in range(0,len(texts),256):
        batch=tok(texts[start:start+256],add_special_tokens=False,verbose=False)["input_ids"]
        for ids in batch:
            if len(ids)>224:
                ids=ids[:32]+ids[-192:]
            if name=="bert":
                ids=[tok.cls_token_id,*ids,tok.sep_token_id]
            elif tok.bos_token_id is not None:
                ids=[tok.bos_token_id,*ids]
            sequences.append(ids or [tok.pad_token_id])
    batch_size={"openjev":24,"bert":72,"qwen":48,"smollm":64}[name] if device.type=="cuda" else 8
    order=sorted(range(len(sequences)),key=lambda i:len(sequences[i]))
    out=None
    with torch.inference_mode():
        for start in range(0,len(order),batch_size):
            indices=order[start:start+batch_size]
            v=encode_batch([sequences[i] for i in indices],tok,base,name,device).cpu()
            if out is None:
                out=torch.empty((len(texts),v.shape[1]),dtype=torch.float32)
            out[indices]=v
            if len(texts)>1024 and start%(batch_size*100)==0:
                print(name,"encoded",start+len(indices),"/",len(order),flush=True)
    return out


class CatalogTerms:
    """Literal matches are pair features. Every candidate uses the same learned coefficients."""
    def __init__(self,catalog,described):
        self.n=len(catalog)
        self.trie={}
        for i,t in enumerate(catalog):
            phrases=[t["action"].split("/",1)[-1]]
            if described:
                phrases.extend(t["aliases"])
                phrases.extend(t["examples"])
            for phrase in phrases:
                words=WORDS.findall(phrase.lower())
                if not words: continue
                node=self.trie
                for word in words: node=node.setdefault(word,{})
                node.setdefault("",set()).add(i)

    def transform(self,texts):
        out=np.zeros((len(texts),self.n,3),dtype=np.uint8)
        for j,s in enumerate(texts):
            words=WORDS.findall(s.lower())
            for i,w in enumerate(words):
                if w not in self.trie: continue
                node=self.trie[w]
                k=i+1
                while True:
                    for col in node.get("",()):
                        out[j,col,0]=1
                        if i>=len(words)-70: out[j,col,1]=1
                        if i>=len(words)-30: out[j,col,2]=1
                    if k>=len(words) or words[k] not in node: break
                    node=node[words[k]]
                    k+=1
        return torch.from_numpy(out)


class PairHead(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.query=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,192),nn.GELU(),nn.Linear(192,128))
        self.tool=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,192),nn.GELU(),nn.Linear(192,128))
        self.abstain=nn.Linear(128,1)
        self.match=nn.Linear(3,1,bias=False)
        self.scale=nn.Parameter(torch.tensor(2.4))
        nn.init.constant_(self.abstain.bias,-4.)
        nn.init.constant_(self.match.weight,.4)

    def forward(self,query,tools,matches):
        q=self.query(query)
        t=self.tool(tools)
        compatibility=F.normalize(q)@F.normalize(t).T
        return self.scale.exp().clamp(max=40)*compatibility+self.abstain(q)+self.match(matches.float()).squeeze(-1)


def calibration_cutoff(p,y,c):
    # Maximize complete-row F1 under a mean predicted-order budget matching calibration targets.
    p=p[c];y=y[c].bool()
    bins=(p*100).long().clamp(0,100)
    counts=torch.bincount(bins.flatten(),minlength=101).flip([0]).cumsum(0).flip([0])
    correct=torch.bincount(bins[y],minlength=101).flip([0]).cumsum(0).flip([0])
    total=int(y.sum())
    candidates=[t for t in range(1,101) if counts[t]<=total]
    best=max(candidates or [100],key=lambda t:(2*int(correct[t])/max(1,int(counts[t])+total),-t))
    return best/100


@torch.no_grad()
def predict_scores(head,x,t,m,device):
    head.eval()
    return torch.cat([head(x[i:i+192].to(device),t,m[i:i+192].to(device)).sigmoid().cpu() for i in range(0,len(x),192)])


def train_head(x,m,t,labels,device,actions):
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    model=PairHead(x["train"].shape[1]).to(device)
    optim=torch.optim.AdamW(model.parameters(),lr=.0009,weight_decay=.01)
    y,c=labels["train"]
    order=list(range(len(y)))
    best=-1
    history=[]
    t=t.to(device)
    for epoch in range(1,13):
        model.train();rng.shuffle(order)
        loss_sum=0.
        for start in range(0,len(order),128):
            ix=order[start:start+128]
            v=model(x["train"][ix].to(device),t,m["train"][ix].to(device))
            loss=set_loss(v,y[ix].to(device),c[ix].to(device))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            optim.step()
            loss_sum+=float(loss.detach())*len(ix)
        pp=predict_scores(model,x["calibration"],t,m["calibration"],device)
        cy,cc=labels["calibration"]
        cut=calibration_cutoff(pp,cy,cc)
        score=evaluate(pp,cy,cc,cut,actions)["complete"]["micro_f1"] or 0
        history.append({"epoch":epoch,"training_loss":loss_sum/len(y),"calibration_f1":score,"threshold":cut})
        print("epoch",epoch,"loss",round(loss_sum/len(y),5),"calibration F1",round(score,4),flush=True)
        if score>best:
            best,threshold,best_epoch=score,cut,epoch
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch>=3: break
    model.load_state_dict(state)
    return model,state,threshold,history


def candidate_text(t,variant):
    if variant=="examples_and_aliases":
        examples="Catalog examples include "+", ".join(t["examples"])+"." if t["examples"] else ""
        return tool_text(dict(t,description=examples))
    return tool_text(t,variant=="descriptions")


def fit(name,root,out,device,without_prose=False):
    begin=time.monotonic()
    groups=dataset(root)
    catalog=read_json(root/"tool_catalog.json")
    actions=[t["action"] for t in catalog]
    labels={g:labelled(rows,actions) for g,rows in groups.items()}
    cleaner=ReasoningText(actions)
    texts={g:[cleaner(r["reasoning"]) for r in rows] for g,rows in groups.items()}
    encoder=None
    verified=None
    if name!="decision":
        tok,base,_=backbone(name,device)
        encoder=(tok,base)
        verified=getattr(base,"verified_text_tensors",None)
    print("Encoding reasoning and candidate texts",name,flush=True)
    x={g:encode(seq,name,device,encoder) for g,seq in texts.items()}
    variants=("examples_and_aliases",) if without_prose else ("descriptions","names")
    tools={k:encode([candidate_text(t,k) for t in catalog],name,device,encoder) for k in variants}
    if encoder:
        del encoder,base,tok
        if device.type=="cuda": torch.cuda.empty_cache()
    out.mkdir(parents=True,exist_ok=True)
    with (root/"train.jsonl").open("rb") as f:
        data_hash=hashlib.file_digest(f,"sha256").hexdigest()
    metric={"arm":name,"input_format":"prose_only_v1","train_sha256":data_hash,
            "catalog_sha256":hashlib.sha256((root/"tool_catalog.json").read_bytes()).hexdigest(),
            "sets":{g:len(r) for g,r in groups.items()},"variants":{}}
    scores={}
    for variant,tool in tools.items():
        described=variant=="descriptions"
        print("Training",variant,flush=True)
        lexical=CatalogTerms(catalog,variant!="names")
        m={g:lexical.transform(seq) for g,seq in texts.items()}
        model,state,cut,history=train_head(x,m,tool,labels,device,actions)
        tests={}
        for g in texts:
            if g=="train": continue
            p=predict_scores(model,x[g],tool.to(device),m[g],device)
            scores[variant+"_"+g]=p.numpy()
            tests[g]=evaluate(p,*labels[g],cut,actions)
        metric["variants"][variant]={"threshold":cut,"history":history,"evaluation":tests}
        if described:
            sample_indices=[i for i,r in enumerate(groups["train"]) if r["row_id"] in EXAMPLES]
            if sample_indices:
                pp=predict_scores(model,x["train"][sample_indices],tool.to(device),m["train"][sample_indices],device)
                metric["inference_examples"]=[example_result(groups["train"][i],p,cut,catalog)
                                                for i,p in zip(sample_indices,pp)]
            cfg={"mode":"reasoning_tools","arm":name,"backbone":MODELS.get(name),"width":tool.shape[1],"threshold":cut,
                 "actions":actions,"tools":catalog,"legacy_arguments":cleaner.legacy,"input_format":"prose_only_v1",
                 "seed":SEED,"trainable_parameters":sum(p.numel() for p in model.parameters()),
                 "pretrained_backbone_frozen":name!="decision","verified_text_tensors":verified}
            cfg["train_sha256"]=data_hash
            torch.save({"config":cfg,"state_dict":state,"tool_vectors":tool.contiguous()},out/(name+".pt"))
    stem=name+("_without_prose" if without_prose else "")
    np.savez_compressed(out/(stem+"_scores.npz"),**scores)
    metric["elapsed_seconds"]=round(time.monotonic()-begin,2)
    write_json(out/(stem+"_metrics.json"),metric)
    print("Finished",name,metric["elapsed_seconds"],flush=True)


def example_result(row,prob,cut,catalog):
    selected=[t["action"] for t,p in zip(catalog,prob) if p>=cut]
    return {"row_id":row["row_id"],"target":row["target"],"complete":row["complete"],
            "predicted":selected,"tool_calls":tool_calls(selected,catalog),"threshold":cut,
            "target_probabilities":{t["action"]:float(p) for t,p in zip(catalog,prob) if t["action"] in row["target"]}}


class ReasoningToolAgent:
    def __init__(self,checkpoint,device):
        self.cfg=checkpoint["config"]
        self.name=self.cfg.get("encoder",self.cfg["arm"])
        self.device=device
        self.catalog=self.cfg["tools"]
        self.clean=ReasoningText(self.cfg["actions"],self.cfg.get("legacy_arguments")) if self.cfg.get("input_format")=="prose_only_v1" else None
        self.context=None
        if self.cfg.get("input_format")=="clinical_hash_v1":
            from decision_context import ClinicalHash
            self.context=ClinicalHash(self.cfg["actions"],self.cfg["legacy_arguments"])
        self.encoder=None
        if self.name!="decision":
            if tuple(self.cfg["backbone"])!=MODELS[self.name]:
                raise ValueError("Unexpected pretrained revision")
            tok,base,_=backbone(self.name,device)
            self.encoder=(tok,base)
        self.model=PairHead(self.cfg["width"]).to(device).eval()
        self.model.load_state_dict(checkpoint["state_dict"])
        self.vectors=checkpoint["tool_vectors"].to(device)
        self.terms=CatalogTerms(self.catalog,True)

    @torch.no_grad()
    def probabilities(self,reasoning,catalog=None):
        row=reasoning if isinstance(reasoning,dict) else {"reasoning":reasoning}
        reasoning=row["reasoning"]
        if not isinstance(reasoning,str) or not reasoning.strip():
            raise ValueError("Supply the current reasoning as a nonempty string")
        if self.context:
            from decision_context import combine
            parts,texts=self.context.transform([row])
            reasoning=texts[0]
            q=combine(parts,self.cfg["context_weight"],self.cfg["context_weight"])
        if self.clean:
            reasoning=self.clean(reasoning)
        if (self.context or self.clean) and not re.search(r"\w",reasoning):
            return torch.zeros(len(self.catalog if catalog is None else catalog))
        if catalog is None:
            t,terms=self.vectors,self.terms
        else:
            t=encode([tool_text(c) for c in catalog],self.name,self.device,self.encoder).to(self.device)
            terms=CatalogTerms(catalog,True)
        if not self.context:
            q=encode([reasoning],self.name,self.device,self.encoder)
        return self.model(q.to(self.device),t,terms.transform([reasoning]).to(self.device)).sigmoid()[0].cpu()

    def choose(self,row,max_items=None):
        p=self.probabilities(row)
        selected=[t["action"] for i,t in enumerate(self.catalog) if p[i]>=self.cfg["threshold"]]
        calls=tool_calls(selected,self.catalog,max_items)
        return {"test_categories":[a for a in selected if not a.startswith(PE)],
                "physical_examinations":[a[len(PE):] for a in selected if a.startswith(PE)],
                "tool_calls":calls,"simulator_actions":[simulator_action(c) for c in calls]}


def inspect_examples(name,root,out,device):
    from experiment import OrderSetAgent
    policy=OrderSetAgent(out/(name+".pt"),device).tool_policy
    result=[]
    with (root/"train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row=json.loads(line)
            if row["row_id"] not in EXAMPLES: continue
            p=policy.probabilities(row["reasoning"])
            record=example_result(row,p,policy.cfg["threshold"],policy.catalog)
            altered={"reasoning":row["reasoning"],"prior_workup":[{"orders":["Laboratory/Microbiology"]}],"target":[]}
            assert record["tool_calls"]==policy.choose(altered)["tool_calls"]
            result.append(record)
            if len(result)==len(EXAMPLES): break
    write_json(out/(name+"_inference_examples.json"),result)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command",choices=["fit","examples"])
    ap.add_argument("--arm",choices=["decision",*MODELS],required=True)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--without-prose",action="store_true",help="Keep aliases, example tests and literal-match features; remove only scope prose.")
    a=ap.parse_args()
    torch.set_num_threads(4)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.command=="examples":
        inspect_examples(a.arm,a.data,a.out,device)
    else:
        fit(a.arm,a.data,a.out,device,without_prose=a.without_prose)
