"""Fit and serve set-valued order policies. All trainable heads use objective.set_loss."""
import argparse
import csv
import hashlib
import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from objective import set_loss

MODELS = {
    "smollm": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
    "qwen": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "bert": ("microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext", "e1354b7a3a09615f6aba48dfad4b7a613eef7062"),
    "openjev": ("openjev/OpenJev-Flash-9B", "b77b0fff67c77a76c16d4da50a66d2fdbc124fae"),
}
SEED = 41
WORDS = re.compile(r"[a-z0-9]+")
SPLITS = ("train","calibration","validation","test","intent_review")


def read_json(p):
    return json.loads(p.read_bytes())


def write_json(p, value):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    tmp.replace(p)


def dataset(path):
    manifest=path/"experiment_splits.json"
    if manifest.is_file():
        files=read_json(manifest)["files"]
        groups={}
        for name,filename in files.items():
            with (path/filename).open(encoding="utf-8") as stream:
                groups[name]=[json.loads(line) for line in stream]
        return groups
    data = {s:[json.loads(line) for line in (path/(s+".jsonl")).open(encoding="utf-8")] for s in SPLITS[:-1]}
    with (path/"intent_review.tsv").open(encoding="utf-8",newline="") as f:
        review = {(r["pmcid"],int(r["turn"])):r for r in csv.DictReader(f,delimiter="\t")}
    data["intent_review"] = []
    for r in read_json(path/"blind_cases.json"):
        label = review.pop((r["pmcid"],r["turn"]))
        r.update(target=label["targets"].split("|") if label["targets"] else [],complete=bool(int(label["complete"])))
        data["intent_review"].append(r)
    assert not review
    return data


def state_fields(r):
    history = " ".join(str(r.get("history","")).split()[-80:])
    workup = r.get("prior_workup",r.get("workup",[]))
    ledger = " ".join(f"{' / '.join(s.get('orders',s.get('requested',[])))} {s.get('result','')}" for s in workup)
    work = " ".join(ledger.split()[-145:])
    plan = " ".join(r["reasoning"].split()[-235:])
    return history, work, plan


def terms(row):
    history, workup, plan = state_fields(row)
    out = Counter()
    for prefix,paragraph,limit in (("h",history,48),("w",workup,95),("r",plan,200),("p",plan,70)):
        words = WORDS.findall(paragraph.lower())[-limit:]
        out.update(prefix+" "+w for w in words)
        if prefix in {"p","r"}:
            out.update(prefix+" "+a+" "+b for a,b in zip(words,words[1:]))
    return out


def sparse_vectorize(rows, vocab, idf):
    packed = []
    for r in rows:
        c = terms(r)
        entries = [(vocab[w],(1+math.log(n))*idf[vocab[w]]) for w,n in c.items() if w in vocab]
        norm = math.sqrt(sum(v*v for _,v in entries)) or 1
        packed.append(([i for i,_ in entries],[v/norm for _,v in entries]))
    return packed


class DecisionModel(nn.Module):
    def __init__(self,n_vocab,n_actions):
        super().__init__()
        self.bag = nn.EmbeddingBag(n_vocab,96,mode="sum")
        self.head = nn.Sequential(nn.LayerNorm(96),nn.GELU(),nn.Linear(96,n_actions))
        nn.init.normal_(self.bag.weight,std=0.05)

    def forward(self,batch):
        device = self.bag.weight.device
        offsets, indices, values = [], [], []
        for words, weights in batch:
            offsets.append(len(indices))
            indices.extend(words)
            values.extend(weights)
        features = self.bag(torch.tensor(indices,device=device,dtype=torch.long),
                            torch.tensor(offsets,device=device),per_sample_weights=torch.tensor(values,device=device,dtype=torch.float))
        return self.head(features)


class SetHead(nn.Sequential):
    def __init__(self,width,n_actions):
        super().__init__(nn.LayerNorm(width), nn.Linear(width,256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256,n_actions))


def backbone(name, device):
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    repo, rev = MODELS[name]
    tok = AutoTokenizer.from_pretrained(repo,revision=rev)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    config = AutoConfig.from_pretrained(repo,revision=rev)
    dtype = (torch.bfloat16 if device.type=="cuda" and torch.cuda.is_bf16_supported() else
             torch.float16 if device.type=="cuda" else torch.float32)
    if name=="openjev":
        # The released conditional-generation checkpoint stores the text tower under
        # model.language_model. A bare AutoModel in transformers 5.4 can initialize
        # an entirely new tower when loading this particular checkpoint.
        from accelerate import init_empty_weights
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
        index_path=hf_hub_download(repo,"model.safetensors.index.json",revision=rev)
        weight_map=read_json(Path(index_path))["weight_map"]
        prefix="model.language_model."
        names={n.removeprefix(prefix):f for n,f in weight_map.items() if n.startswith(prefix)}
        with init_empty_weights(include_buffers=False):
            model=Qwen3_5TextModel(config.text_config)
        expected=model.state_dict()
        if set(expected)!=set(names):
            raise RuntimeError(f"OpenJev text state differs from release: {set(expected)^set(names)}")
        weights={}
        for filename in sorted(set(names.values())):
            shard=hf_hub_download(repo,filename,revision=rev)
            with safe_open(shard,framework="pt",device="cpu") as source:
                for n,f in names.items():
                    if f==filename:
                        w=source.get_tensor(prefix+n)
                        if w.shape!=expected[n].shape:
                            raise ValueError(f"OpenJev text parameter shape mismatch for {n}")
                        weights[n]=w
        model.load_state_dict(weights,strict=True,assign=True)
        model.verified_text_tensors=len(weights)
        print(f"Verified and loaded all {len(weights)} OpenJev text tensors from revision {rev}",flush=True)
    else:
        model,info=AutoModel.from_pretrained(repo,revision=rev,torch_dtype=dtype,output_loading_info=True)
        missing=[k for k in info.get("missing_keys",[]) if "pooler" not in k]
        if missing or info.get("mismatched_keys"):
            raise ValueError(f"Pretrained encoder loading error: {missing} {info.get('mismatched_keys')}")
    model.eval().to(device=device,dtype=dtype)
    return tok, model, config


def to_ids(rows,tok,name):
    field_markers = [tok.encode(s,add_special_tokens=False) for s in ("History: ","\nPrevious workup: ","\nCurrent reasoning: ")]
    result = []
    for r in rows:
        ids = []
        for marker, field, limit in zip(field_markers,state_fields(r),(40,88,196)):
            ids.extend(marker)
            ids.extend(tok.encode(field,add_special_tokens=False)[-limit:])
        if name=="bert":
            ids=[tok.cls_token_id,*ids,tok.sep_token_id]
        elif tok.bos_token_id is not None:
            ids.insert(0,tok.bos_token_id)
        result.append(ids)
    return result


def encode_batch(ids,tok,model,name,device):
    lengths=torch.tensor([len(v) for v in ids],device=device)
    inputs=nn.utils.rnn.pad_sequence([torch.tensor(v,dtype=torch.long) for v in ids],batch_first=True,
                                       padding_value=tok.pad_token_id).to(device)
    mask=torch.arange(inputs.shape[1],device=device)[None,:]<lengths[:,None]
    kwargs={} if name=="bert" else {"use_cache":False}
    states=model(input_ids=inputs,attention_mask=mask.long(),**kwargs).last_hidden_state
    pooled=(states.float()*mask[:,:,None]).sum(1)/lengths[:,None]
    readout=states[:,0] if name=="bert" else states[torch.arange(len(ids),device=device),lengths-1]
    return torch.cat([pooled,readout.float()],dim=1)


def vectors_for(rows,tok,model,name,device):
    sequences=to_ids(rows,tok,name)
    bs={"openjev":24,"bert":48,"qwen":32,"smollm":48}[name] if device.type=="cuda" else 8
    order=sorted(range(len(rows)),key=lambda i:len(sequences[i]))
    sorted_outputs=[]
    with torch.inference_mode():
        for start in range(0,len(order),bs):
            ids=[sequences[i] for i in order[start:start+bs]]
            sorted_outputs.append(encode_batch(ids,tok,model,name,device).cpu())
            if (start//bs)%80==0:
                print(f"{name} encoded {start+len(ids)}/{len(rows)}",flush=True)
    out=torch.cat(sorted_outputs)
    return out[torch.argsort(torch.tensor(order))]


def labelled(rows,actions):
    index={a:i for i,a in enumerate(actions)}
    y=torch.zeros((len(rows),len(actions)))
    complete=torch.tensor([bool(r["complete"]) for r in rows],dtype=torch.bool)
    for i,r in enumerate(rows):
        y[i,[index[a] for a in r["target"]]]=1
    return y,complete


def evaluate(prob,y,complete,threshold,actions):
    y, pred=y.bool(),prob.ge(threshold)
    def ratio(a,b):
        return float(a/b) if b else None
    def details(yy,pp):
        n=len(yy)
        if not n:
            return {"n":0}
        tp=(yy & pp).sum().item()
        fp=(~yy & pp).sum().item()
        fn=(yy & ~pp).sum().item()
        multi=yy.sum(1)>1
        empty=~yy.any(1)
        label_tp=(yy&pp).sum(0)
        label_support=yy.sum(0)>0
        label_denom=(yy.sum(0)+pp.sum(0)).clamp_min(1)
        return {"n":n,"true_positives":tp,"extra_orders":fp,"missed_orders":fn,
                "micro_precision":ratio(tp,tp+fp),"micro_recall":ratio(tp,tp+fn),"micro_f1":ratio(2*tp,2*tp+fp+fn),
                "macro_f1_supported":float((2*label_tp[label_support]/label_denom[label_support]).mean()) if label_support.any() else None,
                "supported_actions":int(label_support.sum()),"exact_set":float((yy==pp).all(1).float().mean()),
                "predicted_per_turn":float(pp.sum()/n),"reference_per_turn":float(yy.sum()/n),
                "extras_per_turn":fp/n,"misses_per_turn":fn/n,"multi_rows":int(multi.sum()),
                "multi_all_required_recall":ratio(((~yy|pp).all(1)&multi).sum().item(),multi.sum().item()),
                "multi_exact_set":ratio(((yy==pp).all(1)&multi).sum().item(),multi.sum().item()),
                "empty_rows":int(empty.sum()),"correct_empty_set":ratio((~pp.any(1)&empty).sum().item(),empty.sum().item())}
    pidx=torch.tensor([a.startswith("Physical examination/") for a in actions])
    full_y,full_pred=y[complete],pred[complete]
    partial,part_pred=y[~complete],pred[~complete]
    out={"complete":details(full_y,full_pred),
         "complete_test_items":details(full_y[:,~pidx],full_pred[:,~pidx]),
         "complete_exam_items":details(full_y[:,pidx],full_pred[:,pidx]),
         "partial_rows":len(partial),
         "partial_positive_recall":ratio((partial&part_pred).sum().item(),partial.sum().item())}
    return out


def best_threshold(p,y,c):
    yy=y[c].bool()
    def score(t):
        pp=p[c]>=t
        tp=int((pp&yy).sum())
        return (2*tp/max(1,int(pp.sum()+yy.sum())), -abs(int(pp.sum()-yy.sum())), t)
    return max((i/100 for i in range(1,100)),key=score)


def take(xs,indices,device):
    return xs[indices].to(device) if torch.is_tensor(xs) else [xs[i] for i in indices]


def scores(model, x, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(take(x,list(range(i,min(i+128,len(x)))),device)).sigmoid().cpu()
                          for i in range(0,len(x),128)])


class LowRankUpdate(nn.Module):
    def __init__(self,linear):
        super().__init__()
        self.base=linear
        self.down=nn.Linear(linear.in_features,8,bias=False,device=linear.weight.device)
        self.up=nn.Linear(8,linear.out_features,bias=False,device=linear.weight.device)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.base(x)+(2*self.up(self.down(x.float()))).to(x.dtype)


def attach_adapters(base,name):
    base.requires_grad_(False)
    layers=base.encoder.layer if name=="bert" else base.layers
    for layer in layers[-2:]:
        attn=layer.attention.self if name=="bert" else layer.self_attn
        for key in (("query","value") if name=="bert" else ("q_proj","v_proj")):
            setattr(attn,key,LowRankUpdate(getattr(attn,key)))
    return {k:p for k,p in base.named_parameters() if p.requires_grad}


def adapt(name,base,tok,model,groups,labels,actions,device,best_score,cut):
    params=attach_adapters(base,name)
    initial_head={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    best_head=initial_head
    best_adapter=None
    ys,complete=labels["train"]
    ids=to_ids(groups["train"],tok,name)
    opt=torch.optim.AdamW([{"params":list(params.values()),"lr":.0003},
                           {"params":model.parameters(),"lr":.00012}],weight_decay=.01)
    rng=random.Random(SEED+1)
    history=[]
    for epoch in (1,2):
        order=list(range(len(ids)))
        rng.shuffle(order)
        model.train()
        loss_sum=0.
        for start in range(0,len(order),24):
            batch=order[start:start+24]
            vec=encode_batch([ids[i] for i in batch],tok,base,name,device)
            loss=set_loss(model(vec),ys[batch].to(device),complete[batch].to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([*params.values(),*model.parameters()],5.)
            opt.step()
            loss_sum+=float(loss.detach())*len(batch)
        cal_x=vectors_for(groups["calibration"],tok,base,name,device)
        prob=scores(model,cal_x,device)
        cy,cc=labels["calibration"]
        t=best_threshold(prob,cy,cc)
        score=evaluate(prob,cy,cc,t,actions)["complete"]["micro_f1"] or 0
        history.append({"epoch":epoch,"train_loss":loss_sum/len(ids),"calibration_f1":score,"threshold":t})
        print(name,"adapter epoch",epoch,"calibration F1",round(score,4),flush=True)
        if score>best_score:
            best_score,cut=score,t
            best_adapter={k:v.detach().cpu().clone() for k,v in params.items()}
            best_head={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_head)
    if best_adapter:
        with torch.no_grad():
            for k,p in params.items():
                p.copy_(best_adapter[k])
    return best_head,best_adapter,cut,history,sum(v.numel() for v in params.values())


def state_id(row):
    return row.get("row_id") or (row["pmcid"],row["turn"])


def fit(name,root,out,device,baseline_checkpoint=None):
    if name=="decision_context":
        from decision_context import fit as fit_decision_context
        return fit_decision_context(root,out,device,baseline_checkpoint)
    if name=="context_gru":
        from context_gru import fit as fit_context_gru
        return fit_context_gru(root,out,device)
    if (root/"tool_catalog.json").is_file():
        from tool_selector import fit as fit_tool_policy
        if baseline_checkpoint:
            raise ValueError("This dataset has its own matched name-only comparison; omit --baseline-checkpoint")
        return fit_tool_policy(name,root,out,device)
    begin=time.monotonic()
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    actions=read_json(root/"actions.json")
    groups=dataset(root)
    evaluation=[group for group in groups if group!="train"]
    labels={k:labelled(rows,actions) for k,rows in groups.items()}
    cfg={"arm":name,"actions":actions,"seed":SEED,"backbone":MODELS.get(name),"pretrained_backbone_frozen":name!="decision",
         "train_sha256":None}
    with (root/"train.jsonl").open("rb") as stream:
        cfg["train_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
    if name=="decision":
        df=Counter(w for r in groups["train"] for w in terms(r))
        vocab={w:i for i,w in enumerate(sorted(w for w,n in df.items() if n>=3))}
        idf=[1+math.log((1+len(groups["train"]))/(1+df[w])) for w in vocab]
        cfg.update(vocab=vocab,idf=idf)
        x={k:sparse_vectorize(rows,vocab,idf) for k,rows in groups.items()}
        model=DecisionModel(len(vocab),len(actions))
        lr=.003
    else:
        tok,base,_=backbone(name,device)
        if name=="openjev":
            cfg["verified_text_tensors"]=base.verified_text_tensors
        # Encode duplicated audit/test states once, keeping labels outside representation.
        unique={}
        for rows in groups.values():
            for r in rows:
                existing=unique.setdefault(state_id(r),r)
                if existing is not r and state_fields(existing)!=state_fields(r):
                    raise ValueError(f"Same row ID represents different pre-order states: {state_id(r)}")
        idx={key:i for i,key in enumerate(unique)}
        features=vectors_for(list(unique.values()),tok,base,name,device)
        if name=="openjev":
            del base
            if device.type=="cuda":
                torch.cuda.empty_cache()
        x={k:features[[idx[state_id(r)] for r in rows]] for k,rows in groups.items()}
        cfg["width"]=features.shape[1]
        del features,unique
        model=SetHead(cfg["width"],len(actions))
        lr=.001
    if baseline_checkpoint and name!="decision":
        frozen_eval={g:x[g] for g in evaluation}
    y,c=labels["train"]
    bias=(y.sum(0)/len(y)).clamp(.002,.35).logit()
    with torch.no_grad():
        (model.head[-1] if name=="decision" else model[-1]).bias.copy_(bias)
    model.to(device)
    cfg["trainable_parameters"]=sum(w.numel() for w in model.parameters() if w.requires_grad)
    optim=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    order=list(range(len(y)))
    best_score=-1
    history=[]
    state=None
    for epoch in range(1,17):
        rng.shuffle(order)
        model.train()
        total=0
        for start in range(0,len(order),64):
            batch=order[start:start+64]
            logits=model(take(x["train"],batch,device))
            loss=set_loss(logits,y[batch].to(device),c[batch].to(device))
            optim.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5)
            optim.step()
            total+=float(loss.detach())*len(batch)
        prob=scores(model,x["calibration"],device)
        cy,cc=labels["calibration"]
        threshold=best_threshold(prob,cy,cc)
        cal=evaluate(prob,cy,cc,threshold,actions)["complete"]["micro_f1"] or 0
        history.append({"epoch":epoch,"train_loss":total/len(y),"calibration_f1":cal,"threshold":threshold})
        print(name,"head epoch",epoch,"calibration F1",round(cal,4),flush=True)
        if cal>best_score:
            best_score,best_epoch,cut=cal,epoch,threshold
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch-best_epoch>=4:
            break
    model.load_state_dict(state)
    adapter_state=None
    adapter_history=[]
    if name in ("bert","smollm","qwen"):
        state,adapter_state,cut,adapter_history,adapter_count=adapt(name,base,tok,model,groups,labels,actions,device,best_score,cut)
        cfg["adapter_parameters_tried"]=adapter_count
        if adapter_state:
            cfg.update(pretrained_backbone_frozen=False,adapter="rank8_query_value_last_two_blocks",
                       trainable_parameters=cfg["trainable_parameters"]+adapter_count)
            for g in evaluation:
                x[g]=vectors_for(groups[g],tok,base,name,device)
    cfg.update(epoch=best_epoch,threshold=cut)
    out.mkdir(parents=True,exist_ok=True)
    torch.save({"config":cfg,"state_dict":state,"adapter_state":adapter_state},out/(name+".pt"))
    result={"arm":name,"backbone":cfg["backbone"],"seed":SEED,"selected_epoch":best_epoch,
            "threshold":cut,"trainable_parameters":cfg["trainable_parameters"],"history":history,"splits":{},
            "adapter_history":adapter_history,"selected_adapter":cfg.get("adapter"),"verified_text_tensors":cfg.get("verified_text_tensors")}
    paired_scores={}
    for g in evaluation:
        prob=scores(model,x[g],device)
        result["splits"][g]=evaluate(prob,*labels[g],cut,actions)
        if baseline_checkpoint:
            paired_scores[g+"_new"]=prob.numpy()
            paired_scores[g+"_ids"]=[r["row_id"] for r in groups[g]]
        if g in ("test","intent_review"):
            with (out/(name+"_"+g+".jsonl")).open("w",encoding="utf-8") as f:
                for row,ps in zip(groups[g],prob):
                    orders=[actions[i] for i in torch.where(ps>=cut)[0].tolist()]
                    f.write(json.dumps({"pmcid":row["pmcid"],"turn":row["turn"],"orders":orders})+"\n")
    if baseline_checkpoint:
        import numpy as np
        old=torch.load(baseline_checkpoint,map_location="cpu",weights_only=True)
        old_cfg=old["config"]
        if old_cfg["arm"]!=name or old_cfg["actions"]!=actions or old_cfg["backbone"]!=cfg["backbone"]:
            raise ValueError("Incompatible SFT comparison checkpoint")
        if name=="decision":
            old_model=DecisionModel(len(old_cfg["vocab"]),len(actions))
        else:
            old_model=SetHead(old_cfg["width"],len(actions))
        old_model.load_state_dict(old["state_dict"])
        old_model.to(device)
        if old.get("adapter_state"):
            params=dict(base.named_parameters())
            with torch.no_grad():
                for k,value in old["adapter_state"].items():
                    params[k].copy_(value)
        elif name=="openjev" and old_cfg.get("verified_text_tensors")!=cfg["verified_text_tensors"]:
            raise ValueError("Pretrained text weights differ across OpenJev fits")
        for g in evaluation:
            if name=="decision":
                xx=sparse_vectorize(groups[g],old_cfg["vocab"],old_cfg["idf"])
            elif old.get("adapter_state"):
                xx=vectors_for(groups[g],tok,base,name,device)
            else:
                xx=frozen_eval[g]
            paired_scores[g+"_old"]=scores(old_model,xx,device).numpy()
        np.savez_compressed(out/(name+"_scores.npz"),**paired_scores)
        with baseline_checkpoint.open("rb") as stream:
            result["old_checkpoint_sha256"]=hashlib.file_digest(stream,"sha256").hexdigest()
        result["old_threshold"]=old_cfg["threshold"]
    result["elapsed_seconds"]=round(time.monotonic()-begin,1)
    write_json(out/(name+"_metrics.json"),result)
    print(name, "finished",result["elapsed_seconds"],"seconds",flush=True)


class OrderSetAgent:
    def __init__(self,checkpoint,device=None,operating_point=None,*,clinical_catalog=False,descriptions_only=False):
        self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
        self.clinical_catalog = ck.get("clinical_catalog")
        pinned_menu = ck["config"].get("catalog_profile") == "clinical_few_examples"
        semantic_menu = ck["config"].get("mode") == "semantic_order_rlcd"
        chart_menu = ck["config"].get("mode") == "mimic_chart_decision_v1"
        if chart_menu:
            self.clinical_catalog = ck["config"]["tools"]
            if descriptions_only:
                raise ValueError("Chart decision checkpoints use the embedded category descriptions and aliases")
        if semantic_menu:
            from clinical_catalog import catalog_digest
            cfg = ck["config"]
            if (catalog_digest(cfg["tools"]) != cfg["catalog_sha256"] or cfg["tools"] != ck["parent"]["config"]["tools"]
                    or cfg["actions"] != [t["action"] for t in cfg["tools"]]):
                raise ValueError("Semantic checkpoint catalog differs from the fitted tool order or descriptions")
            if descriptions_only:
                raise ValueError("This semantic checkpoint was fitted with its embedded tool descriptions and aliases")
            self.clinical_catalog = cfg["tools"]
        if pinned_menu:
            from clinical_catalog import catalog_digest
            if not self.clinical_catalog or catalog_digest(self.clinical_catalog) != ck["config"]["clinical_catalog_sha256"]:
                raise ValueError("The embedded few-example menu differs from the fitted menu")
        if (clinical_catalog and not pinned_menu and not semantic_menu and not chart_menu) or descriptions_only:
            from clinical_catalog import use_clinical_catalog
            self.clinical_catalog = use_clinical_catalog(ck, descriptions_only=descriptions_only)
            if descriptions_only and self.clinical_catalog is None:
                raise ValueError("Category descriptions require an 82-category hospital hash checkpoint")
        self.cfg=cfg=ck["config"]
        self.name=cfg["arm"]
        if self.name=="openjev" and not cfg.get("verified_text_tensors"):
            raise ValueError("This OpenJev checkpoint lacks verification of the pretrained text tower")
        if operating_point:
            policy=read_json(Path(operating_point))
            if policy["arm"]!=self.name or policy["checkpoint_sha256"]!=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest():
                raise ValueError("Operating point was calibrated for a different checkpoint")
            cfg["threshold"]=policy["threshold"]
            if (semantic_menu or chart_menu) and "test_threshold" in policy:
                cfg["test_threshold"] = policy["test_threshold"]
        if chart_menu:
            from mimic_decision_model import ChartDecisionPolicy
            self.tool_policy = ChartDecisionPolicy(ck, self.device)
            return
        if semantic_menu:
            from semantic_router import SemanticOrderAgent
            self.tool_policy=SemanticOrderAgent(ck,self.device)
            return
        if cfg.get("mode")=="skip_order_guard":
            from skip_order_guard import GuardOrderAgent
            self.tool_policy=GuardOrderAgent(ck,self.device)
            return
        if cfg.get("mode")=="skip_order_rsi":
            from skip_order_model import SkipOrderAgent
            self.tool_policy=SkipOrderAgent(ck,self.device)
            return
        if cfg.get("mode")=="large_decision_rsi":
            from large_rsi_model import LargeOrderAgent
            self.tool_policy=LargeOrderAgent(ck,self.device)
            return
        if cfg.get("mode")=="legacy42_medium_rlcd":
            from legacy42_model import LegacyMediumOrderAgent
            self.tool_policy=LegacyMediumOrderAgent(ck,self.device)
            return
        if cfg.get("mode")=="order_set_refined_rlcd":
            from rlcd_refinement import RefinedOrderAgent
            self.tool_policy=RefinedOrderAgent(ck,self.device)
            return
        if cfg.get("mode")=="order_set_rlcd":
            from rlcd_model import RLCDOrderAgent
            self.tool_policy=RLCDOrderAgent(ck,self.device)
            return
        if cfg.get("mode")=="order_set_rsi":
            from rsi_policy import RSIOrderAgent
            self.tool_policy=RSIOrderAgent(ck,self.device)
            return
        if cfg.get("mode")=="context_gru":
            from context_gru import ContextToolAgent
            self.tool_policy=ContextToolAgent(ck,self.device)
            return
        if cfg.get("mode")=="reasoning_tools":
            from tool_selector import ReasoningToolAgent
            self.tool_policy=ReasoningToolAgent(ck,self.device)
            return
        if self.name=="decision":
            self.model=DecisionModel(len(cfg["vocab"]),len(cfg["actions"]))
        else:
            if tuple(cfg["backbone"])!=MODELS[self.name]:
                raise ValueError("Pretrained revision mismatch")
            self.tok,self.base,_=backbone(self.name,self.device)
            if ck.get("adapter_state"):
                params=attach_adapters(self.base,self.name)
                with torch.no_grad():
                    for k,v in ck["adapter_state"].items():
                        params[k].copy_(v)
            self.model=SetHead(cfg["width"],len(cfg["actions"]))
        self.model.load_state_dict(ck["state_dict"])
        self.model.to(self.device).eval()

    def choose(self,row):
        if hasattr(self,"tool_policy"):
            return self.tool_policy.choose(row)
        if not isinstance(row.get("reasoning"),str) or not row["reasoning"].strip():
            raise ValueError("The current doctor's reasoning is required")
        if self.name=="decision":
            x=sparse_vectorize([row],self.cfg["vocab"],self.cfg["idf"])
        else:
            x=vectors_for([row],self.tok,self.base,self.name,self.device)
        p=scores(self.model,x,self.device)[0]
        chosen=[self.cfg["actions"][i] for i in torch.where(p>=self.cfg["threshold"])[0].tolist()]
        return {"test_categories":[a for a in chosen if not a.startswith("Physical examination/")],
                "physical_examinations":[a.split("/",1)[1] for a in chosen if a.startswith("Physical examination/")]}


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("command",choices=["fit","predict"])
    cli.add_argument("--arm",choices=["decision","decision_context","context_gru",*MODELS])
    cli.add_argument("--data",type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--checkpoint",type=Path)
    cli.add_argument("--baseline-checkpoint",type=Path,help="Score the corresponding original checkpoint on the same evaluation states")
    cli.add_argument("--operating-point",type=Path,help="Optional calibrated cutoff for this checkpoint")
    menu=cli.add_mutually_exclusive_group()
    menu.add_argument("--checkpoint-catalog",action="store_true",
                     help="For predict, reproduce the original checkpoint menu instead of the current 82-category clinical catalog")
    menu.add_argument("--category-descriptions-only",action="store_true",
                      help="For predict, encode just the L1/L2 name and clinical description of each test category")
    source=cli.add_mutually_exclusive_group()
    source.add_argument("--state",type=Path,help="JSON state with reasoning and optional prior_history, prior_workup and current turn.")
    source.add_argument("--reasoning",help="Current doctor reasoning as plain text")
    a=cli.parse_args()
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    if a.command=="fit":
        fit(a.arm,a.data,a.out,device,a.baseline_checkpoint)
    else:
        if not a.state and not a.reasoning:
            cli.error("predict needs --reasoning or --state")
        row={"reasoning":a.reasoning} if a.reasoning is not None else read_json(a.state)
        print(json.dumps(OrderSetAgent(a.checkpoint,device,a.operating_point,
                                      clinical_catalog=not a.checkpoint_catalog,
                                      descriptions_only=a.category_descriptions_only).choose(row)))
