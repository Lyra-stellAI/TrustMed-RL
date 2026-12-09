"""Fit six Skip-aware heads. Select the four deployment strategies before RL validation."""
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from decision_context import digest
from rlcd_data import save_pt
from rlcd_model import marginal
from rlcd_refine_heads import load_pt
from rlcd_refinement import add_rules, to_margin
from rlcd_rsi import mine
from rlcd_train import cpu_state, fit_affine, objective, route_losses
from rsi_feedback import case_bucket, run_lock
from rsi_learning import PhraseIndex
from skip_order_data import DATA, OUT, SKIP, read, write
from skip_order_features import PARENT, WORK
from skip_order_model import SkipSelector, calibrated_scores, decode, indices, project
from tool_catalog import PE


SEEDS = (41,73,101)
SIZES = ("medium","large")
SCOPES = ("joint","tests","exams")
SCHEDULE = (("stage1",3,.002),("rlcd",3,.001))
MED_CUT = (.20,.25,.30,.35,.40,.45,.50,.55,.60,.65,.70,.75,.80)
SKIP_CUT = (.30,.40,.50,.60,.70,.80,.90,.97,1.01)


def scope_data(data,cols,size):
    chunks = []
    for s in range(0,len(data["y"]),256):
        raw = {k:v[s:s+256] for k,v in data.items() if torch.is_tensor(v) and
               (size=="large" or k not in ("word_ids","event_kind"))}
        chunks.append(project(raw,cols))
    out = {k:torch.cat([b[k] for b in chunks]) for k in chunks[0]}
    y = data["y"][:,cols]
    out["y"] = torch.cat((y,~y.any(1,keepdim=True)),dim=1)
    return out


def fit_net(data,ix,net,seed,device):
    tensor = {k:v[ix].to(device) for k,v in data.items()}
    logs = []
    for stage,epochs,lr in SCHEDULE:
        actor_on = stage=="rlcd"
        net.core.actor.requires_grad_(actor_on)
        groups = [{"params":[p for n,p in net.named_parameters() if not n.startswith("core.actor.")],"lr":lr}]
        if actor_on:
            groups.append({"params":net.core.actor.parameters(),"lr":.003})
        opt = torch.optim.AdamW(groups,weight_decay=.005)
        for epoch in range(epochs):
            torch.manual_seed(seed+epoch+1000*actor_on)
            order = torch.randperm(len(ix),device=device)
            total = torch.zeros((),device=device)
            net.train()
            for idx in order.split(192):
                b = {k:v[idx] for k,v in tensor.items()}
                z, pi = net(b)
                nll = route_losses(z,b["y"])
                loss, _ = objective(nll,pi,b["valid"],stage)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                total += len(idx)*(pi.detach().exp()*nll.detach()).sum(1).mean()
            logs.append({"stage":stage,"epoch":epoch+1,"set_nll":float(total/len(ix))})
    return logs


@torch.inference_mode()
def margins(net,data,ids,device):
    net.eval()
    out = []
    for i in range(0,len(ids),192):
        ix = ids[i:i+192]
        z,lp = net({k:v[ix].to(device) for k,v in data.items() if k!="y"})
        out.append(to_margin(marginal(z,lp)))
    return np.concatenate(out)


def refine(hold,dev,y,dy,fi,di,cases,discovery,gate,actions):
    rules, log, tried, stalls = [], [], set(), 0
    def gate_loss(m):
        return float((np.logaddexp(0.,m[gate])-dy[gate]*m[gate]).sum(1).mean())
    for it in range(3):
        proposal, inspected = mine(hold,y,hold>=0.,fi,cases,discovery,actions,tried,stalls)
        tried.update(inspected)
        if not proposal:
            break
        best = gate_loss(dev)
        accepted = []
        for scale in (.5,1.):
            candidate = [{**r,"weight":r["weight"]*scale} for r in proposal]
            score = gate_loss(add_rules(dev,di,candidate,actions))
            if score<best-1e-5:
                accepted,best = candidate,score
        log.append({"round":it+1,"proposed":len(proposal),"accepted":len(accepted),"gate_nll":best})
        if accepted:
            hold = add_rules(hold,fi,accepted,actions)
            dev = add_rules(dev,di,accepted,actions)
            rules.extend(accepted)
            stalls = 0
        else:
            stalls += 1
            if stalls==2:
                break
    return dev,rules,log


def calibrate(m, y, seen, mask, actions):
    # Fit one positive slope and intercept for each medical family and a separate one for Skip.
    slopes, offsets = np.ones(y.shape[1]),np.zeros(y.shape[1])
    families = np.array(["skip" if a==SKIP else "exams" if a.startswith(PE) else "tests" for a in actions])
    live = np.column_stack((~seen,np.ones(len(seen),bool)))
    for family in set(families):
        c = families==family
        eligible = live[mask][:,c]
        z = torch.from_numpy(m[mask][:,c][eligible])
        yy = torch.from_numpy(y[mask][:,c][eligible])
        if not len(yy) or yy.all() or not yy.any():
            continue
        params = fit_affine(z.sigmoid(),yy)
        slopes[c],offsets[c] = params["slope"],params["intercept"]
    return {"slope":slopes.tolist(),"intercept":offsets.tolist()}


def key(y,pred):
    tp = int((y & pred).sum())
    fp = int((~y & pred).sum())
    fn = int((y & ~pred).sum())
    return (int((y==pred).all(1).sum()),2*tp/max(1,2*tp+fp+fn),-fp)


def cuts(params, scopes, names):
    return {s:{"medical":[params["exam_cut" if a.startswith(PE) else "test_cut"] for a in names[s]],
               "skip":params[s+"_skip"]} for s in scopes}


def optimize(probs,y,scopes,names):
    variables = ["test_cut","exam_cut"]+[s+"_skip" for s in scopes]
    def predict(opts):
        thresholds = cuts(opts,scopes,names)
        return np.column_stack([decode(probs[s],thresholds[s]) for s in scopes])
    best = None
    for skip_start in (.55,.90,1.01):
        opts = {v:.50 if v.endswith("_cut") else skip_start for v in variables}
        for _ in range(4):
            before = opts.copy()
            for var in variables:
                opts[var] = max((opts[var],*(MED_CUT if var.endswith("_cut") else SKIP_CUT)),
                                key=lambda val:key(y,predict({**opts,var:val})))
            if before==opts:
                break
        rank = key(y,predict(opts))
        if best is None or rank>best[0]:
            best = (rank,opts.copy())
    return cuts(best[1],scopes,names),best[1]


def train(device):
    tr,cal = (load_pt(WORK/(g+".pt")) for g in ("train","calibration"))
    if set(tr["pmcid"]) & set(cal["pmcid"]):
        raise ValueError("Training and development case overlap.")
    parent = load_pt(PARENT)["parent"]
    actions = parent["config"]["actions"]
    names = {s:[actions[j] for j in indices(actions,s)] for s in SCOPES}
    if names["tests"]+names["exams"]!=actions:
        raise ValueError("Unexpected category order.")
    neural = np.flatnonzero(np.array(tr["partition"])=="neural")
    feedback = np.flatnonzero(np.array(tr["partition"])=="feedback")
    partition = np.asarray(cal["partition"])
    gate = partition=="promotion"
    cutsplit = partition=="threshold"
    discovery = np.asarray([case_bucket(tr["pmcid"][i],"skip-rsi-discovery-v1",2)==0 for i in feedback])
    ids = np.array(tr["pmcid"])[feedback]
    fi = PhraseIndex([tr["reasoning"][i] for i in feedback])
    di = PhraseIndex(cal["reasoning"],set(fi.terms))
    model_dir = OUT/"models"
    model_dir.mkdir(exist_ok=True)
    inputs = {g:digest(WORK/(g+"_features.json")) for g in ("train","calibration")}
    inputs.update(parent=digest(PARENT),trainer=digest(Path(__file__)),
                  model=digest(Path(__file__).with_name("skip_order_model.py")))
    summary = {"inputs":inputs,"seeds":list(SEEDS),"schedule":list(SCHEDULE),
               "device":str(torch.cuda.get_device_name(device) if device.type=="cuda" else device),
               "train_partitions":dict(Counter(tr["partition"])),"dev_partitions":dict(Counter(partition)),
               "models":{},"seed_comparisons":{}}
    for size in SIZES:
        for scope in SCOPES:
            cols = indices(actions,scope)
            training,development = scope_data(tr,cols,size),scope_data(cal,cols,size)
            for seed in SEEDS:
                dest = WORK/f"{size}_{scope}_{seed}.pt"
                if dest.exists() and load_pt(dest)["inputs"]==inputs:
                    continue
                print("Training",size,scope,seed,flush=True)
                start = time.monotonic()
                torch.manual_seed(seed)
                net = SkipSelector(size,len(cols)).to(device)
                logs = fit_net(training,neural,net,seed,device)
                hold = margins(net,training,feedback,device)
                dev = margins(net,development,np.arange(len(partition)),device)
                labels = names[scope]+[SKIP]
                dy = development["y"].numpy()
                dev,rules,rounds = refine(hold,dev,training["y"][feedback].numpy(),dy,fi,di,ids,discovery,gate,labels)
                seen = development["seen"].numpy()
                h = {"scope":scope,"rules":rules,"affine":calibrate(dev,dy,seen,partition=="probability",labels),
                     "state":cpu_state(net),"parameters":sum(p.numel() for p in net.parameters())}
                p = torch.from_numpy(calibrated_scores(dev,seen,h))
                save_pt(dest,{"inputs":inputs,"head":h,"logs":logs,"rsi":rounds,"p":p})
                print("Saved",dest.name,"RSI rules",len(rules),"seconds",round(time.monotonic()-start),flush=True)
                del net
            del training,development
        y = cal["y"].numpy()
        for strategy,scopes in (("joint",("joint",)),("split",("tests","exams"))):
            arm = f"{size}_{strategy}"
            candidates = []
            for seed in SEEDS:
                recs = {s:load_pt(WORK/f"{size}_{s}_{seed}.pt") for s in scopes}
                p = {s:r["p"].numpy() for s,r in recs.items()}
                thresholds,settings = optimize({s:x[cutsplit] for s,x in p.items()},y[cutsplit],scopes,names)
                pred = np.column_stack([decode(p[s][gate],thresholds[s]) for s in scopes])
                rank = key(y[gate],pred)
                candidates.append((rank,seed,thresholds,settings))
            rank,seed,thresholds,settings = max(candidates,key=lambda c:c[0])
            summary["seed_comparisons"][arm] = [{"seed":int(c[1]),"dev_exact_count":c[0][0],
                                                  "dev_micro_f1":c[0][1],"thresholds":c[3]} for c in candidates]
            heads,logs = [],{}
            for s in scopes:
                rec = load_pt(WORK/f"{size}_{s}_{seed}.pt")
                heads.append({**rec["head"],"threshold":thresholds[s]})
                logs[s] = {"training":rec["logs"],"rsi":rec["rsi"],"rules":len(rec["head"]["rules"])}
            dest = model_dir/(arm+".pt")
            cfg = {"arm":arm,"mode":"skip_order_rsi","size":size,"strategy":strategy,"seed":seed}
            save_pt(dest,{"config":cfg,"parent":parent,"heads":heads})
            summary["models"][arm] = {"file":dest.relative_to(OUT).as_posix(),"sha256":digest(dest),
                    "seed":seed,"thresholds":settings,"gate_exact_count":rank[0],
                    "parameters":sum(h["parameters"] for h in heads),"logs":logs}
            if strategy=="split":
                for h in heads:
                    single = model_dir/(size+"_"+h["scope"]+".pt")
                    save_pt(single,{"config":{**cfg,"arm":size+"_"+h["scope"],"strategy":h["scope"]},
                                    "parent":parent,"heads":[h]})
            print("Selected",arm,seed,settings,flush=True)
    write(OUT/"selection.json",summary)


if __name__=="__main__":
    torch.set_num_threads(3)
    with run_lock(OUT):
        train(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
