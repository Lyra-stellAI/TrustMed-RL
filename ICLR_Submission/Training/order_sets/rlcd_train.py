"""Two-stage RL for calibrated multilabel tool decisions, with matched controls."""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from decision_context import digest
from experiment import read_json, write_json
from rlcd_data import KEYS, OUT, parent_path, prepare, save_pt
from rlcd_model import CalibratedSelector, VIEWS, affine, marginal
from rsi_feedback import run_lock
from rsi_learning import cutoff_at_count


PROTOCOL = {"seeds":[41,73,101],"primary_seed":41,"warmup_epochs":6,"continuation_epochs":5,
            "batch_size":256,"draws":4,"policy_weight":.3,"kl_weight":.04,
            "warmup_lr":.002,"continuation_lr":.001,"actor_lr":.003,
            "weight_decay":.005,"gradient_clip":5.,"views":list(VIEWS)}


def route_losses(z, y):
    return F.binary_cross_entropy_with_logits(z,y.float().unsqueeze(1).expand_as(z),reduction="none").sum(-1)


def objective(losses, log_pi, valid, arm, draws=None):
    pi = log_pi.exp()
    kl = (pi*(log_pi+valid.sum(1,keepdim=True).float().log())).sum(1).mean()
    if arm=="exact":
        readout = (pi.detach()*losses).sum(1).mean()
        policy = (pi*losses.detach()).sum(1).mean()
    else:
        if draws is None:
            draws = torch.multinomial(pi.detach(),PROTOCOL["draws"],replacement=True)
        chosen = losses.gather(1,draws)
        readout = chosen.mean()
        if arm in ("stage1","readout"):
            return readout,kl
        reward = -chosen.detach()
        advantage = reward - (reward.sum(1,keepdim=True)-reward)/(draws.size(1)-1)
        policy = -(advantage*log_pi.gather(1,draws)).mean()
    return readout+PROTOCOL["policy_weight"]*(policy+PROTOCOL["kl_weight"]*kl),kl


def fit(net, data, arm, seed, epochs):
    torch.manual_seed(seed)
    actor = list(net.actor.parameters())
    for p in actor:
        p.requires_grad_(arm in ("rlcd","exact"))
    groups = [{"params":[p for n,p in net.named_parameters() if not n.startswith("actor.")],
               "lr":PROTOCOL["warmup_lr" if arm=="stage1" else "continuation_lr"]}]
    if actor[0].requires_grad:
        groups.append({"params":actor,"lr":PROTOCOL["actor_lr"]})
    opt = torch.optim.AdamW(groups,weight_decay=PROTOCOL["weight_decay"])
    n = len(data["y"])
    logs = []
    for epoch in range(epochs):
        gen = torch.Generator().manual_seed(seed+1000+epoch)
        order = torch.randperm(n,generator=gen).to(data["y"].device)
        totals = torch.zeros(3,device=order.device)
        net.train()
        for idx in order.split(PROTOCOL["batch_size"]):
            b = {k:data[k][idx] for k in KEYS}
            z, lp = net(b)
            losses = route_losses(z,data["y"][idx])
            obj, kl = objective(losses,lp,b["valid"],arm)
            opt.zero_grad(set_to_none=True)
            obj.backward()
            actor_norm = (sum(p.grad.detach().square().sum() for p in actor if p.grad is not None)**.5
                          if actor[0].requires_grad else obj.new_zeros(()))
            torch.nn.utils.clip_grad_norm_(net.parameters(),PROTOCOL["gradient_clip"])
            opt.step()
            totals += len(idx)*torch.stack(((lp.exp()*losses).sum(1).mean().detach(),kl.detach(),actor_norm))
        expected,kl,grad = (totals/n).tolist()
        if not all(map(math.isfinite,(expected,kl,grad))):
            raise FloatingPointError(f"Nonfinite {arm} training")
        logs.append({"epoch":epoch+1,"expected_set_nll":expected,"kl_to_uniform":kl,"actor_grad_norm":grad})
    return logs


@torch.inference_mode()
def predict(net, data, device):
    probs, route_nll, divergences = [], [], []
    net.eval()
    for i in range(0,len(data["y"]),256):
        sl = slice(i,i+256)
        b = {k:data[k][sl].to(device) for k in KEYS}
        z, lp = net(b)
        probs.append(marginal(z,lp).cpu())
        route_nll.append((lp.exp()*route_losses(z,data["y"][sl].to(device))).sum(1).cpu()/z.size(-1))
        divergences.append((lp.exp()*(lp+b["valid"].sum(1,keepdim=True).log())).sum(1).cpu())
    return torch.cat(probs),torch.cat(route_nll),torch.cat(divergences)


def fit_affine(p, y):
    z = torch.logit(p.double().clamp(1e-7,1-1e-7))
    y = y.double()
    log_scale = torch.zeros((),dtype=torch.float64,requires_grad=True)
    intercept = torch.zeros((),dtype=torch.float64,requires_grad=True)
    opt = torch.optim.LBFGS([log_scale,intercept],max_iter=60,line_search_fn="strong_wolfe",tolerance_grad=1e-11)
    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(z*log_scale.exp()+intercept,y)
        loss.backward()
        return loss
    opt.step(closure)
    return {"slope":float(log_scale.detach().exp()),"intercept":float(intercept.detach())}


def budget_cut(p, y, budget, fp_cap):
    values = p.numpy().ravel()
    truth = y.numpy().astype(bool).ravel()
    order = np.argsort(-values,kind="stable")
    ranked = values[order]
    ends = np.flatnonzero(np.r_[ranked[1:]!=ranked[:-1],True])+1
    counts = np.r_[0,ends[ends<=budget]]
    tp = np.r_[0,np.cumsum(truth[order])][counts]
    feasible = counts-tp<=fp_cap
    f1 = 2*tp/np.maximum(counts+truth.sum(),1)
    j = np.argmax(np.where(feasible,f1,-1))
    n = int(counts[j])
    cut = cutoff_at_count(ranked,n)
    if int((p>=cut).sum())!=n:
        raise ValueError("Threshold does not reproduce the selected order count.")
    return {"threshold":cut,"orders":n,"extra_orders":int(n-tp[j]),"f1":float(f1[j])}


def selection(p, cal, budget, fp_cap):
    fit_ids, cut_ids = cal["prob_fit"], cal["cut_fit"]
    params = fit_affine(p[fit_ids],cal["y"][fit_ids])
    cut = budget_cut(affine(p[cut_ids],**params),cal["y"][cut_ids],budget,fp_cap)
    return {"affine":params,**cut}


def cpu_state(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def train(device):
    prepare()
    manifest = read_json(OUT/"preparation.json")
    inputs = {"data":manifest["inputs"],"protocol":PROTOCOL,"trainer":digest(Path(__file__))}
    if (OUT/"selection.json").exists():
        frozen = read_json(OUT/"selection.json")
        if inputs!=frozen["inputs"] or any(digest(OUT/f)!=h for f,h in frozen["weights"].items()):
            raise ValueError("Frozen run has different inputs or checksums.")
        return
    parent = torch.load(parent_path(),weights_only=True,map_location="cpu")
    train_data, cal = [torch.load(OUT/f"prepared_{g}.pt",weights_only=True,map_location="cpu")
                       for g in ("train","calibration")]
    if not all(d["complete"].all().item() for d in (train_data,cal)) or not cal["cut_fit"].any() or not cal["prob_fit"].any():
        raise ValueError("Full supervision and nonempty calibration partitions are required.")
    train_data = {k:train_data[k].to(device) for k in (*KEYS,"y")}
    parent_p = cal["parent"].float().sigmoid().clamp(1e-7,1-1e-7)
    cfg = parent["config"]
    ref = cal["y"][cal["cut_fit"]]
    orders = parent_p[cal["cut_fit"]]>=cfg["threshold"]
    budget,fp_cap = min(int(ref.sum()),int(orders.sum())),int((orders&~ref).sum())
    records = {"rsi_platt":selection(parent_p,cal,budget,fp_cap),
               "rsi_deployed":{"threshold":cfg["threshold"],"affine":{"slope":1.,"intercept":0.}}}
    models = OUT/"models"
    models.mkdir(exist_ok=True)
    weights, logs = {}, {}
    for seed in PROTOCOL["seeds"]:
        seed_path = models/f"seed_{seed}.pt"
        if seed_path.exists():
            saved = torch.load(seed_path,weights_only=True,map_location="cpu")
            if saved["inputs"]!=inputs:
                raise ValueError("Seed checkpoint belongs to a different run.")
        else:
            start = time.monotonic()
            torch.manual_seed(seed)
            net = CalibratedSelector(len(cfg["actions"])).to(device)
            seed_logs = {"stage1":fit(net,train_data,"stage1",seed,PROTOCOL["warmup_epochs"])}
            states, params = {"stage1":cpu_state(net)},{}
            for arm in ("stage1","readout","rlcd","exact"):
                if arm!="stage1":
                    net.load_state_dict(states["stage1"])
                    seed_logs[arm] = fit(net,train_data,arm,seed+10_000,PROTOCOL["continuation_epochs"])
                    states[arm] = cpu_state(net)
                p, _, _ = predict(net,cal,device)
                params[arm] = selection(p,cal,budget,fp_cap)
                print(f"seed {seed} {arm} complete ({time.monotonic()-start:.0f}s)  {seed_logs[arm][-1]}",flush=True)
            saved = {"inputs":inputs,"states":states,"parameters":params,"logs":seed_logs}
            save_pt(seed_path,saved)
        weights[seed_path.relative_to(OUT).as_posix()] = digest(seed_path)
        records[str(seed)] = saved["parameters"]
        logs[str(seed)] = saved["logs"]
        if seed==PROTOCOL["primary_seed"]:
            chosen = saved["parameters"]["rlcd"]
            c = {"mode":"order_set_rlcd","arm":"rlcd","actions":cfg["actions"],"tools":cfg["tools"],
                 "threshold":chosen["threshold"],"affine":chosen["affine"],"seed":seed}
            ck = models/"rlcd.pt"
            save_pt(ck,{"config":c,"parent":parent,"state_dict":saved["states"]["rlcd"]})
            weights[ck.relative_to(OUT).as_posix()] = digest(ck)
    write_json(OUT/"selection.json",{"inputs":inputs,"weights":weights,"parameters":records,"training":logs,
        "device":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU",
        "threshold_fit":{"orders_cap":budget,"extra_orders_cap":fp_cap,"reference_orders":int(ref.sum()),
                         "published_rsi_orders":int(orders.sum()),"turns":len(ref)}})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu",choices=("cuda","cpu"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    with run_lock(OUT):
        train(torch.device(args.device))
