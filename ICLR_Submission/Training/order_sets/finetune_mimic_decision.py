"""Paired transfer experiment on native doctor states. Fit thresholds only on calibration patients."""
import argparse
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from experiment import write_json
from mimic_decision_model import probabilities
from tool_catalog import PE
from train_mimic_decision import initialize, learning_step, save


def cut(p, y):
    # Prefer the best complete-label F1 within the observed calibration order budget.
    y = y.flatten().bool()
    p, ix = p.flatten().sort(descending=True, stable=True)
    ends = torch.where(torch.cat((p[1:] != p[:-1], torch.ones(1, dtype=torch.bool))))[0]+1
    ends = ends[ends <= int(y.sum())]
    if not len(ends):
        return 1.000001
    tp = y[ix].long().cumsum(0)[ends-1]
    i = int((2*tp/(y.sum()+ends)).argmax())
    return float(p[ends[i]-1]) if tp[i] else 1.000001


def statistics(p, y, cuts, exam):
    y = y.bool()
    selected = p >= torch.where(exam, cuts[1], cuts[0])
    def scores(scope):
        pred, target = selected[:, scope], y[:, scope]
        tp, chosen, gold = int((pred & target).sum()), int(pred.sum()), int(target.sum())
        return {"true_positives":tp, "selected":chosen, "reference_positives":gold,
                "precision":tp/max(1,chosen), "recall":tp/max(1,gold), "f1":2*tp/max(1,chosen+gold)}
    return {"states":len(y), "joint":scores(torch.ones_like(exam)), "tests":scores(~exam), "exams":scores(exam),
            "nll":float(F.binary_cross_entropy(p.clamp(1e-7,1.-1e-7),y.float())),
            "brier":float((p-y.float()).square().mean())}


def features(data, ix, device):
    return {k:data[k][ix].to(device) for k in ("x","matches","evidence","valid","ledger","turn")}


@torch.inference_mode()
def predict(model, data, tools, device):
    model.eval()
    chunks = []
    for start in range(0,len(data["y"]),256):
        b = features(data, slice(start,start+256), device)
        chunks.append(probabilities(*model(b,tools)).cpu())
    return torch.cat(chunks)


def run(args):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    groups = json.loads((args.native/"groups.json").read_text())
    data = {g:torch.load(args.native/(g+".pt"),map_location="cpu",weights_only=True) for g in groups["groups"]}
    cal = data["calibration"]
    evaluation = ("rl_validation", "rl_validation_extended")
    info = {"seed":41, "epochs_per_arm":args.epochs, "groups":groups, "arms":{}}
    for arm in getattr(args, "arms", ("scratch", "mimic")):
        torch.manual_seed(41)
        model, tools, cfg = initialize(args.catalog, device)
        if arm == "mimic":
            pretrained = torch.load(args.pretrained, map_location="cpu", weights_only=True)
            if pretrained["config"]["actions"] != cfg["actions"] or not torch.equal(pretrained["tool_vectors"],tools.cpu()):
                raise ValueError("MIMIC and native tool inputs differ")
            model.load_state_dict(pretrained["state_dict"])
            if "pretraining_corpus" in pretrained["config"]:
                cfg["pretraining_corpus"] = pretrained["config"]["pretraining_corpus"]
        exam = torch.tensor([a.startswith(PE) for a in cfg["actions"]])
        opt = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.005)
        train = data["train"]
        best, history = -1., []
        for epoch in range(args.epochs):
            model.train()
            generator = torch.Generator().manual_seed(41000+epoch)
            for ix in torch.randperm(len(train["y"]),generator=generator).split(192):
                b = features(train, ix, device)
                objective, _ = learning_step(model,b,train["y"][ix].to(device),train["known"][ix].to(device),
                                              tools, pair_weighted=True)
                opt.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                opt.step()
            cp = predict(model, cal, tools, device)
            cuts = [cut(cp[:,scope],cal["y"][:,scope]) for scope in (~exam, exam)]
            metrics = statistics(cp,cal["y"],cuts,exam)
            score = metrics["joint"]["f1"]
            if not math.isfinite(metrics["nll"]):
                raise FloatingPointError("Nonfinite validation scores")
            history.append({"epoch":epoch+1, "calibration_f1":score, "cuts":cuts})
            if score > best:
                best, final_cuts, selected_epoch = score, cuts, epoch+1
                state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            print(arm, epoch+1, "calibration F1", round(score,4), flush=True)
        model.load_state_dict(state)
        cfg.update(threshold=final_cuts[1],test_threshold=final_cuts[0],arm="chart_decision_"+arm, objective="native_intent")
        save(args.out/(arm+".pt"),{"config":cfg,"state_dict":state,"tool_vectors":tools.cpu()})
        result = {g:statistics(predict(model,data[g],tools,device),data[g]["y"],final_cuts,exam) for g in evaluation}
        info["arms"][arm] = {"best_epoch":selected_epoch,"calibration":history,"thresholds":final_cuts,"evaluation":result}
    info["arms"]["released_a4"] = {"thresholds":groups["a4_thresholds"],"evaluation":{
        g:statistics(data[g]["a4"],data[g]["y"],groups["a4_thresholds"],exam) for g in evaluation}}
    write_json(args.out/"transfer.json",info)
    for arm, entry in info["arms"].items():
        print(arm, {g:round(m["joint"]["f1"],4) for g,m in entry["evaluation"].items()},flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("native","catalog","pretrained","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--arms",nargs="+",choices=("scratch","mimic"),default=("scratch","mimic"))
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    run(p.parse_args())
