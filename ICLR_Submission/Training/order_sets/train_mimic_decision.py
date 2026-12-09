"""Train a 103-category decision model locally on every eligible MIMIC-IV chart day."""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from experiment import write_json
from mimic_decision_model import DecisionModel, MimicEncoder, loss_per_view
from tool_catalog import tool_text
from tool_selector import encode


def save(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def initialize(menu_file, device):
    parent = torch.load(menu_file, map_location="cpu", weights_only=True)["parent"]
    cfg = parent["config"]
    tools = encode([tool_text(a) for a in cfg["tools"]], "decision", "cpu")
    if not torch.equal(tools, parent["tool_vectors"]):
        raise ValueError("Tool description vectors differ from the native action menu")
    config = {k: cfg[k] for k in ("tools", "legacy_arguments", "actions")}
    config.update(mode="mimic_chart_decision_v1", arm="chart_decision", threshold=None, seed=41)
    return DecisionModel(len(config["actions"])).to(device), tools.to(device), config


def learning_step(model, features, y, known, tools, anchor=None, pair_weighted=False):
    z, policy = model(features, tools)
    losses = loss_per_view(z, y, known)
    mass = known.sum(1).float() if pair_weighted else known.any(1).float()
    mass = mass/mass.sum().clamp_min(1.)
    if anchor is None:
        # An expert over available views derived from the per-view proper scores.
        expert = (-losses.detach()/.1).masked_fill(~features["valid"], -1e9).softmax(1)
        readout = (losses*policy.detach().exp()).sum(1)
        actor = -(expert*policy).sum(1)
        obj = (mass*(readout+.3*actor)).sum()
    else:
        draws = torch.multinomial(policy.detach().exp(), 4, replacement=True)
        chosen = losses.gather(1, draws)
        reward = -chosen.detach()
        advantage = reward - (reward.sum(1, keepdim=True)-reward)/3
        with torch.no_grad():
            ref = model.routing(features, anchor)
        kl = (policy.exp()*(policy-ref)).sum(1)
        policy_loss = -(advantage*policy.gather(1, draws)).mean(1)
        obj = (mass*(chosen.mean(1)+.3*(policy_loss+.04*kl))).sum()
    return obj, (mass*(losses.detach()*policy.detach().exp()).sum(1)).sum()


def load_part(path, device):
    with np.load(path) as data:
        result = {}
        for k in data.files:
            a = data[k]
            if a.dtype == np.uint64:
                a = a.view(np.int64)
            result[k] = torch.from_numpy(a).to(device)
    return result


def train(states, out, catalog, device, batch_size, initialize_with=None):
    torch.manual_seed(41)
    torch.set_float32_matmul_precision("high")
    torch.set_num_threads(4)
    manifest = json.loads((states/"manifest.json").read_text())
    model, tools, cfg = initialize(catalog, device)
    if initialize_with is not None:
        initial = torch.load(initialize_with, map_location="cpu", weights_only=True)
        if initial["config"]["actions"] != cfg["actions"] or not torch.equal(initial["tool_vectors"], tools.cpu()):
            raise ValueError("Pretraining initialization uses a different native tool vocabulary")
        model.load_state_dict(initial["state_dict"])
        if "pretraining_corpus" in initial["config"]:
            cfg["pretraining_corpus"] = initial["config"]["pretraining_corpus"]
    if cfg["actions"] != manifest["actions"]:
        raise ValueError("The pretraining vocabulary and the native checkpoint differ")
    encoder = MimicEncoder(cfg["actions"], manifest["scope_masks"], device)
    out.mkdir(parents=True, exist_ok=True)
    report = {"parameters": sum(p.numel() for p in model.parameters()), "device": str(device),
              "batch_size": batch_size, "patients": manifest["patients_with_targets"], "stages": {}}
    start = time.monotonic()
    for name, is_rl in (("sft", False), ("rlcd", True)):
        complete = out/(name+".pt")
        if complete.is_file():
            ck = torch.load(complete, map_location="cpu", weights_only=True)
            model.load_state_dict(ck["state_dict"])
            report["stages"][name] = ck["training"]
            continue
        anchor = copy.deepcopy(model.actor).requires_grad_(False).eval() if is_rl else None
        opt = torch.optim.AdamW(model.parameters(), lr=.0002 if is_rl else .00055, weight_decay=.005)
        n, total, pair_count, steps = 0, 0., 0, 0
        stage_start = time.monotonic()
        before = model.pair.query[1].weight.detach().clone()
        parts = np.random.default_rng(419+is_rl).permutation(manifest["partitions"])
        for i, part in enumerate(parts):
            data = load_part(states/f"{part}.npz", device)
            eligible = torch.where(data["is_rl"] == is_rl)[0]
            order = eligible[torch.randperm(len(eligible), device=device)]
            loss_sum = torch.zeros((), device=device)
            pairs = torch.zeros((), device=device, dtype=torch.long)
            for ix in order.split(batch_size):
                if not len(ix):
                    continue
                b, y, known = encoder.batch(data, ix)
                objective, proper = learning_step(model, b, y, known, tools, anchor)
                opt.zero_grad(set_to_none=True)
                objective.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step()
                loss_sum += proper * len(ix)
                pairs += known.sum()
                steps += 1
            n += len(order)
            total += loss_sum.item()
            pair_count += int(pairs.item())
            if not math.isfinite(total):
                raise FloatingPointError(f"Nonfinite training loss during {name}")
            if i == 0 or (i+1)%8 == 0:
                print(f"{name} partitions {i+1}/{len(parts)}, {n:,} states, proper loss {total/max(n,1):.5f}", flush=True)
        expected = manifest["rl_states"] if is_rl else manifest["states"]-manifest["rl_states"]
        delta = (model.pair.query[1].weight.detach()-before).norm().item()
        if n != expected or not delta > 0 or not math.isfinite(delta):
            raise ValueError("Failed state coverage or parameter update check")
        metrics = {"states": n, "known_pairs": pair_count, "steps": steps, "mean_per_view_proper_loss": total/n,
                   "patients": manifest["rl_patients"] if is_rl else manifest["patients_with_targets"]-manifest["rl_patients"],
                   "query_weight_change_l2": delta, "seconds": round(time.monotonic()-stage_start, 1)}
        report["stages"][name] = metrics
        save(complete, {"config": cfg, "state_dict": model.cpu().state_dict(), "tool_vectors": tools.cpu(), "training": metrics})
        model.to(device)
    if sum(s["states"] for s in report["stages"].values()) != manifest["states"]:
        raise ValueError("Incomplete full-release pass")
    report["seconds_this_invocation"] = round(time.monotonic()-start, 1)
    write_json(out/"pretraining.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("states", "out", "catalog"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--initialize-with", type=Path, help="Initialize chart-day training from a compatible source-code pretraining checkpoint")
    p.add_argument("--native", type=Path, help="Also fit and evaluate on the prepared patient-disjoint native splits")
    args = p.parse_args()
    train(args.states, args.out, args.catalog, torch.device(args.device), args.batch, args.initialize_with)
    if args.native:
        from finetune_mimic_decision import run
        run(argparse.Namespace(native=args.native,catalog=args.catalog,pretrained=args.out/"rlcd.pt",
                               out=args.out/"transfer",epochs=12,device=args.device))
