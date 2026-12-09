"""Train one large action-set model on a frozen simulator menu, then freeze its operating point."""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from decision_context import ClinicalHash, digest
from experiment import labelled, read_json, write_json
from large_rsi_model import BINS, HIDDEN, TEXT_KEYS, WIDTH, LargeSelector, text_batch
from legacy42_data import CAPS, DATA as OLD_DATA, OUT as OLD_RUN
from rlcd_data import DATA as NEW_DATA, KEYS, OUT as NEW_PREP, save_pt
from rlcd_model import marginal
from rlcd_refine_heads import OUT as NEW_RUN, load_pt
from rlcd_rsi import development_partitions, improve
from rlcd_train import PROTOCOL, cpu_state, objective, route_losses
from rsi_feedback import ROOT, case_bucket, run_lock
from rsi_learning import PhraseIndex
from tool_catalog import DEFAULT_CAPS


OUT = ROOT / "analysis/order_tools_large_rsi_20261205"
SEEDS = (41, 73, 101)
FEATURES = (*KEYS, *TEXT_KEYS)
CODE = ("large_rsi_train.py", "large_rsi_model.py", "rlcd_train.py", "rlcd_model.py", "rlcd_refinement.py",
        "rlcd_rsi.py", "rlcd_refine_heads.py", "rsi_learning.py", "rsi_policy.py", "context_inputs.py", "context_gru.py")


class Menu:
    def __init__(self, n):
        if n not in (42, 82):
            raise ValueError("Use the 42- or 82-test menu.")
        self.n = n
        self.out = OUT / f"menu{n}"
        self.data = OLD_DATA if n == 42 else NEW_DATA
        self.medium = OLD_RUN if n == 42 else NEW_RUN
        self.export = (OLD_DATA if n == 42 else NEW_PREP) / "training_rows.jsonl"
        self.caps = CAPS if n == 42 else DEFAULT_CAPS
        self.prior = read_json(self.medium / "selection.json")
        self.catalog = read_json(self.data / "tool_catalog.json")
        self.actions = [t["action"] for t in self.catalog]
        counts = Counter(t["function"] for t in self.catalog)
        if counts != {"order_tests": n, "physical_examination": 21} or len(set(self.actions)) != n+21:
            raise ValueError("The saved tool catalog does not match the requested menu.")

    def medium_record(self, seed):
        key = f"{seed}_rsi" if self.n == 42 else f"{seed}_medium_rsi"
        return self.prior["models"][key]

    def tensor_file(self, split):
        if self.n == 42:
            return self.medium / "work" / f"features_{split}.pt"
        return NEW_PREP / f"prepared_{split}.pt"

    def provenance(self):
        files = {"train_export": self.export, "calibration": self.data / "calibration.jsonl",
                 "catalog": self.data / "tool_catalog.json", "medium_selection": self.medium / "selection.json",
                 **{g+"_features": self.tensor_file(g) for g in ("train", "calibration")}}
        hashes = {k: digest(p) for k,p in files.items()}
        if self.n == 82:
            receipt = read_json(NEW_PREP / "preparation.json")
            expected = {"train_export": receipt["training_export"]["sha256"], "calibration": receipt["inputs"]["calibration"],
                        "catalog": receipt["inputs"]["catalog"],
                        **{g+"_features": receipt["cache_hashes"][self.tensor_file(g).name] for g in ("train", "calibration")}}
        else:
            receipt = read_json(OLD_DATA / "development_manifest.json")
            expected = {"train_export": receipt["files"]["training_rows.jsonl"], "calibration": receipt["files"]["calibration.jsonl"],
                        "catalog": receipt["inputs"]["menu"]}
        if any(hashes[k] != h for k,h in expected.items()):
            raise ValueError("The data differ from the original medium experiment.")
        return {"menu_tests": self.n, "files": hashes, "code": {f: digest(Path(__file__).with_name(f)) for f in CODE}}

    def cached(self, split):
        ck = load_pt(self.tensor_file(split))
        if self.n == 42:
            if ck["inputs"] != self.prior["inputs"]:
                raise ValueError("The native evidence tensor has a different parent or recipe.")
            return ck["data"]
        return ck


def seed_rank(record):
    gate = record["gate"]
    return (gate["brier"], gate["fp"] + gate["fn"], record["seed"])


def read_turns(path):
    with path.open(encoding="utf-8") as stream:
        for r in map(json.loads, stream):
            r["source"] = r.get("source") or r["origin"]["source"]
            yield r


def development_rows(menu, split, clinical):
    cached = menu.cached(split)
    slim, chunks = [], []
    batch = []
    def add_chunk():
        chunks.append(text_batch(batch, clinical))
        slim.extend({k:r[k] for k in ("pmcid", "row_id", "source", "reasoning", "target", "complete")} for r in batch)
        batch.clear()
    for row in read_turns(menu.export if split == "train" else menu.data / "calibration.jsonl"):
        if row["complete"]:
            batch.append(row)
        if len(batch) == 128:
            add_chunk()
    if batch:
        add_chunk()
    y, c = labelled(slim, menu.actions)
    if not c.all() or not torch.equal(y.bool(), cached["y"]) or not cached["complete"].all():
        raise ValueError("Training examples and original out-of-fold features disagree.")
    tensors = {k: cached[k] for k in (*KEYS, "y")}
    tensors.update({k: torch.cat([x[k] for x in chunks]) for k in TEXT_KEYS})
    return slim, tensors


def fit_stage(net, data, stage, seed):
    train_actor = stage == "rlcd"
    torch.manual_seed(seed)
    net.actor.requires_grad_(train_actor)
    groups = [{"params": [p for n,p in net.named_parameters() if not n.startswith("actor.")],
               "lr": PROTOCOL["continuation_lr" if train_actor else "warmup_lr"]}]
    if train_actor:
        groups.append({"params": net.actor.parameters(), "lr": PROTOCOL["actor_lr"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=PROTOCOL["weight_decay"])
    logs = []
    n = len(data["y"])
    for epoch in range(PROTOCOL["continuation_epochs" if train_actor else "warmup_epochs"]):
        net.train()
        generator = torch.Generator().manual_seed(seed+1000+epoch)
        order = torch.randperm(n, generator=generator).to(data["y"].device)
        totals = torch.zeros(2, device=order.device)
        for ix in order.split(PROTOCOL["batch_size"]):
            b = {k: data[k][ix] for k in FEATURES}
            z, lp = net(b)
            losses = route_losses(z, data["y"][ix])
            loss, kl = objective(losses, lp, b["valid"], stage)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), PROTOCOL["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            totals += len(ix)*torch.stack(((lp.exp()*losses).sum(1).mean().detach(), kl.detach()))
        nll, kl = (totals/n).tolist()
        logs.append({"epoch": epoch+1, "expected_set_nll": nll, "kl_to_uniform": kl})
        print(f"  {stage} epoch {epoch+1} set loss {nll:.4f}", flush=True)
    return logs


@torch.inference_mode()
def probabilities(net, data, device):
    net.eval()
    out = []
    for i in range(0, len(data["y"]), PROTOCOL["batch_size"]):
        sl = slice(i, i+PROTOCOL["batch_size"])
        z, lp = net({k: data[k][sl].to(device) for k in FEATURES})
        out.append(marginal(z, lp).cpu())
    return torch.cat(out)


def check_artifacts(out, records):
    for rec in records:
        if digest(out / rec["file"]) != rec["sha256"]:
            raise ValueError("Changed weights " + rec["file"])


def freeze(menu, device):
    inputs = menu.provenance()
    out = menu.out
    frozen = out / "selection.json"
    if frozen.exists():
        saved = read_json(frozen)
        if saved["inputs"] != inputs:
            raise ValueError("A frozen large run uses different inputs.")
        check_artifacts(out, [*saved["models"].values(), saved["published"]])
        return saved
    (out / "models").mkdir(parents=True, exist_ok=True)
    medium_rec = min([menu.medium_record(s) for s in SEEDS], key=seed_rank)
    check_artifacts(menu.medium, [medium_rec])
    medium_ck = load_pt(menu.medium / medium_rec["file"])
    parent = medium_ck["parent"]
    if parent["config"]["tools"] != menu.catalog or parent["config"]["actions"] != menu.actions:
        raise ValueError("Parent text encoder uses a different menu.")
    clinical = ClinicalHash(menu.actions, parent["config"]["legacy_arguments"]).clean
    train, tensors = development_rows(menu, "train", clinical)
    cal, val = development_rows(menu, "calibration", clinical)
    y = tensors["y"].numpy()
    cy = val["y"].float()
    tensors = {k: v.to(device) for k,v in tensors.items()}
    if {r["pmcid"] for r in train} & {r["pmcid"] for r in cal}:
        raise ValueError("Training and development share patients.")
    tune = np.array([case_bucket(r["pmcid"], "rsi-calibration-v1", 2) == 0 for r in cal])
    rl = np.array([r["source"] == "RL" for r in cal])
    groups = development_partitions(cal, {"prob_fit": torch.from_numpy(tune), "cut_fit": torch.from_numpy(~tune & rl)})
    partitions = {k: {"rows": int(v.sum()), "cases": len({r["pmcid"] for r,b in zip(cal,v) if b})} for k,v in groups.items()}
    if partitions != menu.prior["partitions"]:
        raise ValueError("Development partition differs from the medium comparator.")
    folds = np.array([case_bucket(r["pmcid"], "rlcd-rsi-affine-1", 3) for r in cal])
    names, cid = np.unique([r["pmcid"] for r in train], return_inverse=True)
    discovery = np.array([case_bucket(c, "rlcd-rsi-discovery-1", 3) != 0 for c in names])[cid]
    tr_index = PhraseIndex([clinical.reasoning(r["reasoning"]).strip() for r in train])
    cal_index = PhraseIndex([clinical.reasoning(r["reasoning"]).strip() for r in cal], set(tr_index.terms))
    models, ledgers = {}, {}
    budget = menu.prior["budget"]
    for seed in SEEDS:
        path = out / f"seed_{seed}.json"
        if path.is_file():
            audit = read_json(path)
            if inputs != audit["inputs"]:
                raise ValueError("Partial seed results do not match this run.")
            check_artifacts(out, audit["models"].values())
        else:
            torch.manual_seed(seed)
            net = LargeSelector(len(menu.catalog)).to(device)
            print(f"Training {menu.n}+21, seed {seed}, {sum(p.numel() for p in net.parameters()):,} head parameters", flush=True)
            logs = {"warmup": fit_stage(net, tensors, "stage1", seed), "rlcd": fit_stage(net, tensors, "rlcd", seed+10000)}
            scores = {"train": probabilities(net, tensors, device), "cal": probabilities(net, val, device)}
            start, end, rules, rounds = improve(scores, train, y, cy, (tr_index, cal_index), discovery, cid,
                                                menu.actions, groups, folds, budget)
            state = cpu_state(net)
            audit = {"inputs": inputs, "training": logs, "rounds": rounds, "models": {}}
            for variant, setting, correction in (("base", start, []), ("rsi", end, rules)):
                file = f"models/large_{variant}_seed{seed}.pt"
                cfg = {"mode": "large_decision_rsi", "size": "large", "seed": seed, "arm": f"large_{menu.n}_{variant}",
                       "test_categories": menu.n, "actions": menu.actions, "tools": menu.catalog, "call_caps": menu.caps,
                       "threshold": setting["threshold"], "affine": setting["affine"],
                       "rules": [{k:r[k] for k in ("term", "action", "weight")} for r in correction]}
                save_pt(out / file, {"config": cfg, "parent": parent, "state_dict": state})
                audit["models"][f"{seed}_{variant}"] = {"file": file, "sha256": digest(out/file), "seed": seed,
                    "rule_count": len(correction), "rounds_accepted": sum(r["accepted"] for r in rounds) if variant=="rsi" else 0, **setting}
            write_json(path, audit)
            del net, state, scores
        models.update(audit["models"])
        ledgers[path.name] = digest(path)
    chosen = min((models[f"{s}_rsi"] for s in SEEDS), key=seed_rank)
    rel = "models/large_rsi.pt"
    tmp = (out / rel).with_suffix(".part")
    shutil.copyfile(out / chosen["file"], tmp)
    tmp.replace(out / rel)
    key = "trainable_neural_parameters"
    published_ck = load_pt(out/rel)
    counts = {"medium_head": sum(v.numel() for v in medium_ck["state_dict"].values()),
              "large_head": sum(v.numel() for v in published_ck["state_dict"].values()),
              "frozen_parent": sum(v.numel() for v in parent["state_dict"].values())}
    selected = {"inputs": inputs, "models": models, "seed_ledgers": ledgers, "selected_seed": chosen["seed"],
                "published": {"file": rel, "sha256": digest(out/rel)}, "medium_comparator": medium_rec,
                "selection_rule": "lowest RSI promotion-case Brier, then FP+FN, then seed; identical for both capacities",
                "partitions": partitions, "budget": budget, "training_rows": len(train), "training_cases": len(names),
                "training_sources": dict(Counter(r["source"] for r in train)), "positive_support": dict(zip(menu.actions,y.sum(0).tolist())),
                "training_export": menu.export.relative_to(ROOT).as_posix(), key: counts, "rlcd": PROTOCOL,
                "text": {"hash_bins": BINS, "embedding_width": WIDTH, "gru_hidden": HIDDEN},
                "device": torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"}
    write_json(frozen, selected)
    print(f"Frozen {menu.n}+21 seed {chosen['seed']}, threshold {chosen['threshold']:.8f}", flush=True)
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--menu", type=int, choices=(42,82), required=True)
    p.add_argument("--device", choices=("cpu","cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    menu = Menu(args.menu)
    with run_lock(menu.out):
        freeze(menu, torch.device(args.device))
