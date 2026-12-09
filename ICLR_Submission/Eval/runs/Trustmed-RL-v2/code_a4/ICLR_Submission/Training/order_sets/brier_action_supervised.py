"""Matched supervised loss experiment on the frozen 82-test, 21-exam selector."""
import argparse
import copy
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from decision_context import digest
from experiment import read_json, write_json
from report_context_gru import paired_f1
from rlcd_data import DATA, OUT as INPUTS, ROOT, encode_rows, parent_path, read_rows, save_pt
from rlcd_evaluate import calibration_scores, paired_brier
from rlcd_model import COMMON_DIM, EvidenceEncoder, affine
from rlcd_train import budget_cut, fit_affine
from rsi_evaluate import cases_in
from rsi_feedback import run_lock


OUT = ROOT / "analysis/order_tools_brier_action_rl_20261207"
SEEDS = (41, 73, 101)
LOSSES = {"bce": 0.0, "bce_brier": 0.5}
VALIDATION = ("rl_validation", "rl_validation_extended")


class ToolReadout(nn.Module):
    """Shared residual MLP on the existing PairHead + RSI features, with one bias per tool."""

    def __init__(self, num_tools):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(float(np.log(0.65))))
        self.offset = nn.Parameter(torch.tensor(-2.0))
        self.bias = nn.Parameter(torch.zeros(num_tools))
        self.common = nn.Sequential(nn.Linear(COMMON_DIM, 24), nn.Tanh(), nn.Linear(24, 1))
        nn.init.zeros_(self.common[-1].weight)
        nn.init.zeros_(self.common[-1].bias)

    def forward(self, common):
        x = common.float()
        parent_logit = x[..., 0] * 4
        return self.log_scale.exp() * parent_logit + self.offset + self.bias + self.common(x).squeeze(-1)


@torch.no_grad()
def probabilities(model, common, device):
    return torch.cat([model(batch.to(device)).sigmoid().cpu() for batch in common.split(256)])


def train_head(initial, x, y, seed, brier_weight):
    model = copy.deepcopy(initial)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.005)
    history = []
    for epoch in range(11):
        if epoch == 6:
            opt.param_groups[0]["lr"] = 0.001
        rng = torch.Generator().manual_seed(seed + 1000 + epoch)
        order = torch.randperm(len(x), generator=rng).to(x.device)
        total = torch.zeros((), device=x.device)
        for idx in order.split(256):
            logits = model(x[idx])
            target = y[idx]
            loss = F.binary_cross_entropy_with_logits(logits, target)
            if brier_weight:
                loss = loss + brier_weight * F.mse_loss(logits.sigmoid(), target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.detach() * len(idx)
        history.append(float(total / len(x)))
    if not np.isfinite(history).all():
        raise FloatingPointError(history)
    return model.eval(), history


def score(p, y, top, threshold):
    top_y = np.take_along_axis(y, top, axis=1)
    top_p = np.take_along_axis(p, top, axis=1)
    result = {}
    for name, values, labels in (("all", p, y), ("top5", top_p, top_y)):
        metrics = calibration_scores(values, labels)
        for metric in ("brier", "nll", "ece"):
            result[f"{name}_{metric}"] = metrics[metric]
    decisions = p >= threshold
    hits = (decisions & y).sum()
    result.update(micro_f1=float(2 * hits / max(1, decisions.sum() + y.sum())),
                  orders=int(decisions.sum()), fp=int(decisions.sum() - hits), fn=int(y.sum() - hits))
    return result


def run(device):
    manifest = read_json(INPUTS / "preparation.json")
    files = read_json(DATA / "experiment_splits.json")["files"]
    ids = {s: cases_in(DATA / files[s]) for s in ("train", "calibration", *VALIDATION)}
    for i, split in enumerate(ids):
        if any(ids[split] & ids[other] for other in list(ids)[:i]):
            raise ValueError(f"Overlapping patient split: {split}")
    for split in ("train", "calibration"):
        name = f"prepared_{split}.pt"
        if digest(INPUTS / name) != manifest["cache_hashes"][name] or digest(DATA / files[split]) != manifest["inputs"][split]:
            raise ValueError(f"Source changed for {split}")
    budget = read_json(INPUTS / "selection.json")["threshold_fit"]
    protocol = {"seeds": list(SEEDS), "primary_seed": 41, "epochs": 11, "batch_size": 256,
                "losses": LOSSES, "parent_sha256": digest(parent_path()), "source_sha256": digest(Path(__file__)),
                "splits": {s: digest(DATA / files[s]) for s in ids}, "threshold_budget": budget,
                "closed_loop_initialization": "seed41_bce_brier", "calibration": "global positive-slope affine"}
    if (OUT / "supervised_protocol.json").exists() and read_json(OUT / "supervised_protocol.json") != protocol:
        raise ValueError("Existing supervised results were produced with different inputs or settings.")
    write_json(OUT / "supervised_protocol.json", protocol)
    data, cal = [torch.load(INPUTS / f"prepared_{s}.pt", map_location="cpu", weights_only=True)
                 for s in ("train", "calibration")]
    if not all(bool(d["complete"].all()) for d in (data, cal)):
        raise ValueError("Expected fully annotated training and calibration examples.")
    x, y = data["common"].to(device), data["y"].float().to(device)
    num_tools = y.size(1)
    del data
    models = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = ToolReadout(num_tools).to(device)
        for arm, weight in LOSSES.items():
            path = OUT / f"seed{seed}_{arm}.pt"
            if not path.exists():
                model, history = train_head(initial, x, y, seed, weight)
                p = probabilities(model, cal["common"], device)
                cf, ct = cal["prob_fit"], cal["cut_fit"]
                transform = fit_affine(p[cf], cal["y"][cf])
                cutoff = budget_cut(affine(p[ct], **transform), cal["y"][ct], budget["orders_cap"], budget["extra_orders_cap"])
                raw_cut = budget_cut(p[ct], cal["y"][ct], budget["orders_cap"], budget["extra_orders_cap"])
                save_pt(path, {"weights": model.cpu().state_dict(), "affine": transform, "threshold": cutoff["threshold"],
                               "raw_threshold": raw_cut["threshold"], "training_loss": history, "seed": seed,
                               "arm": arm, "num_tools": num_tools, "protocol": protocol})
            ck = torch.load(path, map_location="cpu", weights_only=True)
            if ck["protocol"] != protocol:
                raise ValueError(f"Incompatible checkpoint {path}")
            model = ToolReadout(num_tools).to(device).eval()
            model.load_state_dict(ck["weights"])
            models[seed, arm] = model, ck
            print(f"Supervised weights ready: {path.name}", flush=True)
    del x, y
    encoder = EvidenceEncoder(torch.load(parent_path(), map_location="cpu", weights_only=True))
    records, differences = [], {}
    for split in VALIDATION:
        rows = [r for r in read_rows(split) if r["complete"]]
        data = encode_rows(rows, encoder)
        target = data["y"].numpy()
        cases = np.array([r["pmcid"] for r in rows])
        top = np.argsort(-data["parent"].numpy(), axis=1, kind="stable")[:, :5]
        cached = {}
        for (seed, arm), (model, ck) in models.items():
            raw = probabilities(model, data["common"], device)
            for method, p, cutoff in (("raw", raw, ck["raw_threshold"]),
                                      ("calibrated", affine(raw, **ck["affine"]), ck["threshold"])):
                p = p.numpy()
                cached[seed, arm, method] = p, p >= cutoff
                records.append({"split": split, "seed": seed, "arm": arm, "probabilities": method,
                                "turns": len(rows), "cases": len(np.unique(cases)), "threshold": cutoff,
                                **score(p, target, top, cutoff)})
        differences[split] = {}
        for method in ("raw", "calibrated"):
            p1, a1 = cached[41, "bce", method]
            p2, a2 = cached[41, "bce_brier", method]
            differences[split][method] = {"brier": paired_brier(target, p2, p1, cases),
                "top5_brier": paired_brier(np.take_along_axis(target, top, axis=1),
                    np.take_along_axis(p2, top, axis=1), np.take_along_axis(p1, top, axis=1), cases),
                "micro_f1": paired_f1(target, a2, a1, cases)}
        print(f"Scored {split}: {len(rows)} complete turns", flush=True)
    write_json(OUT / "supervised_results.json", {"data": manifest["splits"], "metrics": records,
                                                 "primary_paired_brier_minus_bce": differences})
    with (OUT / "supervised_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.set_num_threads(4)
    with run_lock(OUT):
        run(torch.device(args.device))
