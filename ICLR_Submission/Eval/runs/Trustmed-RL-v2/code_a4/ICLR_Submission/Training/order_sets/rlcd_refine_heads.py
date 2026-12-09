"""Train the capacity comparison using only the previous RLCD experiment's development data."""
from pathlib import Path

import torch

from decision_context import digest
from experiment import read_json, write_json
from rlcd_data import KEYS, OUT as PRIOR, save_pt
from rlcd_refinement import selector
from rlcd_train import PROTOCOL as HEAD_PROTOCOL, cpu_state, fit, predict
from rsi_feedback import run_lock


OUT = PRIOR.parent / "order_tools_rlcd_rsi_20261204"
SIZES = ("small", "medium")
SEEDS = HEAD_PROTOCOL["seeds"]
PRIMARY = HEAD_PROTOCOL["primary_seed"]
PROTOCOL = {"version": 1, "head": HEAD_PROTOCOL, "sizes": list(SIZES), "primary_seed": PRIMARY,
            "max_rounds": 6, "rejection_patience": 3, "minimum_error_cases": 4,
            "maximum_rules_per_tool_per_round": 3, "newton_ridge": 4.0, "initial_shrinkage": .7,
            "minimum_gate_brier_gain": .000001, "gate_max_fp_increase": 0, "gate_max_fn_increase": 0,
            "gate_max_multi_exact_count_drop": 0, "calibration_shrinkages": [0., .5, 1.],
            "calibration_folds": 3, "probability_source": "RL", "gamma_budget": "previous fixed 751 RL cut turns",
            "promotion": "one half of the original RL probability-fit cases, selected by PMCID hash",
            "primary_model": "prefer small RSI unless medium RSI passes the same development promotion rule"}


def load_pt(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def prepare_heads(device):
    prior = read_json(PRIOR / "selection.json")
    prep = read_json(PRIOR / "preparation.json")
    checks = {**prep["cache_hashes"], **prior["weights"]}
    if any(digest(PRIOR / f) != h for f, h in checks.items()):
        raise ValueError("Original development features or checkpoints changed.")
    directory = Path(__file__).parent
    inputs = {"prior": digest(PRIOR / "selection.json"), "caches": prep["cache_hashes"], "protocol": PROTOCOL,
              "code": {n: digest(directory / n) for n in
                       ("rlcd_refinement.py","rlcd_model.py","rlcd_train.py","rlcd_refine_heads.py")}}
    manifest = OUT / "heads.json"
    if manifest.exists():
        old = read_json(manifest)
        if old["inputs"] != inputs:
            raise ValueError("The current development heads belong to another protocol.")
        if all((OUT / f).is_file() and digest(OUT / f) == h for f, h in old["weights"].items()):
            return old
    (OUT / "heads").mkdir(parents=True, exist_ok=True)
    tr = load_pt(PRIOR / "prepared_train.pt")
    cal = load_pt(PRIOR / "prepared_calibration.pt")
    if not tr["complete"].all() or not cal["complete"].all():
        raise ValueError("Complete supervised targets are required for this experiment.")
    tr = {k: tr[k].to(device) for k in (*KEYS, "y")}
    n_actions = tr["y"].shape[1]
    weights, counts = {}, {}
    for seed in SEEDS:
        dest = OUT / "heads" / f"seed_{seed}.pt"
        if dest.exists():
            saved = load_pt(dest)
            if saved["inputs"] != inputs:
                raise ValueError("Incomplete run has incompatible protocol.")
        else:
            old = load_pt(PRIOR / f"models/seed_{seed}.pt")
            saved = {"inputs": inputs, "models": {}}
            for size in SIZES:
                torch.manual_seed(seed)
                net = selector(size, n_actions).to(device)
                if size == "small":
                    net.load_state_dict(old["states"]["rlcd"])
                    logs = {k: old["logs"][k] for k in ("stage1", "rlcd")}
                else:
                    logs = {"stage1": fit(net, tr, "stage1", seed, HEAD_PROTOCOL["warmup_epochs"])}
                    logs["rlcd"] = fit(net, tr, "rlcd", seed + 10000, HEAD_PROTOCOL["continuation_epochs"])
                params = sum(p.numel() for p in net.parameters())
                saved["models"][size] = {"state": cpu_state(net), "count": params, "logs": logs,
                                         "train": predict(net, tr, device)[0], "cal": predict(net, cal, device)[0]}
                print(f"Frozen {size} head, seed {seed}, {params:,} parameters", flush=True)
            save_pt(dest, saved)
        counts = {k: v["count"] for k, v in saved["models"].items()}
        weights[dest.relative_to(OUT).as_posix()] = digest(dest)
    result = {"inputs": inputs, "weights": weights, "head_parameters": counts,
              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}
    write_json(manifest, result)
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    with run_lock(OUT):
        prepare_heads(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
