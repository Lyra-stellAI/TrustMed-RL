"""Fit and freeze the native 42-test, 21-exam medium RLCD model and its RSI control."""
import argparse
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from decision_context import ClinicalHash, combine, digest
from experiment import SEED, labelled, read_json, write_json
from legacy42_data import CAPS, DATA, OUT, lines
from objective import set_loss
from rlcd_data import FIELDS, KEYS, encode_rows, save_pt
from rlcd_model import EvidenceEncoder
from rlcd_refine_heads import PROTOCOL as RSI_PROTOCOL, load_pt
from rlcd_refinement import MediumSelector
from rlcd_rsi import development_partitions, improve
from rlcd_train import PROTOCOL as HEAD, budget_cut, cpu_state, fit, predict
from rsi_feedback import case_bucket, logits, run_lock
from rsi_learning import PhraseIndex
from rsi_policy import empty_policy
from tool_selector import CatalogTerms, PairHead, encode


SEEDS = [41, 73, 101]
WORK = OUT / "work"
MODELS = OUT / "models"
RECIPES = ("legacy42_train.py", "legacy42_model.py", "decision_context.py", "context_inputs.py",
           "tool_selector.py", "tool_catalog.py", "objective.py", "rlcd_model.py", "rlcd_train.py",
           "rlcd_refinement.py", "rlcd_refine_heads.py", "rlcd_rsi.py", "rsi_learning.py", "rsi_policy.py")


def rows_for(group):
    return [{k: r[k] for k in (*FIELDS, "source")} for r in lines(DATA / (group + ".jsonl"))]


def make_inputs(rows, cfg):
    clinical = ClinicalHash(cfg["actions"], cfg["legacy_arguments"])
    terms = CatalogTerms(cfg["tools"], True)
    queries = torch.empty(len(rows), cfg["width"])
    matches = torch.empty(len(rows), len(cfg["tools"]), 3, dtype=torch.uint8)
    for i in range(0, len(rows), 512):
        chunk = rows[i:i+512]
        parts, texts = clinical.transform(chunk)
        queries[i:i+len(chunk)] = combine(parts, cfg["context_weight"], cfg["context_weight"])
        matches[i:i+len(chunk)] = terms.transform(texts)
    return queries, matches


def fit_base(q, m, y, complete, vectors, ids, seed, device):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = PairHead(q.size(1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0009, weight_decay=.01)
    order = ids.tolist()
    for _ in range(5):
        rng.shuffle(order)
        for start in range(0, len(order), 128):
            batch = order[start:start+128]
            predicted = model(q[batch].to(device), vectors, m[batch].to(device))
            loss = set_loss(predicted, y[batch].to(device), complete[batch].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
    return model


def train_parent(train, cal, groups, fingerprints, device):
    cache = WORK / "native_parent.pt"
    if cache.is_file():
        saved = load_pt(cache)
        if saved["inputs"] != fingerprints:
            raise ValueError("Cached native base belongs to different data or code.")
        return saved
    menu = read_json(DATA / "tool_catalog.json")
    cfg = {"actions": [t["action"] for t in menu], "tools": menu, "width": 2048, "encoder": "decision",
           "mode": "reasoning_tools", "arm": "decision_context", "input_format": "clinical_hash_v1",
           "context_weight": .15, "legacy_arguments": read_json(DATA / "legacy_arguments.json"),
           "rsi_policy": empty_policy(), "train_sha256": fingerprints["train"]}
    # The signed-hash encoder retains the tail. Keep the native description in that window;
    # the lexical matcher separately uses the entire alias inventory.
    descriptions = [", ".join(t["aliases"][:12]) + ". " + t["action"] + ". " + t["description"] for t in menu]
    vectors = encode(descriptions, "decision", "cpu").to(device)
    print("Encoding causal history, workup and reasoning for the native parent", flush=True)
    q, m = make_inputs(train, cfg)
    y, complete = labelled(train, cfg["actions"])
    fold = np.array([case_bucket(r["pmcid"], "rsi-training-v1", 3) for r in train])
    oof = torch.full_like(y, float("nan"))
    logs = []
    for k in range(3):
        ids, held = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        fit_cases = {train[i]["pmcid"] for i in ids}
        held_cases = {train[i]["pmcid"] for i in held}
        if not held_cases or fit_cases & held_cases:
            raise ValueError("Invalid patient-level training fold.")
        head = fit_base(q, m, y, complete, vectors, ids, SEED + k, device)
        oof[held] = logits(head, q, m, vectors, device, held)
        logs.append({"fold": k, "fit_rows": len(ids), "out_of_fold_rows": len(held), "held_cases": len(held_cases)})
        print("Finished base fold", logs[-1], flush=True)
    if not torch.isfinite(oof).all():
        raise ValueError("Missing or nonfinite out-of-fold score.")
    head = fit_base(q, m, y, complete, vectors, np.arange(len(train)), SEED, device)
    del q, m
    q, m = make_inputs(cal, cfg)
    cal_logits = logits(head, q, m, vectors, device)
    ref = labelled(cal, cfg["actions"])[0][groups["threshold"]].bool()
    p = cal_logits[groups["threshold"]].sigmoid()
    base_decision = budget_cut(p, ref, int(ref.sum()), ref.numel())
    cfg["rsi_origin_threshold"] = cfg["threshold"] = base_decision["threshold"]
    budget = {"orders_cap": base_decision["orders"], "extra_orders_cap": base_decision["extra_orders"],
              "turns": len(ref), "reference_orders": int(ref.sum())}
    saved = {"inputs": fingerprints, "parent": {"config": cfg, "state_dict": cpu_state(head),
             "tool_vectors": vectors.cpu()}, "train_logits": oof, "cal_logits": cal_logits,
             "folds": logs, "budget": budget, "base_operating_point": base_decision}
    save_pt(cache, saved)
    print("Native base complete", base_decision, flush=True)
    return saved


def feature_cache(name, rows, encoder, raw, fingerprints):
    path = WORK / ("features_" + name + ".pt")
    if path.is_file():
        saved = load_pt(path)
        if saved["inputs"] != fingerprints:
            raise ValueError("Cached RLCD features do not match the native recipe.")
        return saved["data"]
    data = encode_rows(rows, encoder, raw.numpy())
    save_pt(path, {"inputs": fingerprints, "data": data})
    return data


def publish(source, name):
    temp = MODELS / (name + ".part")
    shutil.copyfile(OUT / source, temp)
    final = MODELS / (name + ".pt")
    temp.replace(final)
    return {"file": final.relative_to(OUT).as_posix(), "sha256": digest(final)}


def train(device):
    manifest = read_json(DATA / "development_manifest.json")
    for filename, checksum in manifest["files"].items():
        if digest(DATA / filename) != checksum:
            raise ValueError("Changed dataset file " + filename)
    if digest(DATA / "tool_catalog.json") != manifest["inputs"]["menu"]:
        raise ValueError("Native menu changed.")
    inputs = {"train": manifest["files"]["train.jsonl"], "data": digest(DATA / "development_manifest.json"),
              "code": {f: digest(Path(__file__).with_name(f)) for f in RECIPES}}
    selection = OUT / "selection.json"
    if selection.is_file():
        frozen = read_json(selection)
        paths = [*frozen["models"].values(), *frozen["published"].values()]
        if frozen["inputs"] != inputs or any(digest(OUT / a["file"]) != a["sha256"] for a in paths):
            raise ValueError("Frozen selection has different inputs or weights.")
        return frozen
    WORK.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    all_train = rows_for("train")
    cal = [r for r in rows_for("calibration") if r["complete"]]
    if {r["pmcid"] for r in all_train} & {r["pmcid"] for r in cal}:
        raise ValueError("Development cases overlap with training.")
    tuning = np.array([case_bucket(r["pmcid"], "rsi-calibration-v1", 2) == 0 for r in cal])
    rl = np.array([r["source"] == "RL" for r in cal])
    groups = development_partitions(cal, {"prob_fit": torch.from_numpy(tuning), "cut_fit": torch.from_numpy(~tuning & rl)})
    parent_run = train_parent(all_train, cal, groups, inputs, device)
    parent, budget = parent_run["parent"], parent_run["budget"]
    cfg = parent["config"]
    encoder = EvidenceEncoder(parent, device)
    indices = [i for i, r in enumerate(all_train) if r["complete"]]
    train = [all_train[i] for i in indices]
    del all_train
    packed = feature_cache("train", train, encoder, parent_run["train_logits"][indices], inputs)
    val = feature_cache("calibration", cal, encoder, parent_run["cal_logits"], inputs)
    train_y = packed["y"].numpy()
    cal_y = val["y"].float()
    tensors = {k: packed[k].to(device) for k in (*KEYS, "y")}
    actions = cfg["actions"]
    if len(actions) != 63 or not all(r["complete"] for r in train):
        raise ValueError("Expected full native action sets for RLCD.")
    names, ids = np.unique([r["pmcid"] for r in train], return_inverse=True)
    discovery = np.array([case_bucket(c, "rlcd-rsi-discovery-1", 3) != 0 for c in names])[ids]
    folds = np.array([case_bucket(r["pmcid"], "rlcd-rsi-affine-1", 3) for r in cal])
    tr_index = PhraseIndex([encoder.clinical.clean.reasoning(r["reasoning"]).strip() for r in train])
    cal_index = PhraseIndex([encoder.clinical.clean.reasoning(r["reasoning"]).strip() for r in cal], set(tr_index.terms))
    models, ledgers = {}, {}
    for seed in SEEDS:
        audit = OUT / f"rounds_{seed}.json"
        if audit.exists():
            saved = read_json(audit)
            if saved["inputs"] != inputs or any(digest(OUT / v["file"]) != v["sha256"] for v in saved["models"].values()):
                raise ValueError("Seed checkpoint differs from its recorded provenance.")
        else:
            torch.manual_seed(seed)
            net = MediumSelector(len(actions)).to(device)
            print("Fitting medium RLCD, seed", seed, flush=True)
            logs = {"readout": fit(net, tensors, "stage1", seed, HEAD["warmup_epochs"]),
                    "rlcd": fit(net, tensors, "rlcd", seed+10000, HEAD["continuation_epochs"])}
            scores = {"train": predict(net, tensors, device)[0], "cal": predict(net, val, device)[0]}
            start, finish, rules, rounds = improve(scores, train, train_y, cal_y, (tr_index, cal_index),
                                                  discovery, ids, actions, groups, folds, budget)
            saved = {"inputs": inputs, "training": logs, "rounds": rounds, "models": {}}
            for name, point, correction in (("base", start, []), ("rsi", finish, rules)):
                key = f"{seed}_{name}"
                file = f"models/medium_{name}_seed{seed}.pt"
                config = {"mode": "legacy42_medium_rlcd", "menu_version": 2, "arm": "legacy42_medium_" + name,
                          "size": "medium", "seed": seed, "tools": cfg["tools"], "actions": actions, "call_caps": CAPS,
                          "threshold": point["threshold"], "affine": point["affine"],
                          "rules": [{k: r[k] for k in ("term", "action", "weight")} for r in correction]}
                save_pt(OUT / file, {"config": config, "parent": parent, "state_dict": cpu_state(net)})
                saved["models"][key] = {"file": file, "sha256": digest(OUT / file), "rule_count": len(correction),
                    "accepted": sum(r["accepted"] for r in rounds) if name == "rsi" else 0, "seed": seed, **point}
            write_json(audit, saved)
        models.update(saved["models"])
        ledgers[audit.name] = digest(audit)
    def seed_key(seed):
        gate = models[f"{seed}_rsi"]["gate"]
        return (gate["brier"], gate["fp"] + gate["fn"], seed)
    chosen = min(SEEDS, key=seed_key)
    published = {v: publish(models[f"{chosen}_{v}"]["file"], "medium_" + v) for v in ("base", "rsi")}
    protocol = {k: RSI_PROTOCOL[k] for k in ("max_rounds","rejection_patience","minimum_error_cases",
                "maximum_rules_per_tool_per_round","newton_ridge","initial_shrinkage","minimum_gate_brier_gain",
                "gate_max_fp_increase","gate_max_fn_increase","gate_max_multi_exact_count_drop","calibration_shrinkages")}
    frozen = {"inputs": inputs, "models": models, "published": published, "chosen_seed": chosen, "round_ledgers": ledgers,
              "seed_selection": "lowest RSI promotion-case Brier, then FP+FN, then seed number",
              "head_protocol": HEAD, "rsi_protocol": protocol, "base_folds": parent_run["folds"], "budget": budget,
              "parent_cut": parent_run["base_operating_point"],
              "base_parameters": sum(x.numel() for x in encoder.base.parameters()),
              "medium_parameters": sum(x.numel() for x in MediumSelector(len(actions)).parameters()),
              "partitions": {k: {"rows": int(v.sum()), "cases": len({r["pmcid"] for r, u in zip(cal, v) if u})}
                             for k, v in groups.items()},
              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"}
    write_json(selection, frozen)
    print("Frozen native medium seed", chosen, "threshold", models[f"{chosen}_rsi"]["threshold"], flush=True)
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with run_lock(OUT):
        train(torch.device(args.device))
