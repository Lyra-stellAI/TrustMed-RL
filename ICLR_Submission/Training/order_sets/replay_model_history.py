"""Replay frozen RLCD seeds and large-model stages omitted from the per-turn score archives."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from all_model_outcomes import ANALYSIS, GROUPS, OUT
from doctor_action_model import limit_orders
from large_rsi_model import LargeEvidenceEncoder, LargeSelector
from large_rsi_train import Menu, probabilities, read_turns
from rlcd_data import encode_rows
from rlcd_model import CalibratedSelector, affine
from rlcd_refine_heads import load_pt
from rlcd_refinement import add_rules, calibrated, selector, to_margin
from rlcd_train import predict
from rsi_learning import PhraseIndex
from selected_result_yield import digest
from skip_order_data import ROOT, read, records, write


def replay(n):
    menu = Menu(n)
    evidence = {r["row_id"] for r in records(OUT/"turn_evidence.jsonl") if r[f"Y{n}"] is not None}
    rows = [r for g in GROUPS for r in read_turns(menu.data/(g+".jsonl")) if r["row_id"] in evidence]
    ids = np.array([r["row_id"] for r in rows])
    assert len(set(ids)) == len(evidence) == len(rows)
    large_stages = [(stage, menu.out/stage if stage != "initial" else menu.out)
                    for stage in ("initial", "crossfit", "release")]
    configs, files, metadata = {}, {}, {}
    def config(key, dir_, record):
        path = (dir_/record["file"]).resolve()
        if path not in files:
            assert digest(path) == record["sha256"]
            files[path] = load_pt(path)
        ck = files[path]
        configs[key] = ck
        metadata[key] = {"source":path.relative_to(ROOT).as_posix(), "threshold":ck["config"]["threshold"]}
    for stage, directory in large_stages:
        for name, r in read(directory/"selection.json")["models"].items():
            config("large_"+stage+"_"+name, directory, r)
    if n == 82:
        for name, r in menu.prior["models"].items():
            config("capacity_"+name, menu.medium, r)
    parent = next(iter(configs.values()))["parent"]
    encoder = LargeEvidenceEncoder(parent, "cpu")
    assert encoder.actions == menu.actions
    data = encode_rows(rows, encoder)
    terms = {v["term"] for ck in configs.values() for v in ck["config"].get("rules",())}
    index = PhraseIndex([encoder.clinical.clean.reasoning(r["reasoning"]).strip() for r in rows], terms)
    scores, probabilities_by_key = {}, {}
    for seed in (41, 73, 101):
        by_size = {"large": [k for k in configs if k.startswith("large_") and f"_{seed}_" in k]}
        if n == 82:
            by_size.update({size:[k for k in configs if k.startswith(f"capacity_{seed}_{size}_")]
                            for size in ("small","medium")})
        for size, keys in by_size.items():
            ck = configs[keys[0]]
            net = LargeSelector(len(menu.actions)) if size == "large" else selector(size, len(menu.actions))
            net.load_state_dict(ck["state_dict"])
            raw = to_margin(probabilities(net,data,"cpu") if size=="large" else predict(net,data,"cpu")[0])
            for key in keys:
                w = configs[key]
                assert all(torch.equal(v,w["state_dict"][k]) for k,v in ck["state_dict"].items())
                cfg = w["config"]
                prob = calibrated(add_rules(raw,index,cfg["rules"],menu.actions), cfg["affine"])
                probabilities_by_key[key] = prob.numpy()
                scores[key] = (prob.numpy() >= cfg["threshold"])
        if n == 82:
            directory = ANALYSIS/"order_tools_rlcd_20261204"
            meta = read(directory/"selection.json")
            path = directory/f"models/seed_{seed}.pt"
            assert digest(path) == meta["weights"][f"models/seed_{seed}.pt"]
            net = CalibratedSelector(len(menu.actions))
            for arm, state in load_pt(path)["states"].items():
                net.load_state_dict(state)
                cfg = meta["parameters"][str(seed)][arm]
                probs = affine(predict(net,data,"cpu")[0], **cfg["affine"])
                key = f"rlcd_{seed}_{arm}"
                probabilities_by_key[key] = probs.numpy()
                scores[key] = probs.numpy() >= cfg["threshold"]
                metadata[key] = {"source":path.relative_to(ROOT).as_posix(), "threshold":cfg["threshold"]}
        print("Replayed", n, seed, flush=True)
    # Check sampled and unsampled seeds against every frozen probability matrix available for that arm.
    checks, boundary = {}, {}
    for directory, prefix in [(large_stages[-1][1], "large"), (menu.medium, "capacity"),
                              (ANALYSIS/"order_tools_rlcd_20261204", "rlcd")]:
        if n == 42 and prefix != "large":
            continue
        with np.load(directory/"scores.npz", allow_pickle=False) as archived:
            for group in GROUPS:
                positions = {rid:i for i,rid in enumerate(archived[group+"_ids"])}
                ix = [i for i,r in enumerate(rows) if r["row_id"] in positions]
                hi = [positions[ids[i]] for i in ix]
                for name in archived.files:
                    if not name.startswith(group+"_"):
                        continue
                    tail = name[len(group)+1:]
                    if prefix == "large":
                        key = ("capacity_"+tail if "_medium_" in tail and n==82 else
                               "large_release_"+tail.replace("_large_", "_"))
                    else:
                        key = prefix+"_"+tail
                    if key in scores:
                        saved = archived[name][hi]
                        actual = probabilities_by_key[key][ix]
                        canonical = saved >= metadata[key]["threshold"]
                        differs = scores[key][ix] != canonical
                        if differs.any():
                            error = float(np.max(np.abs(actual[differs]-saved[differs])))
                            print("Boundary check", key, group, int(differs.sum()), error, flush=True)
                            assert error < .002, (key, error)
                        scores[key][ix] = canonical
                        probabilities_by_key[key][ix] = saved
                        boundary[key] = boundary.get(key,0)+int(differs.sum())
                        checks[key] = checks.get(key, 0) + len(ix)
    assert checks and all(v == len(rows) for v in checks.values())
    for key, p in probabilities_by_key.items():
        scores[key+"__top3"] = limit_orders(scores[key],p,3)
    dest = OUT/f"replay{n}.npz"
    with dest.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, ids=ids, actions=np.array(menu.actions), **scores)
    dest.with_suffix(".part").replace(dest)
    write(OUT/f"replay{n}.json", {"models":metadata, "archived_rows_checked":checks, "boundary_restored":boundary,
                                   "predictions_sha256":digest(dest)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("menu", type=int, choices=(42,82), nargs="+")
    torch.set_num_threads(3)
    for n in cli.parse_args().menu:
        replay(n)
