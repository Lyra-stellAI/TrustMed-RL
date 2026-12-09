"""Run, resume and evaluate the lightweight order selector's supervised self-improvement loop."""
import argparse
from pathlib import Path

import numpy as np
import torch

from decision_context import digest
from experiment import labelled, read_json, write_json
from rsi_feedback import DATA, OUT, PARENT, load_parent, prepare, rows_for, run_lock
from rsi_learning import PhraseIndex, apply_policy, error_report, promotion, propose, rates, tune_cutoff
from rsi_policy import FEATURES, empty_policy, log_odds, pair_features, score_prob


PROTOCOL = {"version":1,"features":list(FEATURES),"minimum_gain_f1":.001,"max_extra_increase":0,
            "max_miss_increase":0,"max_multi_exact_drop":0,"max_partial_recall_drop":.01,
            "minimum_error_cases_per_rule":4}


def save_checkpoint(ck, policy, threshold, origin, out, generation):
    rel = f"checkpoints/round_{generation:03}.pt"
    path = out / rel
    path.parent.mkdir(exist_ok=True)
    cfg = dict(ck["config"], mode="order_set_rsi", arm="decision_rsi", encoder="decision",
               threshold=threshold, rsi_policy=policy, rsi_origin_threshold=origin, rsi_generation=generation,
               rsi_coefficients=len(policy["shared"])+len(policy["rules"]))
    tmp = path.with_suffix(".part")
    torch.save(dict(ck, config=cfg), tmp)
    tmp.replace(path)
    return {"generation":generation,"file":rel,"sha256":digest(path),"threshold":threshold,"rule_count":len(policy["rules"])}


def freeze(out, state):
    record = {"rounds_completed":len(state["rounds"]),"base_checkpoint":state["seed"],"champion":state["champion"],
              "feedback_sha256":state["inputs"]["cache_sha256"],"protocol":PROTOCOL}
    write_json(out / "frozen.json", record)
    return record


def run(data, parent, out, rounds, patience, device):
    if rounds < 1 or patience < 1:
        raise ValueError("rounds and patience must be positive")
    feedback = prepare(data, parent, out, device)
    ck = load_parent(parent, data)
    cfg = ck["config"]
    actions, catalog = cfg["actions"], cfg["tools"]
    origin = cfg.get("rsi_origin_threshold", cfg["threshold"])
    ledger = out / "run.json"
    if ledger.exists():
        state = read_json(ledger)
        if state["inputs"] != feedback or state["protocol"] != PROTOCOL:
            raise ValueError("Run inputs or protocol changed. Start a separate run.")
    else:
        seed = save_checkpoint(ck, cfg.get("rsi_policy",empty_policy()), cfg["threshold"] if "rsi_policy" in cfg else .5,
                               origin, out, 0)
        state = {"inputs":feedback,"protocol":PROTOCOL,"seed":seed,"champion":seed,"stalls":0,"rounds":[]}
        write_json(ledger, state)
    champ = state["champion"]
    if digest(out / champ["file"]) != champ["sha256"]:
        raise ValueError("Current checkpoint checksum differs from the committed ledger.")
    if len(state["rounds"]) >= rounds or state["stalls"] >= patience:
        return freeze(out, state)
    current = torch.load(out / champ["file"], map_location="cpu", weights_only=True)["config"]
    policy, cut = current["rsi_policy"], current["threshold"]
    train, cal = rows_for(data, "train"), rows_for(data, "calibration")
    with np.load(out / "feedback.npz") as f:
        assert list(f["train_ids"]) == [r["row_id"] for r in train]
        assert list(f["calibration_ids"]) == [r["row_id"] for r in cal]
        base, cal_base = f["train"] - log_odds(origin), f["calibration"] - log_odds(origin)
        tune = f["tuning"]
    assert {r["pmcid"] for i,r in enumerate(cal) if tune[i]}.isdisjoint(r["pmcid"] for i,r in enumerate(cal) if not tune[i])
    targets, full = labelled(train, actions)
    y, c = targets.bool().numpy(), full.numpy()
    targets, full = labelled(cal, actions)
    cy, cc = targets.bool().numpy(), full.numpy()
    _, case_ids = np.unique([r["pmcid"] for r in train], return_inverse=True)
    features, texts = pair_features(train, base, catalog)
    cal_features, cal_texts = pair_features(cal, cal_base, catalog)
    index = PhraseIndex(texts)
    vocabulary = set(index.terms) | {r["term"] for r in policy["rules"]}
    cal_index = PhraseIndex(cal_texts, vocabulary)
    print(f"Mining {len(index.terms):,} phrases from {len(train):,} training turns", flush=True)
    for gen in range(len(state["rounds"])+1, rounds+1):
        lexical = state["stalls"] >= 3 or any(t.get("strategy") == "lexical" for t in state["rounds"])
        strategy = "lexical" if lexical else "joint"
        tried = {(r["term"],r["action"]) for r in policy["rules"]}
        for past in state["rounds"]:
            if past.get("strategy","joint") == strategy:
                tried.update((r["term"],r["action"]) for r in past["proposed_rules"])
        baseline = apply_policy(base, features, index, policy, actions)
        train_p = score_prob(baseline).numpy()
        parent_p = score_prob(apply_policy(cal_base, cal_features, cal_index, policy, actions)).numpy()
        tuning_parent = rates(parent_p[tune], cy[tune], cc[tune], cut)
        gate_parent = rates(parent_p[~tune], cy[~tune], cc[~tune], cut)
        candidate, rules, eta = propose(policy, baseline, features, index, actions, y, c, case_ids,
                                        cut, tried, state["stalls"], lexical_only=lexical)
        steps = []
        best = None
        for scale in ((1., .5, .25) if lexical else (1.,)):
            # The lexical fallback freezes all existing coefficients and backtracks on the tuning cases.
            scaled = [{**r,"weight":r["weight"]*scale} for r in candidate["rules"][len(policy["rules"]):]]
            proposal = {"shared":candidate["shared"],"rules":policy["rules"]+scaled}
            pp = score_prob(apply_policy(cal_base, cal_features, cal_index, proposal, actions)).numpy()
            threshold = tune_cutoff(pp[tune], cy[tune], cc[tune], tuning_parent)
            tune_metric = rates(pp[tune], cy[tune], cc[tune], threshold)
            steps.append({"scale":scale,"threshold":threshold,"tuning":tune_metric})
            rank = (tune_metric["fp"] <= tuning_parent["fp"] and tune_metric["fn"] <= tuning_parent["fn"],
                    tune_metric["f1"], tune_metric["multi_exact"] or 0., -scale)
            if best is None or rank > best[0]:
                best = rank, proposal, pp, threshold, scale
        _, candidate, cand_p, candidate_cut, scale = best
        gate_candidate = rates(cand_p[~tune], cy[~tune], cc[~tune], candidate_cut)
        keep = promotion(gate_parent, gate_candidate)
        trial = {"round":gen,"parent":state["champion"],"shrinkage":eta,"strategy":strategy,"chosen_scale":scale,
                 "tuning_steps":steps,
                 "training_errors":error_report(train_p,y,c,cut,train,actions),
                 "proposed_rules":rules,"proposed_shared":candidate["shared"],"proposed_threshold":candidate_cut,
                 "tuning_parent":tuning_parent,"tuning_candidate":rates(cand_p[tune],cy[tune],cc[tune],candidate_cut),
                 "gate_parent":gate_parent,"gate_candidate":gate_candidate,"accepted":keep}
        if keep:
            state["champion"] = save_checkpoint(ck, candidate, candidate_cut, origin, out, gen)
            trial["checkpoint"] = state["champion"]
            policy, cut = candidate, candidate_cut
        state["stalls"] = 0 if keep else state["stalls"]+1
        state["rounds"].append(trial)
        write_json(ledger, state)
        print(f"Round {gen} {'accepted' if keep else 'rejected'} | gate F1 {gate_candidate['f1']:.4f} "
              f"| FP {gate_candidate['fp']} FN {gate_candidate['fn']} | {len(rules)} proposed rules", flush=True)
        if state["stalls"] >= patience:
            break
    return freeze(out, state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run","evaluate","calibrate-precision","evaluate-precision"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--parent", type=Path, default=PARENT, help="Initial context-aware checkpoint for training")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--rounds", type=int, default=8, help="Total rounds, including completed rounds on resume")
    parser.add_argument("--patience", type=int, default=5, help="Stop after this many consecutive rejections")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with run_lock(args.out):
        if args.command == "run":
            final = run(args.data,args.parent,args.out,args.rounds,args.patience,torch.device("cuda" if torch.cuda.is_available() else "cpu"))
            print("Frozen champion:",final["champion"]["file"],flush=True)
        elif args.command == "evaluate":
            from rsi_evaluate import evaluate_frozen
            evaluate_frozen(args.data,args.out)
        else:
            from rsi_operating import calibrate_precision, evaluate_precision
            (calibrate_precision if args.command == "calibrate-precision" else evaluate_precision)(args.data,args.out)
