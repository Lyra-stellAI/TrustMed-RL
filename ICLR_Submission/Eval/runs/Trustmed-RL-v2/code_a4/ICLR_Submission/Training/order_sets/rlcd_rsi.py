"""Improve a frozen RLCD selector from its recurrent training errors and freeze each comparison before RL validation."""
import json
from pathlib import Path

import numpy as np
import torch

from decision_context import ClinicalHash, digest
from experiment import labelled, read_json, write_json
from rlcd_data import DATA, OUT as PRIOR, read_rows, save_pt
from rlcd_refine_heads import OUT, PRIMARY, PROTOCOL, SEEDS, SIZES, load_pt, prepare_heads
from rlcd_refinement import add_rules, calibrated, to_margin
from rlcd_train import budget_cut, fit_affine
from rsi_feedback import case_bucket, run_lock
from rsi_learning import PhraseIndex, error_report


def development_partitions(rows, cached):
    prob = cached["prob_fit"].numpy() & np.array([r["source"] == "RL" for r in rows])
    cut = cached["cut_fit"].numpy()
    part = np.array([case_bucket(r["pmcid"], "rlcd-rsi-promotion-1", 2) for r in rows])
    groups = {"probability": prob & (part == 0), "threshold": cut, "promotion": prob & (part == 1)}
    ids = [{r["pmcid"] for r, use in zip(rows, mask) if use} for mask in groups.values()]
    if not all(ids) or any(a & b for i, a in enumerate(ids) for b in ids[i+1:]):
        raise ValueError("Probability fitting, threshold selection and promotion must use separate cases.")
    return groups


def shrink_affine(params, amount):
    return {"slope": 1. + amount * (params["slope"] - 1.), "intercept": amount * params["intercept"]}


def probability_fit(margin, y, folds):
    p = calibrated(margin, {"slope": 1., "intercept": 0.})
    shrinkages = PROTOCOL["calibration_shrinkages"]
    totals = np.zeros(len(shrinkages))
    for k in range(PROTOCOL["calibration_folds"]):
        test = folds == k
        if not test.any() or test.all():
            raise ValueError("The probability calibration fold is empty.")
        est = fit_affine(p[~test], y[~test])
        for j, amount in enumerate(shrinkages):
            pred = calibrated(margin[test], shrink_affine(est, amount))
            totals[j] += (pred.double() - y[test]).square().sum().item()
    scores = totals / y.numel()
    best = int(np.argmin(scores))
    params = shrink_affine(fit_affine(p, y), shrinkages[best])
    return params, {"shrinkage": shrinkages[best], "cv_brier": scores.tolist()}


def gate_metrics(p, y, cut):
    yy = y.numpy().astype(bool)
    pred = p.numpy() >= cut
    multi = yy.sum(1) > 1
    tp = int((pred & yy).sum())
    fp, fn = int((pred & ~yy).sum()), int((~pred & yy).sum())
    return {"brier": float((p.double()-y).square().mean()), "fp": fp, "fn": fn,
            "f1": 2*tp / max(2*tp+fp+fn, 1), "multi_exact_count": int((pred[multi] == yy[multi]).all(1).sum()),
            "multi_rows": int(multi.sum()), "rows": len(y)}


def promote(incumbent, candidate):
    return (candidate["brier"] <= incumbent["brier"] - PROTOCOL["minimum_gate_brier_gain"]
            and candidate["fp"] <= incumbent["fp"] and candidate["fn"] <= incumbent["fn"]
            and candidate["multi_exact_count"] >= incumbent["multi_exact_count"])


def operating_point(margin, y, groups, folds, budget):
    prob, cut, gate = (groups[k] for k in ("probability", "threshold", "promotion"))
    params, cv = probability_fit(margin[prob], y[prob], folds[prob])
    p = calibrated(margin, params)
    decision = budget_cut(p[cut], y[cut], budget["orders_cap"], budget["extra_orders_cap"])
    return {"affine": params, "cv": cv, "decision": decision, "threshold": decision["threshold"],
            "gate": gate_metrics(p[gate], y[gate], decision["threshold"])}


def mine(margin, y, selected, index, case_ids, discovery, actions, tried, stalls, *, protocol=PROTOCOL):
    """Rank recurring FP/FN phrases by Bernoulli loss reduction. Estimate weights on separate cases."""
    prob = torch.from_numpy(margin).sigmoid().numpy()
    residual = y.astype(np.float32) - prob
    curvature = prob * (1 - prob)
    derivatives = np.concatenate((residual, curvature), axis=1)
    sums = torch.sparse.mm(index.matrix, torch.from_numpy(derivatives * discovery[:, None])).numpy()
    g, h = np.split(sums, 2, axis=1)
    ridge = protocol["newton_ridge"]
    gain = g*g / (h + ridge)
    proposals, inspected = [], set()
    for j, action in enumerate(actions):
        terms, support, fit_posts, mine_posts = [], [], [], []
        for t in np.argsort(-gain[:, j], kind="stable")[:200]:
            if len(terms) == protocol["maximum_rules_per_tool_per_round"] or gain[t, j] < .5:
                break
            term = index.terms[t]
            if (action, term) in tried:
                continue
            ids = index.posts[term]
            disc = ids[discovery[ids]]
            sign = np.sign(g[t, j])
            errs = (y[disc, j] & ~selected[disc, j]) if sign > 0 else (~y[disc, j] & selected[disc, j])
            n_cases = len(np.unique(case_ids[disc[errs]]))
            if n_cases < protocol["minimum_error_cases"]:
                continue
            est = ids[~discovery[ids]]
            if np.sign(residual[est, j].sum()) != sign:
                continue
            if any(len(np.intersect1d(disc, b, assume_unique=True)) > .8*min(len(disc),len(b)) for b in mine_posts):
                continue
            terms.append(term)
            support.append((n_cases, sign))
            mine_posts.append(disc)
            fit_posts.append(est)
            inspected.add((action, term))
        if not terms:
            continue
        lhs = np.diag([curvature[ix, j].sum() + ridge for ix in fit_posts]).astype(np.float64)
        rhs = np.array([residual[ix, j].sum() for ix in fit_posts])
        for a, ids in enumerate(fit_posts):
            for b in range(a):
                shared = np.intersect1d(ids, fit_posts[b], assume_unique=True)
                lhs[a,b] = lhs[b,a] = curvature[shared, j].sum()
        step = protocol["initial_shrinkage"] * .7**stalls * np.clip(np.linalg.solve(lhs, rhs), -3., 3.)
        for term, w, (n_cases, sign) in zip(terms, step, support):
            if abs(w) >= .03 and np.sign(w) == sign:
                proposals.append({"term": term, "action": action, "weight": float(w), "error_cases": n_cases})
    return proposals, inspected


def improve(model, train_rows, train_y, cal_y, indexes, discovery, case_ids, actions, groups, folds, budget):
    train_margin = to_margin(model["train"])
    cal_margin = to_margin(model["cal"])
    original = operating_point(cal_margin, cal_y, groups, folds, budget)
    incumbent = original
    rules, rounds, tried, stalls = [], [], set(), 0
    tr_index, cal_index = indexes
    for number in range(1, PROTOCOL["max_rounds"] + 1):
        p = calibrated(train_margin, incumbent["affine"]).numpy()
        selected = p >= incumbent["threshold"]
        proposals, inspected = mine(train_margin, train_y, selected, tr_index, case_ids, discovery,
                                    actions, tried, stalls)
        tried.update(inspected)
        if not proposals:
            rounds.append({"round": number, "accepted": False, "rules": [], "reason": "no supported rule"})
            break
        cand_margin = add_rules(cal_margin, cal_index, proposals, actions)
        candidate = operating_point(cand_margin, cal_y, groups, folds, budget)
        keep = promote(incumbent["gate"], candidate["gate"])
        rounds.append({"round": number, "accepted": keep, "rules": proposals, "parent": incumbent,
                       "candidate": candidate, "training_errors": error_report(p, train_y, np.ones(len(p),bool),
                                                                                incumbent["threshold"], train_rows, actions)})
        if keep:
            rules.extend(proposals)
            train_margin = add_rules(train_margin, tr_index, proposals, actions)
            cal_margin, incumbent, stalls = cand_margin, candidate, 0
        else:
            stalls += 1
        print(f"  round {number}: {len(proposals)} rules, gate Brier {candidate['gate']['brier']:.6f}, "
              f"FP/FN {candidate['gate']['fp']}/{candidate['gate']['fn']}, accepted={keep}", flush=True)
        if stalls >= PROTOCOL["rejection_patience"]:
            break
    return original, incumbent, rules, rounds


def freeze(device):
    heads = prepare_heads(device)
    prep = read_json(PRIOR / "preparation.json")
    if digest(PRIOR / prep["training_export"]["file"]) != prep["training_export"]["sha256"]:
        raise ValueError("Training examples changed.")
    data_files = read_json(DATA / "experiment_splits.json")["files"]
    if digest(DATA / data_files["calibration"]) != prep["inputs"]["calibration"]:
        raise ValueError("Calibration examples changed.")
    inputs = {"heads": digest(OUT / "heads.json"), "loop": digest(Path(__file__)),
              "training_export": prep["training_export"]["sha256"], "calibration": prep["inputs"]["calibration"]}
    manifest = OUT / "selection.json"
    if manifest.exists():
        old = read_json(manifest)
        if inputs != old["inputs"] or any(digest(OUT/r["file"]) != r["sha256"] for r in old["models"].values()):
            raise ValueError("This frozen selection belongs to another experiment.")
        return old
    parent = load_pt(PRIOR / "models/rlcd.pt")["parent"]
    cfg = parent["config"]
    actions = cfg["actions"]
    old = read_json(PRIOR / "selection.json")
    budget = old["threshold_fit"]
    tr_cached, cal_cached = (load_pt(PRIOR / f"prepared_{g}.pt") for g in ("train", "calibration"))
    with (PRIOR / prep["training_export"]["file"]).open(encoding="utf-8") as stream:
        train = [{k: r[k] for k in ("reasoning","target","row_id","pmcid","complete")} for r in map(json.loads,stream)]
    cal = [r for r in read_rows("calibration") if r["complete"]]
    for records, cache in ((train, tr_cached), (cal, cal_cached)):
        if not torch.equal(labelled(records, actions)[0].bool(), cache["y"]):
            raise ValueError("Cached order targets do not match the text.")
    train_y, cal_y = tr_cached["y"].numpy(), cal_cached["y"].float()
    del tr_cached
    groups = development_partitions(cal, cal_cached)
    if groups["threshold"].sum() != budget["turns"]:
        raise ValueError("Operating point split changed.")
    del cal_cached
    folds = np.array([case_bucket(r["pmcid"], "rlcd-rsi-affine-1", PROTOCOL["calibration_folds"]) for r in cal])
    case_names = np.array([r["pmcid"] for r in train])
    _, case_ids = np.unique(case_names, return_inverse=True)
    discovery = np.array([case_bucket(case, "rlcd-rsi-discovery-1", 3) != 0 for case in case_names])
    if set(case_names) & {r["pmcid"] for r in cal}:
        raise ValueError("Development and training overlap.")
    clean = ClinicalHash(actions, cfg["legacy_arguments"]).clean
    tr_index = PhraseIndex([clean.reasoning(r["reasoning"]).strip() for r in train])
    cal_index = PhraseIndex([clean.reasoning(r["reasoning"]).strip() for r in cal], set(tr_index.terms))
    (OUT / "models").mkdir(exist_ok=True)
    models, ledgers = {}, {}
    for seed in SEEDS:
        audit = OUT / f"rounds_{seed}.json"
        if audit.exists():
            saved = read_json(audit)
            if (saved["inputs"] != inputs
                    or any(digest(OUT / r["file"]) != r["sha256"] for r in saved["models"].values())):
                raise ValueError("Partial seed run does not match the experiment.")
        else:
            base = load_pt(OUT / "heads" / f"seed_{seed}.pt")["models"]
            saved = {"inputs": inputs, "sizes": {}, "models": {}}
            for size in SIZES:
                print(f"Mining RLCD errors for {size}, seed {seed}", flush=True)
                start, finish, rules, rounds = improve(base[size], train, train_y, cal_y, (tr_index,cal_index),
                                                       discovery, case_ids, actions, groups, folds, budget)
                saved["sizes"][size] = {"start": start, "rounds": rounds, "finish": finish}
                for variant, setting, correction in (("base", start, []), ("rsi", finish, rules)):
                    key = f"{size}_{variant}"
                    suffix = "" if seed == PRIMARY else f"_seed{seed}"
                    rel = "models/" + key + suffix + ".pt"
                    config = {"mode":"order_set_refined_rlcd","arm":key,"size":size,"seed":seed,"actions":actions,
                              "tools":cfg["tools"],"threshold":setting["threshold"],"affine":setting["affine"],
                              "rules":[{k:r[k] for k in ("action","term","weight")} for r in correction]}
                    save_pt(OUT / rel, {"config":config,"parent":parent,"state_dict":base[size]["state"]})
                    saved["models"][f"{seed}_{key}"] = {"file":rel,"sha256":digest(OUT/rel),"rule_count":len(correction),
                                                        "accepted":sum(t["accepted"] for t in rounds) if variant=="rsi" else 0,
                                                        "size":size,"seed":seed,**setting}
            write_json(audit, saved)
        models.update(saved["models"])
        ledgers[audit.name] = digest(audit)
    small, medium = (f"{PRIMARY}_{size}_rsi" for size in SIZES)
    chosen = medium if promote(models[small]["gate"], models[medium]["gate"]) else small
    result = {"inputs":inputs,"models":models,"round_ledgers":ledgers,"chosen":chosen,"budget":budget,
              "protocol":PROTOCOL,"head_parameters":heads["head_parameters"],"device":heads["device"],
              "partitions":{k:{"rows":int(mask.sum()),"cases":len({r["pmcid"] for r,u in zip(cal,mask) if u})}
                            for k,mask in groups.items()},
              "mining":{"discovery_rows":int(discovery.sum()),"weight_fit_rows":int((~discovery).sum()),
                        "discovery_cases":len(set(case_names[discovery])),"weight_fit_cases":len(set(case_names[~discovery]))}}
    write_json(manifest, result)
    print("Frozen development choice", chosen, models[chosen]["threshold"], flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(4)
    with run_lock(OUT):
        freeze(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
