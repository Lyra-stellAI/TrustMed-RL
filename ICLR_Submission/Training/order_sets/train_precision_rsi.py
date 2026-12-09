"""Fit and evaluate a test-precision RSI policy on the clinical menu with archived examples."""
import argparse
import json
from collections import Counter

import numpy as np
import torch

from clinical_catalog import catalog_digest, use_clinical_catalog
from decision_context import digest
from evaluate_catalog_descriptions import CHECKPOINT, STATE, summarize
from experiment import OrderSetAgent
from precision_rsi_model import FEATURES, correct, evidence
from rlcd_data import save_pt
from rlcd_refine_heads import load_pt
from rlcd_refinement import add_rules
from rlcd_rsi import mine
from rsi_feedback import case_bucket
from rsi_learning import PhraseIndex, cutoff_at_count
from skip_order_data import DATA, ROOT, SKIP, read, records, write
from skip_order_evaluate import GROUPS
from skip_order_features import medical_targets, partition
from skip_order_model import ledger_mask
from tool_catalog import PE
from tool_selector import WORDS


OUT = ROOT / "analysis/order_tools_precision_rsi_20261206"
BASE = OUT / "medium_few_examples_baseline.pt"
MODEL = OUT / "medium_few_examples_precision_rsi.pt"
HIGH_MODEL = OUT / "medium_few_examples_high_precision_rsi.pt"
HIGH_SELECTION = OUT / "high_precision_operating_point.json"
SELECTION = OUT / "selection.json"
WORK = OUT / "work"
MINING = {"minimum_error_cases": 3, "maximum_rules_per_tool_per_round": 8,
          "newton_ridge": 2., "initial_shrinkage": .8}
ROUNDS = 6
RIDGE_SHARED, RIDGE_TEST = 4., 14.


def package_baseline():
    ck = load_pt(CHECKPOINT)
    archived = ck["original"]["config"]["tools"]
    catalog = use_clinical_catalog(ck, few_examples=True)
    for old, new in zip(archived, catalog, strict=True):
        if old["aliases"] != new["aliases"] or old["examples"] != new["examples"]:
            raise ValueError("The few-example menu must use exactly the archived examples and aliases.")
    ck["clinical_catalog"] = catalog
    ck["config"].update(arm="medium_few_examples_guard", catalog_profile="clinical_few_examples",
                        clinical_catalog_sha256=catalog_digest(catalog), source_sha256=digest(CHECKPOINT))
    save_pt(BASE, ck)
    write(OUT / "tool_catalog.json", catalog)


def prepare(group):
    if group in GROUPS and not SELECTION.exists():
        raise ValueError("Freeze the policy before scoring either validation split.")
    WORK.mkdir(parents=True, exist_ok=True)
    if not BASE.exists():
        package_baseline()
    rows = [r for r in records(DATA / (group + ".jsonl")) if r["complete"]]
    if group == "calibration":
        rows = [r for r in rows if r["origin"]["source"] == "RL"]
    agent = OrderSetAgent(BASE, "cpu")
    scorer = agent.tool_policy.intent
    actions = scorer.cfg["actions"]
    chunks, features, texts = [], [], []
    for start in range(0, len(rows), 96):
        states = [{k: row[k] for k in STATE} for row in rows[start:start+96]]
        m, x, t = evidence(scorer, states)
        chunks.append(torch.from_numpy(m))
        features.append(torch.from_numpy(x).half())
        texts.extend(t)
        if start and start % 2880 == 0:
            print(group, start, "/", len(rows), flush=True)
    seen = ledger_mask(rows, actions)
    y = medical_targets(rows, actions, "target")
    if (seen & y).any():
        raise ValueError("A target contains a previously ordered category.")
    pack = {"base_sha256": digest(BASE), "data_sha256": digest(DATA / (group + ".jsonl")),
            "actions": actions, "margin": torch.cat(chunks), "x": torch.cat(features), "texts": texts,
            "present": torch.tensor([bool(WORDS.search(t.lower())) for t in texts]), "seen": seen, "y": y,
            "row_id": [r["row_id"] for r in rows], "pmcid": [r["pmcid"] for r in rows],
            "turn": [r["turn"] for r in rows], "source": [r["origin"]["source"] for r in rows],
            "partition": [partition(r, group) for r in rows]}
    save_pt(WORK / (group + ".pt"), pack)
    print("Prepared", group, len(rows), "turns", len(set(pack["pmcid"])), "cases", flush=True)


def load_group(group):
    pack = load_pt(WORK / (group + ".pt"))
    if pack["base_sha256"] != digest(BASE) or pack["data_sha256"] != digest(DATA / (group + ".jsonl")):
        raise ValueError("Prepared scores and current inputs have different checksums.")
    return pack


def fit_evidence(pack, tests):
    x = pack["x"].float()
    offset = pack["margin"][:, tests]
    y = pack["y"][:, tests].float()
    eligible = ~pack["seen"][:, tests] & pack["present"][:, None]
    shared = torch.zeros(x.shape[-1], requires_grad=True)
    individual = torch.zeros(x.shape[1:], requires_grad=True)
    optimizer = torch.optim.LBFGS([shared, individual], lr=1., max_iter=70, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-7, tolerance_change=1e-10)

    def objective():
        optimizer.zero_grad()
        z = offset + (x * (shared + individual)).sum(2)
        bce = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
        penalty = (RIDGE_SHARED * shared.square().sum() + RIDGE_TEST * individual.square().sum()) / 2
        loss = ((bce * eligible).sum() + penalty) / len(x)
        loss.backward()
        return loss

    before = float(objective().detach())
    optimizer.step(objective)
    after = float(objective().detach())
    print("Evidence fit", round(before, 5), "->", round(after, 5), flush=True)
    return (shared + individual).detach().numpy(), {"before": before, "after": after}


def sigmoid(m):
    return torch.from_numpy(m).sigmoid().clamp(1e-7, 1-1e-7).numpy()


def predictions(pack, tests, test_margin, test_cut, exam_cut):
    eligible = (~pack["seen"] & pack["present"][:, None]).numpy()
    p = sigmoid(pack["margin"].numpy())
    p[:, tests] = sigmoid(test_margin)
    cuts = np.where(tests, test_cut, exam_cut).astype(np.float32)
    return (p >= cuts) & eligible


def counts(ordered, target, exact_exams):
    hits = int((ordered & target).sum())
    selected = int(ordered.sum())
    return {"hits": hits, "selected": selected, "precision": hits / selected if selected else 0.,
            "target": int(target.sum()), "exact_sets": int(((ordered == target).all(1) & exact_exams).sum())}


def choose_cut(margin, eligible, y, exam_exact, ref, cut):
    p = sigmoid(margin)
    candidates = np.unique([cut, *np.arange(.15, .951, .01).round(2)])
    choices = []
    for v in candidates:
        result = counts((p >= np.float32(v)) & eligible, y, exam_exact)
        if result["hits"] >= ref["hits"] and result["exact_sets"] >= ref["exact_sets"]:
            choices.append((result["precision"], result["hits"], result["exact_sets"], -abs(v-cut), float(v)))
    return max(choices)[-1] if choices else None


def inventory(pack):
    return {"turns": len(pack["row_id"]), "cases": len(set(pack["pmcid"])),
            "sources": dict(Counter(pack["source"])), "data_sha256": pack["data_sha256"]}


def train():
    tr, dev = (load_group(g) for g in ("train", "calibration"))
    if not set(tr["pmcid"]).isdisjoint(dev["pmcid"]) or tr["actions"] != dev["actions"]:
        raise ValueError("Development and training data overlap or use incompatible menus.")
    actions = tr["actions"]
    tests = np.array([not a.startswith(PE) for a in actions])
    names = [a for a, yes in zip(actions, tests) if yes]
    ck = load_pt(BASE)
    cfg = ck["original"]["config"]
    cut = cfg["threshold"]
    tune = np.array(dev["partition"]) == "threshold"
    gate = ~tune
    if not set(np.array(dev["pmcid"])[gate]).isdisjoint(np.array(dev["pmcid"])[tune]):
        raise ValueError("Cutoff and promotion use overlapping cases.")
    dm = dev["margin"][:, tests].numpy()
    dy = dev["y"][:, tests].numpy()
    live = (~dev["seen"][:, tests] & dev["present"][:, None]).numpy()
    parent_sets = predictions(dev, tests, dm, cut, cut)
    exam_exact = (parent_sets[:, ~tests] == dev["y"].numpy()[:, ~tests]).all(1)
    masks = {"threshold": tune, "promotion": gate}
    ref = {k: counts(parent_sets[ix][:, tests], dy[ix], exam_exact[ix]) for k, ix in masks.items()}
    threshold_only = choose_cut(dm[tune], live[tune], dy[tune], exam_exact[tune], ref["threshold"], cut)
    print("Development baseline", ref, "cutoff control", threshold_only, flush=True)

    weights, losses = fit_evidence(tr, tests)
    rules = []
    model = {"features": list(FEATURES), "weights": weights.tolist(), "rules": rules}
    tr_text, dev_text = tr["texts"], dev["texts"]
    train_index = PhraseIndex(tr_text)
    dev_index = PhraseIndex(dev_text, set(train_index.terms))
    fit_margin = correct(tr["margin"][:, tests].numpy(), tr["x"].numpy(), train_index, model, names)
    dev_margin = correct(dm, dev["x"].numpy(), dev_index, model, names)
    train_live = (~tr["seen"][:, tests] & tr["present"][:, None]).numpy()
    y = tr["y"][:, tests].numpy()
    cases = np.array(tr["pmcid"])
    discovery = np.array([case_bucket(case, "precision-rsi-discovery-v1", 3) != 0 for case in cases])
    if set(cases[discovery]) & set(cases[~discovery]):
        raise ValueError("Phrase discovery and weight fitting share cases.")
    history, tried = [], set()
    best, best_rank = None, None
    for it in range(ROUNDS + 1):
        fitted = choose_cut(dev_margin[tune], live[tune], dy[tune], exam_exact[tune], ref["threshold"], cut)
        settings = []
        for threshold in dict.fromkeys(v for v in (cut, fitted) if v is not None):
            pred = (sigmoid(dev_margin) >= np.float32(threshold)) & live
            result = {k: counts(pred[ix], dy[ix], exam_exact[ix]) for k, ix in masks.items()}
            eligible = all(r["hits"] >= ref[k]["hits"] and r["exact_sets"] >= ref[k]["exact_sets"]
                           and r["precision"] > ref[k]["precision"] for k, r in result.items())
            settings.append({"cut": threshold, "eligible": eligible, **result})
            rank = (result["promotion"]["precision"], result["promotion"]["hits"],
                    result["promotion"]["exact_sets"], result["threshold"]["precision"])
            if eligible and (best_rank is None or rank > best_rank):
                best = {"round": it, "cut": threshold, "rules": list(rules), "scores": result}
                best_rank = rank
        history.append({"round": it, "total_rules": len(rules), "operating_points": settings})
        print("Round", it, "rules", len(rules),
              [(s["cut"], s["promotion"]["hits"], round(s["promotion"]["precision"], 4),
                s["eligible"]) for s in settings], flush=True)
        if it == ROUNDS:
            break
        residual_margin = np.where(train_live, fit_margin, -32.).astype(np.float32)
        proposals, inspected = mine(residual_margin, y, (sigmoid(residual_margin) >= cut) & train_live,
                                    train_index, cases, discovery, names, tried, 0, protocol=MINING)
        if not proposals:
            break
        tried.update(inspected)
        rules.extend(proposals)
        fit_margin = add_rules(fit_margin, train_index, proposals, names)
        dev_margin = add_rules(dev_margin, dev_index, proposals, names)

    selected_rules = [] if best is None else best["rules"]
    if best is not None:
        cfg["precision_rsi"] = {**model, "rules": selected_rules}
        cfg["test_threshold"] = best["cut"]
    ck["config"]["arm"] = "medium_few_examples_precision_rsi" if best is not None else "medium_few_examples_guard"
    save_pt(MODEL, ck)
    subjects = {k: {"turns": int(ix.sum()), "cases": len(set(np.array(dev["pmcid"])[ix]))}
                for k, ix in masks.items()}
    selection = {"baseline_sha256": digest(BASE), "original_checkpoint_sha256": digest(CHECKPOINT),
                 "model_sha256": digest(MODEL), "catalog_sha256": ck["config"]["clinical_catalog_sha256"],
                 "menu_examples": sum(len(t["examples"]) for t in ck["clinical_catalog"] if t["function"] == "order_tests"),
                 "train": inventory(tr), "rl_development": inventory(dev), "development_partitions": subjects,
                 "discovery_cases": len(set(cases[discovery])), "phrase_fit_cases": len(set(cases[~discovery])),
                 "baseline_threshold": cut, "threshold_only": threshold_only, "selected_test_threshold": cfg.get("test_threshold", cut),
                 "exam_threshold": cut, "training_loss": losses, "mining": MINING, "max_rounds": ROUNDS,
                 "ridge_shared": RIDGE_SHARED, "ridge_per_test": RIDGE_TEST,
                 "selection_rule": "Higher test precision with at least the same test hits and exact sets as the baseline on both patient-disjoint development partitions. Rank eligible candidates by promotion precision.",
                 "baseline_development": ref, "rounds": history,
                 "selected_round": best["round"] if best is not None else None, "selected_rule_count": len(selected_rules)}
    write(SELECTION, selection)
    print("Frozen", selection["selected_round"], "rules", len(selected_rules), "test cut", cfg.get("test_threshold", cut), flush=True)


def policy_margin(pack, cfg, tests):
    base = pack["margin"].numpy()[:, tests]
    model = cfg.get("precision_rsi")
    if not model:
        return base
    ix = PhraseIndex(pack["texts"], {r["term"] for r in model["rules"]})
    names = [a for a, use in zip(cfg["actions"], tests) if use]
    return correct(base, pack["x"].numpy(), ix, model, names)


def high_precision_cut(margin, pack, tests):
    # Target the exact precision of the previously reported description-only comparator.
    # Choose the largest order volume that clears it in both RL development partitions.
    live = (~pack["seen"][:, tests] & pack["present"][:, None]).numpy()
    y = pack["y"][:, tests].numpy()
    tune = np.array(pack["partition"]) == "threshold"
    row_ids, _ = np.nonzero(live)
    p = sigmoid(margin)[live]
    if not p.size:
        return None
    rank = np.argsort(-p, kind="stable")
    scores, target, groups = p[rank], y[live][rank], tune[row_ids[rank]]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]) + 1, len(scores)]
    valid = np.ones(len(ends), dtype=bool)
    for subset in (groups, ~groups):
        n = np.cumsum(subset, dtype=np.int64)[ends-1]
        hits = np.cumsum(target & subset, dtype=np.int64)[ends-1]
        valid &= (n > 0) & (hits * 651 >= n * 607)
    if not valid.any():
        return None
    n = int(ends[valid][-1])
    cut = cutoff_at_count(scores, n)
    selected = (sigmoid(margin) >= np.float32(cut)) & live
    if int(selected.sum()) != n:
        raise ValueError("The saved cut does not reproduce its whole group of tied scores.")
    dev = {}
    for name, mask in (("threshold", tune), ("promotion", ~tune)):
        choices = selected[mask]
        count, hits = int(choices.sum()), int((choices & y[mask]).sum())
        dev[name] = {"selected": count, "hits": hits, "precision": hits / count,
                     "recall": hits / int(y[mask].sum())}
    return {"test_threshold": cut, "development": dev}


def fit_high_precision():
    chosen = read(SELECTION)
    if digest(MODEL) != chosen["model_sha256"] or digest(BASE) != chosen["baseline_sha256"]:
        raise ValueError("The precision operating point requires the frozen models.")
    dev = load_group("calibration")
    ck = load_pt(MODEL)
    cfg = ck["original"]["config"]
    tests = np.array([not a.startswith(PE) for a in cfg["actions"]])
    summary = {"target_hits": 607, "target_selected": 651, "target_precision": 607/651,
               "source": "Published descriptions-only comparator", "selection_sha256": digest(SELECTION),
               "data": inventory(dev), "arms": {}}
    for name, margin in (("baseline", dev["margin"].numpy()[:, tests]), ("rsi", policy_margin(dev, cfg, tests))):
        summary["arms"][name] = high_precision_cut(margin, dev, tests)
    if summary["arms"]["rsi"]:
        cfg["test_threshold"] = summary["arms"]["rsi"]["test_threshold"]
        ck["config"]["arm"] = "medium_few_examples_high_precision_rsi"
        save_pt(HIGH_MODEL, ck)
        summary["model_sha256"] = digest(HIGH_MODEL)
    write(HIGH_SELECTION, summary)
    print("Precision target", summary["target_precision"], "frozen development settings", summary["arms"], flush=True)


def metrics(values, y, tests):
    result = summarize(values, y, tests)
    multi = y[:, tests].sum(1) >= 2
    if multi.any():
        ordered, target = values[multi][:, tests], y[multi][:, tests]
        result["multi_test_turns"] = int(multi.sum())
        result["multi_test_exact"] = float((ordered == target).all(1).mean())
        result["multi_test_recall"] = float((target & ordered).sum() / target.sum())
    return result


def case_totals(cases, gold, pred, tests):
    ordered, targets = pred[:, tests], gold[:, tests]
    counts = np.column_stack(((ordered & targets).sum(1), ordered.sum(1), targets.sum(1),
                              (gold == pred).all(1), np.ones(len(gold), dtype=int)))
    ids, inv = np.unique(cases, return_inverse=True)
    out = np.zeros((len(ids), counts.shape[1]), dtype=np.int64)
    np.add.at(out, inv, counts)
    return out


def paired_intervals(strata):
    rng = np.random.default_rng(7319)
    def rates(total):
        hits, selected, target, exact, turns = total.T
        return np.column_stack((hits / selected, hits / target, exact / turns))
    before = after = 0
    for baseline, improved in strata:
        sampled = rng.integers(0, len(baseline), size=(4000, len(baseline)))
        before = before + baseline[sampled].sum(1)
        after = after + improved[sampled].sum(1)
    diff = 100 * (rates(after) - rates(before))
    ci = np.quantile(diff, [.025, .975], axis=0)
    return {name: ci[:, j].tolist() for j, name in enumerate(("precision", "recall", "exact_accuracy"))}


def rank_at_budget(scores, labels, budget):
    order = np.argsort(-scores, kind="stable")
    p, y = scores[order], labels[order]
    tp = np.cumsum(y, dtype=np.int64)
    # Treat equal scores as one operating point for average precision.
    ends = np.r_[np.flatnonzero(p[:-1] != p[1:]) + 1, len(p)]
    hits = tp[ends - 1]
    ap = float(np.sum((hits / ends) * np.diff(np.r_[0, hits])) / tp[-1])
    return {"average_precision": ap, "selected": budget, "hits": int(tp[budget-1]),
            "precision_at_baseline_order_count": float(tp[budget-1] / budget)}


def evaluate():
    chosen = read(SELECTION)
    if chosen["model_sha256"] != digest(MODEL) or chosen["baseline_sha256"] != digest(BASE):
        raise ValueError("Frozen models do not match the selection manifest.")
    agents = {"baseline": OrderSetAgent(BASE, "cpu", clinical_catalog=True),
              "rsi": OrderSetAgent(MODEL, "cpu", clinical_catalog=True)}
    high = read(HIGH_SELECTION)
    if high["selection_sha256"] != digest(SELECTION):
        raise ValueError("High-precision cutoffs and model selection differ.")
    if high["arms"]["rsi"]:
        if digest(HIGH_MODEL) != high["model_sha256"]:
            raise ValueError("High-precision checkpoint checksum changed.")
        agents["high_precision_rsi"] = OrderSetAgent(HIGH_MODEL, "cpu", clinical_catalog=True)
    cfg = agents["rsi"].tool_policy.intent.cfg
    actions = cfg["actions"]
    tests = np.array([not a.startswith(PE) for a in actions])
    prior_cases = set()
    for g in ("train", "calibration"):
        prior_cases.update(r["pmcid"] for r in records(DATA / (g + ".jsonl")))
    golds, group_results, strata = [], {}, []
    arms = ["baseline", "threshold_only", "baseline_at_rsi_threshold", "rsi_at_original_threshold", "rsi"]
    arms.extend("high_precision_" + a for a, choice in high["arms"].items() if choice)
    chunks = {arm: [] for arm in arms}
    ranking = {"baseline": [], "rsi": []}
    eligible_targets = []
    audit = OUT / "rl_validation_predictions.jsonl"
    part = audit.with_suffix(".part")
    with part.open("w", encoding="utf-8", newline="\n") as stream:
        for group in GROUPS:
            if not (WORK / (group + ".pt")).exists():
                prepare(group)
            pack = load_group(group)
            cases = set(pack["pmcid"])
            if cases & prior_cases:
                raise ValueError("A validation patient already contributed to another split.")
            prior_cases.update(cases)
            base_m = pack["margin"].numpy()[:, tests]
            m = policy_margin(pack, cfg, tests)
            cut = chosen["baseline_threshold"]
            settings = {"baseline": (base_m, cut), "threshold_only": (base_m, chosen["threshold_only"]),
                        "baseline_at_rsi_threshold": (base_m, chosen["selected_test_threshold"]),
                        "rsi_at_original_threshold": (m, cut), "rsi": (m, chosen["selected_test_threshold"])}
            for a, z in (("baseline", base_m), ("rsi", m)):
                if high["arms"][a]:
                    settings["high_precision_" + a] = (z, high["arms"][a]["test_threshold"])
            predictions_by_arm = {a: predictions(pack, tests, z, t, cut) for a, (z, t) in settings.items()}
            gold = pack["y"].numpy()
            eligible = ~pack["seen"].numpy()[:, tests]
            eligible_targets.append(gold[:, tests][eligible])
            for a, z in (("baseline", base_m), ("rsi", m)):
                p = sigmoid(z)
                p[~pack["present"].numpy()] = 0
                ranking[a].append(p[eligible])
            rows = [r for r in records(DATA / (group + ".jsonl")) if r["complete"]]
            if pack["row_id"] != [r["row_id"] for r in rows]:
                raise ValueError("Validation row order changed.")
            checks = set(np.linspace(0, len(rows) - 1, 11, dtype=int))
            changed = (predictions_by_arm["baseline"] != predictions_by_arm["rsi"]).any(1)
            checks.update(np.flatnonzero(changed)[:6])
            encoded_y = medical_targets(rows, actions, "target").numpy()
            np.testing.assert_array_equal(gold, encoded_y)
            for a in agents:
                for i in checks:
                    orders = [name for name, on in zip(actions, predictions_by_arm[a][i]) if on] or [SKIP]
                    state = {k: rows[i][k] for k in STATE}
                    if agents[a].choose(state)["decision_actions"] != orders:
                        raise ValueError(f"Batched scoring differs from model serving at {pack['row_id'][i]}")
            for a, pred in predictions_by_arm.items():
                if (pred & pack["seen"].numpy()).any():
                    raise ValueError("Repeated order in validation.")
                np.testing.assert_array_equal(pred[:, ~tests], predictions_by_arm["baseline"][:, ~tests])
                chunks[a].append(pred)
            for i, row in enumerate(rows):
                record = {k: row[k] for k in ("row_id", "pmcid", "turn", "target")}
                record["split"] = group
                for a, pred in predictions_by_arm.items():
                    record[a] = [actions[j] for j in np.flatnonzero(pred[i])] or [SKIP]
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            golds.append(gold)
            group_results[group] = {**inventory(pack), "serving_checks_per_model": len(checks),
                                    "arms": {a: metrics(p, gold, tests) for a, p in predictions_by_arm.items()}}
            strata.append(tuple(case_totals(pack["pmcid"], gold, predictions_by_arm[a], tests)
                                for a in ("baseline", "rsi")))
            print(group, {a: (v["test_precision"], v["test_recall"]) for a, v in group_results[group]["arms"].items()},
                  flush=True)
    part.replace(audit)
    all_y = np.concatenate(golds)
    pooled = {a: metrics(np.concatenate(xs), all_y, tests) for a, xs in chunks.items()}
    targets = np.concatenate(eligible_targets)
    at_budget = {a: rank_at_budget(np.concatenate(scores), targets, pooled["baseline"]["selected_tests"])
                 for a, scores in ranking.items()}
    output = {"model_sha256": digest(MODEL), "selection_sha256": digest(SELECTION),
              "high_precision_selection_sha256": digest(HIGH_SELECTION),
              "predictions_sha256": digest(audit), "cases": sum(g["cases"] for g in group_results.values()),
              "turns": len(all_y), "definitions": {"Y": "Complete next-new-order category set, after the historical repeat guard.",
              "test_precision": "Selected test-category occurrences in Y divided by all selected tests. Excludes exams and Skip.",
              "exact_accuracy": "Exact agreement on all 82 test and 21 examination categories per turn, including Skip."},
              "groups": group_results, "pooled": pooled, "ranking_at_baseline_pooled_order_count": at_budget,
              "paired_case_bootstrap_95ci_delta_percentage_points": paired_intervals(strata),
              "bootstrap": {"replicates": 4000, "unit": "PMCID", "strata": list(GROUPS), "seed": 7319}}
    write(OUT / "rl_validation_metrics.json", output)
    print("Pooled", {a: (s["test_hits"], s["selected_tests"], s["test_recall"], s["exact_accuracy"]) for a, s in pooled.items()},
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["prepare", "train", "calibrate-high-precision", "evaluate"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.step == "prepare":
        for group in ("train", "calibration"):
            prepare(group)
    elif args.step == "train":
        train()
        fit_high_precision()
    elif args.step == "calibrate-high-precision":
        fit_high_precision()
    else:
        evaluate()


if __name__ == "__main__":
    main()
