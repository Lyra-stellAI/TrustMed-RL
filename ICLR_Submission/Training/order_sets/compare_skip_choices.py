"""Select Skip policies on development patients and compare their decisions on matched RL turns."""
import argparse
import json

import numpy as np
import torch

from decision_context import digest
from evaluate_catalog_descriptions import STATE
from experiment import OrderSetAgent
from explicit_skip import decide, features, medical_options, requested_objects, restore_requests, skip_probability
from rlcd_data import save_pt
from rlcd_refine_heads import load_pt
from rlcd_model import marginal
from rlcd_refinement import calibrated, to_margin
from rlcd_train import fit_affine
from skip_comparison_control import CONTROL, OUT
from skip_order_data import DATA, SKIP, read, records, write
from skip_order_evaluate import GROUPS
from tool_catalog import PE
from tool_selector import CatalogTerms
from train_precision_rsi import BASE, MODEL, OUT as PRIOR, load_group, policy_margin, sigmoid


GATE = OUT / "gate_selection.json"
EXPLICIT = OUT / "medium_explicit_skip.pt"
RESCUE = OUT / "medium_rescue_skip.pt"
NAMES = OUT / "medium_named_request_fallback.pt"
COMBINED = OUT / "medium_skip_and_named_request.pt"
NAMED_SELECTION = OUT / "named_request_selection.json"
TOLERANCE = .005


def current_scores(pack, ck):
    cfg = ck["original"]["config"]
    tests = np.array([not a.startswith(PE) for a in pack["actions"]])
    p = sigmoid(pack["margin"].numpy())
    p[:, tests] = sigmoid(policy_margin(pack, cfg, tests))
    cuts = np.where(tests, cfg["test_threshold"], cfg["threshold"]).astype(np.float32)
    return p, tests, cuts


def dev_metrics(pred, gold, tests):
    match = pred & gold
    def precision(cols):
        return int(match[:, cols].sum()) / max(1, int(pred[:, cols].sum()))
    return {"choice_hit_turns": int(match.any(1).sum()), "false_skip": int((~pred.any(1) & gold.any(1)).sum()),
            "exact_turns": int((pred == gold).all(1).sum()), "extra_items": int((pred & ~gold).sum()),
            "test_precision": precision(tests), "exam_precision": precision(~tests)}


def ranking(measure, ref):
    deficit = max(0., ref["test_precision"]-TOLERANCE-measure["test_precision"],
                  ref["exam_precision"]-TOLERANCE-measure["exam_precision"])
    return (-deficit, measure["choice_hit_turns"], measure["exact_turns"], -measure["extra_items"])


def fit_skip_classifier(x, skip_y, calibration_x, calibration_y):
    x = torch.from_numpy(x)
    w = torch.zeros(x.shape[1], requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([w, bias], max_iter=80, line_search_fn="strong_wolfe",
                                  tolerance_grad=1e-7, tolerance_change=1e-10)
    def loss():
        optimizer.zero_grad()
        bce = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + bias, skip_y.float(), reduction="sum")
        objective = (bce + 1.5*w.square().sum()) / len(x)
        objective.backward()
        return objective
    optimizer.step(loss)
    affine = fit_affine((torch.from_numpy(calibration_x) @ w.detach() + bias.detach()).sigmoid(), calibration_y)
    return {"weights": w.detach().clone(), "intercept": float(bias.detach()), "affine": affine}


def train_gate():
    OUT.mkdir(exist_ok=True)
    ck = load_pt(MODEL)
    train, dev = load_group("train"), load_group("calibration")
    if not set(train["pmcid"]).isdisjoint(dev["pmcid"]):
        raise ValueError("Gate training and development share cases.")
    tr_p, tests, cuts = current_scores(train, ck)
    p, _, _ = current_scores(dev, ck)
    terms = CatalogTerms(ck["clinical_catalog"], True)
    x, _, _ = features(tr_p, train["seen"].numpy(), train["texts"], train["actions"], terms)
    dx, named, eligible = features(p, dev["seen"].numpy(), dev["texts"], dev["actions"], terms)
    part = np.asarray(dev["partition"])
    calibrate, tune, confirm = (part == k for k in ("probability", "threshold", "promotion"))
    masks = [set(np.asarray(dev["pmcid"])[ix]) for ix in (calibrate, tune, confirm)]
    assert all(a.isdisjoint(b) for i, a in enumerate(masks) for b in masks[i+1:])
    gate = fit_skip_classifier(x, ~train["y"].any(1), dx[calibrate], ~dev["y"][calibrate].any(1))
    ps = skip_probability(dx, gate)
    y = dev["y"].numpy()
    original = (p >= cuts) & eligible
    ref = dev_metrics(original[tune], y[tune], tests)
    ranked = {}
    def consider(name, option, pred):
        score = dev_metrics(pred[tune], y[tune], tests)
        key = ranking(score, ref)
        if name not in ranked or key > ranked[name][0]:
            ranked[name] = (key, {"setting": option, "threshold_split": score,
                                  "promotion_split": dev_metrics(pred[confirm], y[confirm], tests)})

    for s in (1., .95, .9, .85, .8, .75, .65, .55, .45, .35, .25):
        consider("lower_cut", {"scale": s}, (p >= cuts*s) & eligible)
    for rel in (.8, .6, .4, .95):
        regular, restored = medical_options(p, eligible, named, cuts, rel)
        for mode in ("independent", "rescue_only"):
            for threshold in (.50, .40, .30, .20, .10, .60, .70, .80, .90, .95, .98):
                setting = {"mode": mode, "skip_threshold": threshold, "relative": rel}
                consider(mode, setting, decide(regular, restored, ps, setting))
    options = {k: v[1] for k,v in ranked.items()}
    for mode, path in (("independent", EXPLICIT), ("rescue_only", RESCUE)):
        variant = load_pt(MODEL)
        variant["config"]["arm"] = "medium_" + mode + "_skip"
        variant["original"]["config"]["explicit_skip"] = {**gate, "setting": options[mode]["setting"]}
        save_pt(path, variant)
        options[mode]["sha256"] = digest(path)
    split_counts = {k: {"turns": int(ix.sum()), "cases": len(set(np.asarray(dev["pmcid"])[ix]))}
                    for k, ix in (("probability", calibrate), ("threshold", tune), ("promotion", confirm))}
    write(GATE, {"base_sha256": digest(BASE), "rsi_sha256": digest(MODEL),
          "train_turns": len(x), "train_cases": len(set(train["pmcid"])), "training_sha256": train["data_sha256"],
          "development": split_counts, "dev_sha256": dev["data_sha256"], "reference_threshold_split": ref,
          "reference_promotion_split": dev_metrics(original[confirm], y[confirm], tests),
          "selection": "On threshold-development patients, maximize turns recovering at least one intended item, then exact turns, with each family precision at most 0.5 percentage points below the incumbent. If no such candidate, minimize that shortfall first. Promotion patients are reported separately.",
          "gate_supervision": "Y empty after prior-order deduplication; no chart result enters gate training or prediction.",
          "options": options})
    print("Frozen gate operating points", {k: v["setting"] for k,v in options.items()}, flush=True)


def fit_request_floor():
    dev = load_group("calibration")
    ck = load_pt(RESCUE)
    assert digest(RESCUE) == read(GATE)["options"]["rescue_only"]["sha256"]
    p, tests, cuts = current_scores(dev, ck)
    terms = CatalogTerms(ck["clinical_catalog"], True)
    x, named, eligible = features(p, dev["seen"].numpy(), dev["texts"], dev["actions"], terms)
    mentions = terms.transform([requested_objects(t) for t in dev["texts"]]).numpy()[:, :, 0].astype(bool)
    gate = ck["original"]["config"]["explicit_skip"]
    setting = gate["setting"]
    regular, rescue = medical_options(p, eligible, named, cuts, setting["relative"])
    reopened = decide(regular, rescue, skip_probability(x, gate), setting)
    y = dev["y"].numpy()
    part = np.asarray(dev["partition"])
    tune, confirm = part == "threshold", part == "promotion"
    ref = dev_metrics(regular[tune], y[tune], tests)
    output = {}
    for name, parent, path in (("names_only", regular, NAMES), ("combined", reopened, COMBINED)):
        candidates = []
        for floor in (1., .85, .7, .55, .4, .25, .1, 0.):
            pred = restore_requests(parent, eligible, mentions, p, cuts, floor)
            metrics = dev_metrics(pred[tune], y[tune], tests)
            candidates.append((ranking(metrics, ref), floor, metrics, dev_metrics(pred[confirm], y[confirm], tests)))
        _, floor, scores, promotion = max(candidates, key=lambda c: (c[0], c[1]))
        selected = {**setting, "mode": "names_only" if name == "names_only" else "rescue_only", "request_floor": floor}
        variant = load_pt(RESCUE)
        variant["config"]["arm"] = "medium_skip_" + name
        variant["original"]["config"]["explicit_skip"]["setting"] = selected
        save_pt(path, variant)
        output[name] = {"setting": selected, "sha256": digest(path), "threshold_split": scores, "promotion_split": promotion}
    write(NAMED_SELECTION, {"gate_selection_sha256": digest(GATE), "dev_sha256": dev["data_sha256"],
          "protocol": "Exploratory response to the previously discussed scrotal ultrasound example. No case-specific terms. Choose on RL development using the original precision floors. Also evaluate after excluding every turn of PMC3366205.",
          "options": output})
    print("Frozen explicit-request operating points", {k: v["setting"] for k,v in output.items()}, flush=True)


@torch.inference_mode()
def score_control():
    if digest(CONTROL) != read(OUT/"no_rsi_selection.json")["checkpoint_sha256"]:
        raise ValueError("The control differs from the frozen development choice.")
    agent = OrderSetAgent(CONTROL, "cpu", clinical_catalog=True)
    scorer = agent.tool_policy.intent
    assert not scorer.cfg["rules"] and not scorer.encoder.cfg["rsi_policy"]["rules"]
    for group in GROUPS:
        rows = [r for r in records(DATA/(group+".jsonl")) if r["complete"]]
        pack = load_group(group)
        assert pack["row_id"] == [r["row_id"] for r in rows]
        probs = []
        for i in range(0, len(rows), 96):
            states = [{k: row[k] for k in STATE} for row in rows[i:i+96]]
            z, lp = scorer.net(scorer.encoder.batch(states))
            probs.append(calibrated(to_margin(marginal(z, lp)), scorer.cfg["affine"]))
        p = torch.cat(probs)
        p[~pack["present"]] = 0
        pred = (p >= agent.tool_policy.thresholds) & ~pack["seen"]
        for i in np.linspace(0, len(rows)-1, 11, dtype=int):
            expected = [a for a, on in zip(pack["actions"], pred[i]) if on] or [SKIP]
            assert agent.choose({k: rows[i][k] for k in STATE})["decision_actions"] == expected
        save_pt(OUT/(group+"_no_rsi.pt"), {"row_id": pack["row_id"], "pred": pred,
                "control_sha256": digest(CONTROL), "source_sha256": pack["data_sha256"]})
        print("Scored no-RSI control", group, len(rows), flush=True)


def family_counts(pred, y):
    hits, n, gold = int((pred & y).sum()), int(pred.sum()), int(y.sum())
    return {"hits": hits, "orders": n, "targets": gold, "extra": n-hits, "missed": gold-hits,
            "precision": hits/n if n else None, "recall": hits/gold if gold else None}


def measured(pred, y, tests, outcomes):
    empty, intended = ~pred.any(1), y.any(1)
    false_skip = empty & intended
    result = {"turns": len(y), "intended_turns": int(intended.sum()), "skip": int(empty.sum()),
              "true_skip": int((empty & ~intended).sum()), "false_skip": int(false_skip.sum()),
              "false_skip_fraction_of_intended": float(false_skip.sum()/intended.sum()),
              "exact_sets": int((pred == y).all(1).sum()), "exact_accuracy": float((pred == y).all(1).mean()),
              "tests": family_counts(pred[:, tests], y[:, tests]), "exams": family_counts(pred[:, ~tests], y[:, ~tests])}
    result["evidence"] = {}
    for kind, support in outcomes.items():
        per = {}
        for fam, cols in (("tests", tests), ("exams", ~tests)):
            s, medical = support[:, cols], pred[:, cols]
            hits = int((medical & s).sum())
            per[fam] = {"target_items": int(s.sum()), "selected": hits, "missed": int(s.sum())-hits,
                        "items_missed_on_skip": int(s[empty].sum()), "skip_turns_with_result": int((empty & s.any(1)).sum())}
        per["skip_turns_either_family"] = int((empty & support.any(1)).sum())
        result["evidence"][kind] = per
    return result


def changes(parent, candidate, gold, tests, support):
    was_skip, now_skip = ~parent.any(1), ~candidate.any(1)
    opened, vetoed = was_skip & ~now_skip, ~was_skip & now_skip
    got = candidate & gold
    result = {"previous_skips_opened": int(opened.sum()), "opened_with_Y_hit": int((opened & got.any(1)).sum()),
              "opened_on_empty_Y": int((opened & ~gold.any(1)).sum()),
              "opened_with_nonempty_Y_but_no_hit": int((opened & gold.any(1) & ~got.any(1)).sum()),
              "vetoed_nonempty_predictions": int(vetoed.sum()),
              "vetoed_with_previously_correct_item": int((vetoed & (parent & gold).any(1)).sum())}
    for fam, cols in (("tests", tests), ("exams", ~tests)):
        new, old = (arr[:, cols] for arr in (candidate, parent))
        ref, real = gold[:, cols], support[:, cols]
        result[fam] = {"added_Y_hits": int((new & ~old & ref).sum()), "lost_Y_hits": int((~new & old & ref).sum()),
                       "added_extra": int((new & ~old & ~ref).sum()), "removed_extra": int((~new & old & ~ref).sum()),
                       "added_verified_results": int((new & ~old & real).sum()),
                       "lost_verified_results": int((~new & old & real).sum()),
                       "verified_results_recovered_from_previous_skip": int((new[opened] & real[opened]).sum())}
    return result


def case_values(cases, pred, gold, tests, support):
    skip, intended = ~pred.any(1), gold.any(1)
    vectors = [skip & intended, intended, (pred == gold).all(1), np.ones(len(gold), dtype=int)]
    for cols in (tests, ~tests):
        y, selected, backed = (arr[:, cols] for arr in (gold, pred, support))
        vectors.extend(((y & selected).sum(1), selected.sum(1), (selected & backed).sum(1), backed.sum(1)))
    subjects, ix = np.unique(cases, return_inverse=True)
    values = np.zeros((len(subjects), len(vectors)), dtype=np.int64)
    np.add.at(values, ix, np.column_stack(vectors))
    return values


def intervals(strata, parent, candidate):
    rng = np.random.default_rng(71211)
    def rates(a):
        return a[:, ::2] / np.maximum(a[:, 1::2], 1)
    left = right = 0
    for group in strata:
        n = len(group[parent])
        ix = rng.integers(0, n, size=(4000, n))
        left = left + group[parent][ix].sum(1)
        right = right + group[candidate][ix].sum(1)
    bounds = np.quantile(100*(rates(right)-rates(left)), [.025, .975], axis=0)
    names = ("false_skip_rate", "exact_accuracy", "test_precision", "verified_test_recall", "exam_precision", "verified_exam_recall")
    return {name: bounds[:, j].tolist() for j, name in enumerate(names)}


def evaluate():
    from skip_result_evidence import EVIDENCE, INDEX
    cfg = read(GATE)
    no_rsi = read(OUT/"no_rsi_selection.json")
    ck = load_pt(MODEL)
    assert digest(MODEL) == cfg["rsi_sha256"] and digest(BASE) == cfg["base_sha256"]
    agents = {}
    named_cfg = read(NAMED_SELECTION)
    assert named_cfg["gate_selection_sha256"] == digest(GATE)
    choices = {**cfg["options"], **named_cfg["options"]}
    for mode, path in (("independent", EXPLICIT), ("rescue_only", RESCUE), ("names_only", NAMES), ("combined", COMBINED)):
        assert digest(path) == choices[mode]["sha256"]
        agents[mode] = OrderSetAgent(path, "cpu", clinical_catalog=True)
    gate = agents["independent"].tool_policy.intent.cfg["explicit_skip"]
    terms = CatalogTerms(ck["clinical_catalog"], True)
    evidence = {r["row_id"]: r for r in records(EVIDENCE)}
    archive = {r["row_id"]: r for r in records(PRIOR/"rl_validation_predictions.jsonl")}
    assert evidence.keys() == archive.keys()
    excluded = {r["pmcid"] for g in ("train", "calibration") for r in records(DATA/(g+".jsonl"))}
    subjects, groups, Ys, strata, case_ids = set(), {}, [], [], []
    all_predictions, all_outcomes = {}, {}
    out = OUT/"validation_predictions.jsonl"
    tmp = out.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for group in GROUPS:
            pack = load_group(group)
            patients = set(pack["pmcid"])
            assert patients.isdisjoint(excluded | subjects)
            subjects |= patients
            actions, ids = pack["actions"], pack["row_id"]
            outcomes = {k: np.array([[a in evidence[rid][k] for a in actions] for rid in ids])
                        for k in ("returned_strict", "returned_category", "chart_literal_tests", "chart_category")}
            p, tests, cuts = current_scores(pack, ck)
            x, named, eligible = features(p, pack["seen"].numpy(), pack["texts"], actions, terms)
            ps = skip_probability(x, gate)
            mentions = terms.transform([requested_objects(t) for t in pack["texts"]]).numpy()[:, :, 0].astype(bool)
            y = pack["y"].numpy()
            predictions = {a: np.array([[s in archive[rid][a] for s in actions] for rid in ids]) for a in
                           ("baseline", "rsi", "baseline_at_rsi_threshold", "rsi_at_original_threshold")}
            loaded = load_pt(OUT/(group+"_no_rsi.pt"))
            assert loaded["row_id"] == ids and loaded["source_sha256"] == pack["data_sha256"]
            assert loaded["control_sha256"] == no_rsi["checkpoint_sha256"] == digest(CONTROL)
            predictions["without_any_rsi"] = loaded["pred"].numpy()
            np.testing.assert_array_equal(predictions["rsi"], (p >= cuts) & eligible)
            scale = cfg["options"]["lower_cut"]["setting"]["scale"]
            predictions["lower_cut"] = (p >= scale*cuts) & eligible
            for mode in agents:
                setting = choices[mode]["setting"]
                regular, rescue = medical_options(p, eligible, named, cuts, setting["relative"])
                selected = regular if setting["mode"] == "names_only" else decide(regular, rescue, ps, setting)
                if "request_floor" in setting:
                    selected = restore_requests(selected, eligible, mentions, p, cuts, setting["request_floor"])
                predictions[mode] = selected
            legacy = list(records(DATA.parent/(group+"_predictions.jsonl")))
            assert [r["row_id"] for r in legacy] == ids
            predictions["archived_explicit_head_short_menu"] = np.array(
                [[a in r["predictions"]["medium_joint"] for a in actions] for r in legacy])
            states = [r for r in records(DATA/(group+".jsonl")) if r["complete"]]
            assert [r["row_id"] for r in states] == ids
            for name, agent in agents.items():
                sample = set(np.linspace(0, len(y)-1, 10, dtype=int))
                different = (predictions["rsi"] != predictions[name]).any(1)
                sample.update(np.flatnonzero(different)[:7])
                for i in sample:
                    said = agent.choose({k: states[i][k] for k in STATE})
                    expected = [actions[j] for j in np.flatnonzero(predictions[name][i])] or [SKIP]
                    assert said["decision_actions"] == expected and abs(said["skip_probability"]-ps[i]) < .0001
            assert all(not (mask & ~y).any() for mask in outcomes.values())
            assert all(not (pred & pack["seen"].numpy()).any() for pred in predictions.values())
            groups[group] = {"cases": len(patients), "data_sha256": pack["data_sha256"],
                             "arms": {k: measured(v, y, tests, outcomes) for k,v in predictions.items()}}
            for k, arr in predictions.items():
                all_predictions.setdefault(k, []).append(arr)
            for k, arr in outcomes.items():
                all_outcomes.setdefault(k, []).append(arr)
            strata.append({k: case_values(pack["pmcid"], v, y, tests, outcomes["returned_strict"]) for k,v in predictions.items()})
            Ys.append(y)
            case_ids.extend(pack["pmcid"])
            for i, rid in enumerate(ids):
                row = {k: archive[rid][k] for k in ("row_id", "pmcid", "turn", "target", "split")}
                row["skip_probability"] = float(ps[i])
                row.update({k: [actions[j] for j in np.flatnonzero(v[i])] or [SKIP] for k,v in predictions.items()})
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(out)
    pred = {k: np.concatenate(v) for k,v in all_predictions.items()}
    results = {k: np.concatenate(v) for k,v in all_outcomes.items()}
    y = np.concatenate(Ys)
    comparisons = [("without_any_rsi", "rsi"), ("baseline", "rsi"), ("rsi_at_original_threshold", "rsi"),
                   ("rsi", "independent"), ("rsi", "rescue_only"), ("independent", "rescue_only"),
                   ("rsi", "names_only"), ("rsi", "combined"), ("rescue_only", "combined")]
    paired = {a+" to "+b: {"counts": changes(pred[a], pred[b], y, tests, results["returned_strict"]),
              "case_bootstrap_95ci_delta_percentage_points": intervals(strata, a, b)} for a,b in comparisons}
    pooled = {k: measured(v, y, tests, results) for k,v in pred.items()}
    other = np.asarray(case_ids) != "PMC3366205"
    sensitivity = {a: measured(pred[a][other], y[other], tests, {k:v[other] for k,v in results.items()})
                   for a in ("rsi", "names_only", "combined")}
    report = {"cases": len(subjects), "turns": len(y), "target": "Complete next-new-order weak labels on the same recorded RL turns.",
              "false_skip": "Predicted empty while at least one eligible category is in Y.",
              "returned_strict": "Same-turn observation from the historical action contained a materialized finding or attached image. Tests require a baseline chart name covering the grounded reasoning span and a compatible category; exams require a finding in the requested system. Post-treatment, unavailable, pending, undelivered and repeated-image placeholders excluded.",
              "returned_category": "Same-turn named baseline test result in the intended category or an actual finding in the intended examination system. Tests can differ within a category.",
              "chart_category": "At least one named baseline record in the same category anywhere in the case. Does not establish the requested test would return here.",
              "full_no_rsi": no_rsi, "gate_selection": cfg, "named_request_selection": named_cfg, "outcome_index_sha256": digest(INDEX),
              "excluding_all_turns_of_discussed_case": {"cases": len(set(np.asarray(case_ids)[other])), "arms": sensitivity},
              "evidence_sha256": digest(EVIDENCE), "predictions_sha256": digest(out), "groups": groups, "pooled": pooled,
              "comparisons": paired, "bootstrap": "4,000 paired PMCID resamples stratified by validation split; seed 71211."}
    write(OUT/"comparison.json", report)
    print("Arms", {k: (v["false_skip"], v["evidence"]["returned_strict"]["tests"]["items_missed_on_skip"],
          v["evidence"]["returned_strict"]["exams"]["items_missed_on_skip"]) for k,v in pooled.items()}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("fit", "fit-requests", "control", "evaluate"))
    args = cli.parse_args()
    torch.set_num_threads(3)
    if args.step == "fit":
        train_gate()
    elif args.step == "fit-requests":
        fit_request_floor()
    elif args.step == "control":
        score_control()
    else:
        evaluate()
