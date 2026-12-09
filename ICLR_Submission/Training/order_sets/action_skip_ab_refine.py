"""Clone a frozen A checkpoint and refine its capped orders and explicit Skip errors."""
import numpy as np

from action_skip_ab import SETTING, artifact, decisions, load_split, output_dir, score
from action_skip_rules import ProposalPhraseIndex, apply_joint_rules
from compare_skip_choices import dev_metrics
from decision_context import digest
from doctor_action_model import ActionFeatures, logit
from rlcd_data import save_pt
from rlcd_refine_heads import load_pt
from rlcd_rsi import mine
from rsi_feedback import case_bucket
from skip_order_data import SKIP, read, write


ROUNDS = 6
MINING = {"newton_ridge": 4., "initial_shrinkage": .7, "minimum_error_cases": 3,
          "maximum_rules_per_tool_per_round": 4}


def dev_score(pred, y, tests):
    f1 = []
    for cols in (tests, ~tests):
        selected, target = pred[:, cols], y[:, cols]
        f1.append(2*int((selected & target).sum()) / max(1, int(selected.sum()+target.sum())))
    measure = dev_metrics(pred, y, tests)
    measure.update(test_F1=f1[0], exam_F1=f1[1], mean_family_F1=sum(f1)/2)
    return measure


def rank(metrics):
    return (metrics["mean_family_F1"], metrics["exact_turns"], -metrics["false_skip"], -metrics["extra_items"])


def refine(mode="full"):
    out = output_dir(mode)
    selection = out / "selection.json"
    parent_file = artifact("rsi_off", mode)
    assert digest(parent_file) == read(selection)["arms"]["rsi_off"]["checkpoint_sha256"]
    model = load_pt(parent_file)
    cfg = model["original"]["config"]
    head, gate = cfg["doctor_action_head"], cfg["explicit_skip"]
    assert gate["uses_doctor_action"] and head["mode"] == mode and "joint_rsi_rules" not in head
    encoder = ActionFeatures(model["clinical_catalog"], head["legacy_crosswalk"])
    tr, dev = (load_split(g, "rsi_off", model, encoder, mode) for g in ("train", "calibration"))
    train = tr["verbs"] != ""
    promo = dev["part"] == "promotion"
    cases, actions = tr["patients"][train], tr["actions"]
    assert set(cases).isdisjoint(dev["patients"])
    dq, dps = score(dev, head, gate)
    tq, tps = score(tr, head, gate)
    tq, tps = tq[train], tps[train]
    for key in ("eligible", "named", "y", "verbs", "signals"):
        if tr[key] is not None:
            tr[key] = tr[key][train]
    index = ProposalPhraseIndex([t for i,t in enumerate(tr["texts"]) if train[i]], tr["verbs"], tr["signals"],
                                tr["eligible"], actions)
    dev_ix = ProposalPhraseIndex(dev["texts"], dev["verbs"], dev["signals"], dev["eligible"], actions, set(index.terms))
    discovery = np.array([case_bucket(case, "action-skip-rsi-v1", 3) != 0 for case in cases])
    assert set(cases[discovery]).isdisjoint(cases[~discovery])
    truth = np.column_stack((tr["y"], ~tr["y"].any(1)))
    before = decisions(dev, dq, dps, head, SETTING)
    base = dev_score(before[promo], dev["y"][promo], encoder.tests)
    rules, tried, history = [], set(), []
    best = None
    for rd in range(1, ROUNDS+1):
        q, skip = apply_joint_rules(tq, tps, index, rules, actions)
        selected = decisions(tr, q, skip, head, SETTING)
        guesses = np.column_stack((selected, ~selected.any(1)))
        margin = np.column_stack((np.where(tr["eligible"], logit(q), -32.), logit(skip))).astype(np.float32)
        updates, inspected = mine(margin, truth, guesses, index, cases, discovery, [*actions, SKIP], tried, 0, protocol=MINING)
        tried.update(inspected)
        if not updates:
            break
        rules.extend(updates)
        q, skip = apply_joint_rules(dq, dps, dev_ix, rules, actions)
        dp = decisions(dev, q, skip, head, SETTING)
        measure = dev_score(dp[promo], dev["y"][promo], encoder.tests)
        history.append({"round": rd, "added_rules": len(updates), "total_rules": len(rules), "promotion": measure})
        if best is None or rank(measure) > rank(best[2]):
            best = rd, list(rules), measure
        print("Joint RSI", rd, "rules", len(rules), "development F1", round(measure["mean_family_F1"], 5), flush=True)
    chosen, frozen, validation = best if best is not None else (0, [], base)
    head["joint_rsi_rules"] = frozen
    if mode == "verb":
        assert not any(r["term"].startswith("proposal|") and not r["term"].startswith("proposal|verb|") for r in frozen)
    model["config"]["arm"] = f"medium_{mode}_explicit_skip_joint_rsi_cap3"
    path = artifact("joint_rsi", mode)
    save_pt(path, model)
    counts = {k: sum((r["action"] == SKIP if k == "skip" else r["action"] in names) for r in frozen)
              for k,names in (("tests", set(np.asarray(actions)[encoder.tests])),
                              ("exams", set(np.asarray(actions)[~encoder.tests])), ("skip", set()))}
    inputs = ("Only the full A outputs, prior ledger, current reasoning and proposed action enter RSI. "
              "Training targets include both category labels and explicit empty-Y Skip.")
    if mode == "verb":
        inputs = "Only the A outputs, prior ledger, reasoning and the proposed verb enter RSI. The item list is unavailable."
    write(out / "joint_selection.json", {"parent_sha256": digest(parent_file), "model_sha256": digest(path),
          "base_selection_sha256": digest(selection), "training_rows": int(len(cases)),
          "discovery_cases": len(set(cases[discovery])), "weight_fitting_cases": len(set(cases[~discovery])),
          "selected_round": chosen, "rule_counts": counts, "training_protocol": MINING,
          "promotion_cases": len(set(dev["patients"][promo])), "promotion_turns": int(promo.sum()),
          "round_selection": "Among nonzero trained candidates select the largest average test/exam micro-F1 on promotion patients. Break ties by exact sets, fewer false Skips, fewer extras, then earlier round. Report round zero independently.",
          "base_promotion": base, "selected_promotion": validation, "dev_preferred_to_off": rank(validation)>rank(base),
          "rounds": history, "inputs": inputs,
          "train_data_sha256": tr["data_sha256"], "dev_data_sha256": dev["data_sha256"]})
    print("Frozen round", chosen, counts, flush=True)
