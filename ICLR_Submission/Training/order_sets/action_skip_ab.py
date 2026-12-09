"""Fit matched medium models with a doctor action and an explicit, exclusive Skip."""
import argparse

import numpy as np
import torch

from action_skip_ab_data import OUT, RSI_BASE, proposal_rows, score_file
from compare_doctor_action import fit_category_head, model_path
from compare_skip_choices import current_scores, dev_metrics, fit_skip_classifier
from decision_context import digest
from doctor_action_model import CAP, ActionFeatures, action_skip_features, design, explicit_orders, logits, posterior
from explicit_skip import skip_probability
from rlcd_data import save_pt
from rlcd_refine_heads import load_pt
from skip_comparison_control import CONTROL
from skip_order_data import legacy_crosswalk, read, write
from train_precision_rsi import load_group


ARMS = {"rsi_off": CONTROL, "rsi_on": RSI_BASE}
TEST_CUT, EXAM_CUT = .40, .60
SETTING = {"mode": "independent", "skip_threshold": .50, "relative": .80}


def output_dir(mode):
    if mode == "full":
        return OUT
    if mode == "verb":
        return OUT.with_name("order_tools_verb_skip_rsi_ab_20261206")
    raise ValueError(f"Unknown doctor action input {mode}")


def artifact(arm, mode="full"):
    suffix = "historical_rsi" if arm == "rsi_on" else arm
    return output_dir(mode) / f"medium_{mode}_explicit_skip_{suffix}_cap3.pt"


def rule_counts(ck):
    cfg, parent = ck["original"]["config"], ck["original"]["parent"]["config"]
    return {"upstream_rules": len(parent["rsi_policy"]["rules"]), "upstream_nonzero_shared": sum(bool(x) for x in parent["rsi_policy"]["shared"]),
            "medium_rules": len(cfg["rules"]), "precision_rules": len(cfg.get("precision_rsi", {}).get("rules", [])),
            "precision_residual": "precision_rsi" in cfg}


def load_split(group, arm, ck, encoder, mode="full"):
    pack = load_group(group)
    rows, action_hash = proposal_rows(group, pack)
    if arm == "rsi_on":
        p, _, _ = current_scores(pack, ck)
    else:
        cache = load_pt(score_file(group))
        assert cache["checkpoint_sha256"] == digest(CONTROL) and cache["data_sha256"] == pack["data_sha256"]
        assert cache["row_id"] == pack["row_id"]
        if arm == "switch_off":
            assert cache["switch_source_sha256"] == digest(RSI_BASE)
        p = cache["switch_off" if arm == "switch_off" else "p"].numpy()
    p[~pack["present"].numpy()] = 0.
    verbs, signals = encoder.encode([r["doctor_action"] for r in rows], "legacy", include_items=mode != "verb")
    if mode == "verb":
        rows = [{**r, "doctor_action": str(verb) or None} for r, verb in zip(rows, verbs)]
    gate_x, named, eligible = action_skip_features(p, pack["seen"].numpy(), pack["texts"], encoder, verbs, signals)
    assert np.array_equal(eligible, (~pack["seen"] & pack["present"][:, None]).numpy())
    return {"rows": rows, "patients": np.asarray(pack["pmcid"]), "tests": encoder.tests, "actions": encoder.actions,
            "texts": pack["texts"],
            "verbs": verbs, "signals": signals, "y": pack["y"].numpy(), "part": np.asarray(pack["partition"]),
            "base": p, "gate_x": gate_x, "named": named, "eligible": eligible,
            "data_sha256": pack["data_sha256"], "action_sha256": action_hash}


def score(data, head, gate):
    offset, x = design(data["base"], data["verbs"], data["signals"], head["mode"])
    q = posterior(logits(offset, x, head), head, data["tests"])
    q = np.where((data["verbs"] != "")[:, None], q, data["base"])
    ps = skip_probability(data["gate_x"], gate)
    if head.get("joint_rsi_rules"):
        from action_skip_rules import corrected_scores
        return corrected_scores(q, ps, data["texts"], data["verbs"], data["signals"], data["eligible"],
                                data["actions"], head["joint_rsi_rules"])
    return q, ps


def decisions(data, q, ps, head, setting):
    cuts = np.where(data["tests"], head["test_cut"], head["exam_cut"]).astype(np.float32)
    return explicit_orders(q, cuts, data["eligible"], data["named"], ps, setting)


def skip_metrics(ps, gold, threshold):
    pred = ps >= threshold
    bins = np.minimum((ps*10).astype(int), 9)
    gap = sum(np.abs((ps[bins == i]-gold[bins == i]).sum(dtype=np.float64)) for i in range(10))
    return {"brier": float(np.mean((ps.astype(np.float64)-gold)**2)), "ece_10_equal_width": float(gap/len(ps)),
            "mean_probability": float(ps.mean()), "observed_rate": float(gold.mean()),
            "correct_skip_classifications": int((pred == gold).sum()), "turns": len(ps)}


def fit(mode="full"):
    out = output_dir(mode)
    out.mkdir(parents=True, exist_ok=True)
    record = {"task": "Matched offline A/B on raw original doctor proposals, prior context, no-repeat ledger and explicit Skip.",
              "main_policy": dict(SETTING), "test_threshold": TEST_CUT, "exam_threshold": EXAM_CUT, "joint_order_cap": CAP,
              "selection": "Thresholds fixed before this evaluation at the previous full action model's family cutoffs and the prior binary Skip cutoff. Heads fit on the same RL training rows. Probability calibration uses the same separate RL patients.",
              "arms": {}}
    if mode == "verb":
        record.update(task="Matched type-only doctor action with an exclusive Skip.",
                      action_input="Only the pre-execution verb enters the selector. The project list, its length and all mappings are withheld from the category head, Skip, rescue and RSI.")
    parent = load_pt(CONTROL)
    current = load_pt(RSI_BASE)
    assert parent["clinical_catalog"] == current["clinical_catalog"]
    assert all(not x for x in rule_counts(parent).values()) and rule_counts(current)["upstream_rules"] > 0
    a = parent["original"]["parent"]
    b = current["original"]["parent"]
    assert torch.equal(a["tool_vectors"], b["tool_vectors"]) and a["config"]["train_sha256"] == b["config"]["train_sha256"]
    assert all(torch.equal(v, b["state_dict"][k]) for k,v in a["state_dict"].items())
    record["catalog_sha256"] = parent["config"]["clinical_catalog_sha256"]
    cross = {k: sorted(v) for k,v in legacy_crosswalk(parent["original"]["config"]["actions"]).items()}
    enc = ActionFeatures(parent["clinical_catalog"], cross)
    old = load_pt(model_path("full"))["original"]["config"]["doctor_action_head"]
    assert (old["test_cut"], old["exam_cut"], old["cap"]) == (TEST_CUT, EXAM_CUT, CAP)
    arms = ARMS if mode == "full" else {"rsi_off": CONTROL}
    for arm, path in arms.items():
        ck = load_pt(path)
        cfg = ck["original"]["config"]
        assert cfg["size"] == "medium" and cfg["seed"] == 73 and cfg["actions"] == enc.actions
        train, dev = (load_split(g, arm, ck, enc, mode) for g in ("train", "calibration"))
        assert set(train["patients"]).isdisjoint(dev["patients"])
        valid = train["verbs"] != ""
        cp = dev["part"] == "probability"
        groups = {k: dev["part"] == k for k in ("probability", "threshold", "promotion")}
        assert sum(int(v.sum()) for v in groups.values()) == len(dev["rows"])
        cases = [set(dev["patients"][v]) for v in groups.values()]
        assert all(a.isdisjoint(b) for i,a in enumerate(cases) for b in cases[i+1:])
        head, log, _ = fit_category_head(mode, train, dev, cross, train["eligible"], dev["eligible"])
        head.update(test_cut=TEST_CUT, exam_cut=EXAM_CUT, only_if_empty=False)
        gate = fit_skip_classifier(train["gate_x"][valid], torch.from_numpy(~train["y"][valid].any(1)),
                                   dev["gate_x"][cp], torch.from_numpy(~dev["y"][cp].any(1)))
        gate.update(uses_doctor_action=True, setting=dict(SETTING))
        cfg.update(doctor_action_head=head, explicit_skip=gate)
        ck["config"].update(arm=f"medium_{mode}_explicit_skip_{arm}", total_order_cap=CAP)
        path_out = artifact(arm, mode)
        save_pt(path_out, ck)
        q, ps = score(dev, head, gate)
        pred = decisions(dev, q, ps, head, SETTING)
        info = {"source_sha256": digest(path), "checkpoint_sha256": digest(path_out),
                "rsi": rule_counts(ck), "category_fit": log, "category_affine": {k:head[k] for k in ("test_affine", "exam_affine")},
                "skip_affine": gate["affine"], "skip_features": gate["weights"].numel(),
                "training_rows": int(valid.sum()), "training_cases": len(set(train["patients"][valid])),
                "inputs": {g: [s["data_sha256"], s["action_sha256"]] for g,s in (("train",train),("calibration",dev))},
                "development": {k: {"turns": int(m.sum()), "cases":len(set(dev["patients"][m])),
                              "orders": dev_metrics(pred[m], dev["y"][m], enc.tests),
                              "skip": skip_metrics(ps[m], ~dev["y"][m].any(1), SETTING["skip_threshold"])}
                              for k,m in groups.items()}}
        if arm == "rsi_on":
            info["max_absolute_delta_from_archived_action_coefficients"] = float(np.abs(np.asarray(head["coefs"])-old["coefs"]).max())
        record["arms"][arm] = info
        print("Fitted", arm, info["training_rows"], "development", info["development"]["promotion"], flush=True)
        del train, dev
    if mode == "full":
        assert record["arms"]["rsi_off"]["inputs"] == record["arms"]["rsi_on"]["inputs"]
    else:
        full = read(OUT / "selection.json")
        for key in ("source_sha256", "inputs", "training_rows", "training_cases"):
            assert record["arms"]["rsi_off"][key] == full["arms"]["rsi_off"][key]
        for key in ("catalog_sha256", "main_policy", "test_threshold", "exam_threshold", "joint_order_cap"):
            assert record[key] == full[key]
    write(out / "selection.json", record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("fit", "refine", "evaluate"))
    parser.add_argument("--action-input", choices=("full", "verb"), default="full")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.step == "fit":
        fit(args.action_input)
    elif args.step == "refine":
        from action_skip_ab_refine import refine
        refine(args.action_input)
    else:
        from action_skip_ab_evaluate import evaluate
        evaluate(args.action_input)
