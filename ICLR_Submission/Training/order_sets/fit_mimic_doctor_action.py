"""Fit a proposal-aware readout on a frozen MIMIC or semantic A4 checkpoint using pre-execution doctor actions."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from compare_doctor_action import fit_weights
from decision_context import digest
from doctor_action_data import OUT
from doctor_action_model import CAP, MEDICAL, ActionFeatures, design, logits, parse_proposal
from experiment import write_json
from mimic_decision_model import ChartDecisionPolicy
from rlcd_train import fit_affine
from semantic_states import STATE_FIELDS
from skip_order_data import DATA, legacy_crosswalk, read, records
from train_mimic_decision import save


def collect(split, score_rows, encoder):
    action_file = OUT / f"{split}_actions.jsonl"
    state_file = DATA / f"{split}.jsonl"
    sources = read(OUT / f"{split}_sources.json")
    if digest(action_file) != sources["rows_sha256"] or digest(state_file) != sources["input_sha256"]:
        raise ValueError(f"{split}: pre-execution actions and the original input manifest disagree")
    entries = {r["row_id"]: r for r in records(action_file) if parse_proposal(r["doctor_action"])[0] in MEDICAL}
    action_index = {name: j for j, name in enumerate(encoder.actions)}
    cases, seen, raw_actions, labels, pending, base = set(), set(), [], [], [], []
    n_skipped = 0
    for row in records(state_file):
        rid = row["row_id"]
        if rid not in entries:
            continue
        e = entries[rid]
        if (rid in seen or e["pmcid"] != row["pmcid"] or e["turn"] != row["turn"] or e["origin"] != row["origin"]
                or e["action_source"] not in ("raw", "doctor_raw")):
            raise ValueError(f"{split}: action provenance mismatch")
        seen.add(rid)
        if not row["intent_complete"]:
            n_skipped += 1
            continue
        cases.add(row["pmcid"])
        raw_actions.append(e["doctor_action"])
        y = np.zeros(len(encoder.actions), dtype=np.float32)
        for name in row["intent_target"]:
            y[action_index[name]] = 1
        labels.append(y)
        pending.append({k: row[k] for k in STATE_FIELDS})
        if len(pending) == 128:
            base.append(score_rows(pending).numpy())
            pending.clear()
            if len(base) % 16 == 0:
                print(split, "scored", sum(len(x) for x in base), flush=True)
    if pending:
        base.append(score_rows(pending).numpy())
    if seen != entries.keys() or not raw_actions:
        raise ValueError(f"{split}: unmatched doctor actions or empty split")
    verbs, signals = encoder.encode(raw_actions, "legacy")
    base = np.concatenate(base)
    off, x = design(base, verbs, signals, "full")
    family = np.where(verbs[:, None] == "order_tests", encoder.tests, ~encoder.tests)
    stats = {"rows": len(verbs), "cases": len(cases), "requested_family_counts": dict(Counter(verbs.tolist())),
             "incomplete_targets_excluded": n_skipped, "action_source_sha256": sources["rows_sha256"],
             "state_source_sha256": sources["input_sha256"]}
    print(split, stats["rows"], "decisions on", stats["cases"], "cases", flush=True)
    return off, x, np.stack(labels), family, cases, stats


def train(args):
    if args.base.resolve() == args.out.resolve():
        raise ValueError("The proposal-aware checkpoint needs its own output path")
    torch.set_num_threads(4)
    ck = torch.load(args.base, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if cfg.get("doctor_action_head"):
        raise ValueError("Expected a parent checkpoint without a pre-existing action readout")
    if (cfg.get("mode"), cfg.get("arm")) == ("semantic_order_rlcd", "A4_mention"):
        from semantic_router import SemanticOrderAgent
        policy = SemanticOrderAgent(ck, torch.device("cpu"))
    elif (cfg.get("mode"), cfg.get("arm")) == ("mimic_chart_decision_v1", "chart_decision_mimic"):
        policy = ChartDecisionPolicy(ck)
    else:
        raise ValueError("Expected the native-fine-tuned MIMIC or released semantic A4 parent")
    cross = {k: sorted(v) for k, v in legacy_crosswalk(cfg["actions"]).items()}
    encoder = ActionFeatures(cfg["tools"], cross)
    off, x, y, mask, train_cases, tr = collect("train", policy.batch_intent, encoder)
    co, cx, cy, cm, cal_cases, cal = collect("calibration", policy.batch_intent, encoder)
    ids = pd.read_parquet(args.test_split, columns=["pmcid", "source_pmcid"])
    test_ids = set(ids.pmcid) | set(ids.source_pmcid)
    if train_cases & cal_cases or (train_cases | cal_cases) & test_ids:
        raise ValueError("Training, calibration and TEST cases must be disjoint")
    w, fitting = fit_weights(off, x, y, mask, encoder.tests, brier_weight=.5)
    head = {"coefs": w, "legacy_crosswalk": cross, "mode": "full", "cap": CAP,
            "test_cut": cfg["test_threshold"], "exam_cut": cfg["threshold"]}
    z = logits(co, cx, head)
    for name, scope in (("test", encoder.tests), ("exam", ~encoder.tests)):
        eligible = cm & scope
        head[f"{name}_affine"] = fit_affine(torch.from_numpy(z[eligible]).sigmoid(), torch.from_numpy(cy[eligible]))
        fit = head[f"{name}_affine"]
        if not np.isfinite(list(fit.values())).all() or fit["slope"] <= 0:
            raise ValueError("Invalid calibrated probabilities")
    parent_arm = cfg["arm"]
    cfg.update(arm=parent_arm + "_doctor_action", doctor_action_head=head)
    ck["parent_sha256"] = digest(args.base)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, ck)
    metric = {"parent_arm": parent_arm, "parent_sha256": ck["parent_sha256"], "checkpoint_sha256": digest(args.out),
              "unchanged_thresholds": {"tests": head["test_cut"], "exams": head["exam_cut"]},
              "training": tr, "calibration": cal, "fit": fitting, "base_frozen": True,
              "effective_readout_coefficients": int(np.size(w)), "affine_coefficients": 4,
              "total_test_cases_checked_for_overlap": len(ids), "overlap_cases": 0,
              "calibration_fit": {k: head[k] for k in ("test_affine", "exam_affine")}}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.report, metric)
    print("Saved", args.out, "SHA256", metric["checkpoint_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("base", "out", "report", "test-split"):
        parser.add_argument("--" + field, required=True, type=Path)
    train(parser.parse_args())
