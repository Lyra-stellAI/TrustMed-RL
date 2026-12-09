"""Train a medium RLCD control without any learned RSI correction, on the few-example menu."""
import random

import numpy as np
import torch

from clinical_catalog import catalog_digest, use_clinical_catalog
from decision_context import digest
from experiment import labelled
from objective import set_loss
from rlcd_data import KEYS, save_pt
from rlcd_model import EvidenceEncoder
from rlcd_refine_heads import load_pt
from rlcd_refinement import MediumSelector, calibrated, to_margin
from rlcd_train import PROTOCOL, cpu_state, fit, fit_affine, predict
from rsi_feedback import FOLDS, FOLD_EPOCHS, PARENT, SEED, base_inputs, case_bucket, logits, rows_for
from rsi_policy import empty_policy
from skip_order_data import DATA, ROOT, SOURCE, records, write
from skip_order_features import medical_targets
from tool_catalog import PE
from tool_selector import PairHead
from train_precision_rsi import MODEL, load_group, policy_margin, sigmoid


OUT = ROOT / "analysis/order_tools_skip_comparison_20261206"
CONTROL = OUT / "medium_without_rsi.pt"


def crossfit(archive, parent, device):
    rows = rows_for(SOURCE, "train")
    cfg = archive["config"]
    if digest(SOURCE / "train.jsonl") != cfg["train_sha256"]:
        raise ValueError("The unrefined parent was fit on different training data.")
    for a, b in zip(cfg["tools"], parent["config"]["tools"], strict=True):
        assert a["action"] == b["action"] and a["examples"] == b["examples"] and a["aliases"] == b["aliases"]
    # Same clinical query and literal matches for the two menus. Fit on the archived menu
    # as the frozen supervised parent was, then score held-out patients using the new vectors.
    q, matches, _ = base_inputs(rows, cfg)
    y, complete = labelled(rows, cfg["actions"])
    old_vectors, few_vectors = (p["tool_vectors"].to(device) for p in (archive, parent))
    fold = np.array([case_bucket(r["pmcid"], "rsi-training-v1", FOLDS) for r in rows])
    out = torch.empty_like(y)
    for k in range(FOLDS):
        training, held = np.flatnonzero(fold != k).tolist(), np.flatnonzero(fold == k)
        torch.manual_seed(SEED + k)
        rng = random.Random(SEED + k)
        net = PairHead(cfg["width"]).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=.0009, weight_decay=.01)
        for _ in range(FOLD_EPOCHS):
            rng.shuffle(training)
            for start in range(0, len(training), 128):
                ix = training[start:start+128]
                z = net(q[ix].to(device), old_vectors, matches[ix].to(device))
                loss = set_loss(z, y[ix].to(device), complete[ix].to(device))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                opt.step()
        out[held] = logits(net, q, matches, few_vectors, device, held)
        print("Supervised patient fold", k+1, "of", FOLDS, flush=True)
    return {r["row_id"]: i for i, r in enumerate(rows)}, out.numpy()


def encode(rows, encoder, raw=None):
    batches = []
    for i in range(0, len(rows), 128):
        batches.append(encoder.batch(rows[i:i+128], None if raw is None else raw[i:i+128]))
        if i and i % 4096 == 0:
            print("Encoded", i, "/", len(rows), flush=True)
    d = {k: torch.cat([b[k] for b in batches]) for k in KEYS}
    d["y"] = medical_targets(rows, encoder.actions, "intent_target").float()
    return d


def train():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archive, parent = load_pt(PARENT), load_pt(PARENT)
    if "rsi_policy" in archive["config"]:
        raise ValueError("The comparator requires supervised parent weights.")
    menu = use_clinical_catalog(parent, few_examples=True)
    cfg = parent["config"]
    cfg.update(rsi_policy=empty_policy(), rsi_origin_threshold=cfg["threshold"])
    rsi = load_pt(MODEL)
    current = rsi["original"]["config"]
    assert catalog_digest(menu) == rsi["config"]["clinical_catalog_sha256"]
    train_rows = [r for r in records(DATA/"train.jsonl") if r["complete"]]
    dev = [r for r in records(DATA/"calibration.jsonl") if r["complete"] and r["origin"]["source"] == "RL"]
    assert {r["pmcid"] for r in train_rows}.isdisjoint(r["pmcid"] for r in dev)
    ids, raw = crossfit(archive, parent, device)
    encoder = EvidenceEncoder(parent, device)
    data = encode(train_rows, encoder, raw[[ids[r["row_id"]] for r in train_rows]])
    data = {k: v.to(device) for k, v in data.items()}
    torch.manual_seed(73)
    net = MediumSelector(len(menu)).to(device)
    logs = {}
    for stage, seed, epochs in (("stage1", 73, PROTOCOL["warmup_epochs"]),
                                ("rlcd", 10073, PROTOCOL["continuation_epochs"])):
        logs[stage] = fit(net, data, stage, seed, epochs)
        print(stage, logs[stage][-1], flush=True)
    del data
    dev_data = encode(dev, encoder)
    raw_p = predict(net, dev_data, device)[0]
    pack = load_group("calibration")
    assert [r["row_id"] for r in dev] == pack["row_id"]
    part = np.array(pack["partition"])
    prob, tune = part == "probability", part == "threshold"
    live = (~pack["seen"] & pack["present"][:, None]).numpy()
    y = pack["y"].numpy()
    params = fit_affine(raw_p[prob][live[prob]], pack["y"][prob][live[prob]])
    p = calibrated(to_margin(raw_p), params).numpy()
    tests = np.array([not a.startswith(PE) for a in pack["actions"]])
    ref_p = sigmoid(pack["margin"].numpy())
    ref_p[:, tests] = sigmoid(policy_margin(pack, current, tests))
    thresholds, selection = {}, {}
    for family, cols, ref_cut in (("test", tests, current["test_threshold"]), ("exam", ~tests, current["threshold"])):
        eligible, truth = live[tune][:, cols], y[tune][:, cols]
        ref_hits = int(((ref_p[tune][:, cols] >= ref_cut) & eligible & truth).sum())
        candidates = []
        for cut in np.linspace(.01, .99, 197):
            pred = (p[tune][:, cols] >= np.float32(cut)) & eligible
            hits = int((pred & truth).sum())
            if hits >= ref_hits:
                candidates.append((hits/max(1, int(pred.sum())), hits, float(cut)))
        precision, hits, cut = max(candidates)
        thresholds[family] = cut
        selection[family] = {"dev_reference_hits": ref_hits, "control_hits": hits, "precision": precision}
    head = {"mode": "order_set_refined_rlcd", "arm": "medium_without_rsi", "size": "medium",
            "seed": 73, "tools": menu, "actions": cfg["actions"], "rules": [], "affine": params,
            "threshold": thresholds["exam"], "test_threshold": thresholds["test"]}
    outer = {"arm": "medium_without_rsi_guard", "mode": "skip_order_guard", "catalog_profile": "clinical_few_examples",
             "clinical_catalog_sha256": catalog_digest(menu)}
    save_pt(CONTROL, {"config": outer, "clinical_catalog": menu, "original": {
        "config": head, "parent": parent, "state_dict": cpu_state(net)}})
    write(OUT/"no_rsi_selection.json", {"checkpoint_sha256": digest(CONTROL), "supervised_parent_sha256": digest(PARENT),
          "catalog_sha256": catalog_digest(menu), "parameters": sum(w.numel() for w in net.parameters()),
          "training_turns": len(train_rows), "training_cases": len({r["pmcid"] for r in train_rows}),
          "patient_crossfit_folds": FOLDS, "device": str(device), "thresholds": thresholds,
          "selection": selection, "epochs": logs, "training_sha256": digest(DATA/"train.jsonl"),
          "calibration_sha256": digest(DATA/"calibration.jsonl")})
    print("Frozen full no-RSI control", thresholds, flush=True)


if __name__ == "__main__":
    train()
