"""Fit doctor-action input ablations on training/development patients and score frozen policies."""
import argparse

import numpy as np
import torch

from compare_skip_choices import RESCUE, current_scores, dev_metrics, ranking
from decision_context import digest
from doctor_action_data import OUT, SPLITS
from doctor_action_model import CAP, ActionFeatures, context_for, design, limit_orders, logits, posterior, selection
from rlcd_data import save_pt
from rlcd_refine_heads import load_pt
from rlcd_train import fit_affine
from skip_order_data import legacy_crosswalk, read, records, write
from train_precision_rsi import load_group


MODES = ("no_action", "verb", "full", "action_only")
OPTIONS = (*MODES, "full_if_empty")
GRID = (.18, .25, .32, .4, .45, .4955, .55, .60, .63, .67, .70, .75, .80, .85, .90, .95)
SELECTION = OUT / "selection.json"
PROTOCOL = ("All arms share the joint three-item budget. Fit residual multilabel logistic weights on original "
            "proposals only. Calibrate per family on probability-dev. On threshold-dev, maximize turns with a "
            "Y hit under each family precision floor (reference minus 0.5 percentage points), then exact sets, "
            "then fewer extra orders. Report promotion-dev without fitting. Use the full Y for supervision "
            "and scoring. Inference uses only information available before execution.")


def model_path(mode):
    return OUT / ("medium_" + mode + "_cap3.pt")


def export_capped_parent():
    base = load_pt(RESCUE)
    base["config"].update(arm="medium_rescue_cap3", total_order_cap=CAP)
    save_pt(model_path("rescue"), base)
    return digest(model_path("rescue"))


def inputs(group, ck, encoder):
    pack = load_group(group)
    path = OUT / (group + "_actions.jsonl")
    sources = read(OUT / (group + "_sources.json"))
    assert digest(path) == sources["rows_sha256"] and pack["data_sha256"] == sources["input_sha256"]
    rows = list(records(path))
    assert [(r["row_id"], r["pmcid"], r["turn"]) for r in rows] == list(zip(pack["row_id"], pack["pmcid"], pack["turn"]))
    p, tests, cuts = current_scores(pack, ck)
    verbs, signals = encoder.encode([r["doctor_action"] for r in rows], "legacy")
    gate = ck["original"]["config"]["explicit_skip"]
    context = context_for(p, pack["seen"].numpy(), pack["texts"], encoder, cuts, gate, verbs != "")
    return {"rows": rows, "patients": np.asarray(pack["pmcid"]), "y": pack["y"].numpy(), "context": context,
            "base": p, "cuts": cuts, "verbs": verbs, "signals": signals, "tests": tests, "actions": pack["actions"],
            "part": np.asarray(pack["partition"]), "raw_sha256": sources["rows_sha256"]}


def subset(context, mask):
    return tuple(x[mask] if isinstance(x, np.ndarray) else x for x in context)


def fit_weights(offset, x, y, eligible, tests, *, brier_weight=0.):
    c, f = x.shape[1:]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    group = torch.from_numpy((~tests).astype(np.int64)).to(device)
    offset, x, y, eligible = (torch.from_numpy(a).to(device) for a in (offset, x, y, eligible))
    w = torch.zeros((2+c, f), device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, tolerance_grad=3e-6, tolerance_change=1e-9,
                            line_search_fn="strong_wolfe")
    def objective():
        opt.zero_grad()
        coefs = w[:2][group] + w[2:]
        z = offset + torch.einsum("ncf,cf->nc", x, coefs)
        scores = torch.nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none")
        if brier_weight:
            scores = scores + brier_weight * (z.sigmoid() - y).square()
        total = (scores * eligible).sum()
        loss = (total + 1.5*w[:2].square().sum() + 7*w[2:].square().sum()) / len(y)
        loss.backward()
        return loss
    opt.step(objective)
    loss = float(objective().detach())
    if not np.isfinite(loss):
        raise ValueError("Nonfinite fit")
    coefs = (w[:2][group]+w[2:]).detach().cpu().tolist()
    return coefs, {"loss": loss, "iterations": opt.state[w]["n_iter"], "device": device}


def fit_category_head(mode, train, dev, cross, training_eligible, development_eligible):
    selected = train["verbs"] != ""
    tests = dev["tests"]
    signals = train["signals"][selected] if train["signals"] is not None else None
    off, x = design(train["base"][selected], train["verbs"][selected], signals, mode)
    w, log = fit_weights(off, x, train["y"][selected].astype(np.float32), training_eligible[selected], tests)
    head = {"mode": mode, "coefs": w, "cap": CAP, "legacy_crosswalk": cross}
    off, x = design(dev["base"], dev["verbs"], dev["signals"], mode)
    z = logits(off, x, head)
    live = development_eligible & ((dev["part"] == "probability") & (dev["verbs"] != ""))[:, None]
    for family, columns in (("test", tests), ("exam", ~tests)):
        ix = live & columns
        head[family+"_affine"] = fit_affine(torch.from_numpy(z[ix]).sigmoid(), torch.from_numpy(dev["y"][ix]))
    return head, log, posterior(z, head, tests)


def train():
    ck = load_pt(RESCUE)
    actions = ck["original"]["config"]["actions"]
    cross = {k: sorted(v) for k,v in legacy_crosswalk(actions).items()}
    enc = ActionFeatures(ck["clinical_catalog"], cross)
    train, dev = (inputs(g, ck, enc) for g in SPLITS[:2])
    assert set(train["patients"]).isdisjoint(dev["patients"])
    selected = train["verbs"] != ""
    masks = {k: dev["part"] == k for k in ("probability", "threshold", "promotion")}
    assert all(set(dev["patients"][a]).isdisjoint(dev["patients"][b]) for i,a in enumerate(masks.values())
               for b in list(masks.values())[i+1:])
    tune = masks["threshold"]
    tests, y, ctx = enc.tests, dev["y"], dev["context"]
    prior = limit_orders(ctx[4], ctx[5])
    ref = dev_metrics(prior[tune], y[tune], tests)
    manifest = {"base": str(RESCUE), "base_sha256": digest(RESCUE), "capped_parent_sha256": export_capped_parent(),
                "cap": CAP, "menu": "82 tests + 21 examinations",
                "training_raw_sha256": train["raw_sha256"], "dev_raw_sha256": dev["raw_sha256"],
                "training_turns": int(selected.sum()), "training_cases": len(set(train["patients"][selected])),
                "development": {k: int(m.sum()) for k,m in masks.items()}, "development_reference": ref,
                "protocol": PROTOCOL, "options": {}}
    for mode in MODES:
        pos = 7 if mode == "action_only" else 0
        head, log, q = fit_category_head(mode, train, dev, cross, train["context"][pos], ctx[pos])
        dev_ctx = subset(ctx, tune)
        best = None
        for t in GRID:
            for e in GRID:
                cut = np.where(tests, t, e).astype(np.float32)
                pred, _ = selection(q[tune], cut, dev_ctx, head)
                m = dev_metrics(pred, y[tune], tests)
                rank = (*ranking(m, ref), -abs(t-.63)-abs(e-.4955))
                if best is None or rank > best[0]:
                    best = rank, t, e, m
        _, t, e, threshold_metrics = best
        head.update(test_cut=t, exam_cut=e)
        cut = np.where(tests, t, e).astype(np.float32)
        for variant in ((mode, "full_if_empty") if mode == "full" else (mode,)):
            h = {**head, "only_if_empty": variant == "full_if_empty"}
            model = load_pt(RESCUE)
            model["config"]["arm"] = "medium_doctor_action_" + variant + "_cap3"
            model["original"]["config"]["doctor_action_head"] = h
            save_pt(model_path(variant), model)
            pred, _ = selection(q, cut, ctx, h)
            manifest["options"][variant] = {"checkpoint_sha256": digest(model_path(variant)), "test_cut": t, "exam_cut": e,
                "fit": log, "threshold_dev": dev_metrics(pred[tune], y[tune], tests),
                "promotion_dev": dev_metrics(pred[masks["promotion"]], y[masks["promotion"]], tests)}
        print(mode, log, t, e, threshold_metrics, flush=True)
    write(SELECTION, manifest)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("train", "evaluate"))
    args = cli.parse_args()
    torch.set_num_threads(3)
    if args.step == "train":
        train()
    else:
        from doctor_action_evaluate import evaluate
        evaluate()
