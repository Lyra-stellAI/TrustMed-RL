"""Fit and evaluate incremental semantic routing arms on case-disjoint doctor trajectories."""
import argparse
import hashlib
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from clinical_catalog import catalog_digest
from decision_context import digest
from experiment import read_json, write_json
from reasoning_labels import PlanLabels
from report_context_gru import paired_f1
from rlcd_data import OUT as RLCD, save_pt
from rlcd_evaluate import calibration_scores, paired_brier
from rlcd_model import marginal
from rlcd_refinement import MediumSelector, add_rules, calibrated, to_margin
from rlcd_train import budget_cut, fit_affine
from rsi_feedback import run_lock
from rsi_learning import PhraseIndex
from semantic_router import SemanticEvidenceEncoder, SemanticSelector, intent_probability
from semantic_states import packet
from semantic_supervision import decision_loss, semantic_loss, targets
from skip_order_data import DATA, records
from skip_order_features import PARENT, partition
from tool_catalog import named_tests


VALIDATION = ("rl_validation", "rl_validation_extended")
ARMS = ("A1", "A2", "A3", "A4")
IDENTITY = {"slope": 1., "intercept": 0.}


def combine_annotations(first, other, rid):
    if not first:
        return {**other, "row_id": rid}
    if first["state_sha256"] != other["state_sha256"]:
        raise ValueError(f"Conflicting snapshots for annotation {rid}")
    result = deepcopy(first)
    def merge(current, incoming):
        for key, value in incoming.items():
            if key not in current or current[key] is None:
                current[key] = deepcopy(value)
            elif isinstance(value, dict) and isinstance(current[key], dict):
                merge(current[key], value)
            elif value is not None and current[key] != value:
                raise ValueError(f"Conflicting annotation of {key} for {rid}")
    for head in ("intent", "clinical", "global", "tools"):
        merge(result.setdefault(head, {}), other.get(head, {}))
    result["annotator"] = ", ".join(dict.fromkeys((first["annotator"], other["annotator"])))
    return result


def indexed(paths, *, annotations=False):
    result = {}
    for path in paths:
        for item in records(path):
            rid = item["row_id"]
            if rid in result and item != result[rid]:
                if not annotations:
                    raise ValueError(f"Conflicting records for {rid}")
                result[rid] = combine_annotations(result[rid], item, rid)
            else:
                result[rid] = item
    return result


def load_training(data_dir, annotations, visited, clean, menu, limit):
    raw = []
    train_cases, existing = set(), {}
    pinned = set(annotations)
    annotated_visits = {r["state_sha256"] for rid, r in visited.items() if rid in annotations}
    visits_by_turn = {(r["pmcid"], r["turn"]) for r in visited.values()}
    for row in records(data_dir / "train.jsonl"):
        train_cases.add(row["pmcid"])
        if (row["pmcid"], row["turn"]) in visits_by_turn:
            h = packet(row, clean)["state_sha256"]
            original = existing.setdefault(h, row["row_id"])
            if h in annotated_visits:
                pinned.add(original)
        if row["intent_complete"] or row["intent_target"] or row["row_id"] in pinned:
            raw.append(row)
    if limit:
        # Keep the annotated base states in every arm, even in a small CPU reproduction.
        raw.sort(key=lambda r: (r["row_id"] not in pinned, hashlib.sha256(r["row_id"].encode()).digest()))
        raw = raw[:limit]
    base = [{**packet(r, clean), "intent_complete": r["intent_complete"], "intent_target": r["intent_target"]} for r in raw]
    base_ids = {r["row_id"] for r in base}
    labeler = PlanLabels(menu, named_tests())
    aggregated = {rid: label for rid, label in annotations.items() if rid in base_ids}
    extra, duplicates = [], 0
    consumed = set(aggregated)
    for rid, v in visited.items():
        if v["pmcid"] not in train_cases:
            raise ValueError(f"Visited patient outside the training split: {v['pmcid']}")
        p = packet(v, clean)
        if p["state_sha256"] != v["state_sha256"]:
            raise ValueError(f"Visited state content changed: {rid}")
        if p["state_sha256"] in existing:
            if rid in annotations:
                original = existing[p["state_sha256"]]
                if annotations[rid]["state_sha256"] != p["state_sha256"]:
                    raise ValueError(f"Stale annotation for {rid}")
                aggregated[original] = combine_annotations(aggregated.get(original), annotations[rid], original)
                consumed.add(rid)
            duplicates += 1
            continue
        if rid in base_ids:
            raise ValueError(f"Visited row ID collision: {rid}")
        existing[p["state_sha256"]] = rid
        if rid in annotations:
            aggregated[rid] = annotations[rid]
            consumed.add(rid)
        intent = labeler(p["reasoning"]) or {}
        if intent.get("complete") or intent.get("target") or p["state_sha256"] in annotated_visits:
            extra.append({**p, "intent_complete": intent.get("complete", False), "intent_target": intent.get("target", [])})
    missing = annotations.keys() - consumed
    if missing:
        raise ValueError(f"Training annotations without matching states: {sorted(missing)[:3]}")
    if aggregated.keys() - (base_ids | {r["row_id"] for r in extra}):
        raise ValueError("The archive limit excludes a reannotated training state")
    return base, extra, train_cases, duplicates, aggregated


def held_out(data_dir, group, case_limit=None):
    rows = list(records(data_dir / (group + ".jsonl")))
    cases = {r["pmcid"] for r in rows}
    if group == "calibration":
        rows = [r for r in rows if r["origin"]["source"] == "RL" and r["intent_complete"]]
    elif case_limit:
        keep = set(sorted(cases, key=lambda x: hashlib.sha256(x.encode()).digest())[:case_limit])
        rows = [r for r in rows if r["pmcid"] in keep]
    return rows, cases


def encode_rows(rows, encoder, raw=None):
    if not rows:
        raise ValueError("No decision states to encode")
    if raw is not None and len(raw) != len(rows):
        raise ValueError("Every decision state needs a matching parent score vector")
    data = {}
    for i in range(0, len(rows), 128):
        chunk = encoder.batch(rows[i:i+128], None if raw is None else raw[i:i+128])
        for k, v in chunk.items():
            if k != "parent":
                if k not in data:
                    data[k] = v.new_empty((len(rows), *v.shape[1:]))
                data[k][i:i+len(v)] = v
        if i and i % 8192 == 0:
            print(f"Encoded {i:,} of {len(rows):,} states", flush=True)
    return data


def subset(data, indices, device):
    return {k: v[indices].to(device) for k, v in data.items()}


def fit(arm, initial, data, rows, annotations, actions, args, device):
    torch.manual_seed(args.seed)
    net = SemanticSelector(len(actions)).to(device)
    net.base.load_state_dict(initial)
    net.base.requires_grad_(False)
    net.base.actor.requires_grad_(True)
    supervision = targets(rows, annotations, actions)
    if arm == "A1":
        hard = targets(rows, {}, actions)
        supervision.update(intent=hard["intent"], clinical=hard["clinical"])
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad), lr=.001, weight_decay=.005)
    annotated = [i for i, r in enumerate(rows) if r["row_id"] in annotations]
    if annotated:
        # Sparse structured annotations get a separate semantic distillation pass.
        for epoch in range(args.semantic_epochs):
            order = torch.randperm(len(annotated), generator=torch.Generator().manual_seed(args.seed+epoch))
            for pos in order.split(args.batch_size):
                ix = [annotated[j] for j in pos.tolist()]
                out = net(subset(data, ix, device))
                loss = semantic_loss(out, subset(supervision, ix, device))
                if loss.requires_grad:
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
    history = []
    for epoch in range(args.epochs):
        total, count = 0., 0
        gen = torch.Generator().manual_seed(args.seed + 1000 + epoch)
        for ix in torch.randperm(len(rows), generator=gen).split(args.batch_size):
            b, y = subset(data, ix, device), subset(supervision, ix, device)
            out = net(b)
            loss = decision_loss(out, y, b["valid"], routing="exact" if arm in ("A3", "A4") else "rlcd",
                                 brier_weight=0. if arm == "A1" else args.brier, kl_weight=args.kl, reduction=args.label_reduction)
            loss = loss + args.semantic_weight * semantic_loss(out, y)
            if not loss.requires_grad:
                continue
            if not loss.isfinite():
                raise FloatingPointError(f"Nonfinite objective for {arm}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
            opt.step()
            total += loss.item()*len(ix)
            count += len(ix)
        history.append(total / max(1, count))
        if len(rows) >= 8192:
            print(f"{arm} epoch {epoch+1}/{args.epochs} objective {history[-1]:.5f}", flush=True)
    support = {h: int(v.isfinite().sum()) for h, v in supervision.items()}
    return net.eval(), supervision["clinical"].isfinite().sum(0).tolist(), support, history


@torch.inference_mode()
def predict(net, features, device, baseline=False):
    result = {"intent": [], "clinical": []}
    for i in range(0, len(features["common"]), 128):
        b = subset(features, slice(i, i+128), device)
        if baseline:
            z, lp = net(b)
            result["intent"].append(marginal(z, lp).cpu())
        else:
            out = net(b)
            for h in result:
                result[h].append(marginal(out[h], out["log_policy"]).cpu())
    return {k: torch.cat(v) for k, v in result.items() if v}


def operating_point(raw, rows, y, cfg, budget):
    groups = np.asarray([partition(r, "calibration") for r in rows])
    fit_ids, cut, gate = (groups == k for k in ("probability", "threshold", "promotion"))
    by_case = [{r["pmcid"] for r, yes in zip(rows, mask) if yes} for mask in (fit_ids, cut, gate)]
    if not all(by_case) or any(a & b for i, a in enumerate(by_case) for b in by_case[i+1:]):
        raise ValueError("Probability fit, cutoff and RSI comparison require separate cases")
    if int(cut.sum()) != budget["turns"]:
        raise ValueError("The frozen threshold budget does not match the current calibration cohort")
    margin = to_margin(raw)
    rules = cfg["rules"]
    ix = PhraseIndex([r["reasoning"] for r in rows], {r["term"] for r in rules})
    candidates = []
    for correction in ([], rules):
        m = add_rules(margin, ix, correction, cfg["actions"])
        params = fit_affine(calibrated(m[fit_ids], IDENTITY), y[fit_ids])
        p = calibrated(m, params)
        point = budget_cut(p[cut], y[cut], budget["orders_cap"], budget["extra_orders_cap"])
        candidates.append({"affine": params, **point, "n_rules": len(correction),
                           "promotion_brier": (p[gate].double()-y[gate]).square().mean().item()})
    chosen = min(candidates, key=lambda c: (c["promotion_brier"], c["n_rules"]))
    return chosen, candidates


def metrics(p, rows, actions, threshold):
    complete = np.asarray([r["intent_complete"] for r in rows], dtype=bool)
    truth = targets(rows, {}, actions)["intent"]
    y = truth[complete].bool().numpy()
    pp = p[complete].numpy()
    choices = pp >= threshold
    tp = (choices & y).sum(0)
    predicted, positive = choices.sum(0), y.sum(0)
    fp, fn = int((predicted-tp).sum()), int((positive-tp).sum())
    cols = {a: j for j, a in enumerate(actions)}
    ledger = np.zeros_like(choices)
    for i, row in enumerate(r for r in rows if r["intent_complete"]):
        for entry in row["prior_orders"]:
            if entry["turn"] < row["turn"]:
                ledger[i, [cols[a] for a in entry["actions"]]] = True
    s = calibration_scores(pp, y)
    partial = (truth[~complete] == 1)
    support = positive > 0
    return {"turns": len(y), "cases": len({r["pmcid"] for r in rows if r["intent_complete"]}),
            "nll": s["nll"], "brier": s["brier"], "classwise_ece": float(np.mean([
                calibration_scores(pp[:, i], y[:, i])["ece"] for i in range(len(actions))])),
            "micro_f1": float(2*tp.sum()/max(1, predicted.sum()+positive.sum())),
            "macro_f1_present": float((2*tp[support]/(predicted[support]+positive[support])).mean()),
            "precision": float(tp.sum()/max(1, predicted.sum())), "recall": float(tp.sum()/max(1, positive.sum())),
            "orders": int(predicted.sum()), "fp": fp, "fn": fn, "previously_ordered_selections": int((ledger & choices).sum()),
            "intended_repeats": int((ledger & y).sum()),
            "previously_ordered_extras": int((ledger & choices & ~y).sum()),
            "previously_ordered_misses": int((ledger & ~choices & y).sum()),
            "partial_known_positives": int(partial.sum()),
            "partial_positive_recall": float(((p[~complete]>=threshold) & partial).sum()/partial.sum()) if partial.any() else None}


def clinical_gold(rows, annotations, clean, actions):
    """Resolve only reviewed binary clinical labels, verifying identity against the observable prefix."""
    reviewed = {}
    for rid, a in annotations.items():
        labels = {tool: {"gold": e["gold"]} for tool, e in a.get("clinical", {}).items()
                  if e is not None and e.get("gold") is not None}
        reviewed[rid] = {"state_sha256": a["state_sha256"], "annotator": a["annotator"], "clinical": labels}
    visible = [packet(r, clean) for r in rows]
    return targets(visible, reviewed, actions)["clinical"]


def clinical_calibration(p, gold, support):
    mask = gold.isfinite() & torch.as_tensor(support).gt(0)
    y = gold[mask]
    if not y.numel() or y.min() == y.max():
        return IDENTITY, "insufficient independent binary clinical labels", int(mask.sum())
    params = fit_affine(p[mask], y)
    if not np.isfinite(list(params.values())).all() or params["slope"] <= 0:
        raise FloatingPointError("Clinical affine calibration did not converge")
    return params, "affine fitted on held-out reviewed clinical labels", int(mask.sum())


def run(args):
    device = torch.device(args.device)
    reference = torch.load(args.parent, map_location="cpu", weights_only=True)
    cfg, parent = reference["config"], reference["parent"]
    if cfg.get("size") != "medium" or cfg.get("mode") != "order_set_refined_rlcd" or len(cfg["tools"]) != 103:
        raise ValueError("Expected the medium 82-test, 21-exam frozen reference")
    encoder = SemanticEvidenceEncoder(parent, device)
    actions = cfg["actions"]
    ann, visited = indexed(args.annotations, annotations=True), indexed(args.visited)
    cal_ann = indexed(args.calibration_annotations, annotations=True)
    val_ann = indexed(args.validation_annotations, annotations=True)
    base, extra, training_cases, duplicates, aggregated = load_training(args.data, ann, visited, encoder.clinical.clean, cfg["tools"], args.archive_limit)
    held = {}
    seen = set(training_cases)
    for group in ("calibration", *VALIDATION):
        rows, cases = held_out(args.data, group, args.validation_cases)
        if seen & cases:
            raise ValueError(f"Patient overlap in {group}")
        seen.update(cases)
        held[group] = rows
    cal = held["calibration"]
    cal_rows = [r for r in records(args.data / "calibration.jsonl") if r["row_id"] in cal_ann] if cal_ann else []
    if cal_ann.keys() != {r["row_id"] for r in cal_rows}:
        raise ValueError("Clinical calibration annotations must belong to calibration patients")
    if val_ann.keys() - {r["row_id"] for g in VALIDATION for r in held[g]}:
        raise ValueError("Clinical validation annotations must match the selected validation patients")
    clinical_features = encode_rows(cal_rows, encoder) if cal_rows else None
    clinical_targets = clinical_gold(cal_rows, cal_ann, encoder.clinical.clean, actions) if cal_rows else None
    budget = read_json(RLCD / "selection.json")["threshold_fit"]
    protocol = {"seed": args.seed, "epochs": args.epochs, "semantic_epochs": args.semantic_epochs,
                "label_reduction": args.label_reduction, "parent_oof_sha256": digest(args.parent_oof) if args.parent_oof else None,
                "batch_size": args.batch_size, "brier": args.brier, "kl": args.kl, "semantic_weight": args.semantic_weight,
                "reference_sha256": digest(args.parent), "catalog_sha256": catalog_digest(cfg["tools"]),
                "inputs": {s: digest(args.data / (s+".jsonl")) for s in ("train", "calibration", *VALIDATION)},
                "visited_sha256": [digest(p) for p in args.visited], "annotations_sha256": [digest(p) for p in args.annotations],
                "clinical_calibration_annotations": [digest(p) for p in args.calibration_annotations],
                "clinical_validation_annotations": [digest(p) for p in args.validation_annotations],
                "archive_limit": args.archive_limit, "validation_cases": args.validation_cases,
                "archive_states": len(base), "visited_exported": len(visited), "visited_duplicate_states": duplicates,
                "archive_complete_intent": sum(r["intent_complete"] for r in base), "archive_cases": len({r["pmcid"] for r in base}),
                "visited_complete_intent": sum(r["intent_complete"] for r in extra),
                "visited_training_states": len(extra), "visited_training_cases": len({r['pmcid'] for r in extra}),
                "threshold_budget": budget, "arms": args.arms, "device": str(device)}
    previous = args.out / "protocol.json"
    if previous.exists():
        recorded = read_json(previous)
        recorded.setdefault("parent_oof_sha256", None)
        # Early runs used state weighting and no external clinical evaluation labels.
        recorded.setdefault("label_reduction", "states")
        for field in ("clinical_calibration_annotations", "clinical_validation_annotations"):
            recorded.setdefault(field, [])
        # These counts can be reconstructed from the hashed inputs and subset settings.
        for field in ("archive_cases", "archive_complete_intent", "visited_complete_intent"):
            recorded.setdefault(field, protocol[field])
        if recorded != protocol:
            raise ValueError("This output contains a different experiment. Select a separate output directory.")
    write_json(args.out / "protocol.json", protocol)
    print(f"Encoding {len(base)} archive and {len(extra)} additional visited states", flush=True)
    raw = None
    if args.parent_oof:
        from semantic_crossfit import aligned_logits
        raw = aligned_logits(args.parent_oof, base + extra, actions, protocol["reference_sha256"], protocol["inputs"]["train"])
    fit_data = encode_rows(base + extra, encoder, raw)
    cal_data = encode_rows(cal, encoder)
    cal_y = targets(cal, {}, actions)["intent"]
    models = {"A0": MediumSelector(len(actions)).to(device).eval()}
    models["A0"].load_state_dict(reference["state_dict"])
    configs, training = {"A0": cfg}, {}
    for arm in args.arms:
        scope = arm == "A4_scope"
        fitted_arm = "A4" if scope else arm
        rows = base + extra if fitted_arm == "A4" else base
        labels = aggregated if fitted_arm == "A4" else ann
        model, support, counts, loss = fit(fitted_arm, reference["state_dict"], fit_data, rows, labels, actions, args, device)
        contrast = None
        if scope:
            from semantic_scope import tune
            model.enable_scope()
            contrast = tune(model, encoder, fit_data, targets(rows, labels, actions)["intent"], encode_rows, subset, device, args.seed)
        p = predict(model, cal_data, device)["intent"]
        selected, comparisons = operating_point(p, cal, cal_y, cfg, budget)
        config = {"mode": "semantic_order_rlcd", "arm": arm, "actions": actions, "tools": cfg["tools"], "mention_scope": scope,
                  "catalog_sha256": protocol["catalog_sha256"], "rules": cfg["rules"] if selected["n_rules"] else [],
                  "affine": selected["affine"], "threshold": selected["threshold"], "clinical_support": support,
                  "clinical_affine": IDENTITY, "clinical_calibration": "no independent clinical calibration labels"}
        if clinical_features is not None:
            cp = predict(model, clinical_features, device)["clinical"]
            config["clinical_affine"], config["clinical_calibration"], config["clinical_fit_entries"] = clinical_calibration(cp, clinical_targets, support)
        new_count = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in encoder.base.parameters())
        if new_count >= 1_000_000:
            raise ValueError("Semantic router exceeds the model parameter budget")
        save_pt(args.out / (arm+".pt"), {"config": config, "parent": parent, "state_dict": model.cpu().state_dict()})
        models[arm], configs[arm] = model.to(device), config
        training[arm] = {"parameters": new_count, "supervised_entries": counts, "loss": loss,
                         "operating_point": selected, "rsi_comparison": comparisons, "language_contrasts": contrast}
        print(arm, "fitted", counts, selected, flush=True)
    write_json(args.out / "training.json", training)
    del fit_data, cal_data
    results = {}
    for group in VALIDATION:
        rows = held[group]
        feat = encode_rows(rows, encoder)
        texts = [encoder.clinical.clean.reasoning(r["reasoning"]) for r in rows]
        complete = np.asarray([r["intent_complete"] for r in rows])
        cases = np.asarray([r["pmcid"] for r in rows])[complete]
        truth = targets(rows, {}, actions)["intent"][complete].bool().numpy()
        scores = {}
        results[group] = {}
        clinical_ids = [i for i, r in enumerate(rows) if r["row_id"] in val_ann]
        reviewed = clinical_gold([rows[i] for i in clinical_ids], val_ann, encoder.clinical.clean, actions) if clinical_ids else None
        for name, model in models.items():
            raw = predict(model, feat, device, baseline=name=="A0")
            p = intent_probability(raw["intent"], texts, configs[name])
            threshold = configs[name]["threshold"]
            results[group][name] = metrics(p, rows, actions, threshold)
            if reviewed is not None and "clinical" in raw:
                mask = reviewed.isfinite() & torch.as_tensor(configs[name]["clinical_support"]).gt(0)
                if mask.any():
                    cp = calibrated(to_margin(raw["clinical"][clinical_ids]), configs[name]["clinical_affine"])
                    stats = calibration_scores(cp[mask].numpy(), reviewed[mask].numpy())
                    results[group][name]["clinical_review"] = {"entries": int(mask.sum()), **{k: stats[k] for k in ("nll", "brier", "ece")}}
            scores[name] = p[complete].numpy()
        for left, right in (("A4", "A0"), ("A3", "A2"), ("A4", "A3"), ("A4_scope", "A0"), ("A4_scope", "A4")):
            if left in scores and right in scores:
                results[group][left+"_minus_"+right] = {
                    "brier_95ci": paired_brier(truth, scores[left], scores[right], cases),
                    "micro_f1_95ci": paired_f1(truth, scores[left]>=configs[left]["threshold"],
                                              scores[right]>=configs[right]["threshold"], cases)}
        print(group, {a: round(m["micro_f1"], 4) for a, m in results[group].items() if "micro_f1" in m}, flush=True)
    write_json(args.out / "results.json", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parent", type=Path, default=PARENT)
    cli.add_argument("--parent-oof", type=Path, help="Patient-held-out PairHead scores for archive and visited training states")
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--annotations", nargs="*", type=Path, default=[])
    cli.add_argument("--calibration-annotations", nargs="*", type=Path, default=[], help="Independent reviewed clinical gold on calibration cases")
    cli.add_argument("--validation-annotations", nargs="*", type=Path, default=[], help="Independent reviewed clinical gold on validation cases")
    cli.add_argument("--visited", nargs="*", type=Path, default=[])
    cli.add_argument("--arms", nargs="+", choices=(*ARMS, "A4_scope"), default=list(ARMS))
    cli.add_argument("--archive-limit", type=int, help="Deterministic archival training subset for a pilot")
    cli.add_argument("--validation-cases", type=int, help="Deterministic patient subset per validation split")
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--epochs", type=int, default=4)
    cli.add_argument("--semantic-epochs", type=int, default=24)
    cli.add_argument("--seed", type=int, default=73)
    cli.add_argument("--batch-size", type=int, default=96)
    cli.add_argument("--brier", type=float, default=.5)
    cli.add_argument("--label-reduction", choices=("states", "known_pairs"), default="states",
                     help="Give equal weight to labelled states or to observed tool-state pairs within each head")
    cli.add_argument("--kl", type=float, default=.04/103)
    cli.add_argument("--semantic-weight", type=float, default=.1)
    cli.add_argument("--threads", type=int, default=4)
    options = cli.parse_args()
    if any(limit is not None and limit < 1 for limit in (options.archive_limit, options.validation_cases)):
        cli.error("Training and validation subset sizes must be positive")
    if min(options.epochs, options.batch_size, options.threads) < 1 or min(options.semantic_epochs, options.brier, options.kl, options.semantic_weight) < 0:
        cli.error("Invalid training hyperparameters")
    torch.set_num_threads(options.threads)
    with run_lock(options.out):
        run(options)
