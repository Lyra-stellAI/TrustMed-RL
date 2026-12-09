"""Check the fitted RSI layers, language probes and annotation priorities on visited states."""
import argparse
import re
from copy import deepcopy
from pathlib import Path

import torch

from decision_context import digest
from experiment import OrderSetAgent, read_json, write_json
from reasoning_labels import PlanLabels
from rlcd_data import OUT as RLCD
from semantic_router import SemanticEvidenceEncoder, intent_probability
from semantic_states import packet
from skip_order_data import DATA
from skip_order_features import PARENT
from tool_catalog import named_tests
from train_semantic_router import encode_rows, held_out, indexed, operating_point, predict, targets


MRI = "Imaging/Magnetic resonance imaging"
PROBES = (
    "MRI is indicated to confirm the diagnosis.", "MRI has already been performed.",
    "MRI may be considered if CT is inconclusive.", "MRI is unlikely to provide additional diagnostic value.",
    "The first MRI was inconclusive. Repeat MRI now.",
)


def language_probe(agent):
    cut = agent.cfg["threshold"]
    j = agent.cfg["actions"].index(MRI)
    return [{"reasoning": s, "intent_probability": p, "selected": p >= cut}
            for s in PROBES for p in [agent.tool_policy.probabilities(s)[j].item()]]


def mri_in_real_reasoning(data, reference, agents):
    rows, _ = held_out(data, "rl_validation")
    rows = [r for r in rows if r["intent_complete"] and re.search(r"\bmri\b|magnetic resonance", r["reasoning"], re.I)]
    if not rows:
        return {"turns": 0}
    encoder = next(iter(agents.values())).tool_policy.encoder
    features = encode_rows(rows, encoder)
    texts = [encoder.clinical.clean.reasoning(r["reasoning"]) for r in rows]
    j = reference.cfg["actions"].index(MRI)
    y = torch.tensor([MRI in r["intent_target"] for r in rows])
    scored = {}
    for name, agent in {"A0": reference, **agents}.items():
        raw = (predict(agent.tool_policy.net, features, "cpu", baseline=True)["intent"] if name == "A0"
               else agent.tool_policy.raw_intent_scores(features, texts))
        p = intent_probability(raw, texts, agent.cfg)[:,j]
        ordered = p >= agent.cfg["threshold"]
        scored[name] = {"extra": int((ordered & ~y).sum()), "missed": int((~ordered & y).sum()),
                        "brier": (p-y.float()).square().mean().item()}
    return {"turns": len(rows), "cases": len({r['pmcid'] for r in rows}), "reference_positive": int(y.sum()), "scores": scored}


def mine(agent, visits):
    actions, cut = agent.cfg["actions"], agent.cfg["threshold"]
    policy = agent.tool_policy
    labeler = PlanLabels(agent.cfg["tools"], named_tests())
    rows = []
    for row in visits.values():
        p = packet(row, policy.encoder.clinical.clean)
        if p["state_sha256"] != row["state_sha256"]:
            raise ValueError("Modified visited state " + p["row_id"])
        label = labeler(p["reasoning"]) or {}
        rows.append({**p, "intent_complete": label.get("complete", False), "intent_target": label.get("target", [])})
    if not rows:
        return {}
    texts = [r["reasoning"] for r in rows]
    raw = policy.raw_intent_scores(encode_rows(rows, policy.encoder), texts)
    probs = intent_probability(raw, texts, agent.cfg)
    y = targets(rows, {}, actions)["intent"]
    selected = probs >= cut
    past = torch.zeros_like(selected)
    columns = {a: j for j, a in enumerate(actions)}
    for i, r in enumerate(rows):
        for e in r["prior_orders"]:
            past[i, [columns[a] for a in e["actions"]]] = True
    categories = {"extra_vs_parsed_intent": ((y == 0) & selected, probs),
                  "missed_vs_parsed_intent": ((y == 1) & ~selected, -probs),
                  "selected_previously_ordered": (past & selected, probs),
                  "near_intent_cutoff": (torch.ones_like(selected), -(probs-cut).abs())}
    queue = {}
    for name, (mask, priority) in categories.items():
        positions = mask.nonzero()
        order = priority[mask].argsort(descending=True, stable=True).tolist()
        cases, sample = set(), []
        for k in order:
            i, j = positions[k].tolist()
            r = rows[i]
            if r["pmcid"] in cases:
                continue
            cases.add(r["pmcid"])
            sample.append({"row_id": r["row_id"], "state_sha256": r["state_sha256"], "tool": actions[j],
                           "intent_probability": probs[i,j].item()})
            if len(sample) == 8:
                break
        queue[name] = {"pairs": int(mask.sum()), "sample": sample}
    return queue


def run(args):
    loaded = [OrderSetAgent(p, "cpu", clinical_catalog=True) for p in args.checkpoints]
    names = [a.cfg["arm"] for a in loaded]
    names = [n if names.count(n) == 1 else f"{p.parent.name}/{n}" for p, n in zip(args.checkpoints, names)]
    if len(names) != len(set(names)):
        raise ValueError("Checkpoint paths need distinct arm or run directory names for the audit")
    agents = dict(zip(names, loaded))
    ref = torch.load(args.reference, map_location="cpu", weights_only=True)
    cfg = ref["config"]
    cal, _ = held_out(args.data, "calibration")
    y = targets(cal, {}, cfg["actions"])["intent"]
    budget = read_json(RLCD/"selection.json")["threshold_fit"]
    reference_agent = OrderSetAgent(args.reference, "cpu")
    result = {"reference": {"sha256": digest(args.reference), "language_probe": language_probe(reference_agent)},
              "candidates": {}, "mri_in_standard_validation": mri_in_real_reasoning(args.data, reference_agent, agents)}
    for path, (name, agent) in zip(args.checkpoints, agents.items()):
        result["candidates"][name] = {"checkpoint_sha256": digest(path), "language_probe": language_probe(agent),
                                                 "threshold": agent.cfg["threshold"], "rsi_development": []}
    for use_rules in (False, True):
        parent = deepcopy(ref["parent"])
        if not use_rules:
            parent["config"]["rsi_policy"]["rules"] = []
        encoder = SemanticEvidenceEncoder(parent)
        features = encode_rows(cal, encoder)
        for name, agent in agents.items():
            raw = agent.tool_policy.raw_intent_scores(features, [encoder.clinical.clean.reasoning(r["reasoning"]) for r in cal])
            _, points = operating_point(raw, cal, y, cfg, budget)
            for point in points:
                result["candidates"][name]["rsi_development"].append({
                    "upstream_rules": len(encoder.cfg["rsi_policy"]["rules"]), "downstream_rules": point["n_rules"],
                    "promotion_brier": point["promotion_brier"], "cutoff": point["threshold"]})
    if args.visited:
        result["review_checkpoint_sha256"] = digest(args.checkpoints[0])
        result["visited_review"] = mine(loaded[0], indexed(args.visited))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    cli.add_argument("--reference", type=Path, default=PARENT)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--visited", type=Path, nargs="*", default=[])
    cli.add_argument("--out", type=Path, required=True)
    torch.set_num_threads(4)
    run(cli.parse_args())
