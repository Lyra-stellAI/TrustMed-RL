"""Sparse teacher/gold supervision and properly scored evidence routing for tool sets."""
import math

import torch
from torch.nn import functional as F

from rlcd_train import PROTOCOL, objective
from semantic_router import GLOBAL_TASKS, TOOL_TASKS


def probability(value):
    if not isinstance(value, (float, int)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Expected a probability in [0,1], got {value!r}")
    return float(value)


def blended_label(entry, fallback=None):
    if entry is None:
        return fallback
    if not isinstance(entry, dict) or set(entry) - {"gold", "teacher", "alpha"}:
        raise ValueError("Decision annotations take gold, teacher and alpha")
    gold, teacher = entry.get("gold"), entry.get("teacher")
    if gold is not None:
        if probability(gold) not in (0., 1.):
            raise ValueError("Reviewed gold must be binary")
    else:
        gold = fallback
    alpha = probability(entry.get("alpha", 1. if gold is None else 0.))
    if teacher is None:
        if alpha and "alpha" in entry:
            raise ValueError("A positive teacher weight requires a teacher probability")
        return gold
    teacher = probability(teacher)
    if gold is None:
        return teacher if alpha else None
    if "alpha" not in entry:
        raise ValueError("Set alpha explicitly when blending an intent reference or gold with a teacher")
    return (1 - alpha) * gold + alpha * teacher


def targets(rows, annotations, actions):
    n, j = len(rows), len(actions)
    values = {"intent": torch.full((n, j), torch.nan), "clinical": torch.full((n, j), torch.nan),
              "global": torch.full((n, len(GLOBAL_TASKS)), torch.nan),
              "tools": torch.full((n, j, len(TOOL_TASKS)), torch.nan)}
    index = {a: i for i, a in enumerate(actions)}
    for i, row in enumerate(rows):
        # Only the archived current-plan extractor carries the closed-world intent contract.
        if row.get("intent_complete"):
            values["intent"][i].zero_()
        for a in row.get("intent_target", []):
            values["intent"][i, index[a]] = 1.
        ann = annotations.get(row["row_id"])
        if ann is None:
            continue
        if ann["state_sha256"] != row["state_sha256"] or not ann.get("annotator"):
            raise ValueError(f"Stale or unattributed annotation for {row['row_id']}")
        for head in ("intent", "clinical"):
            for action, evidence in ann.get(head, {}).items():
                k = index[action]
                old = values[head][i, k].item()
                val = blended_label(evidence, None if math.isnan(old) else old)
                if val is not None:
                    values[head][i, k] = val
        for key, val in ann.get("global", {}).items():
            if val is not None:
                values["global"][i, GLOBAL_TASKS.index(key)] = probability(val)
        for action, labels in ann.get("tools", {}).items():
            for key, val in labels.items():
                if val is not None:
                    values["tools"][i, index[action], TOOL_TASKS.index(key)] = probability(val)
    return values


def view_scores(logits, labels, brier_weight):
    mask = labels.isfinite()
    y = labels.nan_to_num()[:, None].expand_as(logits)
    proper = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    proper = proper + brier_weight * (logits.sigmoid() - y).square()
    return (proper * mask[:, None]).sum(-1) / mask.sum(1, keepdim=True).clamp_min(1), mask.any(1)


def semantic_loss(outputs, labels):
    loss = outputs["global"].new_zeros(())
    for head in ("global", "tools"):
        known = labels[head].isfinite()
        if known.any():
            loss = loss + F.binary_cross_entropy_with_logits(outputs[head][known], labels[head][known])
    return loss


def decision_loss(outputs, labels, valid, *, routing, brier_weight, kl_weight, clinical_weight=1., reduction="states"):
    if reduction not in ("states", "known_pairs"):
        raise ValueError(f"Unknown label reduction {reduction}")
    terms = []
    for head, w in (("intent", 1.), ("clinical", clinical_weight)):
        if w:
            score, known = view_scores(outputs[head], labels[head], brier_weight)
            mass = labels[head].isfinite().sum(1) if reduction == "known_pairs" else known
            terms.append((score, mass, w))
    active = torch.stack([mass.bool() for _, mass, _ in terms]).any(0)
    if not active.any():
        return outputs["intent"].new_zeros(())
    # Each head has its own denominator. Charge the actor KL once per active state.
    per_view = sum(w * scores * mass[:, None] * (active.sum() / mass.sum().clamp_min(1)) for scores, mass, w in terms)
    loss, kl = objective(per_view[active], outputs["log_policy"][active], valid[active], routing)
    return loss + PROTOCOL["policy_weight"] * (kl_weight - PROTOCOL["kl_weight"]) * kl
