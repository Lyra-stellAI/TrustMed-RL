"""Train and evaluate a next-order policy on the clean TrustMed SFT transcripts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from order_agent import (EXAM, FAMILY_REQUESTS, RETURN, TEST, OrderScorer, action_aliases, blocked_orders,
                         decide, explicit_decision, features, normalized, pack, vectorize)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "Eval/code"))
from hospital_catalog import DEFAULT_PATH, OTHER, load as load_catalog
from sp_consult import PE_ORDER_NAMES


class Menu:
    def __init__(self):
        catalog = load_catalog()
        self.actions = {EXAM + exam for exam in PE_ORDER_NAMES}
        self.actions.update(TEST + pair + ": " + item for pair in catalog.pairs
                            for item in catalog.tests(pair) if item != OTHER)
        self.aliases = {a: action_aliases(a) for a in self.actions}
        by_name = defaultdict(set)
        for action, names in self.aliases.items():
            if action.startswith(TEST):
                for name in names:
                    by_name[name].add(action)
        self.test_by_name = {name: next(iter(matches)) for name, matches in by_name.items() if len(matches) == 1}
        self.request_names = dict(self.test_by_name)
        for exam in PE_ORDER_NAMES:
            action = EXAM + exam
            for name in self.aliases[action]:
                for term in (name + " exam", name + " examination", "focused " + name + " examination"):
                    self.request_names[term] = action
        self.request_names["vital signs"] = EXAM + "vital signs"
        for category, spellings in FAMILY_REQUESTS.items():
            if category not in catalog.pairs:
                raise ValueError(f"Hospital menu lacks the configured order category {category}")
            for name in spellings:
                self.request_names.setdefault(name, TEST + category)

    def reported_test(self, details):
        # Some catalog titles contain a colon. Match the longest complete title before the finding.
        title, separator, _ = details.rpartition(": ")
        while separator:
            action = self.test_by_name.get(normalized(title))
            if action:
                return action
            title, separator, _ = title.rpartition(": ")
        return None

    def release(self, turn):
        """Map visible return-line titles only. An unspecified panel or specimen stays unresolved."""
        verb, payload = turn["verb"], turn["payload"]
        observation = turn.get("observation") or ""
        step = {"requested": [f"{verb}: {p}" for p in payload], "result": observation}
        completed, unavailable = set(), set()
        for line in observation.splitlines():
            category, dash, details = line.partition(" — ")
            if dash and category in payload and ": " in details:
                action = EXAM + category if verb == "physical_examination" else self.reported_test(details)
                if action in self.actions:
                    completed.add(action)
            elif line.endswith(": Not available in record."):
                item = line.removesuffix(": Not available in record.")
                if item in payload:
                    unavailable.add(f"{verb}: {item}")
        step.update(completed=sorted(completed), unavailable=sorted(unavailable))
        return step

    def positives(self, turn, step):
        if turn["verb"] == "physical_examination":
            pool = {EXAM + item for item in turn["payload"]} & self.actions
        else:
            pool = set(step["completed"])
        # The teacher's closing plan and an independent execution record must agree.
        # A broad category returning ten studies does not create ten intention labels.
        plan = " " + normalized(turn.get("think", "")[-900:]) + " "
        return sorted(action for action in pool if any(f" {name} " in plan for name in self.aliases[action]))


@dataclass
class Decision:
    pmcid: str
    turn: int
    state: dict
    preferred: list
    rejected: list
    label_source: str
    doctor_verb: str


def read_reviews(path, menu):
    reviews = {}
    if not path:
        return reviews
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("preferred") == [] and not row.get("rejected"):
            continue
        key = (row["pmcid"], row["turn"])
        good, bad = set(row["preferred"]), set(row.get("rejected", []))
        if (key in reviews or not good or good & bad or (RETURN in good and len(good) > 1)
                or (good | bad) - menu.actions - {RETURN}):
            raise ValueError(f"Invalid or duplicated reviewed labels for {key}")
        reviews[key] = row
    return reviews


def episode_decisions(episode, menu, reviews, add_explicit=False):
    pmcid = episode["meta"]["pmcid"]
    history = [episode["opening"]["answer"]]
    workup = []
    for turn in episode["turns"]:
        verb = turn["verb"]
        if verb == "ask":
            history.extend((turn["payload"], (turn.get("patient") or {}).get("answer", "")))
            continue
        reasoning = turn.get("think") or ""
        acquisition = verb in ("order_tests", "physical_examination")
        release = menu.release(turn) if acquisition else None
        if turn["phase"] == "workup" and reasoning.strip() and not turn.get("fallback"):
            review = reviews.get((pmcid, turn["turn"]))
            preferred, rejected = [], []
            state = {"reasoning": reasoning, "history": "\n".join(history), "workup": workup.copy()}
            source = "logged_handback"
            if review:
                source = "reviewed"
                preferred, rejected = review["preferred"], review.get("rejected", [])
                state["repeat_indications"] = review.get("repeat_indications", {})
                direct, why = explicit_decision(reasoning, menu.request_names)
                if blocked_orders(state, direct, why).intersection(preferred):
                    raise ValueError(f"Reviewed duplicate needs its current indication: {pmcid} T{turn['turn']}")
            elif acquisition:
                source = "grounded_exam" if verb == "physical_examination" else "grounded_test"
                preferred = [a for a in menu.positives(turn, release) if a not in blocked_orders(state)]
            elif verb == "consult_specialist" or (verb in ("final_diagnosis", "defer_to_human")
                                                  and turn.get("remaining", 0) > 0):
                preferred = [RETURN]
            # Fit-only auxiliary examples can recover a clear intention even when the doctor's own order missed.
            # Calibration and validation keep their separately constructed reference labels.
            if add_explicit and not review and not preferred and (acquisition or verb == "invalid"):
                direct, why = explicit_decision(reasoning, menu.request_names)
                if direct in menu.actions and direct not in blocked_orders(state, direct, why):
                    preferred, source = [direct], "explicit_request"
            if add_explicit and acquisition and not preferred:
                source = "type_only"
            if preferred or source == "type_only":
                yield Decision(pmcid, turn["turn"], state, preferred, rejected, source, verb)
        # The current observation can become a feature only on a subsequent turn.
        if release is not None:
            workup.append(release)
        elif verb in ("consult_specialist", "search", "deliver", "continue_results") and turn.get("observation"):
            workup.append({"result": turn["observation"]})


def split_examples(args, menu):
    frozen = set((args.source.parent / "test_pmcids.FROZEN.txt").read_text(encoding="utf-8-sig").split())
    held = set(json.loads((args.source / "split_manifest.json").read_text(encoding="utf-8"))["val_pmcids"])
    reviews = read_reviews(args.reviewed, menu)
    groups = {"train": [], "calibration": [], "validation": []}
    seen, applied, counts = set(), set(), Counter()
    for path in sorted((args.source / "records").glob("kept_*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                ep = json.loads(line)
                pmcid = ep["meta"]["pmcid"]
                if pmcid in frozen or pmcid in seen:
                    raise ValueError(f"Frozen-test or duplicate article in SFT records: {pmcid}")
                seen.add(pmcid)
                if ep.get("corruption"):
                    continue
                counts["clean_episodes"] += 1
                counts["logged_order_or_exam_turns"] += sum(t["phase"] == "workup" and t["verb"] in
                    ("order_tests", "physical_examination") for t in ep["turns"])
                cal_bucket = int.from_bytes(hashlib.sha256(pmcid.encode()).digest()[:4], "big") % 10
                group = "validation" if pmcid in held else "calibration" if cal_bucket == 0 else "train"
                for example in episode_decisions(ep, menu, reviews, add_explicit=group == "train"):
                    groups[group].append(example)
                    if example.label_source == "reviewed":
                        applied.add((pmcid, example.turn))
    if set(reviews) != applied:
        raise ValueError(f"Reviews with no eligible source turn: {sorted(set(reviews) - applied)[:10]}")
    counts.update(all_episodes=len(seen), frozen_overlap=len(seen & frozen), reviewed_decisions=len(applied))
    return groups, dict(counts)


def export_review_packet(fit, path):
    """Sample distinct training articles. Keep the current response, weak label and future outside the packet."""
    buckets = defaultdict(list)
    for e in fit:
        if e.label_source == "reviewed":
            continue
        group = e.label_source
        if group == "type_only":
            if e.doctor_verb != "order_tests":
                continue
            group = "unresolved_test"
        if group == "logged_handback" and e.doctor_verb == "consult_specialist":
            continue
        buckets[group].append(e)
    seen, packet = set(), []
    for group, limit in (("unresolved_test", 8), ("grounded_test", 8), ("grounded_exam", 4), ("logged_handback", 4)):
        ranked = sorted(buckets[group], key=lambda e: hashlib.sha256(f"review|{e.pmcid}|{e.turn}".encode()).digest())
        count = 0
        for e in ranked:
            if e.pmcid in seen:
                continue
            seen.add(e.pmcid)
            packet.append({"pmcid": e.pmcid, "turn": e.turn, "state": e.state, "preferred": [], "rejected": []})
            count += 1
            if count == limit:
                break
    # Mix the sampled groups so row position does not disclose the weak label.
    random.Random(41).shuffle(packet)
    with path.open("x", encoding="utf-8") as stream:
        for row in packet:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def without_reference_names(example, aliases):
    if not example.preferred or example.preferred == [RETURN]:
        return example.state
    names = {n for a in example.preferred if a != RETURN for n in aliases[a]}
    # Preserve sentence boundaries, negation and the rest of the doctor's original wording.
    joiner = r"[^a-zA-Z0-9.!?;\r\n]+"
    phrases = [joiner.join(re.escape(word) for word in name.split())
               for name in sorted(names, key=lambda n: (-len(n), n))]
    pattern = r"(?<![a-zA-Z0-9])(?:" + "|".join(phrases) + r")(?![a-zA-Z0-9])"
    text = re.sub(pattern, " ", example.state["reasoning"], flags=re.I)
    return {**example.state, "reasoning": text}


def log_action_probs(scores, test_indices, exam_indices):
    acquire, test = scores[:, -2], scores[:, -1]
    joint = scores[:, :-2].clone()
    joint[:, 0] = F.logsigmoid(-acquire)
    for indices, kind in ((test_indices, test), (exam_indices, -test)):
        if indices:
            group = F.logsigmoid(acquire) + F.logsigmoid(kind)
            joint[:, indices] = group[:, None] + F.log_softmax(scores[:, indices], dim=1)
    return joint


def train(examples, menu, epochs, seed):
    df = Counter(term for e in examples for term in features(e.state))
    vocab = {t: i for i, t in enumerate(sorted(t for t, n in df.items() if n >= 3))}
    idf = [1 + math.log((1 + len(examples)) / (1 + df[t])) for t in vocab]
    actions = [RETURN] + sorted({a for e in examples for a in e.preferred + e.rejected} - {RETURN})
    if len(actions) < 2 or not vocab:
        raise ValueError("Need labeled acquisition and handback decisions across multiple cases")
    idx = {a: i for i, a in enumerate(actions)}
    test_indices = [idx[a] for a in actions if a.startswith(TEST)]
    exam_indices = [idx[a] for a in actions if a.startswith(EXAM)]
    def vector(state):
        return vectorize(state, vocab, idf, actions, menu.aliases)
    vectors = [vector(e.state) for e in examples]
    masked = [vector(without_reference_names(e, menu.aliases)) if e.preferred and e.preferred != [RETURN]
              else v for e, v in zip(examples, vectors)]
    # Uniform mass over defensible alternatives; a row with five alternatives is still one decision.
    targets = torch.zeros(len(examples), len(actions))
    for i, e in enumerate(examples):
        if e.preferred:
            targets[i, [idx[a] for a in e.preferred]] = 1 / len(e.preferred)
    type_targets = torch.tensor([e.doctor_verb == "order_tests" for e in examples], dtype=torch.float32)
    model = OrderScorer(len(vocab), len(actions))
    sparse = torch.optim.SparseAdam([model.terms.weight], lr=0.035)
    dense = torch.optim.Adam([model.bias, model.mention_weight], lr=0.015)
    rng = random.Random(seed)
    order = list(range(len(examples)))
    for _ in range(epochs):
        rng.shuffle(order)
        for start in range(0, len(order), 96):
            batch = order[start:start + 96]
            x = [masked[i] if rng.random() < 0.4 else vectors[i] for i in batch]
            scores = model(*pack(x))
            log_probs = log_action_probs(scores, test_indices, exam_indices)
            y = targets[batch]
            labeled = y.sum(1) > 0
            loss = -(y * log_probs).sum() / labeled.sum().clamp_min(1)
            # Ambiguous logged orders identify the type of workup only. They give no training signal to
            # the acquisition/handback head or to specific tests and examinations.
            if (~labeled).any():
                loss = loss + F.binary_cross_entropy_with_logits(scores[~labeled, -1], type_targets[batch][~labeled])
            # Explicitly reviewed bad actions can include a redundant test or a premature handback.
            preferences = []
            for j, i in enumerate(batch):
                e = examples[i]
                if e.rejected:
                    positives = log_probs[j, [idx[a] for a in e.preferred]]
                    negatives = log_probs[j, [idx[a] for a in e.rejected]]
                    preferences.append(F.softplus(negatives[:, None] - positives[None, :]).mean())
            if preferences:
                loss = loss + torch.stack(preferences).mean()
            sparse.zero_grad()
            dense.zero_grad()
            loss.backward()
            sparse.step()
            dense.step()
    return model.eval(), vocab, idf, actions


def get_scores(model, states, vocab, idf, actions, aliases):
    vectors = [vectorize(state, vocab, idf, actions, aliases) for state in states]
    with torch.no_grad():
        return [row for i in range(0, len(states), 128) for row in model(*pack(vectors[i:i + 128])).tolist()]


def metrics(examples, choices):
    total, issued, hits, missed, false_orders, handbacks = len(examples), 0, 0, 0, 0, 0
    items = Counter()
    for e, choice in zip(examples, choices, strict=True):
        need = e.preferred != [RETURN]
        use = choice != RETURN
        issued += use
        if need:
            kind = "physical_exam" if all(a.startswith(EXAM) for a in e.preferred) else "named_test"
            items[f"{kind}_decisions"] += 1
            items[f"{kind}_hits"] += choice in e.preferred
            missed += not use
            hits += choice in e.preferred
        else:
            handbacks += 1
            false_orders += use
    need_count = total - handbacks
    return {"decisions": total, "reference_acquisitions": need_count, "reference_handbacks": handbacks,
            "issued_orders": issued, "matched_acquisitions": hits, "wrong_order_on_acquisition": issued - false_orders - hits,
            "missed_by_handback": missed, "orders_on_handback": false_orders,
            "top1_acquisition_match": round(hits / max(1, need_count), 4),
            "correct_handback_rate": round((handbacks - false_orders) / max(1, handbacks), 4),
            **dict(items)}


def choices(states, scores, actions, margin, names):
    return [decide(s, actions, state, margin, names) for state, s in zip(states, scores, strict=True)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=REPO / "split/sft_v1")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reviewed", type=Path, help="Per-article/turn preferences, optionally with explicit rejections")
    p.add_argument("--export-review", type=Path, help="Write up to 24 public training prefixes to a new JSONL file")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--seed", type=int, default=41)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("--epochs must be at least 1")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    menu = Menu()
    groups, counts = split_examples(args, menu)
    fit, cal, val = (groups[k] for k in ("train", "calibration", "validation"))
    if not all(groups.values()):
        raise ValueError("All three article-disjoint splits must contain decisions")
    if args.export_review:
        args.export_review.parent.mkdir(parents=True, exist_ok=True)
        export_review_packet(fit, args.export_review)
    model, vocab, idf, actions = train(fit, menu, args.epochs, args.seed)
    cal_states = [e.state for e in cal]
    cal_scores = get_scores(model, cal_states, vocab, idf, actions, menu.aliases)
    def utility(margin):
        m = metrics(cal, choices(cal_states, cal_scores, actions, margin, menu.request_names))
        test_match = m.get("named_test_hits", 0) / max(1, m.get("named_test_decisions", 0))
        exam_match = m.get("physical_exam_hits", 0) / max(1, m.get("physical_exam_decisions", 0))
        return test_match + exam_match + m["correct_handback_rate"], -m["issued_orders"]
    margin = max((i / 4 for i in range(21)), key=utility)
    val_states = [e.state for e in val]
    scores = get_scores(model, val_states, vocab, idf, actions, menu.aliases)
    predicted = choices(val_states, scores, actions, margin, menu.request_names)
    masked_states = [without_reference_names(e, menu.aliases) for e in val]
    masked_scores = get_scores(model, masked_states, vocab, idf, actions, menu.aliases)
    freq = Counter(a for e in fit for a in e.preferred if a != RETURN)
    popular = [a for a, _ in freq.most_common()]
    summary = {"counts": counts, "seed": args.seed, "epochs": args.epochs,
               "catalog_sha256": hashlib.sha256(DEFAULT_PATH.read_bytes()).hexdigest(),
               "catalog_named_tests": sum(a.startswith(TEST) for a in menu.actions),
               "trained_named_tests": sum(a.startswith(TEST) for a in actions),
               "trained_exam_categories": sum(a.startswith(EXAM) for a in actions),
               "splits": {k: {"articles": len({e.pmcid for e in rows}), "decisions": len(rows),
                              "labeled_acquisitions": sum(bool(e.preferred) and e.preferred != [RETURN] for e in rows),
                              "label_sources": dict(Counter(e.label_source for e in rows))}
                          for k, rows in groups.items()},
               "margin": margin, "validation_unseen_reference_only": sum(set(e.preferred).isdisjoint(actions) for e in val),
               "validation": metrics(val, predicted),
               "validation_handbacks_by_doctor_action": {
                   verb: {"decisions": sum(e.doctor_verb == verb and e.preferred == [RETURN] for e in val),
                          "orders_issued": sum(e.doctor_verb == verb and e.preferred == [RETURN] and a != RETURN
                                               for e, a in zip(val, predicted))}
                   for verb in ("consult_specialist", "final_diagnosis", "defer_to_human")},
               "validation_reference_names_removed": metrics(val, choices(masked_states, masked_scores, actions,
                                                                          margin, menu.request_names)),
               "validation_always_order_most_frequent_allowed": metrics(val, [
                   next((a for a in popular if a not in blocked_orders(e.state)), RETURN) for e in val]),
               "validation_always_hand_back": metrics(val, [RETURN] * len(val))}
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "vocab": vocab, "idf": idf, "actions": actions, "margin": margin,
                "names": menu.request_names},
               args.out / "order_agent.pt")
    (args.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
