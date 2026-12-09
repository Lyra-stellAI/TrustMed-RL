"""Choose one hospital order, one examination, or return control to the doctor."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path

import torch
from torch import nn


RETURN = "return_to_doctor"
EXAM = "physical_examination: "
TEST = "order_tests: "
WORDS = re.compile(r"[a-z0-9]+")


def normalized(text: str) -> str:
    return " ".join(WORDS.findall(text.lower()))


# These spellings identify a single named order on the hospital menu.
TEST_ALIASES = {
    "12-lead electrocardiogram": ("ecg", "ekg", "12 lead ecg", "12 lead ekg", "electrocardiogram"),
    "Ambulatory electrocardiographic monitoring": ("holter monitoring", "holter monitor"),
    "Transthoracic echocardiography": ("tte", "transthoracic echocardiogram"),
    "Transesophageal echocardiography": ("tee", "transesophageal echocardiogram"),
    "Electroencephalography": ("eeg", "electroencephalogram"),
    "Upper gastrointestinal endoscopy": ("egd", "esophagogastroduodenoscopy"),
    "Endoscopic retrograde cholangiopancreatography": ("ercp",),
    "Basic metabolic panel": ("bmp",),
    "Comprehensive metabolic panel": ("cmp",),
    "Complete blood count with differential": ("cbc with differential", "cbc with diff"),
    "C-reactive protein": ("crp",),
    "Erythrocyte sedimentation rate": ("esr",),
    "Thyroid-stimulating hormone": ("tsh", "thyrotropin"),
    "Activated partial thromboplastin time": ("aptt",),
    "Troponin I": ("cardiac troponin i",),
    "Troponin T": ("cardiac troponin t",),
    "Radiography — Chest": ("chest x ray", "chest xray", "cxr"),
    "MRI — Brain": ("mri head", "head mri", "mri of the head"),
    "CT — Brain": ("ct head", "head ct", "ct of the head"),
    "Blood culture": ("blood cultures",),
    "Peripheral blood smear review": ("peripheral blood smear",),
}

EXAM_ALIASES = {
    "general": ("general appearance",), "skin": ("dermatologic", "cutaneous"),
    "lymph nodes": ("lymphadenopathy", "lymph node", "nodal exam"),
    "eyes": ("ocular", "visual acuity", "fundoscopy", "ophthalmic"),
    "mouth and throat": ("oral exam", "oral cavity", "oropharyngeal", "oral mucosa"),
    "respiratory": ("lung exam", "pulmonary exam", "lung auscultation"),
    "cardiovascular": ("cardiac exam", "heart sounds", "cardiac auscultation"),
    "abdomen": ("abdominal",), "neurologic": ("neurological", "neuro exam", "cranial nerves"),
    "vital signs": ("vitals",), "extremities": ("extremity exam", "peripheral pulses"),
}

# The simulator can execute these as categories. A named hospital order needs more detail.
FAMILY_REQUESTS = {
    "Laboratory/Hematology": ("cbc", "complete blood count", "full blood count"),
    "Laboratory/Cardiac and muscle markers": ("troponin", "cardiac troponin"),
    "Imaging/Echocardiography": ("echo", "echocardiogram", "echocardiography"),
    "Imaging/Magnetic resonance imaging": ("mri", "magnetic resonance imaging"),
    "Imaging/Computed tomography": ("ct", "ct scan", "computed tomography"),
}


def action_aliases(action: str) -> set[str]:
    name = action[len(EXAM):] if action.startswith(EXAM) else action[len(TEST):].split(": ", 1)[1]
    spellings = {name}
    if action.startswith(EXAM):
        spellings.update(EXAM_ALIASES.get(name, ()))
    else:
        spellings.update(TEST_ALIASES.get(name, ()))
        modality, dash, region = name.partition(" — ")
        methods = {"CT": ("ct", "ct scan", "computed tomography"),
                   "MRI": ("mri", "magnetic resonance imaging"),
                   "Radiography": ("radiograph", "radiography", "x ray"),
                   "Ultrasound": ("ultrasound", "ultrasonography")}
        if dash and " / " not in region and modality in methods:
            adjective = {"Abdomen": "abdominal", "Pelvis": "pelvic"}.get(region, region)
            for method in methods[modality]:
                spellings.update((f"{region} {method}", f"{adjective} {method}", f"{method} of the {region}",
                                  f"{method} of {region}"))
    return {normalized(s) for s in spellings}


_REQUEST = re.compile(
    r"(?:^(?:(?:plan|next step):\s*|please\s+)?|\b(?:i|we) (?:will|should|would|need to|plan to) (?:now )?"
    r"|\b(?:next (?:step|test|action)|first priority) is (?:to )?)"
    r"(?P<verb>order|obtain|get|request|repeat|recheck|perform)\s+", re.I)
_RATIONALE = re.compile(r"\s*,?\s+\b(?:because|given|since|to (?:assess|look|see|evaluate|check|compare|"
                        r"characterize|determine|confirm|exclude|distinguish|clarify|document|rule out))\b", re.I)
_HAND_BACK = re.compile(
    r"(?:no (?:further|additional|new|more) (?:diagnostic )?(?:tests?|testing|exams?|examinations?|orders?|"
    r"investigations?|workup)(?: (?:is |are )?(?:needed|required|indicated|warranted))?(?: now| at this time)?"
    r"|(?:i|we) (?:can|will|should) return (?:control )?to the doctor"
    r"|(?:i will |we will )?(?:await|wait for) (?:the |a |an )?(?:pending|outstanding) [\w -]+)\Z", re.I)
_DECLINED = re.compile(r"^(?:(?:we|i) (?:will|should) not|do not|don't) (?:order|obtain|repeat|recheck) "
                       r"(?:a |an |the )?(.+?)(?: now| at this time)?$", re.I)


def explicit_decision(reasoning, names):
    """Ground a single, affirmative final instruction using the case-independent menu."""
    # Inspect the last sentence so earlier alternatives or a superseded plan cannot become orders.
    clauses = [s.strip(" -*") for s in re.split(r"[.!?;\n]+", reasoning.strip()) if s.strip(" -*")]
    if not clauses:
        return None, ""
    clause = clauses[-1].strip()
    def previous_or_handback(excluded=None):
        previous, why = explicit_decision(clauses[-2], names) if len(clauses) > 1 else (None, "")
        return (previous, why) if previous and previous != excluded else (RETURN, "")
    if _HAND_BACK.fullmatch(clause):
        return RETURN, ""
    declined = _DECLINED.fullmatch(clause)
    if declined and normalized(declined[1]) in names:
        return previous_or_handback(names[normalized(declined[1])])
    if re.match(r"^(?:if|when|once)\b[^,]*,\s*(?:(?:i|we) (?:will|should) )?"
                r"(?:order|obtain|request|get|repeat|recheck|perform)\b", clause, re.I):
        return previous_or_handback()
    matches = list(_REQUEST.finditer(clause))
    if len(matches) != 1:
        return None, ""
    match = matches[0]
    parts = _RATIONALE.split(clause[match.end():], maxsplit=1)
    if re.search(r"\b(if|unless|later|only after|once|when)\b", clause[:match.start()] + " " + parts[0], re.I):
        return previous_or_handback()
    if re.search(r"\b(instead of|whether|could|might|not|may)\b", clause[:match.start()], re.I):
        return None, ""
    phrase = normalized(parts[0])
    phrase = re.sub(r"^(?:(?:a|an|the|urgent|stat|repeat) )+", "", phrase)
    phrase = re.sub(r" (?:now|first|next|today)$", "", phrase)
    action = names.get(phrase)
    repeating = match["verb"].lower() in {"repeat", "recheck"} or "repeat" in normalized(parts[0]).split()
    indication = parts[1].strip() if repeating and len(parts) == 2 else ""
    return action, indication


def features(state: dict) -> Counter:
    """Use distinct word namespaces so an old result is distinguishable from a current intention."""
    counts = Counter()

    def add(field, text, limit):
        words = WORDS.findall(text.lower())[-limit:]
        counts.update(f"{field} {w}" for w in words)
        if field == "plan":
            counts.update(f"{field} {a} {b}" for a, b in zip(words, words[1:]))

    reasoning = state["reasoning"]
    add("reason", reasoning, 350)
    add("plan", reasoning, 80)
    add("history", state.get("history", ""), 120)
    observations = []
    for step in state.get("workup", []):
        observations.extend(step.get("requested", []))
        observations.extend(step.get("completed", []))
        observations.extend(step.get("pending", []))
        observations.append(step.get("result", ""))
    add("workup", " ".join(observations), 360)
    return counts


def encode(counts: Counter, vocab: dict, idf: list) -> tuple[list, list]:
    pairs = [(vocab[term], (1 + math.log(count)) * idf[vocab[term]])
             for term, count in counts.items() if term in vocab]
    norm = math.sqrt(sum(v * v for _, v in pairs)) or 1
    return [i for i, _ in pairs], [v / norm for _, v in pairs]


def vectorize(state, vocab, idf, actions, aliases):
    plan = " " + normalized(state["reasoning"][-900:]) + " "
    mentions = [any(f" {name} " in plan for name in aliases.get(a, ())) for a in actions]
    return (*encode(features(state), vocab, idf), mentions)


def pack(vectors: list) -> tuple:
    ids, weights, offsets, matches = [], [], [], []
    for tokens, values, mentions in vectors:
        offsets.append(len(ids))
        ids.extend(tokens)
        weights.extend(values)
        matches.append(mentions)
    return (torch.tensor(ids, dtype=torch.long), torch.tensor(offsets, dtype=torch.long),
            torch.tensor(weights, dtype=torch.float32), torch.tensor(matches, dtype=torch.float32))


class OrderScorer(nn.Module):
    def __init__(self, n_terms, n_actions):
        super().__init__()
        # Last two columns answer "acquire?" and, conditional on acquisition, "test or exam?".
        self.terms = nn.EmbeddingBag(n_terms, n_actions + 2, mode="sum", sparse=True)
        nn.init.zeros_(self.terms.weight)
        self.bias = nn.Parameter(torch.zeros(n_actions + 2))
        self.mention_weight = nn.Parameter(torch.tensor(0.0))

    def forward(self, ids, offsets, weights, matches):
        logits = self.terms(ids, offsets, per_sample_weights=weights) + self.bias
        return logits + self.mention_weight * torch.nn.functional.pad(matches, (0, 2))


def blocked_orders(state: dict, repeat_action=None, indication="") -> set:
    """Apply the public order ledger in time order. A later completion resolves a pending order."""
    status = {}
    for step in state.get("workup", []):
        status.update(dict.fromkeys(step.get("pending", []), "pending"))
        status.update(dict.fromkeys(step.get("completed", []), "completed"))
        status.update(dict.fromkeys(step.get("unavailable", []), "unavailable"))
    reasons = dict(state.get("repeat_indications", {}))
    if repeat_action and indication:
        reasons[repeat_action] = indication
    return {action for action, value in status.items() if value in {"pending", "unavailable"} or
            (value == "completed" and not str(reasons.get(action) or "").strip())}


def pick(scores, actions, blocked, margin):
    """When the highest-ranked action is a duplicate, hand back instead of spending the next rank."""
    if scores[-2] < margin:
        return RETURN
    kind = TEST if scores[-1] >= 0 else EXAM
    candidates = [i for i, action in enumerate(actions) if action.startswith(kind)]
    if not candidates:
        return RETURN
    best = actions[max(candidates, key=scores.__getitem__)]
    return RETURN if best in blocked else best


def decide(scores, actions, state, margin, names, category_only=False):
    direct, indication = explicit_decision(state["reasoning"], names)
    if direct == RETURN or scores[-2] < margin:
        return RETURN
    blocked = blocked_orders(state, direct, indication)
    action = direct if direct else pick(scores, actions, blocked, margin)
    if direct and direct.startswith(TEST) and ": " not in direct[len(TEST):] and not category_only:
        return RETURN
    if action in blocked:
        return RETURN
    if category_only and action.startswith(TEST):
        category = TEST + action[len(TEST):].split(": ", 1)[0]
        if category in blocked_orders(state, category if direct == action else None, indication):
            return RETURN
    return action


class OrderAgent:
    def __init__(self, checkpoint):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.vocab, self.idf, self.actions = saved["vocab"], saved["idf"], saved["actions"]
        self.margin = saved["margin"]
        self.names = saved["names"]
        self.aliases = {a: action_aliases(a) for a in self.actions if a != RETURN}
        self.scorer = OrderScorer(len(self.vocab), len(self.actions))
        self.scorer.load_state_dict(saved["model"])
        self.scorer.eval()

    def choose(self, state: dict, *, category_only=False) -> dict:
        if not isinstance(state.get("reasoning"), str) or not state["reasoning"].strip():
            raise ValueError("Provide the doctor's current reasoning in 'reasoning'.")
        vector = vectorize(state, self.vocab, self.idf, self.actions, self.aliases)
        if not vector[0] and not explicit_decision(state["reasoning"], self.names)[0]:
            return {"verb": RETURN, "payload": []}
        with torch.no_grad():
            scores = self.scorer(*pack([vector]))[0].tolist()
        choice = decide(scores, self.actions, state, self.margin, self.names, category_only)
        if choice == RETURN:
            return {"verb": RETURN, "payload": []}
        verb, item = choice.split(": ", 1)
        if category_only and verb == "order_tests":
            item = item.split(": ", 1)[0]
        return {"verb": verb, "payload": [item]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("state", type=Path, help="JSON with reasoning, history and public workup")
    parser.add_argument("--category-only", action="store_true", help="Render a test for the category-only simulator")
    args = parser.parse_args()
    result = OrderAgent(args.checkpoint).choose(json.loads(args.state.read_text(encoding="utf-8-sig")),
                                               category_only=args.category_only)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
