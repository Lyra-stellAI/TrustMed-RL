"""Shared feature extraction and serving for the error-corrected order selector."""
import math
import re
from collections import defaultdict

import numpy as np
import torch

from context_inputs import ClinicalText, state_events
from decision_context import combine
from tool_catalog import PE, tool_text
from tool_selector import CatalogTerms, ReasoningToolAgent, WORDS, encode


FEATURES = ("bias", "base_margin", "gap_from_top", "top_choice", "exam", "mentioned", "last_70",
            "last_30", "last_sentence", "exam_in_last_sentence", "mentioned_in_history",
            "mentioned_in_workup", "current_and_prior_workup")
SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
STOP = set("a an and are as at be by for from has have he her his i in is it of on or she "
           "that the their these this to was were which with would".split())


def last_sentence(text):
    return SENTENCE_BREAK.split(text.rstrip())[-1]


def phrase_terms(text):
    result = set()
    for scope, words in (("tail", WORDS.findall(text.lower())[-110:]),
                         ("end", WORDS.findall(last_sentence(text).lower())[-55:])):
        for i, w in enumerate(words):
            if w not in STOP and len(w) > 1 and any(c.isalpha() for c in w):
                result.add(scope+"|"+w)
            if i and (w not in STOP or words[i-1] not in STOP) and not (w.isdigit() and words[i-1].isdigit()):
                result.add(scope+"|"+words[i-1]+" "+w)
    return result


def log_odds(cut):
    return math.log(cut) - math.log1p(-cut)


def empty_policy():
    return {"shared":[0.] * len(FEATURES), "rules":[]}


def pair_features(rows, raw_margin, catalog, clinical=None, terms=None):
    actions = [t["action"] for t in catalog]
    terms = terms or CatalogTerms(catalog, True)
    clinical = clinical or ClinicalText(actions)
    exam = np.asarray([a.startswith(PE) for a in actions], dtype=np.float32)
    x = np.empty((*raw_margin.shape, len(FEATURES)), dtype=np.float32)
    texts = []
    for start in range(0, len(rows), 512):
        chunk = rows[start:start+512]
        parsed = [state_events(r, clinical) for r in chunk]
        current = [s for s, _ in parsed]
        texts.extend(current)
        prev = [terms.transform(["\n".join(t for k,t in events if k == kind) for _,events in parsed]).numpy()[:,:,0]
                for kind in (0,1)]
        mention = terms.transform(current).numpy()
        final = terms.transform([last_sentence(s) for s in current]).numpy()[:,:,0]
        margin = raw_margin[start:start+len(chunk)]
        gap = margin - margin.max(1, keepdims=True)
        block = x[start:start+len(chunk)]
        for j, v in enumerate((1., np.clip(margin,-9,9)/4, np.maximum(gap,-12)/6, gap==0, exam,
                               mention[:,:,0], mention[:,:,1], mention[:,:,2], final, final*exam,
                               prev[0], prev[1], prev[1]*mention[:,:,0])):
            block[:,:,j] = v
    return x, texts


def shared_margin(base, features, policy):
    return base + (features @ np.asarray(policy["shared"], dtype=np.float32))


def score_prob(margin):
    return torch.from_numpy(np.ascontiguousarray(margin, dtype=np.float32)).sigmoid().clamp(1e-7, 1.-1e-7)


class RSIOrderAgent(ReasoningToolAgent):
    def __init__(self, checkpoint, device):
        super().__init__(checkpoint, device)
        self.policy = self.cfg["rsi_policy"]
        self.origin = log_odds(self.cfg["rsi_origin_threshold"])
        self.by_term = defaultdict(list)
        for r in self.policy["rules"]:
            self.by_term[r["term"]].append((r["action"], r["weight"]))

    @torch.inference_mode()
    def probabilities(self, row, catalog=None):
        row = row if isinstance(row, dict) else {"reasoning":row}
        if not isinstance(row.get("reasoning"), str) or not row["reasoning"].strip():
            raise ValueError("Supply the current reasoning as a nonempty string")
        menu = self.catalog if catalog is None else catalog
        parts, texts = self.context.transform([row])
        if not WORDS.search(texts[0].lower()):
            return torch.zeros(len(menu))
        q = combine(parts, self.cfg["context_weight"], self.cfg["context_weight"]).to(self.device)
        terms = self.terms if catalog is None else CatalogTerms(menu, True)
        t = self.vectors if catalog is None else encode([tool_text(v) for v in menu], "decision", self.device).to(self.device)
        base = self.model(q, t, terms.transform(texts).to(self.device)).cpu().numpy() - self.origin
        f,_ = pair_features([row], base, menu, self.context.clean, terms)
        margin = shared_margin(base, f, self.policy)[0]
        indices = {t["action"]:i for i,t in enumerate(menu)}
        for term in sorted(phrase_terms(texts[0])):
            for action, weight in self.by_term.get(term, ()):
                if action in indices:
                    margin[indices[action]] += weight
        return score_prob(margin)
