"""Error-correction features available before ordering, scoped to reasoning or doctor proposal."""
from collections import defaultdict

import numpy as np
import torch

from rlcd_refinement import add_rules
from rsi_learning import PhraseIndex
from skip_order_data import SKIP


class ProposalPhraseIndex:
    def __init__(self, texts, verbs, signals, eligible, actions, vocabulary=None):
        clinical = PhraseIndex(texts, vocabulary)
        self.posts = clinical.posts.copy()
        del clinical
        extra = defaultdict(list)
        for i, verb in enumerate(verbs):
            verb_term = "proposal|verb|" + (verb or "missing")
            if vocabulary is None or verb_term in vocabulary:
                extra[verb_term].append(i)
            if signals is None:
                continue
            terms = set()
            unique = signals[i, :, 0].astype(bool)
            broad = signals[i, :, 1].astype(bool)
            for prefix, mask in (("unique", unique), ("compatible", broad),
                                 ("already_ordered", (unique | broad) & ~eligible[i])):
                for j in np.flatnonzero(mask):
                    terms.add("proposal|" + prefix + "|" + actions[j])
            for term in terms:
                if vocabulary is None or term in vocabulary:
                    extra[term].append(i)
        self.posts.update({k: np.array(v, dtype=np.int32) for k,v in extra.items()
                           if vocabulary is not None or 8 <= len(v) <= .7*len(texts)})
        self.terms = sorted(self.posts)
        if vocabulary is None:
            lengths = [len(self.posts[t]) for t in self.terms]
            ptr = np.cumsum([0, *lengths], dtype=np.int64)
            cols = np.concatenate([self.posts[t] for t in self.terms]).astype(np.int64)
            self.matrix = torch.sparse_csr_tensor(torch.from_numpy(ptr), torch.from_numpy(cols),
                torch.ones(len(cols)), size=(len(lengths), len(texts)), check_invariants=True)


def apply_joint_rules(q, p_skip, index, rules, actions):
    if not rules:
        return q, p_skip
    raw = np.column_stack((q, p_skip))
    delta = add_rules(np.zeros_like(raw), index, rules, [*actions, SKIP])
    touched = delta != 0
    p = torch.from_numpy(raw[touched]).clamp(1e-7, 1.-1e-7)
    raw[touched] = (torch.logit(p) + torch.from_numpy(delta[touched])).sigmoid().numpy()
    return raw[:, :-1], raw[:, -1]


def corrected_scores(q, ps, texts, verbs, signals, eligible, actions, rules):
    if not rules:
        return q, ps
    index = ProposalPhraseIndex(texts, verbs, signals, eligible, actions, {r["term"] for r in rules})
    return apply_joint_rules(q, ps, index, rules, actions)
