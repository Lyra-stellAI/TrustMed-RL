"""Residual evidence for improving test precision on the few-example hospital menu."""
import re

import numpy as np
import torch

from rlcd_model import marginal
from rlcd_refinement import add_rules, to_margin
from rsi_learning import PhraseIndex
from rsi_policy import SENTENCE_BREAK
from tool_catalog import PE
from tool_selector import WORDS


CURRENT = re.compile(r"\b(?:order(?:ing)?|obtain(?:ing)?|request(?:ing)?|perform(?:ing)?|check(?:ing)?|"
                     r"send(?:ing)?|measure|repeat|arrange|proceed with|recommend|next (?:step|test)|"
                     r"would help|is indicated|are indicated|evaluate with)\b", re.I)
DEFERRED = re.compile(r"\b(?:if|unless|pending|later|defer(?:red)?|would consider|could consider|"
                      r"already (?:done|performed|obtained)|not (?:needed|indicated))\b", re.I)
FEATURES = ("intercept", "parent_logit", "named_in_reasoning", "named_in_last_30_words",
            "named_in_last_sentence", "named_in_plan", "named_in_conditional",
            "named_in_past_workup", "named_in_preceding_sentences")


def passages(text):
    current, conditional = [], []
    for clause in SENTENCE_BREAK.split(text):
        later = DEFERRED.search(clause)
        present = clause[:later.start()] if later else clause
        if CURRENT.search(present):
            current.append(present)
        if later:
            conditional.append(clause[later.start():])
    return " . ".join(current), " . ".join(conditional)


@torch.inference_mode()
def evidence(scorer, rows):
    """Compute exactly the parent margin, plus observable features for each test."""
    cfg = scorer.cfg
    tests = [i for i, a in enumerate(cfg["actions"]) if not a.startswith(PE)]
    texts = [scorer.encoder.clinical.clean.reasoning(r["reasoning"]).strip() for r in rows]
    b = scorer.encoder.batch(rows)
    z, lp = scorer.net({k: v.to(scorer.device) for k, v in b.items() if k != "parent"})
    raw = add_rules(to_margin(marginal(z, lp)), PhraseIndex(texts, scorer.vocabulary),
                    cfg["rules"], cfg["actions"])
    margin = raw * cfg["affine"]["slope"] + cfg["affine"]["intercept"]
    present, deferred = zip(*(passages(t) for t in texts))
    literal = scorer.encoder.terms.transform
    view = b["view"].numpy()
    m = margin[:, tests]
    x = np.stack((np.ones_like(m), np.clip(m, -8, 8) / 4, view[:, 1, :, 0][:, tests],
                  view[:, 1, :, 1][:, tests], view[:, 2, :, 0][:, tests],
                  literal(present).numpy()[:, tests, 0], literal(deferred).numpy()[:, tests, 0],
                  b["common"].numpy()[:, tests, -2], view[:, 3, :, 0][:, tests]), axis=-1)
    return margin, x.astype(np.float16), texts


def correct(margin, x, index, model, actions):
    w = np.asarray(model["weights"], dtype=np.float32)
    if model["features"] != list(FEATURES) or w.shape != x.shape[1:]:
        raise ValueError("Incompatible test evidence weights")
    out = margin + (x * w).sum(-1)
    return add_rules(out, index, model["rules"], actions)


def probabilities(scorer, rows):
    model = scorer.cfg["precision_rsi"]
    margin, x, texts = evidence(scorer, rows)
    tests = [i for i, a in enumerate(scorer.cfg["actions"]) if not a.startswith(PE)]
    actions = [scorer.cfg["actions"][i] for i in tests]
    ix = PhraseIndex(texts, {r["term"] for r in model["rules"]})
    margin[:, tests] = correct(margin[:, tests], x, ix, model, actions)
    p = torch.from_numpy(margin).sigmoid().clamp(1e-7, 1-1e-7)
    p[[not WORDS.search(t.lower()) for t in texts]] = 0
    return p
