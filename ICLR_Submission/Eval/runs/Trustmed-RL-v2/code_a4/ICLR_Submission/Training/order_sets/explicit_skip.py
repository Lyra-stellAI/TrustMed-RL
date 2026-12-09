"""An exclusive Skip classifier for a frozen, multilabel category scorer."""
import re
import numpy as np
import torch

from precision_rsi_model import passages
from rsi_policy import last_sentence
from tool_catalog import PE
from tool_selector import WORDS, encode


ORDER_VERB = r"(?:order|obtain|request|send|check|measure|perform|examine|arrange)"
COMMIT = re.compile(r"(?:^\s*(?:(?:therefore|thus|next|now|plan)[,:]?\s+)?|"
                    r"\b(?:i|we)\s+(?:will|should|need to)\s+(?:now\s+)?|"
                    r"\b(?:step|action|test|investigation)\s+(?:is|should be|would be)\s+(?:to\s+)?)"
                    + ORDER_VERB + r"\b", re.I)
NOT_NEW = re.compile(r"\b(?:interpret(?:ation)?|re-?read|review(?:ing)?|consult(?:ation)?|"
                     r"already (?:obtained|performed|ordered)|no (?:new|further|additional)|do not)\b", re.I)
EXPLANATION = re.compile(r"\(\s*(?:to |for |high[- ]yield|which |because |if )[^()]*\)", re.I)
CONDITIONAL = re.compile(r"\b(?:if|unless|depending on|pending|provided that|only when)\b", re.I)
LATER = re.compile(r"\b(?:later|followed by|then consider|"
                   r"to (?:evaluate|confirm|assess|identify|look for|exclude|rule out|guide))\b", re.I)


def requested_objects(text):
    sentence = last_sentence(text)
    if re.match(r"\s*(?:if|unless|once|after|consider)\b", sentence, re.I) or NOT_NEW.search(sentence):
        return ""
    match = COMMIT.search(sentence)
    if match is None or CONDITIONAL.search(sentence[:match.start()]):
        return ""
    objects = EXPLANATION.sub(" ", sentence[match.end():])
    if CONDITIONAL.search(objects) or re.search(r"\b(?:rather than|instead of|avoid|without ordering)\b", objects, re.I):
        return ""
    return LATER.split(objects, maxsplit=1)[0]


def restore_requests(selected, eligible, mentioned, p, cuts, minimum):
    qualified = mentioned & eligible & (p >= cuts*minimum)
    return selected | (~selected.any(1)[:, None] & qualified)


def features(p, seen, texts, actions, terms):
    tests = np.array([not a.startswith(PE) for a in actions])
    last = [last_sentence(s) for s in texts]
    planned = terms.transform([passages(s)[0] for s in texts]).numpy()[:, :, 0].astype(bool)
    final = terms.transform(last).numpy()[:, :, 0].astype(bool)
    named = planned | final
    present = np.array([bool(WORDS.search(s.lower())) for s in texts])
    eligible = ~seen & present[:, None]
    dense = []
    for cols in (tests, ~tests):
        live = eligible[:, cols]
        prob = p[:, cols]
        scores = np.where(live, prob, 0)
        top = np.sort(scores, axis=1)[:, -2:]
        dense.extend((top[:, 1], top[:, 0], scores.sum(1).clip(0, 8) / 8,
                      np.where(final[:, cols], scores, 0).max(1),
                      np.where(planned[:, cols], scores, 0).max(1),
                      np.where(seen[:, cols], prob, 0).max(1),
                      (named[:, cols] & live).sum(1).clip(0, 8) / 8,
                      (named[:, cols] & seen[:, cols]).sum(1).clip(0, 8) / 8))
    language = .65 * encode(last, "decision", "cpu") + .35 * encode(texts, "decision", "cpu")
    return np.column_stack((*dense, language.numpy())).astype(np.float32), named, eligible


def skip_probability(x, gate):
    z = torch.from_numpy(x) @ gate["weights"] + gate["intercept"]
    affine = gate["affine"]
    return (z * affine["slope"] + affine["intercept"]).sigmoid().numpy()


def medical_options(p, eligible, named, cuts, relative):
    regular = (p >= cuts) & eligible
    rank = np.where(eligible, p / cuts, -1.)
    best = rank.max(1)
    top = rank.argmax(1)
    # Restore additional explicitly named candidates near the highest scoring option.
    # The binary opening decision can rescue an intended test below the usual item cutoff.
    rescue = eligible & named & (rank >= relative * best[:, None]) & (rank >= .12)
    rescue[np.arange(len(rank)), top] = eligible.any(1)
    return regular, rescue


def decide(regular, rescue, p_skip, setting):
    empty = ~regular.any(1)
    opened = p_skip < setting["skip_threshold"]
    if setting["mode"] == "rescue_only":
        opened |= ~empty
    return opened[:, None] & np.where(empty[:, None], rescue, regular)


def online_selection(scorer, row, scores, seen, cuts, gate):
    text = scorer.encoder.clinical.clean.reasoning(row["reasoning"]).strip()
    x, named, eligible = features(scores, seen, [text], scorer.cfg["actions"], scorer.encoder.terms)
    p_skip = skip_probability(x, gate)
    setting = gate["setting"]
    regular, rescue = medical_options(scores, eligible, named, cuts, setting["relative"])
    selected = regular if setting["mode"] == "names_only" else decide(regular, rescue, p_skip, setting)
    if "request_floor" in setting:
        mentioned = scorer.encoder.terms.transform([requested_objects(text)]).numpy()[:, :, 0].astype(bool)
        selected = restore_requests(selected, eligible, mentioned, scores, cuts, setting["request_floor"])
    return selected[0], float(p_skip[0])
