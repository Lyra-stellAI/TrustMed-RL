"""Score eligible medical tools using the doctor's proposal before the environment acts."""
import re

import numpy as np
import torch

from explicit_skip import decide, features, medical_options, skip_probability
from tool_catalog import PE
from tool_selector import CatalogTerms


CAP = 3
VERBS = ("order_tests", "physical_examination", "consult_specialist", "search", "final_diagnosis", "ask", "abstention", "other")
MEDICAL = VERBS[:2]
ALIASES = {"order": "order_tests", "order_test": "order_tests", "tests": "order_tests", "labs": "order_tests",
           "exam": "physical_examination", "physical_exam": "physical_examination", "examination": "physical_examination",
           "consult": "consult_specialist", "refer": "consult_specialist", "diagnosis": "final_diagnosis",
           "abstain": "abstention"}
HEADER = re.compile(r"^([\w -]+?)\s*(?::|\s+[—–-]\s+)\s*(.*)$", re.S)
ITEM_BREAK = re.compile(r"[,;|\n]")


def parse_proposal(body):
    if not body or not body.strip():
        return "", ""
    match = HEADER.fullmatch(body.strip())
    head, payload = (match[1], match[2]) if match else (body.strip(), "")
    head = re.sub(r"[\s-]+", "_", head.strip().lower())
    name = ALIASES.get(head, head)
    return (name if name in VERBS else "other"), payload.strip()


def limit_orders(selected, scores, cap=CAP):
    out = selected.copy()
    over = np.flatnonzero(selected.sum(1) > cap)
    if len(over):
        rank = np.argsort(-np.where(selected[over], scores[over], -np.inf), axis=1, kind="stable")
        out[over] = False
        out[over[:, None], rank[:, :cap]] = True
    return out


class ActionFeatures:
    def __init__(self, menu, legacy):
        self.actions = [s["action"] for s in menu]
        self.tests = np.array([not a.startswith(PE) for a in self.actions])
        indices = {a: i for i, a in enumerate(self.actions)}
        self.native = {a.casefold(): i for a, i in indices.items()}
        self.cross = {k: [indices[a] for a in v] for k, v in legacy.items()}
        self.terms = CatalogTerms(menu, True)

    @classmethod
    def for_readout(cls, cfg):
        head = cfg.get("doctor_action_head")
        if not head:
            return None
        if (head["test_cut"], head["exam_cut"]) != (cfg["test_threshold"], cfg["threshold"]):
            raise ValueError("Mismatched doctor-action and checkpoint thresholds")
        return cls(cfg["tools"], head["legacy_crosswalk"])

    def condition(self, rows, base, head):
        """Adjust intent for the requested family from the doctor's pre-execution proposal."""
        by_menu = {}
        for i, row in enumerate(rows):
            if parse_proposal(row.get("doctor_action"))[0] in MEDICAL:
                by_menu.setdefault(row.get("doctor_action_menu", "native"), []).append(i)
        if not by_menu:
            return base
        result = base.clone()
        for menu, ix in by_menu.items():
            verbs, signals = self.encode([rows[i]["doctor_action"] for i in ix], menu)
            prior = base[ix].detach().cpu().numpy()
            offset, inputs = design(prior, verbs, signals, head["mode"])
            fitted = posterior(logits(offset, inputs, head), head, self.tests)
            requested_family = np.where(verbs[:, None] == "order_tests", self.tests, ~self.tests)
            result[ix] = torch.from_numpy(np.where(requested_family, fitted, prior)).to(result)
        return result

    def encode(self, bodies, menu_kind, *, include_items=True):
        if menu_kind not in ("native", "legacy"):
            raise ValueError("doctor_action_menu must be native or legacy")
        n, c = len(bodies), len(self.actions)
        parsed = [parse_proposal(b) for b in bodies]
        verbs = np.array([v for v, _ in parsed])
        if not include_items:
            return verbs, None
        signals = np.zeros((n, c, 5), dtype=np.float32)
        signals[:, :, 3] = self.terms.transform([s for _, s in parsed]).numpy()[:, :, 0]
        for i, (verb, payload) in enumerate(parsed):
            if verb not in MEDICAL:
                continue
            names = [s.strip(" \t\r[]'\"") for s in ITEM_BREAK.split(payload) if s.strip()]
            signals[i, :, 4] = min(8, len(names)) / 4.
            for name in names:
                key = name.casefold()
                if verb == "physical_examination":
                    key = PE.casefold() + key.rsplit("/", 1)[-1]
                direct = self.native.get(key)
                if menu_kind == "legacy" and key in self.cross:
                    options = self.cross[key]
                elif direct is not None:
                    options = [direct]
                else:
                    options = self.cross.get(key, [])
                if options:
                    signals[i, options, 0 if len(options) == 1 else 1] = 1
                    signals[i, options, 2] = np.maximum(signals[i, options, 2], 1. / len(options))
        return verbs, signals


def logit(p):
    p = np.clip(p, 1e-7, 1.-1e-7)
    return np.log(p) - np.log1p(-p)


def design(base, verbs, signals, mode):
    has_context = mode != "action_only"
    offset = logit(base) if has_context else np.full(base.shape, -4., dtype=np.float32)
    parts = [np.ones_like(base), offset / 4.] if has_context else [np.ones_like(base)]
    if mode != "no_action":
        for v in VERBS:
            parts.append(np.broadcast_to((verbs == v)[:, None], base.shape))
    if mode in ("full", "action_only"):
        parts.extend(signals[:, :, j] for j in range(signals.shape[2]))
    return offset, np.stack(parts, axis=-1).astype(np.float32, copy=False)


def logits(offset, x, head):
    return offset + np.einsum("ncf,cf->nc", x, np.asarray(head["coefs"], dtype=np.float32), optimize=False)


def posterior(z, head, tests):
    slope = np.where(tests, head["test_affine"]["slope"], head["exam_affine"]["slope"])
    bias = np.where(tests, head["test_affine"]["intercept"], head["exam_affine"]["intercept"])
    return (1 / (1 + np.exp(-np.clip(z * slope + bias, -30., 30.)))).astype(np.float32)


def selection(q, cuts, context, head):
    eligible, named, p_skip, gate_setting, old, old_scores, available, unblocked = context
    if head["mode"] == "action_only":
        selected = (q >= cuts) & unblocked & available[:, None]
    else:
        regular, rescue = medical_options(q, eligible, named, cuts, gate_setting["relative"])
        selected = decide(regular, rescue, p_skip, gate_setting)
        use_old = ~available
        if head.get("only_if_empty"):
            use_old |= old.any(1)
        selected = np.where(use_old[:, None], old, selected)
        q = np.where(use_old[:, None], old_scores, q)
    return limit_orders(selected, q), q


def context_for(base, seen, texts, encoder, cuts, gate, available):
    x, named, eligible = features(base, seen, texts, encoder.actions, encoder.terms)
    p_skip = skip_probability(x, gate)
    setting = gate["setting"]
    regular, rescue = medical_options(base, eligible, named, cuts, setting["relative"])
    original = decide(regular, rescue, p_skip, setting)
    return eligible, named, p_skip, setting, original, base, available, ~seen


def action_skip_features(base, seen, texts, encoder, verbs, signals):
    clinical, named, eligible = features(base, seen, texts, encoder.actions, encoder.terms)
    extra = [verbs == v for v in VERBS]
    extra.append(verbs == "")
    if signals is None:
        return np.column_stack((clinical, *extra)).astype(np.float32, copy=False), named, eligible
    called = np.isin(verbs, MEDICAL)[:, None]
    unique = signals[:, :, 0].astype(bool) & called
    broad = signals[:, :, 1].astype(bool) & called
    mentioned = signals[:, :, 3].astype(bool) & called
    proposed = unique | broad | mentioned
    for cols in (encoder.tests, ~encoder.tests):
        live = eligible[:, cols]
        candidates = proposed[:, cols]
        for matches in (unique[:, cols] & live, broad[:, cols] & live, mentioned[:, cols] & live,
                        candidates & seen[:, cols], candidates & live & named[:, cols]):
            extra.append(np.minimum(matches.sum(1), 8) / 8.)
        extra.extend((np.where(live & candidates, base[:, cols], 0).max(1),
                      np.where(live & ~candidates, base[:, cols], 0).max(1)))
    extra.append(signals[:, 0, 4])
    return np.column_stack((clinical, *extra)).astype(np.float32, copy=False), named | unique, eligible


def explicit_orders(q, cuts, eligible, named, p_skip, setting):
    regular, rescue = medical_options(q, eligible, named, cuts, setting["relative"])
    return limit_orders(decide(regular, rescue, p_skip, setting), q)


def online_choice(scorer, row, base, blocked, old_cuts, encoder, head):
    text = scorer.encoder.clinical.clean.reasoning(row["reasoning"]).strip()
    verbs, signals = encoder.encode([row.get("doctor_action")], row.get("doctor_action_menu", "native"),
                                    include_items=head["mode"] != "verb")
    offset, x = design(base, verbs, signals, head["mode"])
    q = posterior(logits(offset, x, head), head, encoder.tests)
    cuts = np.where(encoder.tests, head["test_cut"], head["exam_cut"]).astype(np.float32)
    gate = scorer.cfg["explicit_skip"]
    if gate.get("uses_doctor_action"):
        gate_x, named, eligible = action_skip_features(base, blocked, [text], encoder, verbs, signals)
        p_skip = skip_probability(gate_x, gate)
        scores = np.where((verbs != "")[:, None], q, base)
        if head.get("joint_rsi_rules"):
            from action_skip_rules import corrected_scores
            scores, p_skip = corrected_scores(scores, p_skip, [text], verbs, signals, eligible,
                                              encoder.actions, head["joint_rsi_rules"])
        selected = explicit_orders(scores, cuts, eligible, named, p_skip, gate["setting"])
        return selected[0], np.where(blocked[0], 0., scores[0]), float(p_skip[0])
    context = context_for(base, blocked, [text], encoder, old_cuts, gate, verbs != "")
    selected, score = selection(q, cuts, context, head)
    return selected[0], np.where(blocked[0], 0., score[0]), float(context[2][0])
