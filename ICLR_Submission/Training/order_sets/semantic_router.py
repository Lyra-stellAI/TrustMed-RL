"""Small probabilistic semantic bottleneck on the frozen-menu, six-view order selector."""
import re
from functools import lru_cache

import numpy as np
import torch
from torch import nn

from context_inputs import state_events
from rlcd_model import COMMON_DIM, VIEW_DIM, EvidenceEncoder, RLCDOrderAgent, marginal
from rlcd_refinement import MediumSelector, add_rules, calibrated, readout, to_margin
from rsi_learning import PhraseIndex
from semantic_states import visible_state
from tool_catalog import PE, simulator_action, tool_calls
from tool_selector import WORDS, feature_hash, signed_bag


GLOBAL_TASKS = ("etiology", "exclude_differential", "laboratory", "imaging", "pathology",
                "progression", "sufficient_evidence", "time_sensitive")
TOOL_TASKS = ("explicit_plan", "discussed_or_excluded", "conditional", "resolves_uncertainty",
              "sufficient_prior_results", "informative_repeat")
TEXT_BINS, WINDOW_BINS = 256, 48
CLAUSES = re.compile(r"[.!?;\n]+|\b(?:but|however|instead)\b", re.I)
CUES = tuple(re.compile(pattern, re.I) for pattern in (
    r"\b(?:order|obtain|perform|request|arrange|indicated|proceed|need)\b",
    r"\b(?:avoid|defer|unlikely|unnecessary|without|no need|not indicated|not needed|will not)\b",
    r"\b(?:if|unless|depending|consider|contingent|may|might)\b",
    r"\b(?:already|previously|completed|performed|showed|revealed|prior)\b",
    r"\b(?:repeat|reassess|serial|follow.up|interval|again|worsen\w*)\b"))
LOCAL_DIM = WINDOW_BINS + len(CUES) + 3  # current mention, prior accepted, prior result mention
GLOBAL_DIM = 3 * TEXT_BINS + 2


@lru_cache(maxsize=8192)
def text_vector(text):
    bag = signed_bag(WORDS.findall(text.lower())[-256:]).reshape(-1, TEXT_BINS).sum(axis=0)
    return (bag / max(1., np.linalg.norm(bag))).astype(np.float32)


def mention_features(text, terms):
    """Pool clause-local, directional context around each longest matching catalog alias."""
    out = np.zeros((terms.n, LOCAL_DIM), dtype=np.float32)
    for clause in CLAUSES.split(text.lower()):
        words = WORDS.findall(clause)
        for start, word in enumerate(words):
            node = terms.trie.get(word)
            end, columns = start, ()
            stop = start + 1
            while node is not None:
                if "" in node:
                    end, columns = stop, node[""]
                if stop == len(words):
                    break
                node = node.get(words[stop])
                stop += 1
            if not columns:
                continue
            cols = list(columns)
            left, right = words[max(0, start-8):start], words[end:end+8]
            window = " ".join([*left, "test", *right])
            out[cols, -3] = 1.
            for i, cue in enumerate(CUES):
                if cue.search(window):
                    out[cols, WINDOW_BINS+i] = 1.
            for side, tokens in (("L", left), ("R", right)):
                phrases = tokens + [a+" "+b for a, b in zip(tokens, tokens[1:])]
                for phrase in phrases:
                    bucket = feature_hash(side + phrase)
                    out[cols, bucket % WINDOW_BINS] += 1. if bucket < 2048 else -1.
    bag = out[:, :WINDOW_BINS]
    bag /= np.maximum(1., np.linalg.norm(bag, axis=1, keepdims=True))
    return out


class SemanticEvidenceEncoder(EvidenceEncoder):
    def semantic_inputs(self, rows):
        global_text, local = [], []
        index = {a: j for j, a in enumerate(self.actions)}
        for row in rows:
            current, prior = state_events(row, self.clinical.clean)
            history, workup = ("\n".join(s for k, s in prior if k == kind) for kind in (0, 1))
            seen = {a for e in row["prior_orders"] for a in e["actions"]}
            v = mention_features(current, self.terms)
            for action in seen:
                v[index[action], -2] = 1.
            if workup:
                v[:, -1] = self.terms.transform([workup])[0, :, 0].numpy()
            global_text.append(np.concatenate([*(text_vector(s) for s in (current, history, workup)),
                                               [min(1., (row["turn"] or 0)/32), len(seen)/len(index)]]))
            local.append(v)
        return {"semantic_text": torch.from_numpy(np.asarray(global_text, dtype=np.float16)),
                "semantic_local": torch.from_numpy(np.asarray(local, dtype=np.float16))}

    def batch(self, rows, raw=None):
        states = [visible_state(r, self.clinical.clean) for r in rows]
        return {**super().batch(states, raw), **self.semantic_inputs(states)}


class SemanticSelector(nn.Module):
    def __init__(self, n_actions, *, mention_scope=False):
        super().__init__()
        self.base = MediumSelector(n_actions)
        self.text = nn.Sequential(nn.Linear(GLOBAL_DIM, 32), nn.Tanh())
        self.global_head = nn.Linear(32, len(GLOBAL_TASKS))
        self.tool_id = nn.Parameter(torch.empty(n_actions, 8))
        nn.init.normal_(self.tool_id, std=.05)
        self.tool_head = nn.Sequential(nn.Linear(32+8+LOCAL_DIM+COMMON_DIM, 32), nn.Tanh(),
                                       nn.Linear(32, len(TOOL_TASKS)))
        width = COMMON_DIM + len(GLOBAL_TASKS) + len(TOOL_TASKS)
        self.intent_delta = readout((width, 24, 1))
        self.clinical = nn.Sequential(nn.Linear(width, 24), nn.Tanh(), nn.Linear(24, 1))
        self.clinical_view = nn.Linear(VIEW_DIM, 1, bias=False)
        self.scope = None
        if mention_scope:
            self.enable_scope()

    def enable_scope(self):
        self.scope = readout((LOCAL_DIM, 24, 3)).to(self.tool_id.device)

    def forward(self, batch):
        base_logits, log_pi = self.base(batch)
        common = batch["common"].float()
        state = self.text(batch["semantic_text"].float())
        global_logits = self.global_head(state)
        n, j = common.shape[:2]
        local = batch["semantic_local"].float()
        features = torch.cat((common, local, state[:, None].expand(-1, j, -1),
                              self.tool_id.expand(n, -1, -1)), dim=-1)
        tool_logits = self.tool_head(features)
        if self.scope is not None:
            # Re-estimate explicit, discussed and conditional intent only for a named tool.
            offset = self.scope(local) * local[..., -3:-2]
            tool_logits = torch.cat((tool_logits[..., :3] + offset, tool_logits[..., 3:]), dim=-1)
            base_logits = base_logits + offset[..., 0][:, None]
        x = torch.cat((common, global_logits.sigmoid()[:, None].expand(-1, j, -1), tool_logits.sigmoid()), -1)
        intent = base_logits + self.intent_delta(x).squeeze(-1)[:, None]
        clinical = self.clinical(x).squeeze(-1)[:, None] + self.clinical_view(batch["view"].float()).squeeze(-1)
        return {"intent": intent, "clinical": clinical, "global": global_logits, "tools": tool_logits,
                "log_policy": log_pi}


def intent_probability(raw, texts, cfg):
    margin = to_margin(raw)
    rules = cfg["rules"]
    if rules:
        hits = PhraseIndex(texts, {r["term"] for r in rules})
        margin = add_rules(margin, hits, rules, cfg["actions"])
    return calibrated(margin, cfg["affine"])


class SemanticOrderAgent(RLCDOrderAgent):
    def __init__(self, ck, device):
        self.cfg = ck["config"]
        self.catalog = self.cfg["tools"]
        self.device = device
        self.encoder = SemanticEvidenceEncoder(ck["parent"], device)
        self.net = SemanticSelector(len(self.catalog), mention_scope=self.cfg.get("mention_scope", False)).to(device).eval()
        self.net.load_state_dict(ck["state_dict"])
        self.ledger_mapper = None
        if "native_ledger_aliases" in self.cfg:
            from legacy42_ledger import NativeLedger
            self.ledger_mapper = NativeLedger(self.cfg["actions"], self.cfg["native_ledger_aliases"])
        self.reference = self.mention = None
        self.action_encoder = None
        if self.cfg.get("doctor_action_head"):
            from doctor_action_model import ActionFeatures
            self.action_encoder = ActionFeatures.for_readout(self.cfg)
        if "mention_weight" in self.cfg:
            from semantic_mention import MentionReadout
            self.reference = MediumSelector(len(self.catalog)).to(device).eval()
            self.reference.load_state_dict(ck["intent_reference"])
            self.mention = MentionReadout(len(self.catalog)).to(device).eval()
            self.mention.load_state_dict(ck["mention_state"])

    def intent_views(self, batch, values, texts):
        if self.reference is None:
            z, lp = values["intent"], values["log_policy"]
            return marginal(z, lp), z, lp
        from semantic_mention import adjust, components
        ref, ix, col, delta, z, lp = components(self.reference, self.mention, batch, values, texts, self.encoder.terms)
        return adjust(ref, ix, col, delta, self.cfg["mention_weight"]), z, lp

    @torch.inference_mode()
    def raw_intent_scores(self, features, texts):
        scores = []
        for i in range(0, len(texts), 128):
            batch = {k: v[i:i+128].to(self.device) for k,v in features.items() if k != "parent"}
            raw, _, _ = self.intent_views(batch, self.net(batch), texts[i:i+128])
            scores.append(raw.cpu())
        return torch.cat(scores)

    def _intent_probabilities(self, raw, texts, rows):
        p = intent_probability(raw, texts, self.cfg)
        if self.action_encoder is not None:
            p = self.action_encoder.condition(rows, p, self.cfg["doctor_action_head"])
        for i, text in enumerate(texts):
            if not WORDS.search(text.lower()):
                p[i].zero_()
        return p

    @torch.inference_mode()
    def batch_intent(self, rows):
        texts = [self.encoder.clinical.clean.reasoning(r["reasoning"]) for r in rows]
        raw = self.raw_intent_scores(self.encoder.batch(rows), texts)
        return self._intent_probabilities(raw, texts, rows)

    @torch.inference_mode()
    def estimates(self, row):
        row = {"reasoning": row} if isinstance(row, str) else row
        if not isinstance(row.get("reasoning"), str) or not row["reasoning"].strip():
            raise ValueError("Supply the current doctor's reasoning")
        if "prior_orders" not in row and "prior_turns" in row:
            from skip_order_model import serving_state
            row, _ = serving_state(row, self.catalog, self.ledger_mapper)
        text = self.encoder.clinical.clean.reasoning(row["reasoning"])
        if not WORDS.search(text.lower()):
            return torch.zeros(len(self.catalog)), {
                "clinical_probabilities": dict.fromkeys(self.cfg["actions"]),
                "clinical_calibration": self.cfg["clinical_calibration"],
            }
        batch = {k: v.to(self.device) for k, v in self.encoder.batch([row]).items() if k != "parent"}
        values = self.net(batch)
        raw, z, lp = self.intent_views(batch, values, [text])
        view_mean = marginal(z, lp)
        disagreement = (lp.exp()[:, :, None] * (z.sigmoid() - view_mean[:, None]).square()).sum(1)
        p = self._intent_probabilities(raw, [text], [row])[0]
        clinical = marginal(values["clinical"], values["log_policy"])[0].cpu()
        clinical = calibrated(to_margin(clinical), self.cfg["clinical_affine"])
        support = self.cfg["clinical_support"]
        return p, {"clinical_probabilities": {a: float(clinical[i]) if support[i] else None for i, a in enumerate(self.cfg["actions"])},
                   "clinical_calibration": self.cfg["clinical_calibration"],
                   "semantic_global": dict(zip(GLOBAL_TASKS, values["global"][0].sigmoid().tolist())),
                   "semantic_tools": {a: dict(zip(TOOL_TASKS, v)) for a, v in zip(self.cfg["actions"], values["tools"][0].sigmoid().tolist())},
                   "raw_intent_view_variance": dict(zip(self.cfg["actions"], disagreement[0].tolist())),
                   "view_weights": lp[0].exp().tolist(),
                   "clinical_view_weights": values["log_policy"][0].exp().tolist()}

    def probabilities(self, row, catalog=None):
        p, _ = self.estimates(row)
        if catalog is None:
            return p
        index = {a: i for i, a in enumerate(self.cfg["actions"])}
        return p[[index[t["action"]] for t in catalog]]

    def choose(self, row, max_items=None):
        p, details = self.estimates(row)
        actions = self.cfg["actions"]
        exam_cut = self.cfg["threshold"]
        test_cut = self.cfg.get("test_threshold", exam_cut)
        selected = [a for a, v in zip(actions, p) if v >= (exam_cut if a.startswith(PE) else test_cut)]
        caps = self.cfg.get("call_caps") if max_items is None else max_items
        calls = tool_calls(selected, self.catalog, caps)
        return {"test_categories": [a for a in selected if not a.startswith(PE)],
                "physical_examinations": [a[len(PE):] for a in selected if a.startswith(PE)],
                "tool_calls": calls, "simulator_actions": [simulator_action(c) for c in calls],
                "order_probabilities": dict(zip(actions, p.tolist())),
                "clinical_probabilities": details["clinical_probabilities"],
                "clinical_calibration": self.cfg["clinical_calibration"]}
