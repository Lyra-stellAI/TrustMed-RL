"""Small probability router shared by MIMIC chart-day pretraining and TrustMed turns."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_inputs import state_events
from decision_context import ClinicalHash, combine, event_vector
from rlcd_model import VIEWS, evidence_views
from semantic_states import visible_state
from tool_catalog import PE, simulator_action, tool_calls
from tool_selector import CatalogTerms, PairHead


CONTEXT_WEIGHT = .65


class DecisionModel(nn.Module):
    def __init__(self, categories):
        super().__init__()
        self.pair = PairHead(2048)
        self.bias = nn.Parameter(torch.zeros(categories))
        self.turn_bias = nn.Parameter(torch.zeros(categories))
        self.seen_weight = nn.Parameter(torch.zeros(categories))
        self.view_gain = nn.Parameter(torch.full((len(VIEWS),), .2))
        self.actor = nn.Sequential(nn.Linear(len(VIEWS)+4, 24), nn.Tanh(), nn.Linear(24, 1))
        self.register_buffer("view_ids", torch.eye(len(VIEWS)), persistent=False)

    def routing(self, batch, actor=None):
        ev, seen = batch["evidence"].float(), batch["ledger"].float()
        n, views, _ = ev.shape
        shared = torch.stack((batch["turn"], seen.mean(1)), -1)[:, None].expand(-1, views, -1)
        stats = torch.cat((ev.amax(-1, keepdim=True), ev.mean(-1, keepdim=True), shared,
                           self.view_ids.expand(n, -1, -1)), dim=-1)
        scores = (self.actor if actor is None else actor)(stats).squeeze(-1)
        return scores.masked_fill(~batch["valid"], -1e9).log_softmax(1)

    def forward(self, batch, tools):
        z = self.pair(batch["x"], tools, batch["matches"]) + self.bias
        z = z + batch["turn"][:, None]*self.turn_bias + batch["ledger"].float()*self.seen_weight
        z_view = z[:, None] + self.view_gain[None, :, None]*batch["evidence"].float()
        return z_view, self.routing(batch)


def scaled_turn(t):
    return t.float().clamp(1, 64).log() / math.log(64.)


def probabilities(z, log_pi):
    return (z.sigmoid()*log_pi.exp()[:, :, None]).sum(1)


def loss_per_view(z, y, known):
    target = y[:, None].expand_as(z)
    loss = F.binary_cross_entropy_with_logits(z, target, reduction="none") + .5*(z.sigmoid()-target).square()
    return (known[:, None]*loss).sum(2)/known.sum(1, keepdim=True).clamp_min(1)


class NativeEncoder:
    def __init__(self, catalog, legacy=None):
        self.actions = [a["action"] for a in catalog]
        self.index = {a: j for j, a in enumerate(self.actions)}
        self.terms = CatalogTerms(catalog, True)
        self.clinical = ClinicalHash(self.actions, legacy)

    def batch(self, rows):
        rows = [visible_state(row, self.clinical.clean) for row in rows]
        parts, texts = self.clinical.transform(rows)
        ledger = torch.zeros(len(rows), len(self.actions), dtype=torch.bool)
        descriptions, allowed = [], []
        for i, row in enumerate(rows):
            _, earlier = state_events(row, self.clinical.clean)
            fields, valid = evidence_views(texts[i], earlier)
            descriptions.append(fields)
            allowed.append(valid)
            for item in row["prior_orders"]:
                for a in item["actions"]:
                    if a in self.index:
                        ledger[i, self.index[a]] = True
        evidence = torch.stack([self.terms.transform(col)[:, :, 0] for col in zip(*descriptions)], 1)
        return {"x": combine(parts, CONTEXT_WEIGHT, CONTEXT_WEIGHT), "matches": self.terms.transform(texts),
                "evidence": evidence, "valid": torch.tensor(allowed), "ledger": ledger,
                "turn": scaled_turn(torch.tensor([r["turn"] or 1 for r in rows]))}


class MimicEncoder:
    """Hashed chart evidence from prior dates only. Reasoning is missing in the release."""
    def __init__(self, actions, scopes, device):
        self.actions = actions
        self.device = device
        self.indices = torch.arange(len(actions), device=device)
        self.scopes = torch.tensor(scopes, dtype=torch.bool, device=device)
        ages = ("under 18", "18 to 34", "35 to 49", "50 to 64", "65 to 79", "80 or above")
        history = [f"{sex} patient, age {age}." for age in ages for sex in ("Male", "Female")]
        def vectors(kind, texts):
            return torch.from_numpy(np.stack([event_vector(kind, t) for t in texts])).to(device)
        self.demographics = vectors(0, history)
        categories = [a.split("/", 1)[-1] for a in actions]
        self.posted = vectors(1, [f"{c} documented in the chart." for c in categories])
        self.abnormal = vectors(1, [f"{c} flagged abnormal." for c in categories])

    def unpack(self, packed):
        return ((packed[:, self.indices//64] >> (self.indices % 64)) & 1).bool()

    def batch(self, arrays, idx):
        posted, flags, ledger, y = (self.unpack(arrays[k][idx]) for k in ("posted", "flags", "ledger", "target"))
        valid = torch.zeros((len(idx), len(VIEWS)), dtype=torch.bool, device=self.device)
        valid[:, 0] = valid[:, 5] = True
        valid[:, 4] = posted.any(1)
        h = self.demographics[arrays["demo"][idx].long()]
        w = F.normalize(posted.float() @ self.posted + flags.float() @ self.abnormal, dim=1)
        evidence = torch.zeros((len(idx), len(VIEWS), len(self.actions)), device=self.device, dtype=torch.uint8)
        evidence[:, 4] = posted
        features = {"x": CONTEXT_WEIGHT*(h+w), "evidence": evidence, "valid": valid, "ledger": ledger,
                    "turn": scaled_turn(arrays["turn"][idx]), "matches": torch.zeros(1, len(self.actions), 3, device=self.device)}
        return features, y.float(), self.scopes[arrays["scope"][idx].long()] | y


class ChartDecisionPolicy:
    def __init__(self, checkpoint, device="cpu"):
        self.device = torch.device(device)
        ck = checkpoint if isinstance(checkpoint, dict) else torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.cfg = ck["config"]
        self.actions = self.cfg["actions"]
        self.encoder = NativeEncoder(self.cfg["tools"], self.cfg["legacy_arguments"])
        self.tools = ck["tool_vectors"].to(self.device)
        self.net = DecisionModel(len(self.actions)).to(self.device).eval()
        self.net.load_state_dict(ck["state_dict"])
        if self.actions != self.encoder.actions:
            raise ValueError("Checkpoint tool menu and trained action order disagree")
        self.action_head = self.cfg.get("doctor_action_head")
        if self.action_head:
            from doctor_action_model import ActionFeatures
            self.action_encoder = ActionFeatures.for_readout(self.cfg)

    def condition_on_action(self, rows, base):
        """Apply the fitted correction only to the family the physician requested, before the environment acts."""
        if not self.action_head:
            return base
        return self.action_encoder.condition(rows, base, self.action_head)

    @torch.inference_mode()
    def batch_intent(self, rows):
        b = {k:v.to(self.device) for k,v in self.encoder.batch(rows).items()}
        p = probabilities(*self.net(b, self.tools)).cpu()
        return self.condition_on_action(rows, p)

    @torch.inference_mode()
    def predict(self, rows):
        p = self.batch_intent(rows)
        cut = self.cfg.get("threshold")
        cuts = [cut if a.startswith(PE) else self.cfg.get("test_threshold", cut) for a in self.actions]
        selected = None if cut is None else [[a for a, v, c in zip(self.actions, row, cuts) if v >= c] for row in p.tolist()]
        return p, selected

    def probabilities(self, row, catalog=None):
        row = {"reasoning": row} if isinstance(row, str) else row
        p = self.predict([row])[0][0]
        return p if catalog is None else p[[self.encoder.index[a["action"]] for a in catalog]]

    def choose(self, row, max_items=None):
        if self.cfg.get("threshold") is None:
            raise ValueError("Chart-occurrence pretraining checkpoints require native fine-tuning and threshold fitting before tool selection")
        if isinstance(row, str):
            row = {"reasoning": row}
        if "prior_orders" not in row and "prior_turns" in row:
            from skip_order_model import serving_state
            row, _ = serving_state(row, self.cfg["tools"], None)
        p, selected = self.predict([row])
        actions = selected[0]
        calls = tool_calls(actions, self.cfg["tools"], max_items)
        return {"test_categories": [a for a in actions if not a.startswith(PE)],
                "physical_examinations": [a[len(PE):] for a in actions if a.startswith(PE)],
                "tool_calls": calls, "simulator_actions": [simulator_action(c) for c in calls],
                "order_probabilities": dict(zip(self.actions, p[0].tolist()))}
