"""A wider evidence-conditioned RLCD head and a sparse log-odds correction for either size."""
import numpy as np
import torch
from torch import nn

from rlcd_model import (COMMON_DIM, ROUTER_DIM, VIEW_DIM, VIEWS, CalibratedSelector,
                        EvidenceEncoder, RLCDOrderAgent, affine, marginal)
from rsi_learning import PhraseIndex
from tool_selector import WORDS


def readout(widths):
    layers = []
    for a, b in zip(widths[:-2], widths[1:-1]):
        layers.extend((nn.Linear(a, b), nn.Tanh()))
    last = nn.Linear(widths[-2], widths[-1])
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class MediumSelector(CalibratedSelector):
    """Use the same inputs and RL objective, adding tool-specific and cross-tool interactions."""
    def __init__(self, n_actions):
        super().__init__(n_actions)
        self.common = readout((COMMON_DIM, 64, 32, 1))
        self.interaction = readout((VIEW_DIM + 2, 32, 16, 1))
        self.actor = readout((ROUTER_DIM + len(VIEWS), 48, 24, 1))
        self.action_context = nn.Parameter(torch.zeros(n_actions, COMMON_DIM))
        self.action_view = nn.Parameter(torch.zeros(n_actions, VIEW_DIM))
        self.coorders = readout((n_actions, 16, n_actions))

    def forward(self, batch):
        logits, policy = super().forward(batch)
        x = batch["common"].float()
        v = batch["view"].float()
        # Predict co-orders from all parent scores available before the decision.
        other_tools = self.coorders((2.6 * x[:, :, 0] - 2.).sigmoid())
        context = (self.action_context * x).sum(-1) + other_tools
        return logits + context[:, None, :] + (self.action_view * v).sum(-1), policy


def selector(size, n_actions):
    return {"small": CalibratedSelector, "medium": MediumSelector}[size](n_actions)


def add_rules(margin, index, rules, actions):
    out = np.array(margin, dtype=np.float32, copy=True)
    columns = {a: j for j, a in enumerate(actions)}
    for rule in rules:
        ids = index.posts.get(rule["term"])
        if ids is not None:
            out[ids, columns[rule["action"]]] += rule["weight"]
    return out


def calibrated(margin, params):
    return (torch.as_tensor(margin) * params["slope"] + params["intercept"]).sigmoid().clamp(1e-7, 1-1e-7)


def to_margin(p):
    return torch.logit(p.float().clamp(1e-7, 1-1e-7)).cpu().numpy()


class RefinedOrderAgent(RLCDOrderAgent):
    def __init__(self, ck, device):
        self.cfg = ck["config"]
        self.catalog = self.cfg["tools"]
        self.device = device
        self.encoder = EvidenceEncoder(ck["parent"], device)
        self.net = selector(self.cfg["size"], len(self.catalog)).to(device).eval()
        self.net.load_state_dict(ck["state_dict"])
        self.vocabulary = {r["term"] for r in self.cfg["rules"]}

    @torch.inference_mode()
    def probabilities(self, row, catalog=None):
        row = row if isinstance(row, dict) else {"reasoning": row}
        if not isinstance(row.get("reasoning"), str) or not row["reasoning"].strip():
            raise ValueError("Supply the current reasoning as a nonempty string")
        if "precision_rsi" in self.cfg:
            from precision_rsi_model import probabilities
            p = probabilities(self, [row])[0]
            if catalog is not None:
                columns = {a: i for i, a in enumerate(self.cfg["actions"])}
                p = p[[columns[t["action"]] for t in catalog]]
            return p
        text = self.encoder.clinical.clean.reasoning(row["reasoning"]).strip()
        actions = self.cfg["actions"]
        if WORDS.search(text.lower()):
            batch = {k: v.to(self.device) for k, v in self.encoder.batch([row]).items() if k != "parent"}
            z, lp = self.net(batch)
            margin = to_margin(marginal(z, lp))
            if self.vocabulary:
                margin = add_rules(margin, PhraseIndex([text], self.vocabulary), self.cfg["rules"], actions)
            p = calibrated(margin, self.cfg["affine"])[0]
        else:
            p = torch.zeros(len(actions))
        if catalog is not None:
            columns = {a: i for i, a in enumerate(actions)}
            p = p[[columns[t["action"]] for t in catalog]]
        return p
