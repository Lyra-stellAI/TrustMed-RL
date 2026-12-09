"""Multilabel probability readout after a sampled, observable evidence view."""
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from context_inputs import state_events
from decision_context import ClinicalHash, combine
from rsi_learning import PhraseIndex, apply_policy
from rsi_policy import FEATURES, SENTENCE_BREAK, log_odds, pair_features
from tool_catalog import PE, simulator_action, tool_calls
from tool_selector import CatalogTerms, PairHead, WORDS, encode


VIEWS = ("direct", "full_reasoning", "last_sentence", "preceding_sentences", "latest_result", "latest_history")
COMMON_DIM, VIEW_DIM, ROUTER_DIM = len(FEATURES)+2, 5, 8


def evidence_views(text, events):
    sentences = [s.strip() for s in SENTENCE_BREAK.split(text.rstrip()) if s.strip()]
    prior = {kind: [s for k,s in events if k == kind] for kind in (0,1)}
    fields = ["", text, sentences[-1] if sentences else "", " ".join(sentences[-4:-1]),
              prior[1][-1] if prior[1] else "", prior[0][-1] if prior[0] else ""]
    seen, valid = set(), [True]
    for s in fields[1:]:
        key = " ".join(WORDS.findall(s.lower()))
        valid.append(bool(key) and key not in seen)
        seen.add(key)
    return fields, valid


class EvidenceEncoder:
    def __init__(self, parent, device="cpu"):
        self.cfg = cfg = parent["config"]
        self.menu = cfg["tools"]
        self.actions = cfg["actions"]
        self.clinical = ClinicalHash(self.actions,cfg["legacy_arguments"])
        self.terms = CatalogTerms(self.menu,True)
        self.device = torch.device(device)
        self.base = PairHead(cfg["width"]).to(self.device).eval()
        self.base.load_state_dict(parent["state_dict"])
        self.tool_text_vectors = parent["tool_vectors"].cpu()
        self.tools = self.tool_text_vectors.to(self.device)
        self.rule_terms = {r["term"] for r in cfg["rsi_policy"]["rules"]}

    @torch.inference_mode()
    def batch(self, rows, raw=None):
        if raw is None:
            parts, texts = self.clinical.transform(rows)
            w = self.cfg["context_weight"]
            q = combine(parts,w,w).to(self.device)
            raw = self.base(q,self.tools,self.terms.transform(texts).to(self.device)).cpu().numpy()
        base = raw - log_odds(self.cfg["rsi_origin_threshold"])
        common, texts = pair_features(rows,base,self.menu,self.clinical.clean,self.terms)
        index = PhraseIndex(texts,self.rule_terms)
        parent = apply_policy(base,common,index,self.cfg["rsi_policy"],self.actions)
        gap = parent-parent.max(1,keepdims=True)
        common = np.concatenate((np.clip(parent[:,:,None],-24,16)/4,np.maximum(gap[:,:,None],-18)/6,common),axis=2)
        descriptions, present = [], []
        for row in rows:
            text, earlier = state_events(row,self.clinical.clean)
            fields, valid = evidence_views(text,earlier)
            descriptions.append(fields)
            present.append(valid)
        view_inputs, router_inputs = [], []
        top = np.argmax(parent,axis=1)
        ix = np.arange(len(rows))
        for strings in zip(*descriptions):
            matches = self.terms.transform(strings).numpy()
            sim = (encode(strings,"decision","cpu") @ self.tool_text_vectors.T).numpy()
            hit = matches[:,:,0].astype(np.float32)
            peaked = np.maximum(.1,sim.max(1,keepdims=True))
            view_inputs.append(np.stack((hit, matches[:,:,2], sim*4, sim/peaked,
                                         hit*(np.maximum(gap,-12)/6)),axis=2))
            count = hit.sum(1)
            mx = np.where(hit>0,parent,-12.).max(1)
            lengths = np.asarray([min(1.,math.log1p(len(s.split()))/6.) for s in strings])
            router_inputs.append(np.stack((lengths, np.log1p(count)/3.,sim.max(1),sim[ix,top],hit[ix,top],
                         np.clip(mx,-12,12)/6, np.clip(parent.max(1),-12,12)/6,
                         np.log1p((parent>0).sum(1))/3),axis=1))
        def compact(v):
            return torch.as_tensor(np.ascontiguousarray(v),dtype=torch.float16)
        return {"common":compact(common), "view":compact(np.stack(view_inputs,axis=1)),
                "router":compact(np.stack(router_inputs,axis=1)), "valid":torch.tensor(present,dtype=torch.bool),
                "parent":torch.from_numpy(parent.copy())}


class CalibratedSelector(nn.Module):
    def __init__(self, n_actions):
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(.65)))
        self.offset = nn.Parameter(torch.tensor(-2.))
        self.action_bias = nn.Parameter(torch.zeros(n_actions))
        self.common = nn.Sequential(nn.Linear(COMMON_DIM,24),nn.Tanh(),nn.Linear(24,1))
        self.view_weights = nn.Parameter(torch.zeros(len(VIEWS),VIEW_DIM))
        self.view_bias = nn.Parameter(torch.zeros(len(VIEWS)))
        self.interaction = nn.Sequential(nn.Linear(VIEW_DIM+2,12),nn.Tanh(),nn.Linear(12,1))
        self.actor = nn.Sequential(nn.Linear(ROUTER_DIM+len(VIEWS),24),nn.Tanh(),nn.Linear(24,1))
        nn.init.zeros_(self.common[-1].weight)
        nn.init.zeros_(self.interaction[-1].weight)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.register_buffer("identity",torch.eye(len(VIEWS)),persistent=False)

    def forward(self, batch):
        x, v = batch["common"].float(), batch["view"].float()
        router = torch.cat((batch["router"].float(),self.identity.expand(len(x),-1,-1)),dim=-1)
        log_pi = self.actor(router).squeeze(-1).masked_fill(~batch["valid"],-1e9).log_softmax(1)
        parent = x[:,:,0] * 4
        z = self.log_scale.exp()*parent + self.offset + self.action_bias + self.common(x).squeeze(-1)
        pair = x[:,:,:2].unsqueeze(1).expand(-1,len(VIEWS),-1,-1)
        correction = self.interaction(torch.cat((v,pair),dim=-1)).squeeze(-1)
        correction = correction + (v*self.view_weights[None,:,None,:]).sum(-1) + self.view_bias[None,:,None]
        return z[:,None,:]+correction, log_pi


def marginal(logits, log_pi):
    return (log_pi.exp()[:,:,None]*logits.sigmoid()).sum(1)


def affine(p, slope, intercept):
    return (torch.logit(p.clamp(1e-7,1-1e-7))*slope+intercept).sigmoid().clamp(1e-7,1-1e-7)


class RLCDOrderAgent:
    def __init__(self, ck, device):
        self.cfg = ck["config"]
        self.catalog = self.cfg["tools"]
        self.device = device
        self.encoder = EvidenceEncoder(ck["parent"],device)
        self.net = CalibratedSelector(len(self.catalog)).to(device).eval()
        self.net.load_state_dict(ck["state_dict"])

    @torch.inference_mode()
    def probabilities(self,row,catalog=None):
        row = row if isinstance(row,dict) else {"reasoning":row}
        if not isinstance(row.get("reasoning"),str) or not row["reasoning"].strip():
            raise ValueError("Supply the current reasoning as a nonempty string")
        found = self.encoder.clinical.clean.reasoning(row["reasoning"])
        if WORDS.search(found.lower()):
            batch = {k:v.to(self.device) for k,v in self.encoder.batch([row]).items() if k!="parent"}
            z, pi = self.net(batch)
            p = affine(marginal(z,pi),**self.cfg["affine"])[0].cpu()
        else:
            p = torch.zeros(len(self.catalog))
        if catalog is not None:
            index = {a:i for i,a in enumerate(self.cfg["actions"])}
            p = p[[index[t["action"]] for t in catalog]]
        return p

    def choose(self,row,max_items=None):
        p = self.probabilities(row)
        actions = self.cfg["actions"]
        selected = [a for a,v in zip(actions,p) if v>=self.cfg["threshold"]]
        calls = tool_calls(selected,self.catalog,max_items)
        return {"test_categories":[a for a in selected if not a.startswith(PE)],
                "physical_examinations":[a[len(PE):] for a in selected if a.startswith(PE)],
                "tool_calls":calls,"simulator_actions":[simulator_action(c) for c in calls],
                "order_probabilities":dict(zip(actions,p.tolist()))}
