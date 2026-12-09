"""Learn an exclusive Skip decision and enforce already-attempted category eligibility."""
import numpy as np
import torch
from torch import nn

from large_rsi_model import LargeEvidenceEncoder, LargeSelector
from rlcd_model import EvidenceEncoder, marginal
from rlcd_refinement import MediumSelector, add_rules, to_margin
from rsi_learning import PhraseIndex
from skip_order_data import LedgerMapper, SKIP
from tool_catalog import PE, simulator_action, tool_calls


def indices(actions, scope):
    if scope not in ("joint","tests","exams"):
        raise ValueError(scope)
    return [i for i,a in enumerate(actions) if scope=="joint" or a.startswith(PE)==(scope=="exams")]


def ledger_mask(rows, actions):
    index = {a:j for j,a in enumerate(actions)}
    out = torch.zeros(len(rows),len(actions),dtype=torch.bool)
    for i,r in enumerate(rows):
        for e in r["prior_orders"]:
            if e["turn"] < r["turn"]:
                for a in e["actions"]:
                    out[i,index[a]] = True
    return out


def serving_state(row, menu, mapper):
    row = dict(row)
    if not isinstance(row.get("reasoning"),str) or not row["reasoning"].strip():
        raise ValueError("Supply the current reasoning.")
    if "prior_orders" not in row:
        if "prior_turns" in row:
            if "turn" not in row:
                raise ValueError("Supply the current turn when replaying a trajectory.")
            mapper = mapper or LedgerMapper(menu)
            now = row["turn"]
            turns = [t for t in row["prior_turns"] if t["turn"]<now]+[{"turn":now}]
            row["prior_orders"] = mapper.ledger(turns,{now})[now][0]
        elif row.get("prior_workup") or row.get("turn",1)>1:
            raise ValueError("Supply prior_orders (use [] for an empty ledger), or prior_turns.")
        else:
            row["prior_orders"] = []
    if row["prior_orders"] and "turn" not in row:
        raise ValueError("Supply the current turn with a chronological order ledger.")
    # With an empty ledger an omitted turn leaves all supplied prior clinical events visible.
    return row, mapper


def project(batch, cols):
    common = batch["common"][:,cols].clone()
    view = batch["view"][:,:,cols].clone()
    parent = batch["parent"][:,cols].float()
    best, top = parent.max(1, keepdim=True)
    gap = parent-best
    common[:,:,1] = gap.clamp_min(-18)/6
    base = common[:,:,3].float()*4
    raw_gap = base-base.max(1,keepdim=True).values
    common[:,:,4] = raw_gap.clamp_min(-12)/6
    common[:,:,5] = raw_gap.eq(0)
    hit, sim = view[:,:,:,0].float(), view[:,:,:,2].float()/4
    peak = sim.amax(2)
    view[:,:,:,3] = sim/peak.clamp_min(.1)[:,:,None]
    view[:,:,:,4] = hit*gap.clamp_min(-12)[:,None,:]/6
    top = top[:,None,:].expand(-1,hit.size(1),-1)
    router = torch.stack((batch["router"][:,:,0].float(),hit.sum(2).log1p()/3,peak,
                          sim.gather(2,top).squeeze(2),hit.gather(2,top).squeeze(2),
                          torch.where(hit>0,parent[:,None,:],-12.).amax(2).clamp(-12,12)/6,
                          best.clamp(-12,12).expand_as(peak)/6,
                          (parent>0).sum(1,keepdim=True).log1p().expand_as(peak)/3),dim=2)
    result = {"common":common,"view":view,"router":router.half(),"valid":batch["valid"],"seen":batch["seen"][:,cols]}
    for k in ("word_ids","event_kind"):
        if k in batch:
            result[k] = batch[k]
    return result


class SkipSelector(nn.Module):
    def __init__(self, size, n):
        super().__init__()
        self.core = {"medium":MediumSelector,"large":LargeSelector}[size](n)
        self.skip_head = nn.Sequential(nn.Linear(6,24),nn.Tanh(),nn.Linear(24,1))
        nn.init.zeros_(self.skip_head[-1].weight)
        nn.init.zeros_(self.skip_head[-1].bias)

    def forward(self,b):
        z, log_policy = self.core(b)
        seen = b["seen"][:,None,:]
        eligible = z.masked_fill(seen,-32.)
        blocked = z.masked_fill(~seen,-32.)
        hit = b["view"][:,:,:,0].float()
        base = -eligible.logsumexp(2).clamp(-14,14)
        features = torch.stack((base/4,eligible.amax(2).clamp(-12,12)/4,
            blocked.amax(2).clamp(-12,12)/4,(hit*seen).sum(2).log1p(),
            (hit*~seen).sum(2).log1p(),seen.float().mean(2).expand_as(base)),dim=2)
        skip = base+self.skip_head(features).squeeze(2)
        return torch.cat((eligible,skip[:,:,None]),dim=2),log_policy


def calibrated_scores(margins, seen, head):
    z = torch.as_tensor(margins,dtype=torch.float32)
    params = head["affine"]
    p = (z * torch.as_tensor(params["slope"]) + torch.as_tensor(params["intercept"])).sigmoid()
    p[:,:-1].masked_fill_(torch.as_tensor(seen,dtype=torch.bool),0)
    return p.numpy()


def decode(p, threshold):
    return (p[:,:-1] >= np.asarray(threshold["medical"])) & (p[:,-1:] < threshold["skip"])


class SkipOrderAgent:
    def __init__(self, ck, device):
        self.cfg = ck["config"]
        self.menu = ck["parent"]["config"]["tools"]
        self.actions = [t["action"] for t in self.menu]
        self.device = device
        size = self.cfg["size"]
        self.encoder = (LargeEvidenceEncoder if size=="large" else EvidenceEncoder)(ck["parent"],device)
        self.heads = []
        for h in ck["heads"]:
            cols = indices(self.actions,h["scope"])
            net = SkipSelector(size,len(cols)).to(device).eval()
            net.load_state_dict(h["state"])
            self.heads.append((h,cols,net))
        self.mapper = None

    @torch.inference_mode()
    def choose(self,row,max_items=None):
        row,self.mapper = serving_state(row,self.menu,self.mapper)
        b = self.encoder.batch([row])
        b["seen"] = ledger_mask([row],self.actions)
        text = self.encoder.clinical.clean.reasoning(row["reasoning"])
        selected, prob, decisions = [], {}, {}
        for h,cols,net in self.heads:
            scoped = project(b,cols)
            names = [self.actions[j] for j in cols]
            z, lp = net({k:v.to(self.device) for k,v in scoped.items()})
            margin = to_margin(marginal(z,lp))
            if h["rules"]:
                phrases = PhraseIndex([text],{r["term"] for r in h["rules"]})
                margin = add_rules(margin,phrases,h["rules"],names+[SKIP])
            p = calibrated_scores(margin,scoped["seen"],h)
            orders = [a for a,m in zip(names,decode(p,h["threshold"])[0]) if m]
            selected.extend(orders)
            decisions[h["scope"]] = {"actions":orders or [SKIP],"skip_probability":float(p[0,-1])}
            prob.update(zip(names,p[0,:-1].tolist()))
        calls = tool_calls(selected,self.menu,max_items)
        return {"decision_actions":selected or [SKIP],"skip":not selected,"heads":decisions,
                "test_categories":[a for a in selected if not a.startswith(PE)],
                "physical_examinations":[a[len(PE):] for a in selected if a.startswith(PE)],
                "decision_tool_calls":calls or [{"name":SKIP,"arguments":{}}],
                "tool_calls":calls,"simulator_actions":[simulator_action(c) for c in calls],"order_probabilities":prob}
