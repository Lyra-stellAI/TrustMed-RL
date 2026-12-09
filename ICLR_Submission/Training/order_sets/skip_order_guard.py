"""Package the archived medium intent policy with exactly the same category-level repeat guard."""
import numpy as np
import torch

from decision_context import digest
from experiment import OrderSetAgent
from rlcd_data import KEYS, save_pt
from rlcd_model import marginal
from rlcd_refine_heads import load_pt
from rlcd_refinement import RefinedOrderAgent, add_rules, calibrated, to_margin
from rsi_learning import PhraseIndex
from skip_order_data import DATA, OUT, ROOT, SKIP, read, records, write
from skip_order_features import PARENT, WORK
from skip_order_model import ledger_mask, serving_state
from tool_catalog import PE, simulator_action, tool_calls


class GuardOrderAgent:
    def __init__(self, ck, device):
        self.intent = RefinedOrderAgent(ck["original"],device)
        self.actions = self.intent.cfg["actions"]
        cfg = self.intent.cfg
        self.thresholds = torch.tensor([cfg["threshold"] if a.startswith(PE) else cfg.get("test_threshold", cfg["threshold"])
                                        for a in self.actions])
        self.mapper = None
        self.order_cap = ck["config"].get("total_order_cap")
        self.action_encoder = None
        if "doctor_action_head" in cfg:
            from doctor_action_model import ActionFeatures
            self.action_encoder = ActionFeatures(self.intent.catalog, cfg["doctor_action_head"]["legacy_crosswalk"])
            if cfg.get("menu_version") == 2:
                from legacy42_ledger import NativeLedger
                self.mapper = NativeLedger(self.actions, cfg["doctor_action_head"]["legacy_crosswalk"])

    @torch.inference_mode()
    def choose(self, row):
        row,self.mapper = serving_state(row,self.intent.catalog,self.mapper)
        blocked = ledger_mask([row],self.actions)[0]
        raw = self.intent.probabilities(row)
        p = raw.masked_fill(blocked, 0.)
        use = p >= self.thresholds
        extra = {}
        if self.action_encoder is not None:
            from doctor_action_model import online_choice
            use, score, probability = online_choice(self.intent, row, raw.numpy()[None, :], blocked.numpy()[None, :],
                self.thresholds.numpy(), self.action_encoder, self.intent.cfg["doctor_action_head"])
            p = torch.from_numpy(score)
            if self.intent.cfg["doctor_action_head"]["mode"] != "action_only":
                extra["skip_probability"] = probability
        elif "explicit_skip" in self.intent.cfg:
            from explicit_skip import online_selection
            use, probability = online_selection(self.intent, row, raw.numpy()[None, :], blocked.numpy()[None, :],
                                                self.thresholds.numpy(), self.intent.cfg["explicit_skip"])
            extra["skip_probability"] = probability
        if self.order_cap is not None and self.action_encoder is None:
            from doctor_action_model import limit_orders
            use = limit_orders(np.asarray(use)[None, :], p.numpy()[None, :], self.order_cap)[0]
        selected = [a for a, on in zip(self.actions, use) if on]
        calls = tool_calls(selected,self.intent.catalog)
        return {"decision_actions":selected or [SKIP],"skip":not selected,
                "test_categories":[a for a in selected if not a.startswith(PE)],
                "physical_examinations":[a[len(PE):] for a in selected if a.startswith(PE)],
                "decision_tool_calls":calls or [{"name":SKIP,"arguments":{}}],
                "tool_calls":calls,"simulator_actions":[simulator_action(c) for c in calls],
                "eligible_intent_probabilities":dict(zip(self.actions,p.tolist())), **extra}


@torch.inference_mode()
def check_archive(agent):
    from skip_order_evaluate import GROUPS, old_predictions
    intent = agent.tool_policy.intent
    cfg = intent.cfg
    checks = {}
    for group in GROUPS:
        data = load_pt(WORK/(group+".pt"))
        seen = data["seen"].numpy()
        old = old_predictions(group,data["row_id"],seen)["old_medium_masked"]
        margins = []
        for i in range(0,len(old),128):
            z,lp = intent.net({k:data[k][i:i+128] for k in KEYS})
            margins.append(to_margin(marginal(z,lp)))
        ix = PhraseIndex(data["reasoning"],{r["term"] for r in cfg["rules"]})
        m = add_rules(np.concatenate(margins),ix,cfg["rules"],cfg["actions"])
        pred = (calibrated(m,cfg["affine"]).numpy()>=cfg["threshold"]) & ~seen
        np.testing.assert_array_equal(old,pred)
        rows = [r for r in records(DATA/(group+".jsonl")) if r["complete"]]
        for kind in ("repeat_only","mixed","new","no_order"):
            i = data["kind"].index(kind)
            expected = [a for a,on in zip(cfg["actions"],old[i]) if on]
            assert agent.choose(rows[i])["decision_actions"]==(expected or [SKIP])
        checks[group] = {"archived_prediction_sets_reproduced":len(rows),"serving_cases_checked":4}
    return checks


def package():
    release = read(ROOT/"analysis/order_tools_large_rsi_20261205/menu82/release/selection.json")
    ref = release["medium_comparator"]
    if digest(PARENT)!=ref["sha256"]:
        raise ValueError("Archived medium comparator changed.")
    ck = load_pt(PARENT)
    if ck["config"]["threshold"]!=ref["threshold"]:
        raise ValueError("Archived threshold mismatch.")
    dest = OUT/"models/archived_medium_guard.pt"
    save_pt(dest,{"config":{"arm":"archived_medium_guard","mode":"skip_order_guard"},"original":ck})
    agent = OrderSetAgent(dest,"cpu")
    case = read(OUT/"example_state.json")
    result = agent.choose(case)
    assert result["decision_actions"]==[SKIP] and not result["tool_calls"]
    write(OUT/"guard_reference.json",{"file":dest.relative_to(OUT).as_posix(),"sha256":digest(dest),
         "original_sha256":ref["sha256"],"threshold":ref["threshold"],"seed":ref["seed"],
         "metric_key":"old_medium_masked","example":result["decision_actions"],"checks":check_archive(agent)})


if __name__=="__main__":
    torch.set_num_threads(3)
    package()
