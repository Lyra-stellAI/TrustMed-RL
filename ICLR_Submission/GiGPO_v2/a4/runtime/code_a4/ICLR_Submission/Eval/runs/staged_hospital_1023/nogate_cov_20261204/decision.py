"""decision.py — an order-set model of Training/order_sets as the one that names the items of an order.

The checkpoint decides which model runs, through the package's own inference entry (experiment.py: `predict`,
`OrderSetAgent(checkpoint, device).choose(state)`):

    analysis/order_tools_rlcd_rsi_20261204/models/medium_rsi.pt          <- the default since 2026-12-04 05:42 EST
        (Amber: "用这个模型选test"; mode order_set_refined_rlcd, arm medium_rsi: the RLCD order head, "medium" size,
        over 103 tools = 82 test categories + 21 examination systems; a tool is ordered when its probability
        reaches the checkpoint's own threshold, 0.5107)
    analysis/order_tools_decision_context_20261204/models/decision_context.pt   (the model of the first runs that
        day: mode reasoning_tools, threshold 0.97) — FIRST below, `--decision-checkpoint` in nogate_run.py
    analysis/order_tools_skip_20261205/models/archived_medium_guard.pt   — GUARD below (Amber 2026-12-05 21:21 EST:
        "加上这个decision model 原中版加去重权重"; mode skip_order_guard: the archived medium model, seed 73, at its
        own threshold 0.4955, behind a repeat guard — every category or examination system already on the ORDER
        LEDGER is blocked before the threshold is applied; when nothing is left it answers Skip, no order)

The selector uses the hospital's case-independent clinical catalog, including every L3 name from coarse_list.csv.
The checkpoint supplies the learned weights and threshold. The episode state is {turn, reasoning, prior_history,
prior_workup, prior_orders}.
  - turn, prior_history, prior_workup: built by the package's OWN projection of a trajectory
    (`context_inputs.snapshots`, the function the training rows were made with) from the turns of the running
    episode: the opening statement, each question with its answer, each returned result (orders, examinations,
    consultations; search results are not part of its input), and the doctor's reasoning of the turn being decided.
    A result line of an unavailable item is handed to the model in the frozen wording ("<item>: Not available in
    record."), the wording of its training rows, which its own cleaning turns into "Result unavailable." — the
    doctor is told it in this folder's wording (na_wording.py), which that cleaning does not know. (Runs made
    between 2026-12-05 04:04 and 21:21 EST gave the model the doctor's wording: runs/first_later_100_rsi_all_na.)
  - prior_orders (the ledger a guard model blocks by; the older kinds do not read it): one entry per earlier
    turn in which the environment accepted an order or an examination, {turn, actions: [the model's names of the
    categories and systems it took]} — also when nothing came back for them (results.md of the model: "上游应在受理后
    登记类别，即使结果缺失也登记"). Taken from `turns[].staged`, the environment's own account of what an action
    opened; a refused answer is no turn and opens nothing.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import threading
import time
from pathlib import Path

import na_wording as W

REPO = Path(__file__).resolve().parents[5]
ORDER_SETS = REPO / "ICLR_Submission" / "Training" / "order_sets"
CHECKPOINT = REPO / "analysis" / "order_tools_rlcd_rsi_20261204" / "models" / "medium_rsi.pt"
FIRST = REPO / "analysis" / "order_tools_decision_context_20261204" / "models" / "decision_context.pt"
GUARD = REPO / "analysis" / "order_tools_skip_20261205" / "models" / "archived_medium_guard.pt"
PE = "Physical examination/"
LIST_VERBS = ("order_tests", "physical_examination")

# National Academies of Sciences, Engineering, and Medicine (2015), The Diagnostic Process.
# https://www.nationalacademies.org/read/21794/chapter/4
_GUIDANCE = (
    "Use the history, examination, and results already available to form a working diagnosis. After each finding, "
    "update the relative likelihood of credible alternatives and attend to any important inconsistency. "
    "A pending, unavailable, or unperformed investigation leaves its result unknown.\n\n"
    "Identify the question that matters for this patient's next decision. Consider how the likelihood before "
    "testing, the timing and limitations of the investigation, and plausible results would affect that decision. "
    "Prioritize a plausible time-sensitive condition when delay could cause harm. Weigh the value of resolving "
    "the uncertainty against delay, patient burden, and the consequences of a "
    "misleading result. Use existing findings or an available interpretation when they answer the question. "
    "Request complementary items together when each is necessary now. Sequence them when the first result "
    "determines whether the next is needed. Conclude at the level of diagnostic specificity the evidence supports "
    "when another available action is unlikely to change care.\n\n"
    "This menu is shared across cases. {catalog_scope} If you "
    "order tests, name the intended investigations in your assessment and submit their exact L1/L2 categories "
    "in order_tests. One category can cover several intended {level}investigations. Base patient-specific conclusions "
    "on the recorded history, examination findings, and returned results."
)
DIAGNOSTIC_GUIDANCE = _GUIDANCE.format(catalog_scope="The L3 names identify the investigations within each category.",
                                      level="L3 ")
EXAMPLE_GUIDANCE = _GUIDANCE.format(catalog_scope="Each category has a clinical description and a few illustrative L3 investigations.",
                                   level="L3 ")
DESCRIPTION_GUIDANCE = _GUIDANCE.format(catalog_scope="The descriptions explain the clinical scope of each category.",
                                       level="")


def clinical_workup_template(text: str, catalog: list[dict], *, repeat_guard: bool = False) -> str:
    from tool_catalog import category_description

    # A saved effective template can be supplied to the same launcher on a later run.
    for previous in (DIAGNOSTIC_GUIDANCE, EXAMPLE_GUIDANCE, DESCRIPTION_GUIDANCE):
        text = text.replace("\n\n" + previous + "\n\n", "\n\n", 1)
    # The older sp_consult first/later templates prescribe the same baseline workup for every case.
    # Replace those specific stock rules while preserving the action menu, Jinja conditions and case history.
    text = re.sub(r"(?ms)^GENERAL RULE\n\nPick the action with the highest expected diagnostic value:.*?"
                  r"^   diagnosis would change management\.\n", "", text, count=1)
    text = re.sub(r"(?m)^RULE: pick the single action with the highest expected diagnostic value; "
                  r"examine every system [^\n]*under-ordering loses the diagnosis\.\n", "", text, count=1)
    if repeat_guard:
        text = text.replace("Repeat a previously used examination, test category, or consultation only if it appears",
                            "Use the findings already requested under each examination system or test category. "
                            "A new L3 name within a previously ordered category counts as the same category. "
                            "Repeat a consultation only if it appears", 1)
    tests = {t["action"]: t for t in catalog if t["function"] == "order_tests"}
    found = set()
    lines = []
    previous_category = False
    for line in text.splitlines(keepends=True):
        if previous_category and line.startswith("    L3 tests: "):
            previous_category = False
            continue
        name, sep, _ = line.partition(" — ")
        previous_category = bool(sep and name in tests)
        if previous_category:
            if name in found:
                raise ValueError(f"Repeated test category in doctor prompt: {name}")
            found.add(name)
            line = f"{name} — {category_description(tests[name])}" + ("\n" if line.endswith("\n") else "")
        lines.append(line)
    if found != tests.keys():
        raise ValueError(f"Doctor prompt is missing test categories: {sorted(tests.keys() - found)}")
    role, newline, body = "".join(lines).partition("\n")
    examples = sum(len(t["examples"]) for t in tests.values())
    guidance = DIAGNOSTIC_GUIDANCE
    if examples == 0:
        guidance = DESCRIPTION_GUIDANCE
    elif all(len(t["examples"]) <= 3 for t in tests.values()):
        guidance = EXAMPLE_GUIDANCE
    return role + newline + "\n" + guidance + "\n\n" + body.lstrip("\n")


class Chooser:
    def __init__(self, checkpoint: Path = CHECKPOINT, *, descriptions_only: bool = False):
        if str(ORDER_SETS) not in sys.path:
            sys.path.append(str(ORDER_SETS))            # after Eval/code: none of its module names is taken there
        import torch
        import context_inputs
        from clinical_catalog import catalog_digest
        from experiment import OrderSetAgent
        torch.set_num_threads(2)
        self.checkpoint = Path(checkpoint)
        self.sha256 = hashlib.sha256(self.checkpoint.read_bytes()).hexdigest()
        self.agent = OrderSetAgent(self.checkpoint, "cpu", clinical_catalog=True, descriptions_only=descriptions_only)
        self.catalog = self.agent.clinical_catalog
        if self.catalog is None:
            raise ValueError(f"{self.checkpoint.name}: the hospital decision arm needs the 82-category hash selector")
        self.catalog_sha256 = catalog_digest(self.catalog)
        # The doctor's menu (the category lines of the doctor's prompt) is the hospital's clinical catalogue under
        # every decision model. A model whose own menu is embedded in its checkpoint (mode semantic_order_rlcd, the
        # A4 kind) carries illustrative L3 names INSIDE each description ("... Catalog examples include ..."), which
        # dropping the `examples` list does not remove: that menu stays the model's input and is not what the doctor
        # is shown (Amber 2026-12-07 12:58 EST: "医生收到的prompt里面不应该有L3。 L3是指给decision model"). So the doctor
        # reads the same 82 descriptions whichever model decides. DOCTOR_MENU=model in the environment: the doctor is
        # shown the model's own menu (what this file did for such a checkpoint before 2026-12-08 03:20 EST; no run
        # on a real model was made that way).
        self.doctor_catalog = self.catalog
        if (self.agent.cfg.get("mode") == "semantic_order_rlcd"
                and os.environ.get("DOCTOR_MENU", "").strip().lower() != "model"):
            from clinical_catalog import build_clinical_catalog
            self.doctor_catalog = build_clinical_catalog(self.catalog)
        self.doctor_catalog_sha256 = catalog_digest(self.doctor_catalog)
        self.policy = getattr(self.agent, "tool_policy", None)
        if self.policy is None:
            raise ValueError(f"{self.checkpoint.name}: a checkpoint of the first order-set kind (no tool catalogue) "
                             "cannot name items of the hospital order list")
        # a guard (mode skip_order_guard) wraps the model that scores: the cut, the tool list and the cleaning of
        # the clinical text are the wrapped model's; the guard adds the ledger block and the Skip answer
        self.scorer = getattr(self.policy, "intent", self.policy)
        self.guarded = self.scorer is not self.policy
        holder = getattr(self.scorer, "context", None) or getattr(getattr(self.scorer, "encoder", None), "clinical", None)
        cfg = getattr(self.scorer, "cfg", None) or {}
        if holder is None or not isinstance(cfg.get("threshold"), (int, float)) or not cfg.get("actions"):
            raise ValueError(f"{self.checkpoint.name}: no clinical-text reader, single threshold or tool list found "
                             f"on its policy ({type(self.policy).__name__}); this file knows the reasoning_tools "
                             "and RLCD kinds and the guard around one of them (skip_order_guard)")
        self.cut = float(cfg["threshold"])
        self.action_input = cfg.get("doctor_action_head")
        gate = cfg.get("explicit_skip") or {}
        self.skip_option = ({"name": "Skip", "exclusive": True, "uses_doctor_action": True,
                             "threshold": gate["setting"]["skip_threshold"]} if gate.get("uses_doctor_action") else None)
        self.order_cap = self.action_input["cap"] if self.action_input else self.agent.cfg.get("total_order_cap")
        self.actions = list(cfg["actions"])
        self.tests = [a for a in self.actions if not a.startswith(PE)]
        self.exams = [a[len(PE):] for a in self.actions if a.startswith(PE)]
        self._by_lower = {a.lower(): a for a in self.actions}
        self._snapshots = context_inputs.snapshots
        self._clinical = holder.clean                   # the model's own cleaning of history, results and reasoning
        self._lock = threading.Lock()

    def about(self) -> dict:
        cfg, outer = self.scorer.cfg, self.agent.cfg
        return {"checkpoint": str(self.checkpoint), "sha256": self.sha256, "arm": outer.get("arm"),
                "mode": outer.get("mode"), "size": cfg.get("size"), "served_by": type(self.policy).__name__,
                "repeat_guard": self.guarded,
                **({"scored_by": {"arm": cfg.get("arm"), "mode": cfg.get("mode"), "class": type(self.scorer).__name__}}
                   if self.guarded else {}),
                "threshold": self.cut, "tools": len(self.actions),
                **({"test_threshold": cfg["test_threshold"], "exam_threshold": self.cut} if "test_threshold" in cfg else {}),
                **({"skip_policy": cfg["explicit_skip"]["setting"]} if "explicit_skip" in cfg else {}),
                **({"skip_option": self.skip_option} if self.skip_option else {}),
                **({"total_order_cap": self.order_cap} if self.order_cap is not None else {}),
                **({"doctor_action_input": self.action_input["mode"],
                    "action_test_threshold": self.action_input["test_cut"],
                    "action_exam_threshold": self.action_input["exam_cut"]} if self.action_input else {}),
                "test_categories": len(self.tests), "examination_systems": len(self.exams),
                "catalog_sha256": self.catalog_sha256,
                **({"doctor_menu": "hospital clinical catalogue", "doctor_menu_sha256": self.doctor_catalog_sha256}
                   if self.doctor_catalog is not self.catalog else {}),
                "l3_tests": sum(len(t["examples"]) for t in self.catalog if t["function"] == "order_tests")}

    def ledger(self, turns: list[dict]) -> tuple[list[dict], list[str]]:
        """The order ledger: per earlier turn, the categories and examination systems the environment accepted
        (the model's own names), whatever came back. Second value: accepted items that are no tool of the model."""
        out, stray = [], []
        for t in turns:
            verb, opened = t.get("verb"), t.get("staged")
            if verb not in LIST_VERBS or not isinstance(opened, dict):
                continue
            names = []
            for item in opened:
                low = str(item).lower()
                if verb == "physical_examination" and not low.startswith(PE.lower()):
                    low = PE.lower() + low
                name = self._by_lower.get(low)
                if name is None:
                    stray.append(str(item))
                elif name not in names:
                    names.append(name)
            if names:
                out.append({"turn": t["turn"], "actions": sorted(names)})
        return out, stray

    @staticmethod
    def _as_trained(turn: dict) -> dict:
        """The turn with an unavailable item said as in the model's training rows (the frozen line)."""
        obs = turn.get("observation")
        if not isinstance(obs, str) or (W.TEST_LINE not in obs and W.EXAM_LINE not in obs):
            return turn
        return {**turn, "observation": obs.replace(W.TEST_LINE, W.FROZEN).replace(W.EXAM_LINE, W.FROZEN)}

    def state(self, opening: str | None, turns: list[dict], reasoning: str) -> dict:
        """The model's input for the turn after `turns`: {turn, reasoning, prior_history, prior_workup, prior_orders}."""
        cur = (turns[-1]["turn"] if turns else 0) + 1
        episode = {"opening": {"answer": opening or ""},
                   "turns": [*map(self._as_trained, turns), {"turn": cur, "verb": "order_tests", "think": reasoning}]}
        turn, _, history, workup = next(self._snapshots(episode, {cur}, self._clinical))
        orders, stray = self.ledger(turns)
        return {"turn": turn, "reasoning": reasoning, "prior_history": history, "prior_workup": workup,
                "prior_orders": orders, "_stray": stray}

    def choose(self, opening: str | None, turns: list[dict], reasoning: str, *, doctor_action: str | None = None,
               doctor_action_menu: str = "native") -> dict:
        """Every tool the model orders, most probable first: {"tests": [...], "exams": [...], "scores": {tool: p}}.
        OrderSetAgent.choose selects the set. The category scores determine its display order. A guard returns
        skip=True when it selects zero medical orders. Checkpoints with a learned Skip classifier also expose
        skip_probability. The top field lists up to five candidates by their ledger-masked scores."""
        started = time.time()
        out = {"tests": [], "exams": [], "scores": {}, "top": {}, "skip": None, "n_ledger": 0, "ledger_stray": [],
               "n_history": 0, "n_workup": 0, "seconds": 0.0}
        if not (reasoning or "").strip():
            return out
        row = self.state(opening, turns, reasoning)
        stray = row.pop("_stray")
        if self.action_input:
            if self.action_input["mode"] == "verb":
                from doctor_action_model import parse_proposal
                doctor_action = parse_proposal(doctor_action)[0] or None
            row.update(doctor_action=doctor_action, doctor_action_menu=doctor_action_menu)
        with self._lock:
            said = self.agent.choose(row)
            p = said.get("order_probabilities") or said.get("eligible_intent_probabilities")
            if p is None:                               # the reasoning_tools kind returns the set alone
                p = dict(zip(self.actions, (float(x) for x in self.scorer.probabilities(row))))
        rank = lambda names: sorted(names, key=lambda a: -float(p.get(a, 0.0)))
        tests = rank(said.get("test_categories") or [])
        exams = [a[len(PE):] for a in rank([PE + e for e in said.get("physical_examinations") or []])]
        ranked = sorted(p.items(), key=lambda kv: -float(kv[1]))
        out.update(tests=tests, exams=exams,
                   scores={a: round(float(p.get(a, 0.0)), 4) for a in [*tests, *(PE + e for e in exams)]},
                   top={a: round(float(s), 4) for a, s in ranked[:5]},
                   skip=bool(said["skip"]) if "skip" in said else None,
                   n_ledger=sum(len(e["actions"]) for e in row["prior_orders"]), ledger_stray=stray,
                   n_history=len(row["prior_history"]), n_workup=len(row["prior_workup"]),
                   seconds=round(time.time() - started, 3))
        if self.agent.cfg.get("mode") == "semantic_order_rlcd":
            from semantic_states import visible_state
            out["visited_state"] = visible_state(row, self._clinical)
            out["router_sha256"] = self.sha256
            out["intent_probabilities"] = p
        if "skip_probability" in said:
            out["skip_probability"] = float(said["skip_probability"])
            out["decision_actions"] = list(said["decision_actions"])
        return out
