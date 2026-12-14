"""Run the test-case A4 harness with the RL episode, policy queue and reward."""
from __future__ import annotations

import functools
import hashlib
import importlib.util
import sys
import threading
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

import sp_consult as training
from case_contracts import A4_CASE_ENVIRONMENTS
from key_evidence import doctor_result_stage

_install_lock = threading.Lock()
_runtime = None
_public_policy = ContextVar("a4_public_policy", default=None)


def _load(home, catalog):
    # The evaluator installs its readers and menus on its imported sp_consult
    # module. Give it a private copy of the training core, so old runs and
    # offline exports in the same interpreter keep their own environment.
    loaded = set(sys.modules)
    name = "_trustmed_a4_training_core"
    spec = importlib.util.spec_from_file_location(name, training.__file__)
    core = importlib.util.module_from_spec(spec)
    sys.modules[name] = core
    spec.loader.exec_module(core)
    code = home / "code_a4/ICLR_Submission/Eval/runs/staged_hospital_1023/nogate_cov_20261204"
    paths = sys.path[:]
    sys.path.insert(0, str(code))
    sys.modules["sp_consult"] = core
    try:
        import nogate_run as ng
        import decision
        import jinja2

        if ng.S is not core or Path(ng.__file__).resolve().parent != code:
            raise RuntimeError("A different evaluation harness was already imported in this worker")
        prompts = home / "runs/testset_1519_sol_a4/prompts"
        ng.OWN, _ = ng.own_flags(["--arm", "decision", "--prompt", str(prompts / "first_turn.txt"),
                                  "--prompt-later", str(prompts / "turn2_onward.txt"),
                                  "--strict-after", "2", "--exam-cap", "3", "--over-workup-after", "-1"])
        ng.TOGETHER = set()
        ng.CHOOSER = decision.Chooser(home / "models/A4_seed41_bce_brier.pt")
        menu = [dict(item, examples=[]) for item in ng.CHOOSER.doctor_catalog]
        compiler = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)

        def prompt(path):
            text = decision.clinical_workup_template(path.read_text(encoding="utf-8"), menu, repeat_guard=False)
            text = text.replace(ng.L3_REPEAT, ng.NO_L3_REPEAT)
            return text, hashlib.sha256(text.encode("utf-8")).hexdigest(), compiler.from_string(text)

        ng.PROMPT_TEXT, ng.PROMPT_SHA, ng.TEMPLATE = prompt(ng.OWN.prompt)
        ng.PROMPT_LATER_TEXT, ng.PROMPT_LATER_SHA, ng.TEMPLATE_LATER = prompt(ng.OWN.prompt_later)
        if any(ng.L3_WORD.search(line) for text in (ng.PROMPT_TEXT, ng.PROMPT_LATER_TEXT)
               for line in text.splitlines()):
            raise ValueError("A4 doctor prompt still includes L3 instructions")
        parse = core.parse_doctor_ex
        # The shared reader retains the module it was installed on. The frozen
        # reader imports the process-wide legacy menu inside each list action.
        reader_path = home / "list_reading.py"
        if not reader_path.is_file():
            reader_path = (Path(__file__).resolve().parents[2] / "Eval/runs/staged_hospital_1023"
                           / "nogate_cov_20261204/list_reading.py")
        reader_spec = importlib.util.spec_from_file_location("_a4_training_list_reading", reader_path)
        ng.R = importlib.util.module_from_spec(reader_spec)
        reader_spec.loader.exec_module(ng.R)
        ng.G._BASE_PARSE_DOCTOR = functools.partial(parse, allow_square_brackets=True)
        ng.G._make_run_episode = ng.make
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from GiGPO_v2.core import clinical_timeline
        ng.timeline_module = clinical_timeline
        # Some evaluator snapshots import the timeline by its flat module name.
        previous_timeline = sys.modules.get("clinical_timeline")
        sys.modules["clinical_timeline"] = clinical_timeline
        try:
            ng.install(order_level="hospital", catalog=catalog, max_categories=3, max_tests=3)
        finally:
            if previous_timeline is not None:
                sys.modules["clinical_timeline"] = previous_timeline

        a4_adaptive_rule, a4_selector_turn = ng.adaptive_rule, ng.CHOOSER._as_trained

        def adaptive_rule():
            return "off" if _public_policy.get() is not None else a4_adaptive_rule()

        def selector_turn(turn):
            policy = _public_policy.get()
            if policy is None:
                return a4_selector_turn(turn)
            return policy.selector_turn(turn)

        ng.adaptive_rule = adaptive_rule
        ng.CHOOSER._as_trained = selector_turn

        # Both the training reader and the evaluator use the same availability
        # rules. Keep frozen harness snapshots usable with previously made rows.
        patient_root = home.parents[1]
        clinical_timeline.install(ng, (patient_root / "rl_train_cases.jsonl",
                                      patient_root / "validation/rl_val_cases.jsonl",
                                      patient_root / "validation/rl_val_extended_cases.jsonl"))

        class RewardEnvironment(core.Env):
            def __init__(self, cfg, ep, swap_pool=()):
                self.public_policy = _public_policy.get()
                super().__init__(cfg, ep, swap_pool)
                self.consults_without_report = set()
                if self.public_policy is not None:
                    empty_prior = {("Examination, " if r.l1 == "Physical_Examination" else "")
                                   + f"{r.name}: {r.findings or '(no findings text)'}"
                                   for r in ep.records if not (r.findings or "").strip()}
                    ep.prior = [line for line in ep.prior if line not in empty_prior]

            def _exam_or_tests(self, verb, items, match):
                start = len(self.returned_assets)
                text, parts, extras = super()._exam_or_tests(verb, items, match)
                policy = self.public_policy
                if policy is not None:
                    new_images = {r.rid for r in self.returned_assets[start:]}
                    text = policy.omit_unreturned_records(self, text, new_images, ng.W.FROZEN)
                return text, parts, extras

            def _consult(self, dept):
                policy = self.public_policy
                if policy is None:
                    return super()._consult(dept)
                pending = self._pending_for(dept)
                text, parts, extras = super()._consult(dept)
                text, extras = policy.empty_consult_reports(self, pending, text, extras)
                return text, parts, extras

            def said(self, verb, text):
                policy = self.public_policy
                if policy is None or verb not in core.LIST_VERBS:
                    return super().said(verb, text)
                empty = {item for item, (_, _, _, out) in self._turn.items() if not out}
                return policy.neutral_results(text, empty | self._answered.keys())

            def validate(self, *args, **kwargs):
                err = super().validate(*args, **kwargs)
                policy = self.public_policy
                return policy.rule_feedback(err, ng.MISMATCH_ERR) if policy is not None and err else err

            def _search_feedback(self, result, error=None):
                policy = self.public_policy
                if policy is None:
                    return super()._search_feedback(result, error)
                return policy.search_feedback(result, error)

            def reward_chart(self, *, through_etiology=False):
                prior = {r.rid for item, r in zip(self.ep.source_items, self.ep.records)
                         if ng.G.is_prior(ng.G.parse_timeline(item.get("report_timeline") or item.get("timeline")))}
                reachable = {rid for stages in self.ep.steps.values() for stage in stages for rid in stage}
                if getattr(self, "timeline", None) is not None:
                    reachable.intersection_update(self.timeline.available)
                    prior = {rid for rid in prior if self.timeline.available.get(rid) == 0}
                shown = prior | self.released
                for rid in self.text_result_ids:
                    lines = self.ep.lines.get(rid, ())
                    if all((rid, part) in self.units_out for part in range(len(lines))):
                        shown.add(rid)
                # The staged display appends visit timing to some names. Match
                # the private rubric against the chart's original result names.
                records = []
                views = {}
                require_written_finding = getattr(self, "public_policy", None) is not None
                for item, r in zip(self.ep.source_items, self.ep.records):
                    if through_etiology and not doctor_result_stage(
                            item.get("stage"), physical_exam=r.l1 == "Physical_Examination"):
                        continue
                    if r.rid not in reachable and r.rid not in prior:
                        continue
                    if require_written_finding and not (r.findings or "").strip():
                        continue
                    name = r.original_name or item.get("test_name") or item.get("location") or r.name
                    source = (r.event_id, name, r.findings)
                    if r.event_id and source in views:
                        if r.rid in shown:
                            shown.add(views[source])
                        continue
                    views[source] = r.rid
                    records.append(replace(r, original_name=name))
                return records, shown

        core.Env = RewardEnvironment
        # The RL concluding prompt already has the v8 abstention vocabulary.
        core.render_conclude_prompt = ng._REAL["conclude_prompt"]
        a4_workup, a4_conclude_menu = core.render_workup_prompt, core.conclude_menu

        def workup(*args, **kwargs):
            policy = _public_policy.get()
            if policy is None:
                return a4_workup(*args, **kwargs)
            return clinical_timeline.workup_prompt(policy.workup(core, *args, **kwargs))

        def conclude_menu(cfg, searches_done=0, wk_used=0):
            policy = _public_policy.get()
            if policy is None:
                return a4_conclude_menu(cfg, searches_done, wk_used)
            return policy.terminals(core, cfg, searches_done, wk_used, True)

        core.render_workup_prompt, core.conclude_menu = workup, conclude_menu
        category_parse = core.parse_doctor_ex

        def parse_action(text, contract=2, menu=2, *, allow_square_brackets=True):
            return category_parse(text, contract, menu)

        core.parse_doctor_ex = parse_action
        load_picture = core._b64_image_part

        def picture(path):
            part = load_picture(path)
            state = getattr(ng._TL, "state", None)
            if part and state is not None:
                state.setdefault("image_paths", {})[id(part)] = str(path)
            return part

        core._b64_image_part = picture
        append = ng._append

        def audit(name, entry):
            state = getattr(ng._TL, "state", None)
            if state is not None and name == "order_entry.jsonl":
                state["latest_order"] = {key: entry.get(key) for key in ("kept", "names", "error")}
            append(name, entry)

        ng._append = audit
        return A4Environment(core, ng)
    except BaseException:
        snapshot = home / "code_a4"
        for module in set(sys.modules) - loaded:
            path = getattr(sys.modules.get(module), "__file__", None)
            if module == name or (path and Path(path).resolve().is_relative_to(snapshot)):
                sys.modules.pop(module, None)
        raise
    finally:
        sys.modules["sp_consult"] = training
        sys.path[:] = paths


def load(home, catalog, case_environment="testset_a4", *, penalize_unavailable_orders=True):
    global _runtime
    if case_environment not in A4_CASE_ENVIRONMENTS:
        raise ValueError(f"Unknown A4 environment {case_environment!r}")
    key = (Path(home).resolve(), Path(catalog).resolve())
    with _install_lock:
        if _runtime is None:
            if case_environment != "testset_a4":
                print("Initializing the shared A4 reader. Its startup messages describe the original evaluator.")
            _runtime = key, _load(*key)
        elif _runtime[0] != key:
            raise ValueError("A4 train and validation workers must use the same catalog and snapshot")
        runtime = _runtime[1]
        if case_environment == "testset_a4":
            return runtime
        root = str(Path(__file__).resolve().parents[2])
        if root not in sys.path:
            sys.path.insert(0, root)
        from GiGPO_v2.policy import EMPTY_RESULT, policy_factory
        factory, digest = policy_factory(runtime, case_environment.removeprefix("gigpo_v2_"))
        print(f"Active RL environment {case_environment}, empty feedback {EMPTY_RESULT!r}, contract {digest[:12]}")
        return A4Environment(runtime.core, runtime.harness, factory, digest,
                             penalize_unavailable_orders=penalize_unavailable_orders)


class A4Environment:
    def __init__(self, core, harness, policy_factory=None, policy_digest=None, *, penalize_unavailable_orders=False):
        self.core = core
        self.harness = harness
        self.policy_factory, self.policy_digest = policy_factory, policy_digest
        self.penalize_unavailable_orders = penalize_unavailable_orders

    def run_episode(self, cfg, row, doctor, patient, swap_pool=(), on_turn=None, **kwargs):
        if cfg.integrity_check or cfg.rule_violation != "format_only" or not cfg.rl_mode:
            raise ValueError("A4 training requires the v8 no-check, format-only RL contract")
        if not row.get("staged"):
            raise ValueError("A4 requires a six-stage patient profile")
        ng, core = self.harness, self.core
        surface = self.policy_factory() if self.policy_factory else None
        sampled = {}
        penalize_orders = self.penalize_unavailable_orders

        class Policy:
            model = doctor.model

            def complete(self, messages, pmcid, phase, step=None):
                if phase == "workup" and surface is None:
                    messages = ng.reword(messages)
                content = messages[0]["content"]
                parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
                text = "\n".join(p["text"] for p in parts if p["type"] == "text")
                paths = ng._TL.state.get("image_paths", {})
                images = [paths[id(p)] for p in parts if p["type"] == "image_url"]
                if images:
                    ids = {str(r.asset_path): r.asset_id for r in ng._TL.env.ep.records if r.asset_path}
                    sampled["policy_asset_ids"] = [ids[path] for path in images]
                raw = doctor.complete(messages, pmcid, phase, step)
                action = core.parse_doctor_ex(raw, cfg.prompt_contract, cfg.menu)
                executed = raw
                if (phase == "workup" and action.error is None and action.verb in core.LIST_VERBS
                        and (action.payload or action.dropped)):
                    if penalize_orders:
                        sampled["requested_order"] = action
                    executed = ng.decide(self, raw, pmcid, step)
                    if "latest_order" in ng._TL.state:
                        sampled["order_entry"] = ng._TL.state.pop("latest_order")
                sampled.update(raw=raw, policy_prompt=text, policy_images=images)
                if executed != raw:
                    sampled["executed_raw"] = executed
                return executed

        def record(turn):
            requested = sampled.pop("requested_order", None)
            if requested is not None and requested.verb == turn.get("verb"):
                # The staged reader records stage 0 per unavailable category before it
                # combines the public receipt. A4 can replace the doctor's list.
                doctor_items = set(turn["payload"]).intersection(requested.payload or ())
                unavailable = [name for name, receipt in turn.get("staged", {}).items()
                               if name in doctor_items and receipt["stage"] == 0]
                if unavailable:
                    turn["unavailable_doctor_categories"] = unavailable
                    turn["unavailable_order_penalty"] = -0.0001 * len(unavailable)
            turn.update(sampled)
            sampled.clear()
            if surface is not None:
                surface.observe(turn)
            if on_turn:
                on_turn(turn)

        token = _public_policy.set(surface)
        try:
            rec = core.run_episode(cfg, row, Policy(), patient, swap_pool, on_turn=record, **kwargs)
        finally:
            _public_policy.reset(token)
        rec["budgets"].update(case_environment="testset_a4", decision_sha256=ng.CHOOSER.sha256)
        ng.timeline_module.stamp(rec, ng._TL.env)
        if surface is not None:
            surface.stamp(rec, self.policy_digest)
            rec["budgets"]["penalize_unavailable_orders"] = penalize_orders
        return rec
