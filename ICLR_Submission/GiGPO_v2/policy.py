"""Doctor-facing contract for GiGPO 2.0, shared by training and validation."""
from __future__ import annotations

import os
from functools import partial
from hashlib import sha256
from pathlib import Path


EMPTY_RESULT = "Tool unavailable."
REMINDER = "Review the information obtained so far before choosing your next action."
OFF_MENU = "choose an action from the current menu"
LIST_ACTIONS = ("order_tests", "physical_examination")

WORKUP = """You are the doctor in the diagnostic workup. Choose one action based on the patient's history and the findings received so far.

Your admissible actions are:
<action>physical_examination: examination categories</action> — choose up to {exam_cap} from:
{exams}
<action>order_tests: test categories</action> — choose up to {test_cap} from:
{tests}
<action>consult_specialist: specialty</action> — request the interpretation of a received image from its specialty:
{specialists}
{search}{terminals}

Patient history:
{history}

Workup so far:
{log}

Studies awaiting interpretation: {awaiting}
Workup actions remaining: {remaining}.

{reminder}Write your clinical reasoning inside <reasoning> </reasoning> and one action inside <action> </action>."""

ABSTENTION = "<action>abstention: out_of_knowledge</action>"
SEARCH = "<action>search: one clinical question</action> — literature searches remaining: {left}.\n"


def neutral_results(text, empty_items):
    """Report tool status for unfilled items and omit the clinical header if all are unfilled.

    Actual findings are emitted under 'category — study: ...'. Their text,
    including negative findings and quoted availability language, is clinical data.
    """
    if not empty_items:
        return text
    lines = []
    for line in text.split("\n"):
        item, sep, message = line.partition(": ")
        generated = (message == "Not available in record." or message == "No later result in record."
                     or (message.startswith("Same study as ") and message.endswith(", already returned."))
                     or (message.startswith("Not available in record. The record holds a study of this kind ")
                         and "; it is returned as " in message))
        lines.append(f"{item}: {EMPTY_RESULT}" if sep and item in empty_items and generated else line)
    has_header = lines[0].startswith("Results for patient ") and lines[0].endswith(":")
    item_lines = lines[1:] if has_header else lines
    if set(item_lines) == {f"{item}: {EMPTY_RESULT}" for item in empty_items}:
        return EMPTY_RESULT
    return "\n".join(lines)


def omit_unreturned_records(env, text, new_images, empty_token):
    """An image-only study can fall outside the image budget. Only delivered
    text or pixels can open its course notes or count as held evidence."""
    replacements = {}
    for item, (key, stages, stage, records) in env._turn.items():
        missing = [r for r in records if not (r.findings or "").strip() and r.rid not in new_images]
        if not missing:
            continue
        missing_ids = {r.rid for r in missing}
        delivered = [r for r in records if r.rid not in missing_ids]
        env._turn[item] = key, stages, stage, delivered
        # These units were tried. Closing them prevents a second request from
        # revealing a hidden later stage. They never enter the evidence ledger.
        env.units_out.update((unit, item) for unit in env._taken[item] if unit[0] in missing_ids)
        env.text_result_ids.difference_update(missing_ids)
        lines = [f"{item} — {r.name}: {r.findings or '(no findings text)'}" for r in missing]
        replacements.update(dict.fromkeys(lines))
        if not delivered:
            # The staged reader finishes its bookkeeping before said() formats this receipt.
            replacements[lines[0]] = f"{item}: {empty_token}"
    if not replacements:
        return text
    return "\n".join(line for raw in text.split("\n") if (line := replacements.get(raw, raw)) is not None)


def empty_consult_reports(env, pending, text, extras):
    """A consultation consumes the request. Only a written reading earns credit."""
    missing = [r for r in pending if not (r.findings or "").strip()]
    if not missing:
        return text, extras
    ids = {r.rid for r in missing}
    env.consults_without_report.update(ids)
    env.released.difference_update(ids)
    extras["released"] = [item for item in extras["released"] if item["rid"] not in ids]
    if not extras["released"]:
        return EMPTY_RESULT, extras
    replacements = {f"- {r.name} ({r.category}): {r.findings or '(no findings text)'}":
                    f"- {env.alias(r.asset_id)}: {EMPTY_RESULT}" for r in missing}
    return "\n".join(replacements.get(line, line) for line in text.split("\n")), extras


class PublicPolicy:
    """One instance per episode. The prompt can only adapt to published turns."""

    neutral_results = staticmethod(neutral_results)
    omit_unreturned_records = staticmethod(omit_unreturned_records)
    empty_consult_reports = staticmethod(empty_consult_reports)

    @staticmethod
    def rule_feedback(error, mismatch_error):
        if error == mismatch_error or error == "search is not available in this run":
            return OFF_MENU
        if error.startswith(("already ordered:", "already examined:")):
            return error.partition(";")[0]
        if " has no studies awaiting interpretation — " in error:
            return error.partition(" — ")[0]
        return error

    @staticmethod
    def selector_turn(turn):
        # The order ledger already names the accepted categories. Give A4 the
        # same neutral receipt as the doctor, once per consecutive empty block.
        items, obs = turn.get("payload"), turn.get("observation")
        if turn.get("verb") not in LIST_ACTIONS or not isinstance(items, list) or not obs:
            return turn
        markers = {f"{item}: {EMPTY_RESULT}" for item in items}
        lines = []
        for line in obs.split("\n"):
            if line not in markers:
                lines.append(line)
            elif not lines or lines[-1] != EMPTY_RESULT:
                lines.append(EMPTY_RESULT)
        return {**turn, "observation": "\n".join(lines)}

    @staticmethod
    def search_feedback(result, error=None):
        documents = result.get("evidence")
        if error is not None or not documents:
            return f"<information>{EMPTY_RESULT}</information>"
        if result.get("evidence_text"):
            return result["evidence_text"]
        from .search.medical_search.execution import format_evidence_prompt
        return f"<information>\n{format_evidence_prompt(documents)}\n</information>"

    def __init__(self, mode, test_menu, exam_cap):
        if mode not in ("fixed", "adaptive"):
            raise ValueError(f"Unknown GiGPO 2.0 prompt mode {mode!r}")
        self.mode = mode
        self.test_menu = test_menu
        self.exam_cap = exam_cap
        self.empty_run = self.longest_run = self.reminders = 0
        self.first_reminder = None

    def observe(self, turn):
        if turn["phase"] != "workup":
            return
        items = turn.get("payload")
        empty = (turn.get("verb") in LIST_ACTIONS and isinstance(items, list) and bool(items)
                 and not turn.get("images") and turn.get("observation") == EMPTY_RESULT)
        self.empty_run = self.empty_run + 1 if empty else 0
        self.longest_run = max(self.longest_run, self.empty_run)

    @staticmethod
    def terminals(core, cfg, searches_done, wk_used, must_end):
        final, _ = core.terminal_menu_lines(cfg, "workup", cfg.min_asks, wk_used,
                                             searches_done, must_end=must_end)
        return "\n".join(([ABSTENTION] if cfg.allow_defer else []) + [final])

    def workup(self, core, cfg, ep, deck, steps, remaining, searches_done=0,
               images_pending=0, env=None, wk_used=0):
        history = core.render_facts(deck)
        if not any(fact["section"] == "Demographics" for fact in deck["known_facts"]):
            history = f"- demographics: {ep.demographics or '(not stated)'}\n{history}"
        unknown = ", ".join(deck["unknown_topics"]) or "(none)"
        history += f"\n- topics the patient could not answer: {unknown}"
        remind = self.mode == "adaptive" and self.empty_run >= 2
        if remind:
            self.reminders += 1
            if self.first_reminder is None:
                self.first_reminder = wk_used + 1
        left = max(0, cfg.max_searches - searches_done) if cfg.search_url else 0
        prompt = WORKUP.format(
            exams=", ".join(core.PE_MENU_MAP), tests=self.test_menu,
            specialists=", ".join(core.specialists(cfg.menu)),
            exam_cap=self.exam_cap(cfg),
            test_cap=min(env.max_categories, cfg.max_items_per_action),
            search=SEARCH.format(left=left) if left else "",
            terminals=self.terminals(core, cfg, searches_done, wk_used, remaining <= 0),
            history=history, log=core.render_workup_log(steps),
            awaiting=core.render_awaiting_line(env), remaining=remaining,
            reminder=REMINDER + "\n" if remind else "")
        if cfg.identity_anchor:
            prompt += core.identity_anchor_block(core._patient_tag(ep.pmcid), ep.demographics, False)
        return prompt

    def stamp(self, rec, digest):
        rec["budgets"].update(
            case_environment=f"gigpo_v2_{self.mode}", prompt_mode=self.mode,
            workup_prompt_sha256=digest, workup_prompt_later_sha256=digest,
            unavailable_wording=EMPTY_RESULT, public_later_results_hint=False,
            adaptive_rule="public_empty_orders" if self.mode == "adaptive" else "off",
            strict_after=None, strict_sticky=False,
            reminder_after=2 if self.mode == "adaptive" else None)
        rec["metrics"].update(empty_attempts_in_a_row_max=self.longest_run, strict_prompts=0,
                              strict_prompt_from=None, strict_skip_messages=0,
                              reminder_prompts=self.reminders, first_reminder=self.first_reminder)
        rec["metrics"].pop("unavailable_lines_reworded", None)


def policy_factory(runtime, mode):
    menu = "\n".join(f"{item['action']} — {item['description']}"
                     for item in runtime.harness.CHOOSER.doctor_catalog if item["function"] == "order_tests")
    # Identifies the prompt and observation implementation, menu, and selected mode.
    code_sha = implementation_sha()
    expected = os.environ.get("GIGPO_V2_POLICY_SHA")
    if expected and code_sha != expected:
        raise ValueError("GiGPO 2.0 worker prompt implementation differs from the launch manifest")
    digest = sha256(code_sha.encode() + b"\0" + menu.encode() + b"\0" + mode.encode()).hexdigest()
    return partial(PublicPolicy, mode, menu, runtime.harness.exam_cap), digest


def implementation_sha():
    policy = Path(__file__).resolve()
    sources = (policy, policy.parent / "core/clinical_timeline.py")
    return sha256(b"\0".join(p.read_text(encoding="utf-8").encode() for p in sources)).hexdigest()
