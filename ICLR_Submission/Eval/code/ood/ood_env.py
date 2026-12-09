"""The OOD environment — sp_consult with no integrity gate, WITHOUT editing it.

    import ood_env
    ood_env.install()          # then run sp_consult.main() exactly as usual

WHY A SEPARATE MODULE. `sp_consult.py` is the frozen environment: every number
in the paper is produced by the bytes that file has today, the SFT/RL tooling
shares it, and eval passes are still running against it. So the OOD
cross-benchmarks do not edit it — they patch the same way
`sp_consult_baseline.py` patches the request seam for per-pass seeds: rebind
one constant (seven without an evidence surface), wrap three functions, leave
the file alone.

WHAT THE OOD CORPORA NEED, AND WHY IT IS EXACTLY THIS MUCH (ood_evaluation, 2026-09-12)
--------------------------------------------------------------------------
AgentClinic MedQA and NEJM carry NO corrupted evidence and NO label for any
abstention: no case is designed to be abstained on and no study can be a
mismatch. So two things come off, and nothing else does:

  1. THE GATE TURN. `run_episode` opens one whenever `env.execute` hands back a
     non-empty `gate_assets`. The wrapper below marks those studies gate-passed
     (so a consult can read them straight away, which is what the gate verdict
     would have unlocked) and hands back an EMPTY list — so `run_episode` takes
     its own existing else-branch, attaches the images to the NEXT workup
     prompt, and never opens a gate turn. No line of `run_episode` is touched.
  2. THE GATE WORDING, in the image return line, in the consult validator's
     hint and in the workup menu's consult line. All three are literals pinned
     below: if a future edit to sp_consult moves them, `install()` raises
     instead of silently leaving the environment promising a check that never
     happens.
  3. ABSTENTION — OFF ENTIRELY, and not by this module. `run_ood.py` never
     passes `--allow-defer`, which is sp_consult's own supported path: the
     defer block renders nothing, `Env.validate` refuses the verb, the
     terminal set (workup menu AND the conclude menu) shrinks to
     `final_diagnosis`. With no OOK label an abstention could never be scored
     right, so the action is not offered at all. Versions 1-5 of this module
     withdrew only the `mismatch` FORM and kept an ook-only menu behind an
     `--abstention` switch; both are gone. What this module does instead is
     REFUSE to run an episode whose Config has `allow_defer=True`, so the
     abstention can never come back through a flag.
  4. `INTEGRITY_LINE_V3` — whose own last clause is "...is a mismatch
     abstention". No patch needed: `--no-integrity-hint` is already a flag, and
     `run_ood.py` pins it.
  5. MTMedDialog ONLY (`install(evidence_surface=False)`, automatic for
     `--dataset mtmeddialog`): the corpus records no examination, no studies
     and no figures, so the doctor's action set is ask / begin_workup /
     search / final_diagnosis and nothing else. `physical_examination`,
     `order_tests` and `consult_specialist` are stripped from the workup
     menu EXPLICITLY and the validator refuses them with the environment's
     own wording for an action a run does not have ("<verb> is not
     available in this run" — an uncharged no-op under
     rule_violation=noop). And no prompt may describe them either (Amber,
     2026-09-12: "all other does not fit"): the first-turn workup rules
     lose their PHYSICAL EXAMINATION and AUXILIARY TESTS sections, the
     brief rule its examine / escalate clauses, the menu's Rules sentence
     its category / pair / consult repeats and its "Not available in
     record." clause, the history menu's two terminal lines their
     examination and test wording, the workup prompt its "Already used" and
     "Studies awaiting interpretation" lines, the conclude prompt its
     awaiting line, and the validator's begin_workup-in-workup refusal its
     examination / test / consult hint. Every cut is a pinned trim of the
     frozen text (nothing is written anew) and `uninstall()` restores every
     constant. Records are stamped `budgets.evidence_surface = "none"`, so
     `contract_fingerprint` keeps that arm apart from the AgentClinic rows.
     v2 left the three actions on the menu and let the policy burn its
     workup turns into empty walls (191 of 206 in the 09-04 smoke).
  6. MedQA ONLY (`install(consult=False)`, automatic for `--dataset medqa`):
     the corpus has examination and test records but NO image study, and a
     specialist reads only returned image studies — so `consult_specialist`
     can never succeed there (the 2026-09-07 runs spent 30-67 turns per base
     arm on refused consults). The consult line comes off the workup menu,
     the validator refuses the verb the same way ("consult_specialist is not
     available in this run", an uncharged no-op), the menu's Rules sentence
     loses its "or consult", the "Studies awaiting interpretation" line
     leaves the workup and conclude prompts, and the begin_workup-in-workup
     refusal says "choose an examination, test, or terminal action".
     Examination and orders stay exactly as in the main table. Records are
     stamped `budgets.stripped_actions = ["consult_specialist"]` (MTMedDialog
     records carry all three verbs there).

THE 2026-09-11 HARNESS. `Env.validate` grew a `dropped=` keyword (the lenient
parser hands unresolved list items over instead of refusing them), which broke
the v5 wrapper's fixed signature on every call. The wrappers now forward every
argument verbatim (`*args, **kwargs`), so the next signature change cannot
break them the same way. The conclude phase (2026-09-09) renders its menu from
the same accessors the workup menu uses, so the gate clause and the abstention
block are already absent there; a pin checks the conclude menu carries no
integrity wording of its own.

EVERYTHING ELSE IS THE FROZEN CONTRACT: same verbs minus abstention, same
42-pair order menu, same 21 examination categories, same 8 specialists, same
budgets, same floors, same validator (rule_violation=noop, refusal_text=terse,
conclude_retry — pinned by the runner), same scorer.

REVERSIBLE AND PROVABLE. `install()` returns the state it replaced and
`uninstall()` puts it back, so a test can assert the frozen surfaces are
byte-identical before and after. Nothing is patched at import time.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for _p in (str(CODE), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sp_consult  # noqa: E402

# What every record collected under this patch is stamped with
# (`meta.harness`). Bumped when the environment the patch produces changes:
#   ood_env/1  v1-v5: gate off, mismatch form withdrawn, ook behind --abstention
#   ood_env/2  ood_evaluation (2026-09-12): gate off, NO abstention at all, conclude-phase harness
#              (rule_violation=noop, refusal_text=terse, conclude_retry pinned)
HARNESS_TAG = "ood_env/2"

# --------------------------------------------------------------------------- #
# The literals this module depends on, quoted from sp_consult.py.
# --------------------------------------------------------------------------- #
# Every one of them is checked at install() time. A pin that no longer matches
# is a HARD ERROR, not a warning: the failure it prevents is silent — an OOD
# run whose prompts still tell the doctor an integrity check is coming.

# `workup_menu` formats this slot into the consult line. Removed from the
# TEMPLATE rather than from the renderer: `str.format` ignores a keyword no
# field consumes, so `workup_menu` keeps passing `gate_clause=` unchanged.
GATE_CLAUSE_SLOT = "{gate_clause}"

# `Env._exam_or_tests`, the image return line.
ATTACH_NOTE = ("integrity check next; once it passes, consult the "
               "matching specialist for the written interpretation")
ATTACH_NOTE_NOGATE = ("consult the matching specialist for the written "
                      "interpretation")

# `Env.validate`, the consult_specialist refusal. The replacement is
# sp_consult's OWN wording for the same situation in a run with no gate — the
# `prompt_version < 2` branch of that very expression — so the doctor is never
# shown a sentence this project did not write. (Under rule_violation=noop +
# refusal_text=terse the doctor sees `terse_reason`'s clause, "no study is
# waiting for <dept>", and neither hint; the replacement still matters for
# `full` wording and for the `error` field of the turn.)
CONSULT_HINT = ("order the study first; it must pass the integrity "
                "check before a specialist reads it")
CONSULT_HINT_NOGATE = ("strict order-then-consult: order the relevant "
                       "examination or tests first")

# The three actions a corpus without an evidence surface cannot answer; stripped
# from the menu and refused by the validator under evidence_surface=False.
NO_EVIDENCE_VERBS = ("physical_examination", "order_tests", "consult_specialist")
# `workup_menu`'s template line that follows the three action lines
SEARCH_SLOT_LINE = "{search_module}"
# Order cap (Amber 2026-09-24 18:09 EDT, MedQA / NEJM): "at most 3 workup turns to order test and then 3 search budget".
# The env charges every executed workup action (orders AND searches) to max_workup_turns, so the runner sets
# max_workup_turns = order_cap + max_searches and this patch caps the EVIDENCE actions (examination / order / consult)
# at order_cap per episode: the validator refuses the (cap+1)-th as a rule no-op, the workup menu drops the three action
# blocks once the cap is spent, and the budget sentence reports both budgets. Searches keep their own max_searches.
ORDER_VERBS = NO_EVIDENCE_VERBS
ORDER_CAP_ERR = "the test-ordering budget ({cap} turns) is exhausted; search or give the final diagnosis"
BUDGET_SENTENCE = "You have {remaining_workup_turns} workup action(s) remaining (ceiling, not a target)."
BUDGET_RE = re.compile(r"You have \d+ workup action\(s\) remaining \(ceiling, not a target\)\.")
BUDGET_OPEN = ("You have {orders_left} test-ordering turn(s) (examination / order / consult) and {searches_left} "
               "search(es) remaining (ceilings, not targets).")
BUDGET_SPENT = ("Your {cap} test-ordering turns are spent: no more examinations, orders or consults; you may still "
                "search ({searches_left} left) or give the final diagnosis.")

# --------------------------------------------------------------------------- #
# evidence_surface=False: the prompt text that describes what the corpus does
# not have. Each cut is a pinned fragment of one sp_consult constant, which must
# occur EXACTLY ONCE there or install() refuses; the replacements are trims of
# the frozen sentences, never new guidance.
# --------------------------------------------------------------------------- #
# the sp_consult names rebound in that mode (WORKUP_MENU_C3 is rebound in both)
NO_EVIDENCE_NAMES = ("FINAL_DX_NOTE_HISTORY_C3", "BEGIN_WORKUP_LINE_C3",
                     "WORKUP_RULES_FULL", "WORKUP_RULES_BRIEF",
                     "WORKUP_TEMPLATE_V3", "CONCLUDE_TEMPLATE_V3")
# history menu: the early-stop note under final_diagnosis
HISTORY_FINAL_NOTE_CUT = (", examination, testing, or search.", " or search.")
# history menu: what begin_workup opens
BEGIN_WORKUP_CUT = ("the examination and test menus appear next turn.",
                    "the workup menu appears next turn.")
# first-turn workup rules: the general rule stays, everything from here on is
# examination and test guidance
RULES_FULL_TAIL = " Under-ordering loses"
RULES_FULL_TAIL_MUST_CONTAIN = ("PHYSICAL EXAMINATION", "AUXILIARY TESTS")
# later-turn workup rule: the first clause stays
RULES_BRIEF_TAIL = "; examine every system"
RULES_BRIEF_TAIL_MUST_CONTAIN = ("escalate tests",)
# the workup menu's Rules sentence
MENU_RULES_CUTS = (
    ("never repeat a category, pair, query, or consult already used",
     "never repeat a query already used"),
    ('; results come only from the case record and "Not available in record." '
     'is final', ""),
)
# the workup prompt's two record lines (the conclude prompt carries the second)
USED_LINE = "Already used (inadmissible, never repeat): {used_line}\n"
AWAITING_LINE = "Studies awaiting interpretation: {awaiting_line}\n"
# `Env.validate`, begin_workup emitted inside the workup: the full wording (terse
# mode says "not available in this phase" either way)
WORKUP_BEGUN_HINT = "choose an examination, test, consult, or terminal action"
WORKUP_BEGUN_HINT_NOEV = "choose a search or terminal action"
WORKUP_BEGUN_HINT_NOCONSULT = "choose an examination, test, or terminal action"
# consult_specialist alone (MedQA): the Rules sentence keeps its category /
# pair repeats and its "Not available in record." clause; only the consult goes
MENU_RULES_CUT_CONSULT = ("never repeat a category, pair, query, or consult already used",
                          "never repeat a category, pair, or query already used")
CONSULT_ONLY = ("consult_specialist",)

_STATE: dict[str, Any] | None = None


def _pin(condition: bool, what: str) -> None:
    if not condition:
        raise RuntimeError(
            f"ood_env: {what} no longer matches sp_consult.py. The OOD "
            "environment is a patch over the frozen harness, so a change there "
            "must be reflected here deliberately. Refusing to install a "
            "half-applied environment.")


# --------------------------------------------------------------------------- #
# the three wrapped functions
# --------------------------------------------------------------------------- #

def _make_execute(original, order_cap: int | None = None):
    def execute(self, verb: str, payload: Any, *args, **kwargs):
        """`Env.execute`, with the gate turn short-circuited.

        Two things happen to a batch of returned images that would otherwise
        have opened a gate turn: the studies are marked gate-passed — the exact
        state a `pass` verdict produces, and what `_pending_for` and the
        awaiting line read — and the batch is emptied, so `run_episode`'s own
        `if cfg.prompt_version >= 2 and gate_assets:` falls through to the
        branch that attaches the pictures to the NEXT workup prompt. The
        observation's promise of a check is rewritten to match."""
        obs, parts, extras = original(self, verb, payload, *args, **kwargs)
        if order_cap is not None and verb in ORDER_VERBS:
            self._ood_orders = getattr(self, "_ood_orders", 0) + 1     # executed evidence actions this episode
        assets = extras.get("gate_assets") or []
        if assets:
            self.note_gate(assets, "pass")
            extras["gate_assets"] = []
        if ATTACH_NOTE in obs:
            obs = obs.replace(ATTACH_NOTE, ATTACH_NOTE_NOGATE)
        return obs, parts, extras
    return execute


def _make_validate(original, stripped: tuple[str, ...] = (), order_cap: int | None = None):
    def validate(self, *args, **kwargs):
        """`Env.validate`, verbatim except for the gate hint — and the refusal
        of the actions this corpus's menu no longer offers (`stripped`: the
        three evidence verbs on MTMedDialog, the consult alone on MedQA).

        An action this run does not have is refused FIRST, in the environment's
        own words for that situation (cf. "search is not available in this run"
        when a run has no search server): the doctor is told the action does not
        exist, not that its payload was wrong. terse_reason keeps the sentence
        whole and forfeit_class says rule, so under rule_violation=noop it is an
        uncharged no-op. For every other verb the original runs and its verdict
        wins — every rejection keeps its exact wording and its exact precedence;
        the one edit is the consult refusal's pointer at a check this run never
        performs. Arguments are forwarded untouched: the 2026-09-11 harness added
        `dropped=` to this signature and a fixed-arity wrapper broke on every call."""
        verb = args[0] if args else kwargs.get("verb")
        if verb in stripped:
            return f"{verb} is not available in this run"
        if order_cap is not None and verb in ORDER_VERBS and getattr(self, "_ood_orders", 0) >= order_cap:
            return ORDER_CAP_ERR.format(cap=order_cap)         # forfeit_class -> rule: an uncharged no-op
        err = original(self, *args, **kwargs)
        if err is not None and CONSULT_HINT in err:
            return err.replace(CONSULT_HINT, CONSULT_HINT_NOGATE)
        if err is not None and stripped and WORKUP_BEGUN_HINT in err:
            hint = (WORKUP_BEGUN_HINT_NOEV if set(NO_EVIDENCE_VERBS) <= set(stripped)
                    else WORKUP_BEGUN_HINT_NOCONSULT)
            return err.replace(WORKUP_BEGUN_HINT, hint)
        return err
    return validate


def _make_run_episode(original, evidence_surface: bool = True,
                      stripped: tuple[str, ...] = (), order_cap: int | None = None):
    def run_episode(cfg, row, doctor, patient, *args, **kwargs):
        """`run_episode`, with the environment's identity stamped on the record
        and the no-abstention contract enforced.

        `budgets` is what every downstream reader — the exporters, the viewers,
        the replay — rebuilds a rollout's prompts from. A record collected
        without the gate whose budgets did not say so would replay against the
        gated menus, which is the one way this patch could corrupt an analysis
        long after the run. `harness` names the patch itself, so an OOD
        trajectory is never mistaken for an in-distribution one."""
        if getattr(cfg, "allow_defer", False):
            raise RuntimeError(
                "ood_env: Config.allow_defer is True. The OOD corpora carry no "
                "OOK / mismatch label, so no abstention can ever be scored; the "
                "runner never passes --allow-defer and this environment refuses "
                "to run with it.")
        rec = original(cfg, row, doctor, patient, *args, **kwargs)
        rec.setdefault("budgets", {})["integrity_gate"] = False
        if not evidence_surface:
            rec["budgets"]["evidence_surface"] = "none"
        if stripped:
            # the verbs this corpus's menu did not offer, named on the record
            # so a replay rebuilds the same menu and the fingerprint differs
            rec["budgets"]["stripped_actions"] = list(stripped)
        if order_cap is not None:
            rec["budgets"]["order_cap"] = int(order_cap)            # evidence actions per episode; searches separate
        rec.setdefault("meta", {})["harness"] = HARNESS_TAG
        return rec
    return run_episode


def _strip_rendered_evidence(text: str) -> str:
    """The RENDERED workup prompt without the three evidence action blocks: each block runs from its `<action>` line
    to the next `<action>` line (search or final_diagnosis). Absent verbs (the consult on MedQA) are skipped."""
    lines = text.split("\n")
    action_idx = [i for i, ln in enumerate(lines) if ln.startswith("<action>")]
    drop: set[int] = set()
    for verb in ORDER_VERBS:
        starts = [i for i in action_idx if lines[i].startswith(f"<action>{verb}")]
        _pin(len(starts) <= 1, f"the rendered workup menu's {verb} line")
        for a in starts:
            later = [i for i in action_idx if i > a]
            _pin(bool(later), "an action line after the evidence blocks (search or final_diagnosis)")
            drop.update(range(a, later[0]))
    return "\n".join(ln for i, ln in enumerate(lines) if i not in drop)


def _make_render_workup_prompt(original, order_cap: int):
    def render_workup_prompt(cfg, ep, deck, steps, remaining, searches_done=0, images_pending=0, env=None, wk_used=0):
        """`render_workup_prompt` under the order cap: the budget sentence names both budgets, and once the cap is
        spent the three evidence action blocks leave the menu (the validator refuses them anyway)."""
        text = original(cfg, ep, deck, steps, remaining, searches_done=searches_done, images_pending=images_pending,
                        env=env, wk_used=wk_used)
        used = getattr(env, "_ood_orders", 0) if env is not None else 0
        orders_left = max(0, order_cap - used)
        searches_left = max(0, cfg.max_searches - searches_done) if cfg.search_url else 0
        if orders_left == 0:
            text = _strip_rendered_evidence(text)
            sentence = BUDGET_SPENT.format(cap=order_cap, searches_left=searches_left)
        else:
            sentence = BUDGET_OPEN.format(orders_left=orders_left, searches_left=searches_left)
        _pin(len(BUDGET_RE.findall(text)) == 1, "the workup prompt's budget sentence")
        return BUDGET_RE.sub(lambda _m: sentence, text)
    return render_workup_prompt


def _strip_action_lines(template: str, verbs: tuple[str, ...]) -> str:
    """`WORKUP_MENU_C3` without the action lines of `verbs`. Each evidence
    action owns the lines from its `<action>` line up to the next action line
    (or the `{search_module}` slot): physical_examination carries its category
    menu, order_tests its pair menu, consult_specialist its department list.
    The block boundaries are pinned; `str.format` ignores the template fields
    that go with a removed block."""
    lines = template.split("\n")
    starts: dict[str, int] = {}
    for verb in NO_EVIDENCE_VERBS:
        idx = [i for i, ln in enumerate(lines) if ln.startswith(f"<action>{verb}")]
        _pin(len(idx) == 1, f"the workup menu's {verb} line")
        starts[verb] = idx[0]
    slot = [i for i, ln in enumerate(lines) if ln.startswith(SEARCH_SLOT_LINE)]
    _pin(len(slot) == 1, "the workup menu's {search_module} slot")
    _pin(slot[0] > max(starts.values()),
         "the order of the workup menu's action lines (search slot last)")
    bounds = sorted(starts.values()) + slot
    drop: set[int] = set()
    for verb in verbs:
        a = starts[verb]
        b = min(i for i in bounds if i > a)
        drop.update(range(a, b))
    return "\n".join(ln for i, ln in enumerate(lines) if i not in drop)


def _strip_evidence_actions(template: str) -> str:
    """The MTMedDialog menu: all three evidence actions gone."""
    return _strip_action_lines(template, NO_EVIDENCE_VERBS)


def _cut(text: str, old: str, new: str, where: str) -> str:
    """Replace a pinned fragment that must occur exactly once."""
    _pin(text.count(old) == 1, f"{where} ({old[:48]!r})")
    return text.replace(old, new)


def _no_evidence_texts(menu: str) -> dict[str, str]:
    """The prompt constants of a run with no evidence surface, cut from the
    CURRENT sp_consult text (`menu` = the workup menu with the gate clause and
    the three action lines already gone). Nothing is patched here: every cut
    is checked first, so a sentence that moved in sp_consult.py makes
    `install()` refuse whole rather than leave the doctor a rule about
    examinations that do not exist."""
    head, sep, tail = sp_consult.WORKUP_RULES_FULL.partition(RULES_FULL_TAIL)
    _pin(bool(sep) and all(m in tail for m in RULES_FULL_TAIL_MUST_CONTAIN),
         "the first-turn workup rules (general rule, then the examination "
         "and test sections)")
    brief, sep, tail = sp_consult.WORKUP_RULES_BRIEF.partition(RULES_BRIEF_TAIL)
    _pin(bool(sep) and all(m in tail for m in RULES_BRIEF_TAIL_MUST_CONTAIN),
         "the brief workup rule")
    for old, new in MENU_RULES_CUTS:
        menu = _cut(menu, old, new, "the workup menu's Rules sentence")
    workup = _cut(sp_consult.WORKUP_TEMPLATE_V3, USED_LINE, "",
                  "the workup prompt's used line")
    workup = _cut(workup, AWAITING_LINE, "", "the workup prompt's awaiting line")
    return {
        "FINAL_DX_NOTE_HISTORY_C3": _cut(sp_consult.FINAL_DX_NOTE_HISTORY_C3,
                                         *HISTORY_FINAL_NOTE_CUT,
                                         "the history menu's early-stop note"),
        "BEGIN_WORKUP_LINE_C3": _cut(sp_consult.BEGIN_WORKUP_LINE_C3,
                                     *BEGIN_WORKUP_CUT,
                                     "the history menu's begin_workup line"),
        "WORKUP_RULES_FULL": head,
        "WORKUP_RULES_BRIEF": brief + ".",
        "WORKUP_MENU_C3": menu,
        "WORKUP_TEMPLATE_V3": workup,
        "CONCLUDE_TEMPLATE_V3": _cut(sp_consult.CONCLUDE_TEMPLATE_V3,
                                     AWAITING_LINE + "\n", "",
                                     "the conclude prompt's awaiting line"),
    }


# --------------------------------------------------------------------------- #
# install / uninstall
# --------------------------------------------------------------------------- #

def _no_consult_texts(menu: str) -> dict[str, str]:
    """The prompt constants of a run whose only missing action is the consult
    (MedQA: no image study exists for a specialist to read): the Rules
    sentence loses its consult clause, the workup and conclude prompts their
    awaiting line. Examination and orders, their rules block and their
    "Already used" line stay verbatim."""
    menu = _cut(menu, *MENU_RULES_CUT_CONSULT, "the workup menu's Rules sentence")
    return {
        "WORKUP_MENU_C3": menu,
        "WORKUP_TEMPLATE_V3": _cut(sp_consult.WORKUP_TEMPLATE_V3, AWAITING_LINE, "",
                                   "the workup prompt's awaiting line"),
        "CONCLUDE_TEMPLATE_V3": _cut(sp_consult.CONCLUDE_TEMPLATE_V3, AWAITING_LINE + "\n", "",
                                     "the conclude prompt's awaiting line"),
    }


def install(evidence_surface: bool = True, consult: bool = True, order_cap: int | None = None) -> dict:
    """Patch sp_consult in place for an OOD run. Refuses to double-install
    rather than nesting wrappers. `evidence_surface=False` (MTMedDialog) also
    strips the three evidence actions from the menu, refuses them, and trims
    every prompt sentence that describes them; `consult=False` (MedQA) strips
    the consult alone — the corpus has no image study for a specialist to
    read — and leaves examination and orders as they are. Every pin is checked
    before anything is rebound, so a refusal leaves sp_consult untouched."""
    global _STATE
    if _STATE is not None:
        raise RuntimeError("ood_env.install() called twice")

    _pin(GATE_CLAUSE_SLOT in sp_consult.WORKUP_MENU_C3,
         f"the workup menu's {GATE_CLAUSE_SLOT} slot")
    _pin(_source_contains(sp_consult, ATTACH_NOTE), "the image return line")
    _pin(_source_contains(sp_consult, CONSULT_HINT), "the consult hint")
    # the conclude menu (2026-09-09) is composed from the same accessors the
    # workup menu uses (`defer_module`, `terminal_menu_lines`,
    # `contract3_trailer`): no gate clause of its own, nothing to strip. If it
    # ever grows one, this patch is incomplete and must say so.
    _pin("{defer_line}" in sp_consult.CONCLUDE_MENU_C3
         and "integrity" not in sp_consult.CONCLUDE_MENU_C3.lower()
         and "mismatch" not in sp_consult.CONCLUDE_MENU_C3.lower(),
         "the conclude menu (no gate wording expected)")
    _pin(hasattr(sp_consult.Env, "note_gate"), "Env.note_gate")
    if order_cap is not None:
        _pin(int(order_cap) > 0, "order_cap must be a positive number of evidence actions")
        _pin(BUDGET_SENTENCE in sp_consult.WORKUP_TEMPLATE_V3, "the workup prompt's budget sentence")

    stripped: tuple[str, ...] = (NO_EVIDENCE_VERBS if not evidence_surface
                                 else CONSULT_ONLY if not consult else ())
    state = {
        "WORKUP_MENU_C3": sp_consult.WORKUP_MENU_C3,
        **{name: getattr(sp_consult, name) for name in NO_EVIDENCE_NAMES},
        "Env.execute": sp_consult.Env.execute,
        "Env.validate": sp_consult.Env.validate,
        "run_episode": sp_consult.run_episode,
        "render_workup_prompt": sp_consult.render_workup_prompt,
        "evidence_surface": bool(evidence_surface),
        "stripped": stripped,
        "order_cap": order_cap,
    }

    menu = sp_consult.WORKUP_MENU_C3.replace(GATE_CLAUSE_SLOT, "")
    texts: dict[str, str] = {}
    if not evidence_surface:
        _pin(_source_contains(sp_consult, WORKUP_BEGUN_HINT),
             "the begin_workup-in-workup refusal")
        texts = _no_evidence_texts(_strip_action_lines(menu, NO_EVIDENCE_VERBS))
        menu = texts.pop("WORKUP_MENU_C3")
    elif not consult:
        _pin(_source_contains(sp_consult, WORKUP_BEGUN_HINT),
             "the begin_workup-in-workup refusal")
        texts = _no_consult_texts(_strip_action_lines(menu, CONSULT_ONLY))
        menu = texts.pop("WORKUP_MENU_C3")

    _STATE = state
    sp_consult.WORKUP_MENU_C3 = menu
    for name, text in texts.items():
        setattr(sp_consult, name, text)
    sp_consult.Env.execute = _make_execute(state["Env.execute"], order_cap)
    sp_consult.Env.validate = _make_validate(state["Env.validate"], stripped, order_cap)
    sp_consult.run_episode = _make_run_episode(state["run_episode"], evidence_surface, stripped, order_cap)
    if order_cap is not None:
        sp_consult.render_workup_prompt = _make_render_workup_prompt(state["render_workup_prompt"], int(order_cap))
    return dict(state)


def uninstall() -> None:
    """Undo `install()`. Exists so a test can prove the frozen surfaces come
    back byte-identical — a patch you cannot take off is a fork."""
    global _STATE
    if _STATE is None:
        return
    sp_consult.WORKUP_MENU_C3 = _STATE["WORKUP_MENU_C3"]
    for name in NO_EVIDENCE_NAMES:
        setattr(sp_consult, name, _STATE[name])
    sp_consult.Env.execute = _STATE["Env.execute"]
    sp_consult.Env.validate = _STATE["Env.validate"]
    sp_consult.run_episode = _STATE["run_episode"]
    sp_consult.render_workup_prompt = _STATE["render_workup_prompt"]
    _STATE = None


def installed() -> bool:
    return _STATE is not None


def evidence_surface() -> bool | None:
    """The mode of the current install (None when not installed)."""
    return None if _STATE is None else bool(_STATE["evidence_surface"])


def order_cap() -> int | None:
    """The evidence-action cap of the current install (None when not installed or uncapped)."""
    return None if _STATE is None else _STATE["order_cap"]


def stripped_actions() -> tuple[str, ...] | None:
    """The verbs the current install took off the menu (None when not
    installed; () for the full NEJM surface)."""
    return None if _STATE is None else tuple(_STATE["stripped"])


def _source_contains(module, literal: str) -> bool:
    """Is this literal still in the module's source?

    Both pinned sentences are built by string CONCATENATION inside a function,
    so they exist nowhere as a single constant to compare against — the source
    is the only place to look. Read once and memoised."""
    flat = getattr(_source_contains, "_flat", None)
    if flat is None:
        src = Path(module.__file__).read_text(encoding="utf-8")
        # rejoin adjacent string literals ("abc "\n  "def" -> "abc def"), which
        # is what the interpreter does, then collapse whitespace
        flat = " ".join(re.sub(r'["\']\s*\n\s*["\']', "", src).split())
        _source_contains._flat = flat
    return " ".join(literal.split()) in flat
