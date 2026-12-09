"""nogate_run.py — the staged environment ordered by category, with NO integrity-check turn, behind the frozen launcher.

    python nogate_run.py [--arm own|decision] [--prompt FILE] [--replay RUN_DIR] [--patient-batch] [--no-images] \
        --order-level hospital --test-catalog <json> --max-categories 3 --baseline --doctor-model M \
        --doctor-base-url http://127.0.0.1:18100/v1 --patient-model gpt-6-luna --profiles P --out DIR ...

Every flag after the first line is staged_consult's (and, after --baseline, run_baseline's). Nothing under Eval/code,
nothing in stepper.py / category_only.py and no notebook is edited: this process rebinds names of the frozen modules
at run time, as scripts/run_luna.py and notebooks/category_only.py do.

WHAT IS DIFFERENT FROM THE FROZEN STAGED RUN
1. An order is categories only (notebooks/category_only.py: CategoryEnv, parse_order, NAME_BEFORE_DASH on): each
   category returns what the record holds under it; at most --max-categories per order; no test prompt.
2. No integrity check. In the frozen loop an order that returns a picture is followed by a GATE TURN (the doctor is
   shown the picture and must answer pass / mismatch; a specialist may read the study only after a pass, and a
   "mismatch" ends the episode). Here a returned study is readable by its specialist at once: NoGateEnv marks it as
   passed when it is returned and hands the loop no gate. The picture then rides on the next workup prompt — the
   frozen loop's own behaviour when no gate follows (--no-images: it is not shown at all). An answer
   `abstention: mismatch` is refused as off the menu (the prompt lists no such action; --allow-mismatch: the frozen
   rule, it ends the episode). --keep-gate is the control: the frozen gate, same order level, same prompt.
3. The workup prompt is ONE text (--prompt, a Jinja template): the user's Initial_Workup_PROMPT with the search
   action. It is filled the way stepper.py fills CATEGORY_PROMPT: the frozen workup prompt of the turn is rendered
   from a template of markers, and its fields (history_facts, workup_log, used_line, awaiting_line,
   remaining_workup_turns) go into the text, with first_workup_turn, max_categories, searches_left, searches_done.
   The interview prompt is the frozen code's. So is the concluding prompt (sent when the workup turns are used
   up), less the mismatch abstention this environment refuses: its action line and its two lines of guidance go
   (conclude_prompt; kept with --allow-mismatch or --keep-gate). Until 2026-12-05 22:40 EST they were still sent:
   29 episodes of runs/sp_consult_82_guard_100 ended on a concluding prompt that listed the action.
4. --arm decision: when the doctor's action is an order of tests or a physical examination, the order-tools decision
   model (decision.py) names the items from the interview, the results so far and the doctor's reasoning of this
   turn; its names take the place of the list the doctor wrote (most probable first, none that is closed, at most
   the limit of one action). When it names nothing admissible, the doctor's own list stands. The verb is always
   the doctor's. --arm own: the doctor's action is run as written.
   A guard model (--decision-checkpoint analysis/order_tools_skip_20261205/models/archived_medium_guard.pt, since
   2026-12-05 21:21 EST) is also given the order ledger — what the environment accepted in the earlier turns —
   and leaves those out itself. Its answer Skip (nothing new to order) is BINDING since 2026-12-05 23:25 EST
   (Amber: "让 Skip 生效"): the doctor's order or examination of that answer is not carried out. The environment
   reports the outcome of this attempt and asks the doctor to answer again in the same turn. If retries run out,
   the workup log records the outcome of the last attempt. A list with nothing left to run gets the list
   validator's explanation.
   What the doctor is told after the outcome (Amber 2026-12-06 02:06 EST: "skip如果生效，doctor agent会收到
   carefully reevaluate xxxx, 让doctor agent 生成一个更深入的reasoning and clinical assessment， 提高reponse token
   上限"): REEVALUATE asks which next step would help the patient most, how plausible findings would affect that
   decision, and what would support concluding the workup. The answers that follow it may be --reevaluate-max-tokens long
   (default 8000; the frozen limit of every other answer is cfg.max_output_tokens, 4000). --no-reevaluate: the
   message of 2026-12-06 01:08 EST ("... Respond with <reasoning> and one <action>."), no longer answer.
   --doctor-max-tokens N (Amber 2026-12-06 03:50 EST: "提高reponse token到5000 token"): EVERY answer of the doctor
   may be N long, in every phase, not only those after REEVALUATE (0, the default: the frozen 4000).
   --skip-advisory: the rule of runs/sp_consult_82_guard_100 — Skip is "names nothing", the doctor's own action
   goes to the environment as written. `skip`, `skip_binding` and `n_ledger` of order_entry.jsonl say when.
   --exam-cap: examination systems in one physical_examination action (default 3; Amber 2026-12-06 02:06 EST:
   "改成3个体检系统"). One number for the decision model's list, for the doctor's own list (the environment runs
   the first N it can and says which were not taken; the frozen limit is 4) and for the prompt ({{ max_exams }}).
   --exam-cap 4: the limits of every run before that.
8. A prompt that adapts to how the doctor is doing in THIS episode (Amber 2026-12-06 02:06 EST: "如果doctor agent
   tends to over workup。 Add this to the prompt ... We are making prompt adaptive to agent performance"). The
   workup template is given `over_workup`: false until the guard decision model has answered Skip to
   --over-workup-after of the doctor's orders or examinations of the episode (default 2: it was asked to
   reevaluate once and ordered again), true in every workup prompt after that. What the prompt says then is in the
   prompt file, under {% if over_workup %} (prompts/sp_consult_82_adaptive.*: her sections CHOOSING THE NEXT
   ACTION / WHEN TO FINISH). 0: true from the first workup turn; negative: never. A prompt file that does not
   name the field is rendered as before. metrics.decision_skips and metrics.over_workup_prompt_from (the workup
   turn whose prompt first carried the text) of each record say what happened.
5. --patient-batch: every patient request goes through the OpenAI Batch API (Eval/code/batch_gateway.py): the
   episodes run side by side on threads, each parks its request, a wave is shipped as one batch job when no new
   request has arrived for --wave-idle seconds, and each episode goes on when its answer is back. Needs
   --workers >= the number of episodes to be worth it. Without the flag the patient is called directly.
   A patient model matching ^gpt-6 is sent no `temperature` (it takes the default only), as in run_luna.py.
6. --replay RUN_DIR: an interview exchange (doctor or patient, phase "history") that RUN_DIR/dialogue.jsonl holds
   with exactly the same messages is answered from that file, with no model call. An arm started on another arm's
   run thus gets the same interviews, and only its workups are new. (--replay-strict: an exchange the file does
   not hold stops the episode instead of calling a model.)
7. An item the record holds nothing under is said as "<item>: This test is not available." (an examination: "This
   examination is not available."), not as the frozen "<item>: Not available in record." — in EVERY arm and variant
   of this launcher (own, decision, --all-stages, --keep-gate, course_notice.py), since Amber 2026-12-05 04:04 EST:
   "change the not available in record to the test is not available to all env first, so that we do not make same
   change again and again". The wording is defined once, in na_wording.py; the frozen code still writes its own
   line, which is reworded where the environment hands the result over (NoGateEnv.execute), and a prompt file that
   quotes the frozen wording in a rule is reworded when it is rendered. Nothing else changes: the same item is
   closed, the same turn is spent, `turns[].staged` is the same. --frozen-wording (FROZEN_WORDING=1 of
   scripts/run_nogate.sh): the frozen line, as in every run before that.
9. Every name written in a list is read (list_reading.py; Amber 2026-12-06 18:23 EST: "fix this first", on the
   orders where the decision model selected a category and the environment did not run it). The frozen reader
   joins neighbouring pieces of a comma list whenever every word of them lies in one name of the list: of
   `Imaging/Ultrasonography, Imaging/Doppler and vascular ultrasonography` (and of `Diagnostic procedures/Diagnostic
   sampling, Diagnostic procedures/Image-guided sampling`), in either order, it kept the longer name alone, with no
   word to the doctor — whoever wrote the list, the doctor or the decision model (46 lists of the runs of this
   folder until then, 19 of them in runs/sp_consult_82_adaptive_200). Here a piece that is a name by itself is
   never swallowed; nothing else of the reading changes. In EVERY arm and variant of this launcher.
   --frozen-list-reading (FROZEN_LIST_READING=1 of scripts/run_nogate.sh): the frozen reader, as in every run
   before 2026-12-06 19:00 EST. `list_reading` of launcher.json and of a record's budgets says which.
10. A name that is not on the list is read by the order list itself (list_reading.py, rule 2; Amber 2026-12-06
   20:03 EST, on `Imaging/PET` read as Imaging/Nuclear medicine: "fix env issue. why this happen?"). The doctor
   often writes its own name for a category — the group and a word of the category's description: `Imaging/PET`,
   `Imaging/CT`, `Imaging/Ultrasound`. The frozen reader reads such a name with rules made for sp_consult's own
   categories (a table of everyday names, "every word of it lies in one name", "what follows the last slash").
   On the 82 categories of this list those rules read `Imaging/PET` right, carried out `Imaging/CT` as Imaging/CT
   angiography and venography and `Imaging/PET/CT` as Imaging/Computed tomography with no word to the doctor (72
   names in the eight runs of this folder until then), kept the last of `A; B` alone, and did not read
   `Imaging/Ultrasound` at all (the list files "Ultrasound — Abdomen" ... under Imaging/Ultrasonography). Here a
   name that is no category is first looked up among the TESTS of the order list — it is read as the one
   category that lists a test of that name — and only then by the frozen rules; `;` and ` and ` before a group
   separate names as `,` does. In EVERY arm and variant of this launcher. --frozen-names (FROZEN_NAMES=1 of
   scripts/run_nogate.sh): point 9 alone. `list_reading` of launcher.json: "list_names" (both), "whole_names"
   (point 9 alone), "frozen".
11. --all-stages all returns the later findings of a PHYSICAL EXAMINATION with the first ones too (Amber 2026-12-06
   20:05 EST: "现在环境的设定不是一次性把所有pre-treatment和post-treatment的结果都给了"). Until then the flag put together the
   stages of the test categories only: an examination system the case records at two points in time (9 of the 783
   examined in runs/sp_consult_82_adaptive_200) still gave one of them per order, and the guard decision model,
   which leaves out everything ordered before, then refused the order that would have returned the second.
   `all`: every test category and every examination system; `tests`: the test categories only (what `all` did
   in every run before 2026-12-06 22:00 EST); `examinations`: the examination systems only; or their names.
   `all_stages_examinations` of launcher.json and of a record's budgets: true when the examinations are in.
12. STRICT MODE (Amber 2026-12-07 10:55 EST: "AT most 3 categroies, 连续两次有skip或者全部order的tests或者exams显示not
   available就用更严格的prompt和更长的reasoning，要求模型carefully reevluate + deep thinking， + thorough clinical
   assessment and reasoning"). The environment counts the doctor's EMPTY ATTEMPTS IN A ROW: an order or examination
   the decision model answered Skip to (binding: it was not carried out), or one that was carried out and of which
   no item returned a result (every item "not available"). An order or examination that returns at least one
   result sets the count back to 0; no other action (search, consultation, a refused answer of another kind) moves
   it. From --strict-after of them in a row (default 2) until the count is back at 0 the doctor is in strict mode:
     - the workup template is given `strict` = true and `strict_text` = strict_text() (STRICT_LEAD + the points of
       REEVALUATE: carefully reevaluate, think deeply, a thorough clinical assessment, longer than before); what
       the prompt says then is in the prompt file (prompts/sp_consult_82_strict.*: her sections CHOOSING THE NEXT
       ACTION / WHEN TO FINISH and that text in the closing instruction). A prompt file that names neither field
       is rendered as before;
     - a Skip that brings the count to the limit or beyond is answered with the outcome + strict_text(); a Skip
       under the limit with the outcome + SKIP_PLAIN (no longer with REEVALUATE at every Skip);
     - the answers written in strict mode may be --reevaluate-max-tokens long (default 8000).
   --strict-sticky: once reached, strict mode stays for the rest of the episode. --strict-after 0: the rule of
   2026-12-06 03:50 EST to 2026-12-07 (REEVALUATE after every binding Skip, no strict mode). --no-reevaluate: neither.
   `over_workup` (point 8) is untouched: it still follows the number of Skips of the episode, for the prompt files
   that name it. metrics.empty_attempts_in_a_row_max, metrics.strict_prompts, metrics.strict_prompt_from and
   metrics.strict_skip_messages of each record, `strict` of a dialogue.jsonl row and `empty_run` of an
   order_entry.jsonl row say what happened. At most 3 test categories an order and 3 examination systems an
   examination: --max-categories 3 (the default of scripts/run_nogate.sh) and --exam-cap 3, as before.
13. NO L3 IN THE DOCTOR'S PROMPT (Amber 2026-12-07 12:58 EST: "医生收到的prompt里面不应该有L3。 L3是指给decision
   model"). In --arm decision the doctor's menu is written by decision.clinical_workup_template from the decision
   model's menu; that menu holds L3 test names (three a category in today's checkpoint), and the doctor's prompt
   carried them as a line "L3 tests: a | b | c" under each category plus guidance sentences about L3. Now the
   doctor's menu is each category with its description only (the template is given the menu without its L3
   names, so it also chooses the guidance text that does not speak of L3), and a prompt that still holds "L3"
   after that is refused at the start. The decision model is NOT touched: it keeps the menu and the vectors it was
   fitted with (--category-descriptions-only is another thing: it re-encodes the decision model's own menu
   without L3). --doctor-sees-l3: the prompt as the launcher wrote it from 2026-12-06 evening to 2026-12-07
   12:58 EST (no run on a real model was made with it). `doctor_sees_l3` of launcher.json.

FILES in --out beside the frozen ones: dialogue.jsonl (every exchange: the messages as sent, the answer handed to
the environment, `doctor_raw` when the decision model rewrote it, `replayed`), order_entry.jsonl (--arm decision:
one row per order or examination the model looked at), order_audit.jsonl (run_luna's), launcher.json, batch_jobs.json.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import inspect
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent                 # nogate_cov_20261204
RUN = HERE.parent                                      # runs/staged_hospital_1023
CODE = RUN.parents[1] / "code"                         # Eval/code
sys.dont_write_bytecode = True
for _p in (HERE, RUN / "scripts", RUN / "notebooks", CODE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import jinja2                    # noqa: E402
import sp_consult as S           # noqa: E402
import staged_consult as G       # noqa: E402
import batch_gateway as bg       # noqa: E402
import run_luna as L             # noqa: E402  (its audit() and its plain-text view of a message; its main() is not run)
import category_only as co       # noqa: E402  (imports stepper; neither is edited)
import na_wording as W           # noqa: E402  (how an unavailable item is said to the doctor: the one definition)
import list_reading as R         # noqa: E402  (every name written in a list is read: the one definition)

PATIENT_NO_TEMPERATURE = re.compile(r"^gpt-6")
REJECTED = re.compile(r"\ARejected: (?P<err>.*)\. Output your <reasoning> and one corrected <action> only\.\Z", re.S)
OVER_CAP_NOTE = re.compile(r"\Aat most \d+ per action: (.+) not taken\Z")       # sp_consult.Env.prepare_list
EXAM_ACTION = re.compile(r"\s*physical[_ ]examination\s*[:：]", re.I)
TAGS = re.compile(r"</?(?:think|thinking|reasoning)>", re.I)
EXAM_CAP = 3                     # examination systems in one action: the decision model's list, the doctor's own, the prompt
REEVALUATE_MAX_TOKENS = 8000     # the answers of a turn after a binding Skip (the frozen limit: cfg.max_output_tokens, 4000)
OVER_WORKUP_AFTER = 2            # Skips of the decision model in an episode from which the prompt is given over_workup
STRICT_AFTER = 2                 # empty attempts in a row (Skip, or every item not available) from which strict mode is on

# the frozen observation line of a returned picture, and what it says here
GATE_WORDS = "integrity check next; once it passes, consult the matching specialist for the written interpretation"
NO_GATE_WORDS = "consult the matching specialist for the written interpretation"
# (regular expression, replacement) on every message sent to the doctor, after category_only's own REWRITES
NOGATE_REWRITES = [
    (r"order the study first; it must pass the integrity check before a specialist reads it", "order the study first"),
    (r"no gate-passed studies awaiting interpretation", "no studies awaiting interpretation"),
]
MISMATCH_ERR = ("abstention: mismatch is not an action of this consultation: returned studies are not "
                "integrity-checked here; choose one of the admissible actions")
# A binding Skip describes the outcome of this attempt, including in the workup log if retries run out.
SKIP_ERR = {
    "order_tests": "no tests were ordered on this attempt",
    "physical_examination": "no physical examination was performed on this attempt",
}
# The retry asks for the clinical decision, the evidence that bears on it, and the value of the chosen action.
REEVALUATE = (
    "Carefully reevaluate this case step by step. In <reasoning>, begin your clinical assessment with a one-sentence "
    "summary of the presentation, time course, and acuity. State the leading diagnosis and weigh any credible "
    "alternative that would change care, especially one for which delay matters. Which findings best distinguish "
    "those possibilities? Update your working diagnosis using the patient's history, documented negatives, "
    "and prior results. "
    "Address any important finding the leading diagnosis leaves unexplained. Treat unassessed findings and "
    "unavailable or pending results as unknown.\n\n"
    "Identify the decision that matters now. Compare your preferred next step with the best available alternative, "
    "weighing urgency, patient burden, and the consequences of missing or falsely suggesting disease. If you seek "
    "more information, say how likely the condition is before testing and how the timing and reliability of the "
    "investigation affect what two plausible results would mean for the next decision. For a combined request, "
    "explain why each item is needed now. If one item depends on the result of "
    "another, choose the first step.\n\n"
    "If you conclude the workup, state what diagnosis the evidence supports, how specific you can be, and why "
    "further evaluation is unlikely to change that judgment. End with exactly one admissible <action> that matches "
    "your assessment."
)
SKIP_PLAIN = "Respond with <reasoning> and one <action>."         # --no-reevaluate: the message of 2026-12-06 01:08 EST
# Strict mode (point 12 of this file's head): what the doctor is told once --strict-after orders or examinations in
# a row were not carried out (Skip) or returned no result. STRICT_LEAD says why and asks for the deeper and longer
# reasoning; the points the assessment must work through are those of REEVALUATE, in its own words.
STRICT_LEAD = (
    "Your recent requests for tests or examinations added no new information. Carefully reevaluate this case before "
    "you act again, thinking deeply and step by step. Your <reasoning> must now be a thorough clinical assessment, "
    "longer and more detailed than before, that works through every point below."
)
REEVALUATE_OPENING = "Carefully reevaluate this case step by step. "


def strict_text() -> str:
    """The text of strict mode: the same words in the workup prompt (`strict_text`) and after a Skip."""
    points = REEVALUATE[len(REEVALUATE_OPENING):] if REEVALUATE.startswith(REEVALUATE_OPENING) else REEVALUATE
    return STRICT_LEAD + "\n\n" + points
# what the frozen concluding prompt says of that abstention (prompts.ABSTENTION_LINES, ABSTENTION_GUIDANCE): its
# action line and its two lines of guidance, each once in the menu above "Patient history:"
CONCLUDE_MISMATCH = (
    "<action>abstention: mismatch — [modality / anatomy]</action>\n\n",
    "Use mismatch only when a returned study is untrustworthy because it conflicts with the ordered modality or "
    "anatomy.\nAn unexpected clinical finding is not, by itself, a mismatch.\n\n",
)
CASE_PART = "\nPatient history:\n"
# what the frozen code fills into its workup template at every turn (stepper.CONTEXT_FIELDS)
CONTEXT_FIELDS = ("rules_module", "action_menu", "history_facts", "workup_log", "used_line", "awaiting_line",
                  "remaining_workup_turns", "integrity_module")
MARKED = "".join(f"\x1e{name}\x1f{{{name}}}" for name in CONTEXT_FIELDS) + "\x1e"

_LOCK = threading.Lock()
_TPL_LOCK = threading.Lock()
_TL = threading.local()
_COUNT = collections.Counter()
OWN: argparse.Namespace | None = None
OUT: Path | None = None
TEMPLATE = None                  # the workup prompt, compiled
TEMPLATE_LATER = None            # --prompt-later: the text of turn 2 onward (None: TEMPLATE serves every workup turn)
PROMPT_TEXT = ""
PROMPT_SHA = ""
PROMPT_LATER_TEXT = ""
PROMPT_LATER_SHA = ""
ADAPTIVE = "over_workup"         # the template field of point 8; a prompt file that names it is an adaptive one
# point 13: no L3 in the doctor's prompt. decision.clinical_workup_template's repeat sentence (put in for a prompt
# file that holds the frozen repeat rule) names L3: the same sentence in words the doctor's menu has.
L3_WORD = re.compile(r"\bL3\b")
L3_REPEAT = "A new L3 name within a previously ordered category counts as the same category."
NO_L3_REPEAT = "Another test of a previously ordered category counts as the same category."
STRICT = "strict"                # the template field of point 12 (true in strict mode), with `strict_text`
STRICT_FIELD = re.compile(r"\{%-?\s*(?:if|elif)\s+(?:not\s+)?strict\b|\{\{-?\s*strict_text\b")   # a prompt file that reads them
CHOOSER = None                   # decision.Chooser when --arm decision
TOGETHER: set[str] = set()       # --all-stages: what is returned whole at its first order (lower case; see together())
ALL_KINDS = ("all", "tests", "examinations")       # --all-stages: everything / every test category / every examination
GATEWAY = None                   # batch_gateway.BatchGateway once a patient request has gone through it
REPLAY: dict[tuple, list] = {}   # (case, agent, key of the messages) -> the answers on file, in file order
_REAL: dict[str, object] = {}    # frozen functions this module took the place of


def own_flags(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--arm", choices=("own", "decision"), default="own")
    p.add_argument("--prompt", type=Path, default=HERE / "prompts" / "Initial_Workup_PROMPT_search.txt")
    p.add_argument("--prompt-later", type=Path, default=None,
                   help="the workup prompt of turn 2 onward, as a file of its own; --prompt is then the text of the "
                        "first workup turn only (without this flag --prompt serves every workup turn)")
    p.add_argument("--replay", type=Path, default=None)
    p.add_argument("--replay-strict", action="store_true",
                   help="an interview exchange the replay file does not hold is an error, not a model call")
    p.add_argument("--patient-batch", action="store_true")
    p.add_argument("--wave-idle", type=float, default=30.0)
    p.add_argument("--wave-poll", type=float, default=20.0)
    p.add_argument("--no-images", action="store_true")
    p.add_argument("--keep-gate", action="store_true",
                   help="the control: the integrity gate stays as the frozen code has it (same order, same prompt)")
    p.add_argument("--allow-mismatch", action="store_true",
                   help="with the gate off, still let `abstention: mismatch` end the episode (the frozen rule)")
    p.add_argument("--decision-checkpoint", type=Path, default=None)
    p.add_argument("--category-descriptions-only", action="store_true",
                   help="In the decision arm, present each test category with its clinical description only")
    p.add_argument("--doctor-sees-l3", action="store_true",
                   help="--arm decision: the doctor's menu carries the decision model's L3 test names again (the "
                        "launcher of 2026-12-06 evening to 2026-12-07 12:58 EST). Default: the doctor's prompt holds "
                        "no L3 — the L3 names are the decision model's (point 13 of this file's head)")
    p.add_argument("--skip-advisory", action="store_true",
                   help="--arm decision with a guard model: its answer Skip does not stop the order — the doctor's "
                        "own action goes to the environment as written (every run before 2026-12-05 23:25 EST); "
                        "without the flag a Skip is binding: the order is refused with SKIP_ERR")
    p.add_argument("--exam-cap", type=int, default=EXAM_CAP,
                   help="examination systems in one physical_examination action: the decision model's list, the "
                        "doctor's own list (the environment runs the first N it can) and {{ max_exams }} of the prompt "
                        "(default 3; 4: the frozen limit, as in every run before 2026-12-06 02:06 EST)")
    p.add_argument("--no-reevaluate", action="store_true",
                   help="after a binding Skip the doctor is told the outcome and \"Respond with <reasoning> and one "
                        "<action>.\" only (the message of 2026-12-06 01:08 EST), and its answer is no longer than any other")
    p.add_argument("--reevaluate-max-tokens", type=int, default=REEVALUATE_MAX_TOKENS,
                   help="the token limit of the doctor's answers written in strict mode (point 12; under "
                        "--strict-after 0: of the answers that follow REEVALUATE in the same turn). Default 8000; an "
                        "answer is never given less than the frozen limit")
    p.add_argument("--doctor-max-tokens", type=int, default=0,
                   help="the token limit of EVERY answer of the doctor (interview, workup, conclusion), instead of the "
                        "frozen cfg.max_output_tokens = 4000 (Amber 2026-12-06 03:50 EST: \"提高reponse token到5000 "
                        "token\"); 0: the frozen limit. An answer after REEVALUATE gets the larger of the two limits")
    p.add_argument("--over-workup-after", type=int, default=OVER_WORKUP_AFTER,
                   help="the prompt field over_workup is true once the guard decision model has answered Skip this "
                        "many times in the episode (default 2); 0: from the first workup turn; negative: never")
    p.add_argument("--strict-after", type=int, default=STRICT_AFTER,
                   help="strict mode (the prompt fields strict / strict_text, strict_text() after a Skip, the longer "
                        "answers) is on once this many of the doctor's orders or examinations IN A ROW were answered "
                        "Skip or returned no result (default 2; Amber 2026-12-07 10:55 EST); 0: the rule before that "
                        "— REEVALUATE after every binding Skip, no strict mode")
    p.add_argument("--strict-sticky", action="store_true",
                   help="strict mode, once reached, stays for the rest of the episode (default: it ends with the "
                        "next order or examination that returns a result)")
    p.add_argument("--all-stages", default="",
                   help="what returns everything the case holds under it at its FIRST order, the later stages (after "
                        "a treatment or a procedure) with the first one: `all` (every test category and every "
                        "examination system), `tests` (the test categories only: what `all` did before 2026-12-06 "
                        "22:00 EST), `examinations`, or a comma list of category / examination names")
    p.add_argument("--frozen-wording", action="store_true",
                   help="an unavailable item is said as the frozen code says it, \"Not available in record.\" (every "
                        "run before 2026-12-05 04:04 EST); without the flag: the wording of na_wording.py")
    p.add_argument("--frozen-list-reading", action="store_true",
                   help="a comma list is read as the frozen code reads it: of two names written next to each other, "
                        "one of which holds every word of the other (Imaging/Ultrasonography, Imaging/Doppler and "
                        "vascular ultrasonography), the longer one alone is kept (every run before 2026-12-06 19:00 "
                        "EST); without the flag: every name written is read (list_reading.py)")
    p.add_argument("--frozen-names", action="store_true",
                   help="a name that is no category of the list (`Imaging/CT`, `Imaging/Ultrasound`) is read by the "
                        "frozen rules alone, which carry out `Imaging/CT` as CT angiography and do not read "
                        "`Imaging/Ultrasound`; without the flag it is first looked up among the tests of the order "
                        "list (list_reading.py, rule 2; since 2026-12-06 22:00 EST)")
    p.add_argument("--standin", action="store_true", help="a scripted doctor, for testing with no GPU (standin.py)")
    p.add_argument("--standin-patient", action="store_true",
                   help="every patient answer is one canned sentence, no API call: with --standin, a dry run of the "
                        "environment over any number of cases at no cost (never a result)")
    p.add_argument("--dialogue", choices=("full", "last", "off"), default="full")
    return p.parse_known_args(argv)


def _flag(argv: list[str], name: str) -> str | None:
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def _append(name: str, obj: dict) -> None:
    if OUT is None:
        return
    with _LOCK:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def code_fingerprint() -> dict:
    """What this process runs: the sha256 of every module file it has loaded from the repository (this folder, the
    run root's scripts and notebooks, Eval/code, Training/order_sets) as the files stand at the start. One row per
    start of the launcher in launcher_starts.jsonl: a run was made by one piece of code only when all its starts
    carry the same `fingerprint` — a long run takes its cases up again in new processes, and other sessions edit
    some of these files during the day."""
    root = HERE.parents[3]                                 # ICLR_Submission
    files = {}
    for mod in list(sys.modules.values()):
        path = getattr(mod, "__file__", None)
        if not path or not str(path).endswith(".py"):
            continue
        try:
            p = Path(path).resolve()
            files[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        except (ValueError, OSError):
            continue
    whole = hashlib.sha256(json.dumps(sorted(files.items())).encode("utf-8")).hexdigest()[:16]
    return {"fingerprint": whole, "files": dict(sorted(files.items()))}


def _key(slim: list[dict]) -> str:
    """One request, by the text of its messages (pictures as placeholders): what a replayed answer is found by."""
    return hashlib.sha256("\x1e".join(f"{m.get('role')}\x1f{m.get('text')}" for m in slim).encode("utf-8")).hexdigest()[:20]


# --- 6. an interview already on record --------------------------------------------------------------------------------
def load_replay(run_dir: Path) -> int:
    n = 0
    with (run_dir / "dialogue.jsonl").open(encoding="utf-8") as fh:
        for line in fh:                                # the file object: never splitlines (U+2028 in JSON strings)
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("phase") != "history" or not isinstance(row.get("raw"), str):
                continue
            msgs = row.get("messages") or []
            key = row.get("key") or (_key(msgs) if len(msgs) == row.get("n_messages") else None)
            if key:
                REPLAY.setdefault((row["pmcid"], row["agent"], key), []).append(row["raw"])
                n += 1
    return n


# --- 5. the patient: no temperature for gpt-6, and the Batch API ------------------------------------------------------
_CREATE = S.LLMAgent._create


def gateway():
    global GATEWAY
    with _LOCK:
        if GATEWAY is None:
            client = S.OpenAI(timeout=600.0, max_retries=0)          # the environment's own key; this machine only
            GATEWAY = bg.BatchGateway(lambda idx: client, idle_s=OWN.wave_idle, poll_s=OWN.wave_poll,
                                      min_wave=1, max_idle_s=OWN.wave_idle)
    return GATEWAY


def create(self, kwargs: dict):
    if self.name == "patient" and PATIENT_NO_TEMPERATURE.match(str(self.model)) and "temperature" in kwargs:
        kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
        _COUNT["patient_temperature_dropped"] += 1
    # the doctor's answers after REEVALUATE (complete() says when): a longer answer is allowed
    more = int(getattr(_TL, "more_tokens", 0) or 0) if self.name == "doctor" else 0
    limit = next((k for k in ("max_completion_tokens", "max_tokens") if k in kwargs), None)
    longer = {**kwargs, limit: more} if more and limit and int(kwargs[limit] or 0) < more else None
    _TL.sent = {k: v for k, v in (longer or kwargs).items() if k != "messages"}
    _TL.attempts = getattr(_TL, "attempts", 0) + 1
    if self.name == "patient" and OWN.patient_batch:
        _COUNT["patient_batch_requests"] += 1
        return gateway().submit(-1, kwargs)
    if longer is not None:
        try:
            out = _CREATE(self, longer)
            _COUNT["doctor_requests_with_raised_token_limit"] += 1
            return out
        except Exception as exc:                                  # noqa: BLE001 — only the one case below is handled
            if "context length" not in str(exc).lower():
                raise
            # prompt + the longer answer would not fit the model's context: this request keeps the frozen limit
            _COUNT["raised_token_limit_withdrawn_for_context"] += 1
            _TL.sent = {k: v for k, v in kwargs.items() if k != "messages"}
    return _CREATE(self, kwargs)


# --- what the doctor is sent: the notebook's wording of a refusal, and no word of an integrity check ------------------
def adaptive_rule() -> str:
    """What follows a binding Skip: "strict" (point 12: the plain line, strict_text() from --strict-after empty
    attempts in a row), "every_skip" (--strict-after 0: REEVALUATE after every Skip), "off" (--no-reevaluate)."""
    return "off" if OWN.no_reevaluate else "strict" if int(OWN.strict_after) > 0 else "every_skip"


def strict_on(st: dict | None, run: int | None = None) -> bool:
    """Is the doctor in strict mode, with `run` empty attempts in a row (default: as the episode stands now)?"""
    if st is None or adaptive_rule() != "strict":
        return False
    run = int(st.get("empty_run", 0)) if run is None else run
    return run >= int(OWN.strict_after) or bool(OWN.strict_sticky and st.get("strict_seen"))


def empty_attempt(empty: bool) -> None:
    """One order or examination of this episode has ended: not carried out for a Skip, or carried out with no
    result (empty), or carried out with a result. The count of empty attempts in a row follows."""
    st = getattr(_TL, "state", None)
    if st is None:
        return
    st["empty_run"] = int(st.get("empty_run", 0)) + 1 if empty else 0
    st["empty_max"] = max(int(st.get("empty_max", 0)), st["empty_run"])
    if adaptive_rule() == "strict" and st["empty_run"] >= int(OWN.strict_after):
        st["strict_seen"] = True


def _skip_refusal(text) -> bool:
    hit = REJECTED.match(text) if isinstance(text, str) else None
    return bool(hit and hit.group("err") in SKIP_ERR.values())


def _words(text: str, first: bool, strict: bool = False) -> str:
    m = None if first else REJECTED.match(text)
    if m:
        reason = m.group("err")
        if reason in SKIP_ERR.values():
            option = getattr(CHOOSER, "skip_option", None)
            status = f"{option['name']}. " if option else ""
            rule = adaptive_rule()
            then = REEVALUATE if rule == "every_skip" else strict_text() if rule == "strict" and strict else SKIP_PLAIN
            return f"{status}{reason.capitalize()}. " + then
        text = co.rejection_message(reason)
    for pattern, repl in list(co.REWRITES) + ([] if OWN.keep_gate else NOGATE_REWRITES):
        text = re.sub(pattern, repl, text)
    return text


def reword(messages: list[dict]) -> list[dict]:
    # Point 12: the k-th Skip refusal of a turn was given with (the count when the turn's prompt was rendered) + k
    # empty attempts in a row — only a Skip moves the count inside a turn — and is worded for that count every
    # time the request is sent again.
    st = getattr(_TL, "state", None)
    start, seen = int((st or {}).get("empty_at_prompt", 0)), bool((st or {}).get("strict_seen_at_prompt"))
    out, skips = [], 0
    for i, m in enumerate(messages):
        if m.get("role") != "user":
            out.append(m)
            continue
        c = m.get("content")
        texts = [c] if isinstance(c, str) else [p.get("text") for p in c or [] if isinstance(p, dict) and p.get("type") == "text"]
        if i and any(_skip_refusal(t) for t in texts):
            skips += 1
        strict = bool(st) and adaptive_rule() == "strict" and (
            start + skips >= int(OWN.strict_after) or bool(OWN.strict_sticky and seen))
        if isinstance(c, str):
            c = _words(c, i == 0, strict)
        else:
            c = [({**p, "text": _words(str(p.get("text", "")), i == 0, strict)}
                  if isinstance(p, dict) and p.get("type") == "text" else p) for p in c or []]
        out.append({**m, "content": c})
    return out


def skip_refused(messages: list[dict]) -> bool:
    """An earlier answer of this turn was refused for a binding Skip: the frozen loop keeps the refused answers of a
    turn and their refusals in the request, so the turn's later answers come after REEVALUATE."""
    for m in messages[1:]:
        c = m.get("content")
        hit = REJECTED.match(c) if m.get("role") == "user" and isinstance(c, str) else None
        if hit and hit.group("err") in SKIP_ERR.values():
            return True
    return False


def reading() -> str:
    """How this run reads the names of an order (list_reading.py): points 9 and 10 of this file's head."""
    return "frozen" if OWN.frozen_list_reading else R.WHOLE if OWN.frozen_names else R.NAME


def together(verb: str, item: str) -> bool:
    """--all-stages: is everything the case holds under this item returned at its first order? An examination
    system is one also when it is written inside an order of tests (`Physical Examination/skin`)."""
    low = item.lower()
    head = S.PE_VIRTUAL_L1.lower() + "/"
    if verb == "physical_examination" or low.startswith(head):
        name = low[len(head):] if low.startswith(head) else low
        return bool({"all", "examinations", name, head + name} & TOGETHER)
    return bool({"all", "tests", low} & TOGETHER)


def exam_cap(cfg) -> int:
    """Examination systems one physical_examination action takes (--exam-cap, never above the frozen limit)."""
    return max(1, min(int(OWN.exam_cap), int(cfg.max_items_per_action)))


# --- 4. the decision model names the items ----------------------------------------------------------------------------
def decide(agent, raw: str, pmcid: str, step) -> str:
    env, st = getattr(_TL, "env", None), getattr(_TL, "state", None)
    m = S.ACTION_RE.search(raw or "")
    if env is None or st is None or not m or env.ep.pmcid != pmcid:
        return raw
    body = m.group(1)
    verb = "order_tests" if G._order_payload(raw) is not None else \
        ("physical_examination" if EXAM_ACTION.match(body) else None)
    if verb is None:
        return raw
    think = S.THINK_RE.search(raw)
    reasoning = think.group(1).strip() if think else TAGS.sub("", raw[:m.start()]).strip()
    row = {"pmcid": pmcid, "step": step, "verb": verb, "doctor_action": " ".join(body.split()), "names": [],
           "kept": "doctor", "selected": {}, "top": {}, "closed": [], "over_limit": [], "unknown": [], "error": None,
           # point 12: the empty attempts in a row before this answer, and whether it was written in strict mode
           "empty_run": int(st.get("empty_run", 0)), "strict": strict_on(st)}
    out = raw
    try:
        got = CHOOSER.choose(st["opening"], st["turns"], reasoning, doctor_action=body)
        if verb == "order_tests":
            menu = {p.lower(): p for p in S.test_pairs(env.cfg.menu)}
            cap, wanted = min(int(env.max_categories), int(env.cfg.max_items_per_action)), got["tests"]
        else:
            menu = None
            cap, wanted = exam_cap(env.cfg), got["exams"]
        names: list[str] = []
        for name in wanted:
            item = name if menu is None else menu.get(name.lower())
            if item is None:
                row["unknown"].append(name)
            elif f"{verb}:{item.lower()}" in env.used:           # closed: the record holds nothing more under it
                row["closed"].append(item)
            elif item not in names:
                names.append(item)
        row.update(selected=got["scores"], top=got["top"], names=names[:cap], over_limit=names[cap:],
                   n_history=got["n_history"], n_workup=got["n_workup"], seconds=got["seconds"],
                   # a guard model (decision.GUARD): its Skip answer, and how many categories and systems of the
                   # order ledger it was given as already ordered (None / 0 for a model without a guard)
                   skip=got.get("skip"), n_ledger=got.get("n_ledger", 0))
        if "visited_state" in got:
            row.update({key: got[key] for key in ("visited_state", "router_sha256", "intent_probabilities")})
            row["source_pmcid"] = getattr(env.ep, "source_pmcid", None) or pmcid
        if "skip_probability" in got:
            row.update(skip_probability=got["skip_probability"], decision_actions=got["decision_actions"])
        if got.get("ledger_stray"):
            row["ledger_stray"] = got["ledger_stray"]
            _COUNT["ledger_items_unknown_to_the_model"] += len(got["ledger_stray"])
        if got.get("skip"):
            _COUNT["decision_skip"] += 1
            st["skips"] = st.get("skips", 0) + 1                  # what over_workup of the later prompts goes by
            if not OWN.skip_advisory:                             # binding: NoGateEnv.validate refuses this answer
                _TL.skip = verb
                row["skip_binding"] = True
        if names:
            out = raw[:m.start(1)] + f"{verb}: " + ", ".join(names[:cap]) + raw[m.end(1):]
            row["kept"] = "entry"
    except Exception as exc:                                      # noqa: BLE001 — the workup goes on with the doctor's action
        row["error"] = f"{type(exc).__name__}: {exc}"[:400]
        _COUNT["decision_errors"] += 1
    _COUNT["decision_" + row["kept"]] += 1
    _append("order_entry.jsonl", row)
    return out


# --- every exchange -------------------------------------------------------------------------------------------------
_COMPLETE = S.LLMAgent.complete


def complete(self, messages: list[dict], pmcid: str, phase: str, step: int | None = None) -> str:
    started = time.time()
    _TL.sent, _TL.attempts = None, 0
    role = self.name
    if role == "doctor":
        _TL.skip = None                                           # a Skip binds the answer it was given for, no other
    # the longer answer: in strict mode (point 12); under --strict-after 0, after REEVALUATE in the same turn
    rule = adaptive_rule() if role == "doctor" and phase == "workup" else "off"
    strict = rule == "strict" and strict_on(getattr(_TL, "state", None))
    _TL.more_tokens = (int(OWN.reevaluate_max_tokens)
                       if strict or (rule == "every_skip" and skip_refused(messages)) else 0)
    if role == "doctor":                                          # --doctor-max-tokens: every answer of the doctor
        _TL.more_tokens = max(_TL.more_tokens, int(OWN.doctor_max_tokens or 0))
    key = _key(L._slim(messages))
    entry = {"ts": round(started, 1), "pmcid": pmcid, "agent": role, "model": self.model, "phase": phase,
             "step": step, "n_messages": len(messages), "key": key, **({"strict": True} if strict else {})}

    def log(**more) -> None:
        if OWN.dialogue != "off":
            shown = L._slim(more.pop("sent") if OWN.dialogue == "full" else more.pop("sent")[-1:])
            _append("dialogue.jsonl", {**entry, "messages": shown, **more,
                                       "seconds": round(time.time() - started, 2)})
        _COUNT["exchanges"] += 1

    if REPLAY and phase == "history":
        # the n-th time an episode sends these very messages, it gets the n-th answer on file for them: every
        # episode of a case (each pass, each arm) replays the same recorded interview
        held = REPLAY.get((pmcid, role, key)) or []
        st = getattr(_TL, "state", None)
        seen = st.setdefault("replayed", collections.Counter()) if st is not None else collections.Counter()
        if seen[(role, key)] < len(held):
            raw = held[seen[(role, key)]]
            seen[(role, key)] += 1
            _COUNT[f"replayed_{role}"] += 1
            log(sent=messages, raw=raw, replayed=True)
            return raw
        _COUNT[f"replay_missed_{role}"] += 1
        if OWN.replay_strict:
            log(sent=messages, error="not in the replay file")
            raise RuntimeError(f"nogate_run: {pmcid} {role} interview exchange {key} is not in {OWN.replay}")
    sent = reword(messages) if role == "doctor" else messages
    try:
        if role == "doctor" and OWN.standin:
            import standin
            calls = getattr(_TL, "state", None) or {}
            raw = standin.answer(L._plain(sent[0].get("content"))[0], phase, calls.setdefault("standin", {}))
        elif role != "doctor" and OWN.standin_patient:
            raw = json.dumps({"answer": "I have had these symptoms for a while.", "used_fact_ids": [], "unknown_topics": []})
        else:
            raw = _COMPLETE(self, sent, pmcid, phase, step)
    except Exception as e:                                        # noqa: BLE001 — logged, then re-raised
        log(sent=sent, error=str(e)[:800], attempts=getattr(_TL, "attempts", 0), request=getattr(_TL, "sent", None))
        raise
    out = raw
    if role == "doctor" and phase == "workup" and CHOOSER is not None:
        out = decide(self, raw, pmcid, step)
    if role == "doctor" and phase == "gate":
        _COUNT["gate_turns"] += 1                                 # 0 unless --keep-gate: this environment has no gate
    log(sent=sent, raw=out, attempts=getattr(_TL, "attempts", 0), request=getattr(_TL, "sent", None),
        **({"doctor_raw": raw} if out != raw else {}))
    return out


# --- 2. no integrity check --------------------------------------------------------------------------------------------
class NoGateEnv(co.CategoryEnv):
    """The category environment with the integrity gate taken out: a study that comes back with a picture is
    readable by its specialist at once, and no gate turn follows the order."""

    def __init__(self, cfg, ep, swap_pool=()):
        super().__init__(cfg, ep, swap_pool)
        if self._chunked() and not OWN.keep_gate:
            raise ValueError("nogate_run: deliver_mode=chunked hands later pictures over through gate turns; "
                             "this environment has none (the evaluation contract is deliver_mode=legacy)")
        _TL.env = self

    def validate(self, verb, payload, phase, asks_used, must_end, wk_used=0, dropped=()):
        # the prompt's menu has no mismatch abstention, and nothing here is integrity-checked: an answer that
        # abstains for a mismatch is refused like any action off the menu (the frozen code would end the episode)
        if not OWN.keep_gate and not OWN.allow_mismatch and verb == S.DEFER_VERB:
            head = S.ABSTENTION_HEAD_RE.match(str(payload or "").strip())
            if head and head.group("mismatch"):
                _COUNT["mismatch_abstentions_refused"] += 1
                return MISMATCH_ERR
        # the guard decision model answered Skip to this very answer (decide): its order is not carried out. The
        # frozen loop comes here only when the list still holds something to run; a list of repeats alone was
        # refused before this, for what it repeats.
        if getattr(_TL, "skip", None) == verb and phase == "workup" and not must_end:
            _TL.skip = None
            _COUNT["decision_skip_refused"] += 1
            empty_attempt(True)                                   # point 12: an order or examination not carried out
            st = getattr(_TL, "state", None)
            if strict_on(st):                                     # ... and this refusal is worded with strict_text()
                st["strict_skips"] = int(st.get("strict_skips", 0)) + 1
                _COUNT["decision_skip_refused_in_strict_mode"] += 1
            return SKIP_ERR[verb]
        err = super().validate(verb, payload, phase, asks_used, must_end, wk_used, dropped=dropped)
        if err and verb == "physical_examination" and err.startswith("give 1-"):     # the frozen count is its own limit
            return f"give 1-{exam_cap(self.cfg)} examination categories from the menu"
        return err

    def prepare_list(self, verb, items, dropped=()):
        """--exam-cap on the doctor's own list: the frozen rule (run what can be run, say what was left out) at this
        launcher's limit of examination systems instead of the frozen 4. One note names everything not taken."""
        kept, notes = super().prepare_list(verb, items, dropped)
        cap = exam_cap(self.cfg)
        if verb != "physical_examination" or cap >= int(self.cfg.max_items_per_action):
            return kept, notes
        over, rest = list(kept[cap:]), []
        for note in notes:                                        # the frozen note of its own limit, when there is one
            hit = OVER_CAP_NOTE.match(note)
            if hit:
                over += hit.group(1).split(", ")
            else:
                rest.append(note)
        if over:
            _COUNT["examination_systems_over_the_cap"] += len(over)
            at = next((i for i, note in enumerate(rest) if "not on the menu" in note), len(rest))
            rest.insert(at, f"at most {cap} per action: {', '.join(over)} not taken")
        return kept[:cap], rest

    def _stages(self, verb, item, match):
        """--all-stages: a category or an examination system named there is ONE stage — its first order returns
        everything the record holds under it, what was found after a treatment or a procedure included, in the
        order of the case (the frozen rule is one stage per order). The course notes still stand above the result
        that follows them. (Point 11 of this file's head: the examinations since 2026-12-06 22:00 EST.)"""
        steps = super()._stages(verb, item, match)
        if len(steps) > 1 and together(verb, item):
            exam = G.order_item(verb, item).startswith("pe:")
            _COUNT["examinations_with_all_stages_together" if exam else "orders_with_all_stages_together"] += 1
            return [[r for stage in steps for r in stage]]
        return steps

    def said(self, verb, text):
        """An unavailable item in the words of na_wording.py (point 7 of this file's head); --frozen-wording: the
        frozen line. Only the text handed over changes, after the frozen code has done its bookkeeping."""
        if OWN.frozen_wording or verb not in S.LIST_VERBS or W.FROZEN not in (text or ""):
            return text
        exams = {item for item, state in (getattr(self, "_turn", None) or {}).items()
                 if str(state[0]).startswith("pe:")}
        text, n = W.reword(text, exams, all_exams=verb == "physical_examination")
        self.na_reworded = getattr(self, "na_reworded", 0) + n
        _COUNT["unavailable_lines_reworded"] += n
        return text

    def execute(self, verb, payload):
        text, parts, extras = super().execute(verb, payload)
        report = extras.get("staged") if verb in S.LIST_VERBS else None
        if isinstance(report, dict) and report:
            # point 12: an order or examination was carried out. `staged` is the frozen account of it, per item
            # {"stage": the stage returned, 0 when nothing came back for the item, ...}
            empty = not any(isinstance(v, dict) and v.get("stage") for v in report.values())
            _COUNT["orders_or_examinations_with_no_result" if empty else "orders_or_examinations_with_a_result"] += 1
            empty_attempt(empty)
        text = self.said(verb, text)
        if OWN.keep_gate:                                         # the control: the frozen gate, untouched
            return text, parts, extras
        assets = extras.get("gate_assets") or []
        if assets:
            self.note_gate(assets, "pass")                        # the frozen bookkeeping of a passed check
            extras["gate_assets"] = []                            # ... and no gate turn for the loop to open
            extras["no_integrity_check"] = sorted({self.alias(r.asset_id) for r in assets if r.asset_id})
            _COUNT["studies_returned_with_picture"] += len(assets)
            if OWN.no_images:
                parts = []
        return text.replace(GATE_WORDS, NO_GATE_WORDS), parts, extras


# --- 3. the workup prompt: one text -----------------------------------------------------------------------------------
def workup_prompt(*args, **kwargs) -> str:
    render = _REAL["workup_prompt"]
    with _TPL_LOCK:                                               # the frozen render reads the template by name
        keep = S.WORKUP_TEMPLATE_V3
        S.WORKUP_TEMPLATE_V3 = MARKED
        try:
            marked = render(*args, **kwargs)
        finally:
            S.WORKUP_TEMPLATE_V3 = keep
    ctx = {}
    for chunk in marked.split("\x1e"):
        name, sep, value = chunk.partition("\x1f")
        if sep and name in CONTEXT_FIELDS:
            ctx[name] = value
    if len(ctx) != len(CONTEXT_FIELDS):
        raise RuntimeError("nogate_run: this workup turn was not rendered from the prompt-version-3 template")
    turn = inspect.signature(render).bind(*args, **kwargs).arguments
    cfg, done = turn["cfg"], int(turn.get("searches_done", 0) or 0)
    left = max(0, int(cfg.max_searches) - done) if getattr(cfg, "search_url", None) else 0
    cap, tests = G.order_caps()
    # point 8 of this file's head: has the doctor tended to over-workup in this episode
    st = getattr(_TL, "state", None)
    after = int(OWN.over_workup_after)
    over = after >= 0 and int((st or {}).get("skips", 0)) >= after
    # point 12: is the doctor in strict mode at this turn (empty attempts in a row), and what it is told then
    strict = strict_on(st)
    if st is not None:                                            # what the Skip refusals of this turn are counted from
        st["empty_at_prompt"], st["strict_seen_at_prompt"] = int(st.get("empty_run", 0)), bool(st.get("strict_seen"))
    fields = {**ctx, "first_workup_turn": not turn.get("wk_used", 0), "max_categories": cap, "max_tests": tests,
              "max_exams": exam_cap(cfg), "searches_left": left, "searches_done": done, ADAPTIVE: over,
              STRICT: strict, "strict_text": strict_text() if strict else "",
              "empty_attempts_in_a_row": int((st or {}).get("empty_run", 0))}
    template = TEMPLATE if fields["first_workup_turn"] or TEMPLATE_LATER is None else TEMPLATE_LATER
    if over and ADAPTIVE in (PROMPT_TEXT if template is TEMPLATE else PROMPT_LATER_TEXT):
        _COUNT["workup_prompts_with_over_workup"] += 1
        if st is not None:
            st.setdefault("over_from", int(turn.get("wk_used", 0) or 0) + 1)
    if strict:
        _COUNT["workup_prompts_in_strict_mode"] += 1
        if STRICT_FIELD.search(PROMPT_TEXT if template is TEMPLATE else PROMPT_LATER_TEXT):
            _COUNT["workup_prompts_with_the_strict_text"] += 1
        if st is not None:
            st["strict_prompts"] = int(st.get("strict_prompts", 0)) + 1
            st.setdefault("strict_from", int(turn.get("wk_used", 0) or 0) + 1)
    # what the frozen code writes after its template (the identity anchor, when that is on) stays after this text
    text = template.render(**fields).rstrip("\n") + marked.rpartition("\x1e")[2]
    if not OWN.frozen_wording and W.FROZEN in text:               # a rule of the prompt file that quotes the frozen line
        _COUNT["frozen_wording_in_prompt_reworded"] += text.count(W.FROZEN)
        text = text.replace(W.FROZEN, W.TEST_LINE)
    return text


def conclude_prompt(*args, **kwargs) -> str:
    """The frozen concluding prompt, without the mismatch abstention: this environment checks no study and refuses
    that answer, so the menu must not offer it. Only the menu above the case part is touched."""
    render = _REAL["conclude_prompt"]
    text = render(*args, **kwargs)
    if OWN.keep_gate or OWN.allow_mismatch:
        return text
    cfg = inspect.signature(render).bind(*args, **kwargs).arguments["cfg"]
    head, sep, case = text.partition(CASE_PART)
    want = 1 if cfg.allow_defer else 0                            # a run without abstentions lists neither of them
    for piece in CONCLUDE_MISMATCH:
        if not sep or head.count(piece) != want:
            raise RuntimeError("nogate_run: the frozen concluding prompt does not hold the mismatch abstention "
                               f"where it was ({head.count(piece)} times, expected {want}): {piece[:50]!r}")
        head = head.replace(piece, "")
    if "mismatch" in head.lower():
        raise RuntimeError("nogate_run: the concluding prompt still speaks of a mismatch")
    _COUNT["concluding_prompts"] += 1
    return head + sep + case


def opening(*args, **kwargs):
    out = _REAL["opening"](*args, **kwargs)
    st = getattr(_TL, "state", None)
    if st is not None and isinstance(out, dict):
        st["opening"] = out.get("answer")
    return out


_MAKE = G._make_run_episode


def make(original):
    inner = _MAKE(original)

    def run_episode(cfg, row, doctor, patient, *args, **kwargs):
        _TL.env = None
        _TL.state = state = {"opening": None, "turns": []}
        theirs = kwargs.get("on_turn")

        def on_turn(turn):
            state["turns"].append(turn)
            if theirs:
                theirs(turn)
        kwargs["on_turn"] = on_turn
        rec = inner(cfg, row, doctor, patient, *args, **kwargs)
        # never tabled with the frozen or the two-step records
        rec.setdefault("budgets", {}).update(
            order_level=co.LEVEL, order_list="hospital", integrity_gate=bool(OWN.keep_gate),
            images_to_doctor=not OWN.no_images, all_stages_together=sorted(TOGETHER),
            all_stages_examinations=bool({"all", "examinations"} & TOGETHER),
            workup_prompt_sha256=PROMPT_SHA, workup_prompt_later_sha256=PROMPT_LATER_SHA or None,
            order_arm=OWN.arm, name_before_dash=bool(co.NAME_BEFORE_DASH), exam_cap=exam_cap(cfg),
            patient_batch=bool(OWN.patient_batch), interview_replayed_from=str(OWN.replay) if OWN.replay else None,
            unavailable_wording="frozen" if OWN.frozen_wording else W.SHA,
            list_reading=reading())
        env = getattr(_TL, "env", None)
        # point 12: the longest run of empty attempts (Skip, or every item not available), the workup prompts rendered
        # in strict mode and the first of them, the Skip refusals worded with strict_text()
        rec["budgets"].update(adaptive_rule=adaptive_rule(), strict_after=int(OWN.strict_after),
                              strict_sticky=bool(OWN.strict_sticky))
        rec.setdefault("metrics", {}).update(
            empty_attempts_in_a_row_max=int(state.get("empty_max", 0)), strict_prompts=int(state.get("strict_prompts", 0)),
            strict_prompt_from=state.get("strict_from"), strict_skip_messages=int(state.get("strict_skips", 0)))
        if not OWN.frozen_wording:
            rec.setdefault("metrics", {}).update(unavailable_lines_reworded=int(getattr(env, "na_reworded", 0) or 0))
        if CHOOSER is not None and CHOOSER.guarded:
            # how often the decision model answered Skip to this episode's orders, and the workup turn whose prompt
            # first carried the text of over_workup (None: never, or a prompt file that does not name the field)
            rec.setdefault("metrics", {}).update(decision_skips=int(state.get("skips", 0)),
                                                 over_workup_prompt_from=state.get("over_from"))
            rec["budgets"].update(over_workup_after=int(OWN.over_workup_after),
                                  skip_message=None if OWN.skip_advisory else
                                  {"off": "plain", "every_skip": "reevaluate", "strict": "plain_then_strict"}[adaptive_rule()])
        if env is not None:
            try:
                _append("order_audit.jsonl", L.audit(env, rec))
            except Exception as e:                                # noqa: BLE001 — never costs the episode
                _COUNT["audit_errors"] += 1
                _append("order_audit.jsonl", {"pmcid": rec.get("meta", {}).get("pmcid"), "error": repr(e)[:500]})
        return rec
    return run_episode


_INSTALL = G.install


def install(*args, **kwargs):
    """staged_consult.install(), then — before the first episode — the category order, the environment without
    the gate, and the one-text workup prompt."""
    if CHOOSER is not None and CHOOSER.order_cap is not None:
        binding = inspect.signature(_INSTALL).bind(*args, **kwargs)
        binding.apply_defaults()
        binding.arguments["max_categories"] = min(binding.arguments["max_categories"], CHOOSER.order_cap)
        OWN.exam_cap = min(OWN.exam_cap, CHOOSER.order_cap)
        args, kwargs = binding.args, binding.kwargs
    state = _INSTALL(*args, **kwargs)
    if G.order_level() != "hospital":
        raise SystemExit("nogate_run: the category order runs on the hospital order list: --order-level hospital")
    if S.Env is not G.StagedEnv:
        raise SystemExit(f"nogate_run: sp_consult.Env is {S.Env!r}, not the staged environment")
    # the prompt's catalogue and the environment's order list must be the same categories, letter for letter
    pairs = list(S.test_pairs(2))
    groups = "|".join(sorted({re.escape(p.split("/")[0]) for p in pairs}))
    for path, text in ((OWN.prompt, PROMPT_TEXT), (OWN.prompt_later, PROMPT_LATER_TEXT)):
        if path is None:
            continue
        listed = re.findall(rf"^((?:{groups})/[^\n—]+?) — ", text, re.M)         # `L1/L2 — what it holds`
        gaps = [p for p in pairs if p not in listed] + [f"(prompt only) {x}" for x in listed if x not in pairs]
        if gaps:
            raise SystemExit(f"nogate_run: {path.name} lists {len(listed)} categories, the order list has "
                             f"{len(pairs)}; not in both: {gaps[:8]}")
    exams = {str(e).lower() for e in S.PE_MENU_MAP}
    stray = sorted(TOGETHER - set(ALL_KINDS) - {p.lower() for p in pairs} - exams
                   - {f"{S.PE_VIRTUAL_L1.lower()}/{e}" for e in exams})
    if stray:
        raise SystemExit(f"nogate_run: --all-stages names no category of the order list and no examination system "
                         f"(nor one of {ALL_KINDS}): {stray}")
    if TOGETHER:
        print("nogate_run: returned whole at the first order (--all-stages): " + ", ".join(sorted(TOGETHER))
              + ("; the physical examination too" if {"all", "examinations"} & TOGETHER else
                 "; a physical examination still one point in time per order"))
    if CHOOSER is not None:
        low = {p.lower() for p in pairs}
        gaps = [t for t in CHOOSER.tests if t.lower() not in low] + \
               [f"physical examination: {e}" for e in CHOOSER.exams if e not in S.PE_MENU_MAP]
        if gaps or len(CHOOSER.tests) != len(pairs):
            raise SystemExit(f"nogate_run: the decision model names {len(CHOOSER.tests)} test categories, the order "
                             f"list has {len(pairs)}; names the environment does not take: {gaps[:8]}")
    print(f"nogate_run: {len(pairs)} categories in the prompt = the order list; integrity gate "
          f"{'ON (control)' if OWN.keep_gate else 'off'}; arm {OWN.arm}")
    if CHOOSER is not None:
        print("nogate_run: the doctor's menu " + (
            "carries the decision model's L3 test names (--doctor-sees-l3)" if OWN.doctor_sees_l3 else
            "holds no L3: each category with its description; the L3 names stay with the decision model"))
    print("nogate_run: an unavailable item is said as " + (f"the frozen code says it: \"{W.FROZEN}\"" if OWN.frozen_wording
          else f"\"{W.TEST_LINE}\" / \"{W.EXAM_LINE}\" (wording {W.SHA}; --frozen-wording: \"{W.FROZEN}\")"))
    adaptive = [p.name for p, t in ((OWN.prompt, PROMPT_TEXT), (OWN.prompt_later, PROMPT_LATER_TEXT)) if p and ADAPTIVE in t]
    print(f"nogate_run: at most {int(OWN.exam_cap)} examination systems an action; over_workup "
          + (f"after {OWN.over_workup_after} Skip(s) of the decision model, read by {adaptive}" if adaptive
             else "is read by no prompt file of this run")
          + ("" if CHOOSER is None or not CHOOSER.guarded else
             "; Skip " + ("advisory" if OWN.skip_advisory else "binding, then " + {
                 "off": "the plain message",
                 "every_skip": f"REEVALUATE (answers up to {OWN.reevaluate_max_tokens} tokens)",
                 "strict": "the plain message, and the strict text in strict mode"}[adaptive_rule()]))
          + (f"; every doctor answer up to {int(OWN.doctor_max_tokens)} tokens" if OWN.doctor_max_tokens else ""))
    reads = [p.name for p, t in ((OWN.prompt, PROMPT_TEXT), (OWN.prompt_later, PROMPT_LATER_TEXT)) if p and STRICT_FIELD.search(t)]
    print("nogate_run: strict mode " + {
        "strict": f"from {int(OWN.strict_after)} empty attempts in a row (an order or examination answered Skip, or "
                  "carried out with every item not available), "
                  + ("for the rest of the episode" if OWN.strict_sticky else "until one returns a result")
                  + f"; its answers up to {int(OWN.reevaluate_max_tokens)} tokens; "
                  + (f"strict / strict_text read by {reads}" if reads else
                     "NO prompt file of this run reads strict / strict_text (the Skip message and the longer answers "
                     "still follow it)"),
        "every_skip": "off (--strict-after 0): REEVALUATE after every binding Skip",
        "off": "off (--no-reevaluate)"}[adaptive_rule()])
    if adaptive and OWN.over_workup_after > 0 and (CHOOSER is None or not CHOOSER.guarded):
        raise SystemExit(f"nogate_run: {adaptive} read over_workup, which follows the Skip answers of a guard decision "
                         "model, and this run has none (--arm decision with archived_medium_guard.pt; or "
                         "--over-workup-after 0 for the text in every workup prompt, negative for never)")
    co._FROZEN.update(parse=S.parse_doctor_ex)
    co.NAME_BEFORE_DASH = True
    S.Env, S.parse_doctor_ex = NoGateEnv, co.parse_order
    # points 9 and 10 of this file's head: the frozen parser looks its readers up by name at every call
    mode = R.use(S, reading(), catalog=G._catalog())
    print("nogate_run: the names of an order are read " + {
        "frozen": "as the frozen code reads them (a name may be swallowed by its neighbour; `Imaging/CT` is carried "
                  "out as CT angiography)",
        R.WHOLE: "name by name; a name that is no category by the frozen rules alone (--frozen-names)",
        R.NAME: f"name by name, and a name that is no category by the tests of the order list first "
                f"({len(R._LIST.get('by_name') or ())} test names; --frozen-names / --frozen-list-reading: as before)",
    }[mode] + f" [list_reading.py: {mode}]")
    _REAL.update(workup_prompt=S.render_workup_prompt, opening=S.load_or_make_opening,
                 conclude_prompt=S.render_conclude_prompt)
    S.render_workup_prompt, S.load_or_make_opening = workup_prompt, opening
    S.render_conclude_prompt = conclude_prompt
    return state


def main() -> int:
    global OWN, OUT, TEMPLATE, TEMPLATE_LATER, PROMPT_SHA, PROMPT_TEXT, PROMPT_LATER_SHA, PROMPT_LATER_TEXT, CHOOSER, TOGETHER
    OWN, rest = own_flags(sys.argv[1:])
    TOGETHER = {x.strip().lower() for x in OWN.all_stages.split(",") if x.strip()}
    for name in ("OPENAI_API_KEY_POOL", "TRUSTMED_DOCTOR_BATCH"):
        if (os.environ.get(name) or "").strip():
            sys.exit(f"nogate_run: {name} is set — it routes requests around the seam this launcher sits on")
    OUT = Path(_flag(rest, "--out")) if _flag(rest, "--out") else None
    CHOOSER = None
    if OWN.arm == "decision":
        import decision
        CHOOSER = decision.Chooser(OWN.decision_checkpoint or decision.CHECKPOINT,
                                   descriptions_only=OWN.category_descriptions_only)
        print("decision model:", json.dumps(CHOOSER.about()))

    def effective_prompt(path):
        raw = path.read_text(encoding="utf-8")
        if CHOOSER is None:
            return raw
        guard = CHOOSER.guarded and not OWN.skip_advisory
        if OWN.doctor_sees_l3:
            return decision.clinical_workup_template(raw, CHOOSER.doctor_catalog, repeat_guard=guard)
        # point 13 of this file's head: the doctor's menu without the L3 names (new rows: the decision model's own
        # menu, CHOOSER.catalog, stays as it was fitted)
        # CHOOSER.doctor_catalog: the hospital's clinical catalogue also when the model's own menu is embedded in its
        # checkpoint (decision.py; that menu names L3 tests inside its descriptions)
        text = decision.clinical_workup_template(raw, [{**t, "examples": []} for t in CHOOSER.doctor_catalog],
                                                 repeat_guard=guard)
        text = text.replace(L3_REPEAT, NO_L3_REPEAT)
        left = [line.strip()[:120] for line in text.split("\n") if L3_WORD.search(line)]
        if left:
            sys.exit(f"nogate_run: {path.name} would still show the doctor L3 in {len(left)} line(s), e.g. {left[:3]} "
                     "(--doctor-sees-l3 to send it so)")
        return text

    PROMPT_TEXT = text = effective_prompt(OWN.prompt)
    PROMPT_SHA = hashlib.sha256(text.encode("utf-8")).hexdigest()
    compiler = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)
    TEMPLATE = compiler.from_string(text)
    if OWN.prompt_later is not None:
        PROMPT_LATER_TEXT = effective_prompt(OWN.prompt_later)
        PROMPT_LATER_SHA = hashlib.sha256(PROMPT_LATER_TEXT.encode("utf-8")).hexdigest()
        TEMPLATE_LATER = compiler.from_string(PROMPT_LATER_TEXT)
    if OWN.replay:
        print(f"replay: {load_replay(OWN.replay)} interview answers on file in {OWN.replay}")
    S.LLMAgent._create = create
    S.LLMAgent.complete = complete
    G._make_run_episode = make
    G.install = install
    if OUT is not None and not _flag(rest, "--dump-profiles"):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "launcher.json").write_text(json.dumps({
            "launcher": str(Path(__file__).resolve()),
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "arm": OWN.arm, "prompt": str(OWN.prompt), "prompt_sha256": PROMPT_SHA,
            "prompt_later": str(OWN.prompt_later) if OWN.prompt_later else None,
            "prompt_later_sha256": PROMPT_LATER_SHA or None,
            "integrity_gate": bool(OWN.keep_gate), "all_stages_together": sorted(TOGETHER),
            # are the later findings of a physical examination returned with the first ones (a run without the
            # field: no — `all` meant the test categories only before 2026-12-06 22:00 EST)
            "all_stages_examinations": bool({"all", "examinations"} & TOGETHER),
            "concluding_prompt_lists_mismatch": bool(OWN.keep_gate or OWN.allow_mismatch),
            "unavailable_wording": {"frozen": True, "line": W.FROZEN} if OWN.frozen_wording else {
                "frozen": False, "sha": W.SHA, "test_line": W.TEST_LINE, "exam_line": W.EXAM_LINE, "instead_of": W.FROZEN},
            # how the names of an order are read (list_reading.py): "list_names" (every name written is read, and a
            # name that is no category by the tests of the order list first), "whole_names" (the first only), "frozen"
            "list_reading": reading(),
            "images_to_doctor": not OWN.no_images, "patient_batch": OWN.patient_batch,
            "wave_idle_s": OWN.wave_idle, "wave_poll_s": OWN.wave_poll, "standin_doctor": OWN.standin,
            "standin_patient": OWN.standin_patient,
            "replay": str(OWN.replay) if OWN.replay else None,
            "decision_model": CHOOSER.about() if CHOOSER else None,
            # point 13: does the doctor's menu carry the decision model's L3 test names (None: --arm own, whose menu
            # is the prompt file's own). A decision-arm launcher.json without the field: yes, it did
            "doctor_sees_l3": bool(OWN.doctor_sees_l3) if CHOOSER else None,
            "decision_exam_cap": int(OWN.exam_cap) if CHOOSER else None,
            # a guard model's Skip: "binding" (the order is refused, SKIP_ERR) or "advisory" (the doctor's own action
            # goes on); None for a decision model that cannot answer Skip, and for --arm own
            "decision_skip": (("advisory" if OWN.skip_advisory else "binding")
                              if CHOOSER is not None and CHOOSER.guarded else None),
            "decision_skip_refusal": None if OWN.skip_advisory or CHOOSER is None or not CHOOSER.guarded else SKIP_ERR,
            # what the doctor is told after that outcome, and how long its next answers of the turn may be
            "decision_skip_then": None if OWN.skip_advisory or CHOOSER is None or not CHOOSER.guarded else {
                "off": {"message": "plain", "text": SKIP_PLAIN},
                "every_skip": {"message": "reevaluate", "text": REEVALUATE, "max_tokens": int(OWN.reevaluate_max_tokens)},
                "strict": {"message": "plain_then_strict", "text": SKIP_PLAIN, "strict_text": strict_text(),
                           "max_tokens": int(OWN.reevaluate_max_tokens)}}[adaptive_rule()],
            # point 12 of this file's head: strict mode. "strict": on from `strict_after` empty attempts in a row (an
            # order or examination answered Skip, or carried out with every item not available); "every_skip": the
            # rule before 2026-12-07 (REEVALUATE after every binding Skip); "off": --no-reevaluate
            "adaptive_rule": adaptive_rule(), "strict_after": int(OWN.strict_after),
            "strict_sticky": bool(OWN.strict_sticky),
            "strict_text": strict_text() if adaptive_rule() == "strict" else None,
            "strict_max_tokens": int(OWN.reevaluate_max_tokens) if adaptive_rule() == "strict" else None,
            "strict_read_by": [p.name for p, t in ((OWN.prompt, PROMPT_TEXT), (OWN.prompt_later, PROMPT_LATER_TEXT))
                               if p and STRICT_FIELD.search(t)],
            "exam_cap": int(OWN.exam_cap),
            # --doctor-max-tokens: the token limit of every answer of the doctor (None: the frozen cfg.max_output_tokens)
            "doctor_max_tokens": int(OWN.doctor_max_tokens) or None,
            # the prompt field over_workup: after how many Skips of an episode it is true, and which files read it
            "over_workup_after": int(OWN.over_workup_after),
            "over_workup_read_by": [p.name for p, t in ((OWN.prompt, PROMPT_TEXT), (OWN.prompt_later, PROMPT_LATER_TEXT))
                                    if p and ADAPTIVE in t],
            "patient_no_temperature": PATIENT_NO_TEMPERATURE.pattern, "argv": sys.argv[1:]}, indent=1), encoding="utf-8")
        try:                                                      # one row per start: launcher.json is overwritten
            about = CHOOSER.about() if CHOOSER else {}
            _append("launcher_starts.jsonl", {
                "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid(),
                "prompt_sha256": PROMPT_SHA, "prompt_later_sha256": PROMPT_LATER_SHA or None,
                "decision_checkpoint_sha256": about.get("sha256"), "decision_catalog_sha256": about.get("catalog_sha256"),
                **code_fingerprint()})
        except Exception as exc:                                  # noqa: BLE001 — a record, never the run
            print(f"nogate_run: launcher_starts.jsonl not written ({type(exc).__name__}: {exc})")
    sys.argv = [sys.argv[0]] + rest
    try:
        G.main()
    finally:
        if GATEWAY is not None:
            GATEWAY.stop()
            if OUT is not None:
                (OUT / "batch_jobs.json").write_text(json.dumps({"waves": GATEWAY.waves, "jobs": GATEWAY.jobs},
                                                               indent=1, default=str), encoding="utf-8")
        print("nogate_run:", json.dumps(dict(_COUNT)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
