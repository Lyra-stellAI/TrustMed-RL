"""na_wording.py — how an item with nothing on record is said to the doctor. THE ONE DEFINITION of that wording.

Amber 2026-12-05 01:45 EST: "change all the not available in record to sth like tools/tests are not available, so we
aovid introduce bias to context"; 03:59 EST: "change the not available in record to the test is not available to
aviod implication or bias"; 04:04 EST: "change the not available in record to the test is not available to all env
first, so that we do not make same change again and aginst".

    <test category>: Not available in record.      ->  <test category>: This test is not available.
    <body system>: Not available in record.        ->  <body system>: This examination is not available.

What prompted it: in runs/first_later_100 the doctor ordered an item again 287 times in 60 of 100 cases, 69% of them
after the first order had come back "Not available in record." — it wrote of such a result as "pending". The frozen
wording speaks of a record that does not hold the result; the new one says the test (or the examination) cannot be
had, which is what the line means for the doctor: nothing will come of ordering it.

WHERE IT IS APPLIED: nogate_run.py (NoGateEnv.execute and its workup prompt), by default, so every arm and variant of
this folder says it the same way — own, decision, --all-stages, --keep-gate, course_notice.py — with no switch to
remember. `--frozen-wording` of nogate_run.py (FROZEN_WORDING=1 of scripts/run_nogate.sh) gives the frozen line, to
repeat a run made before 2026-12-05 04:04 EST. To change the wording, change the two lines below: nothing else
holds it (a workup prompt file may quote it in a rule; one that still quotes the frozen line is reworded when it is
rendered, with the wording of a test).

NOT changed here (not mine to edit; Amber's call): the frozen code under Eval/code (sp_consult.py, staged_consult.py:
the environment of the paper's tables and of the trained doctor), notebooks/category_only.py and stepper.py (the
notebooks), ICLR_Submission/Training. They still write "Not available in record."; this launcher rewords what they
hand over. Left as they are as well: "Later results on record", "No later result in record.", the "Case course" notes.
"""
from __future__ import annotations

import hashlib
import re

FROZEN = "Not available in record."
TEST_LINE = "This test is not available."
EXAM_LINE = "This examination is not available."
LINE_RE = re.compile(r"^(?P<item>[^\n]+?): Not available in record\.", re.M)
SHA = hashlib.sha256("\n".join((FROZEN, TEST_LINE, EXAM_LINE)).encode("utf-8")).hexdigest()[:12]


def reword(text: str, exams: set[str], all_exams: bool = False) -> tuple[str, int]:
    """The result text with every "<item>: Not available in record." reworded; how many lines were."""
    n = 0

    def fix(m: re.Match) -> str:
        nonlocal n
        n += 1
        item = m.group("item")
        return f"{item}: {EXAM_LINE if all_exams or item in exams else TEST_LINE}"
    out = LINE_RE.sub(fix, text or "")
    n += out.count(FROZEN)                       # a line of another shape: the wording of a test
    return out.replace(FROZEN, TEST_LINE), n


def switch_on(N) -> None:
    """Kept for nogate_run_na.py: the wording is the default of nogate_run.py now, so there is nothing to switch."""
    if getattr(N, "W", None) is None:
        raise SystemExit("na_wording: this nogate_run.py does not apply the wording itself")
