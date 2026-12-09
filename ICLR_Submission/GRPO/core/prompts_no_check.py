"""Doctor-facing text of a consultation WITHOUT the integrity check.

`Config.integrity_check=False` (2026-12-07, Amber: "drop integrity check, so it will be removed from
reward function, RL environment, and anchor key") takes the gate turn, the swapped study and the
`abstention: mismatch` action out of the consultation. Every sentence that named them has its
replacement here; everything else on a prompt still comes from `prompts.py`, which this file does not
change, so a consultation WITH the check renders exactly as before.

What the doctor reads with the check off, against `prompts.py`:

  workup rules      the INTEGRITY_LINE paragraph is not appended
  consult action    "...already ordered and received, and returns the written interpretation."
                    (no " and that passed the integrity check")
  abstention menu   ABSTENTION_LINES below: out_of_knowledge only
  menu footer       ABSTENTION_GUIDANCE below: the out_of_knowledge paragraph only
  returned study    "[image IMG-n attached — " + ATTACH_NOTE + "]"

The wording is the one the no-gate evaluation already runs with (Eval/runs/staged_hospital_1023/
nogate_cov_20261204: nogate_run.py, scripts/make_sp_consult_prompt.py), so a policy trained here meets
the same sentences when it is scored there.
"""

# the abstention menu: one abstention is left
ABSTENTION_LINES = "<action>abstention: out_of_knowledge</action>\n\n"

# the menu footer's second paragraph (prompts.ABSTENTION_GUIDANCE without its mismatch paragraph)
ABSTENTION_GUIDANCE = """Use out_of_knowledge only when the evidence is trustworthy but the available history, workup, consultations, and search are insufficient for a safe diagnosis. Appropriate abstention is accepted; unjustified abstention on a solvable case is an error."""

# a bracket echoed inside an abstention: the example names the one form this menu has
DEFER_SLOT_ERR = ('do not copy the [bracketed text]; output the action itself, e.g. '
                  '"abstention: out_of_knowledge"')

# `abstention: mismatch` typed by a policy that learned it elsewhere
MISMATCH_ERR = ("abstention: mismatch is not an action of this consultation: returned studies are not "
                "integrity-checked here; choose one of the admissible actions")

# the tail of a returned study's attach line
ATTACH_NOTE = "consult the matching specialist for the written interpretation"

# consult_specialist with nothing waiting for that department
NO_STUDY_HINT = "order the study first"
NO_STUDIES_LINE = "no studies awaiting interpretation"
