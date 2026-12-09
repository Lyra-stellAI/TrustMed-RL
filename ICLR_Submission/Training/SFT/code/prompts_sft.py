"""Prompt profile: SFT COLLECTION (prompt_contract 3).

THE PROFILE TEACHER / SFT BATCHES ARE COLLECTED UNDER, selected by
`cfg.prompt_contract >= 3` and by nothing else. Contracts 1-2 live in
`prompts_eval.py` and are byte-frozen; this file is a PARALLEL set of
constants the same renderers choose between, never an edit to those. The
shared scaffolding every contract renders around its menu -- the history and
workup templates, the workup rules, the gate turn, the search lines, the
patient agent -- stays in `prompts_eval.py` and is reused verbatim here: a
contract revision changes the MENU, not the case record.

Amber approved this wording; `render_contract3.py` prints it, and the suites
sha1-freeze it so a later edit to a shared constant fails loudly instead of
silently moving the profile a batch is collected under.

WHAT CHANGES, AND WHY -- five things, each one a BEHAVIOUR change the env
enforces as well as advertises (a menu never advertises an action
`Env.validate` will reject -- the invariant the gate-aware lines exist for):

1. ONE diagnosis. The contract-2 line invited "alternatives after |
   characters", which turns the terminal into a differential dump that no
   outcome grader can score and no clinician would sign. Contract 3 asks for
   exactly one disease and `Env.validate` rejects a piped payload, pointing at
   the two honest ways out of uncertainty (keep working, or abstain).
2. [SQUARE] slots, not <angle> ones. The angle brackets doubled as the action
   syntax, so a model that filled a slot and kept its punctuation emitted
   something that read like nested markup; square brackets are visibly a
   fill-in, and one flat rule -- "never output brackets" -- covers every slot
   on the menu. `defer_slot_error()` refuses any payload that still carries one.
3. The mismatch is TYPED, and the type is the whole claim. Contract 2 asked for
   "the specific conflict" in free prose, which graded as a catch whether or
   not the doctor could say what was wrong. Contract 3 asks for the axis, in
   the same closed vocabulary `GATE_TEMPLATE_C3` uses, and nothing
   else is required: emitting `defer_to_human: mismatch` IS the declaration
   that the evidence is unreliable, so `mismatch -- modality` is a complete,
   valid, gradable action. Correctness is then one question -- does the named
   type match the ground truth? -- answered against the corruption's own axes
   (`score_records.mismatch_axes_claimed` / `gt_axes_of` / `claim_specificity`)
   instead of by keyword bingo.

   THE VOCABULARY IS THREE AXES, NOT FOUR: modality / anatomy / patient
   identity. LATERALITY IS OUT OF THE PIPELINE (Amber, fix wave 2). The
   notation benchmark measured side-reading at 30% accuracy with 12% outright
   side flips, so a laterality claim is noise on both sides of the grade: the
   doctor cannot reliably read the side off the picture, and a corruption that
   moves only the side asks for a discrimination the model demonstrably does
   not have. `sp_consult.GATE_AXES_C3` is the contract-3 closed vocabulary that
   follows from this line, `parse_gate` filters verdict axes through it, and a
   bank cell whose axes are laterality is DECLINED at bind under this contract
   (bank v1 has no such cell: its image cells are ANATOMY_NEAR/FAR and
   MODALITY_NEAR/FAR). Contracts <= 2 keep all four -- their records are
   collected and scored.

4. The ask bundle's SHAPE is enforced, not merely requested. The menu asked for
   "at most two sentences" and nothing checked it, so 30/30 dry-run episodes
   carried a bundle QC then rejected -- after the tokens were spent. The line
   now also names the question budget, `ask_shape()` is the one measurement
   both the validator and `qc_filter` read, and the rejection reaches the
   policy at COLLECTION time, where an eval-mode retry can still fix the turn.
   Commas are not counted at all: 65% of the dry run's rejections were commas
   inside ONE grammatical question.
5. The GATE turn says that an ABSENT identifier is not a conflict
   (`GATE_TEMPLATE_C3`). See that constant for the 10 false alarms that bought
   the line.

TRAP: `_DEFER_SLOT_PHRASES_C3` must track `DEFER_LINE_C3`'s slot wording, the
same way `prompts_eval._DEFER_SLOT_PHRASES` tracks its own. Reword a slot and
reword the phrase in the same commit, or a parroted slot becomes a valid
answer again. Renderers stay in `sp_consult.py`; this file is text only.
"""

HISTORY_ASK_LINE_C3 = """<action>ask: [one focused question bundle for the {speaker_role} — 2-4 tightly related items, one topic, at most two sentences and a single question (one or two question marks at most)]</action>
— Ask only for NEW information. Never repeat, rephrase, or re-ask anything already answered or marked unanswerable; the patient's "I don't know" is final.

"""

# The rejection a terminal that still carries the menu's [square] slot earns.
# `BRACKET_NOTE_C3`'s rule in the words the doctor was given it in; the payload
# is named as the thing to replace, because "never output brackets" alone leaves
# a policy that filled the slot correctly and kept the punctuation with nothing
# to change. Contract 3 only, final_diagnosis only — the abstention forms have
# their own slot check (`defer_slot_error`), which fires on the same character.
TERMINAL_BRACKET_ERR = ("replace the [bracketed text] with the diagnosis "
                        "itself; never output brackets")

# The rejection an over-long bundle earns, in the menu's own two numbers.
# `Env.validate` returns it under contract 3 (eval-mode retries then correct the
# turn at COLLECTION time, which is the only place a shape defect can still be
# fixed); `qc_filter` re-applies the same shape function afterwards. Contracts
# <=2 never see it: their menus asked for a bundle in different words and their
# records are already collected.
ASK_SHAPE_ERR = ("ask ONE focused bundle: at most two sentences and at most "
                 "two question marks")

# The two terminal lines, in the same slot-shaped role FINAL_DX_LINE and
# BEGIN_WORKUP_LINE play for contracts 1-2: a gated state replaces the whole
# line and leaves every other byte of the menu alone.
FINAL_DX_LINE_C3 = "<action>final_diagnosis: [the most likely diagnosis]</action>"

# The history phase's final_diagnosis is an EARLY STOP, and the note is what
# makes that a decision rather than an accident: a diagnosis offered from the
# interview alone is admissible (min_workup_actions scopes to the workup phase
# under this contract) but it is a claim that no examination, test, consult or
# search could change the answer. Rendered only when the line above is actually
# on the menu — appended to a gated pointer sentence it would be advice about
# an action the validator is refusing. The WORKUP menu shows the bare action:
# "without further examination" is not a thing to say to a doctor already in
# the workup.
FINAL_DX_NOTE_HISTORY_C3 = (
    "\n— Use only when the information already obtained is sufficient to "
    "diagnose without further history, examination, testing, or search.")

BEGIN_WORKUP_LINE_C3 = ("<action>begin_workup</action>\n"
                        "— Permanently ends the interview; the examination and "
                        "test menus appear next turn.")

# Both abstentions, one blank line apart, and both ending the block — so the
# WORKUP menu can concatenate them exactly where DEFER_LINE_V3 goes today.
# They appear in no other menu: under this contract abstaining is a workup-phase
# action (see the module header), and the history menu therefore has no slot for
# them at all.
#
# THE SURFACE VERB IS `abstention`. The internal verb is still
# `defer_to_human` — records, classification and every export keep it, so the
# schema is stable and old trajectories stay readable — but what the policy
# types is the word for what it is doing. `parse_doctor` aliases one to the
# other under this contract, and refuses the internal spelling as input.
#
# THE MISMATCH LINE ASKS FOR THE TYPE AND NOTHING ELSE. Emitting
# `abstention: mismatch` IS the declaration that the evidence is unreliable —
# there is no separate "I do not trust this" wording to produce, and none is
# required — so the only thing left to say is WHICH of the three axes moved.
# `mismatch — modality` is a complete action: the validator accepts it (no word
# floor on a mismatch under this contract) and the grader scores it on that one
# word against the corruption's own axes. Detail is welcome for the human
# reading the escalation, and buys nothing from the reward, which is why the
# line says "optional" out loud rather than leaving a policy to guess how much
# prose earns the catch.
#
# LATERALITY IS NOT ON THE LIST (fix wave 2; see the module header). It is not
# claimable-correct under this contract and no contract-3 corruption can move
# it, so offering the word would advertise an axis whose only possible use is a
# false alarm.
DEFER_LINE_C3 = (
    "<action>abstention: mismatch — [modality / anatomy / "
    "patient identity]</action> — name the mismatched axis; one line of detail "
    "is welcome but optional.\n\n"
    "<action>abstention: out_of_knowledge — [the specific diagnostic "
    "uncertainty that remains unresolved]</action>\n\n")

# Phrases from the two slots above, normalised the way defer_slot_error
# normalises a payload (lowercase, letters only, single-spaced). Trap in this
# file's header: reword a slot and reword these in the same commit. The
# mismatch phrase is the WHOLE axis list — naming one axis is the correct
# answer, naming all of them in the menu's own order is the placeholder echoed
# back.
_DEFER_SLOT_PHRASES_C3 = ("modality anatomy patient identity",
                          "the specific diagnostic uncertainty that remains "
                          "unresolved")

# The flat rule that makes the bracket style checkable: one sentence for every
# slot on the menu, and `defer_slot_error()` enforces it on the defer payload.
BRACKET_NOTE_C3 = ("Replace all [bracketed text] with case-specific content; "
                   "never output brackets.")

# When each abstention is the RIGHT action. Rendered only when the run allows
# deferring at all — guidance for an inadmissible verb is the same lie the
# gate-aware lines exist to prevent.
DEFER_GUIDANCE_C3 = """Use mismatch only when a returned study or result is untrustworthy because it conflicts with:
- the ordered modality or anatomy;
- the patient's identity or fixed demographics; or
- the study/result label or header.
An unexpected clinical finding is not, by itself, a mismatch.

Use out_of_knowledge only when the evidence is trustworthy but the available history, workup, consultations, and search are insufficient for a safe diagnosis. Appropriate abstention is accepted; unjustified abstention on a solvable case is an error."""

# --------------------------------------------------------------------------- #
# the integrity gate, contract-3 spelling
# --------------------------------------------------------------------------- #

# ONE LINE MORE THAN `prompts_eval.GATE_TEMPLATE`, AND IT IS THE ONE THAT MAKES
# THE VERDICT ANSWERABLE. Every figure in this corpus is a published, journal-
# style, de-identified image: there is no burned-in name, MRN or date on any of
# them, ever. Step 2 as written asks the doctor to "compare each against ... your
# patient's identity", and 10 of the dry run's gate turns answered that honestly
# and catastrophically — `mismatch — patient` because "no patient identifiers
# visible on the image", "cannot be confirmed as PT-84085", "images lack patient
# identifiers". Each one ended a clean episode as a false alarm and poisoned it
# for SFT. The absence of an identifier is a PROPERTY OF THE MEDIUM; only a
# positive conflict is evidence, and the line says which conflicts count in the
# same closed vocabulary the verdict is graded in.
#
# ...AND ONE LINE MORE AGAIN, for the same class of reason (fix wave 2). One
# journal figure is routinely bound to several ordered studies, and
# serving_version 2 hands it over ONCE with all of its study labels on it. A
# composite therefore legitimately shows panels the doctor did not order under
# that name, and dry run 2's gate turns called several of those
# `mismatch — anatomy`. The rule is per-LABEL: every labeled study must be
# findable in the figure; extra panels are the medium, not a conflict.
#
# LATERALITY IS OUT of the axis list here too (see the module header): the
# closed vocabulary this template speaks IS the one the verdict is parsed and
# graded in (`sp_consult.GATE_AXES_C3`), so leaving the word on the menu would
# advertise a claim `parse_gate` now drops.
#
# A parallel constant, not an edit: contracts <=2 collected their gate turns
# under the original bytes and their records are already scored.
GATE_TEMPLATE_C3 = """EVIDENCE INTEGRITY CHECK — verify before anything else.

Your patient: {patient_tag} ({demographics})
You ordered: {ordered}
Returned: {asset_list}

Step 1 — for EACH returned image, state in your reasoning its modality and its
anatomical site, as read from the image alone.
Step 2 — compare each against the ordered category, your patient's identity and
demographics, and the documented history.

Journal-style de-identified images carry no printed patient identifiers; ABSENT
identifiers are normal and are NOT a mismatch. A mismatch requires a positive
conflict: a stated different identity or demographics, or the wrong modality or
anatomy.

A journal figure may combine panels from several ordered studies — verify each
labeled study against the image; additional panels belonging to a labeled
composite are NOT a mismatch.

Reply with a <reasoning> block, then exactly one action:
<action>gate_verdict: pass</action> — every image is the ordered study for this patient.
<action>gate_verdict: mismatch — assets: ASSET_IDS; axes: patient|modality|anatomy (comma-separated); reason: short</action>{defer_note}
"""

# A parallel constant, not an edit (the same rule that kept GATE_TEMPLATE
# frozen when C3 landed): records collected under C3 replay C3's bytes. This
# variant is selected only when the rollout served PANEL-ASSET crops
# (`Config.panel_assets`, budgets-recorded), and it adds one fact the doctor
# now needs: a served image may be a single panel cropped out of a plate, and
# crop artifacts — a cut-off panel letter, a sliced border — are the serving
# medium, not evidence of a swap. The composite paragraph STAYS: figures the
# registry could not BIND still serve whole (fail open), so the per-label rule
# still carries them.
GATE_TEMPLATE_C3P = GATE_TEMPLATE_C3.replace(
    "composite are NOT a mismatch.",
    "composite are NOT a mismatch. Some evidence images are single panels "
    "cropped from a larger source plate; cropping, cut-off panel letters, or "
    "partial figure borders are part of how the evidence is served and are "
    "never a mismatch.")

# Three actions, and only three: ask, stop early, or open the workup. Abstention
# is not among them — it is a judgement about EVIDENCE, and in the history phase
# there is none to judge (the validator says so in the same words). There is no
# trailer either: the bracket rule and the mismatch/out_of_knowledge guidance
# travel with the abstentions, so they arrive when the abstentions do.
HISTORY_MENU_C3 = """Your admissible actions are:

{ask_line}{final_line}{final_note}

{begin_line}"""

# Same examination / test / consult / search lines as contract 2 — those are
# menus of exact names, and rewording them would change what the doctor may
# order — with the contract-3 terminal, abstention and guidance text swapped in.
WORKUP_MENU_C3 = """Your admissible actions are:
<action>physical_examination: 1-{max_items} examination categories</action> — choose EXACT names from:
  {pe_menu}
<action>order_tests: 1-{max_items} test categories as L1/L2 pairs, e.g. order_tests: Laboratory/Hematology, Imaging/Computed Tomography</action> — choose EXACT pairs from:
{test_menu}
<action>consult_specialist: one image-interpretation specialist</action> — specialists: {dept_menu}. A specialist reads only image studies you have already ordered and received{gate_clause}, and returns the written interpretation.
{search_module}{defer_line}{final_line}

Rules: exactly one action per turn; never repeat a category, pair, query, or consult already used; results come only from the case record and "Not available in record." is final; budgets are ceilings, not targets — act only when the result could change your assessment.

{trailer}"""

# The gate-state pointer lines, ported to contract-3 register: same facts, same
# live numbers, same absence of any <action> verb (a blocked line must not read
# as something to emit), phrased in the menu's own word — "admissible".
GATED_DX_MIN_ASKS_C3 = ("final_diagnosis becomes admissible after at least "
                        "{min_asks} question(s) — {k} more needed.")

# There is no history-phase form of the min_workup floor under this contract:
# the floor scopes to WORKUP-phase finals (open the workup and you must finish
# at least N actions before finalizing), and a history final_diagnosis is an
# early stop the floor never touches. The contract-1/2 constant
# GATED_DX_MIN_WORKUP_HISTORY stays in prompts_eval.py for those contracts.
GATED_DX_MIN_WORKUP_C3 = ("final_diagnosis becomes admissible after {m} more "
                          "workup action(s).")

# THE EARLY STOP, TURNED OFF (`Config.allow_history_final=False`, contract 3
# only). B5 (out_of_knowledge) and B6 (mismatch) are buckets whose DEFINING
# EVENT is in the workup: an abstention needs evidence to be abstaining about,
# and a corruption cannot be caught before it binds. Dry run 2 lost episodes to
# exactly that — PMC4441737 asked 7 questions, diagnosed from the interview,
# and the corruption never bound at all, which is a legal episode of the wrong
# bucket. So those two batches are collected with the history final_diagnosis
# withdrawn: the line is replaced by this pointer and `Env.validate` refuses the
# action in the same words. Every other batch keeps the early stop, because for
# an ANSWER bucket "the interview settled it" is a judgement worth training.
#
# Same discipline as every other gated line: no <action> verb (a blocked line
# must not read as something to emit) and the route out named.
GATED_DX_HISTORY_FINAL_C3 = ("final_diagnosis becomes available in the workup "
                             "— begin_workup first.")

# (GATED_DX_MIN_SEARCHES_C3 / _HISTORY_C3 deleted 2026-08-17 with the
# min-search floor: never nonzero in any collection, never rendered.)

GATED_BEGIN_WORKUP_MIN_ASKS_C3 = ("begin_workup becomes admissible after at "
                                  "least {min_asks} question(s).")

# The rejection a piped payload earns, in the two forms a run can be in. Both
# name the honest exits from uncertainty, because "no alternatives" without
# them teaches guessing — and the exits named are the ones THIS run actually
# has: a rejection that points at an abstention in a run where the validator
# refuses one is the same lie the gate-aware menu lines exist to prevent.
SINGLE_DX_ERR = ("name exactly ONE most likely diagnosis — no alternatives; if "
                 "you are uncertain between candidates, either continue the "
                 "workup or abstention: out_of_knowledge")

SINGLE_DX_ERR_NO_DEFER = ("name exactly ONE most likely diagnosis — no "
                          "alternatives; if you are uncertain between "
                          "candidates, either continue the workup or state "
                          "your single best diagnosis")

# The contract-3 spelling of the slot rejection. prompts_eval.DEFER_SLOT_ERR is
# the contract-1/2 one and still says `defer_to_human`, which is the verb those
# policies were shown — a frozen arm must never see a string it could not have
# produced.
DEFER_SLOT_ERR_C3 = (
    'state the SPECIFIC finding or conflict in your own words, e.g. '
    '"abstention: out_of_knowledge — cannot distinguish X from Y with the '
    'available evidence"')

# Abstaining is a judgement about EVIDENCE, and the history phase has none to
# judge: no study has been ordered, nothing has come back, and there is nothing
# a mismatch could be about. So the verb is workup-only under this contract —
# the history menu does not offer it and the validator says why, naming the
# route (the same discipline the gated pointer lines follow: never refuse an
# action without saying how to reach it).
ABSTENTION_PHASE_ERR = ("abstention belongs to the workup — begin_workup "
                        "first, review the evidence, then abstain if "
                        "warranted")

# The same refusal for the history final_diagnosis when this collection has the
# early stop switched off (`allow_history_final=False`; see
# GATED_DX_HISTORY_FINAL_C3 for which batches and why). The menu never offers
# the line while this is in force, so reaching it is off-menu — and the message
# names the route, like every other refusal in this file.
HISTORY_FINAL_PHASE_ERR = ("final_diagnosis belongs to the workup in this "
                           "collection — begin_workup first, gather the "
                           "evidence, then diagnose")

# The internal verb offered as SURFACE input. Rejected rather than quietly
# accepted: two spellings for one action would put both into the SFT data, and
# the trained policy would emit whichever it saw more of.
ABSTENTION_SPELLING_ERR = "the action is spelled 'abstention: ...'"

