"""Frozen prompt text of the retired prompt versions (v<=2) and prompt contracts 1-2.

Nothing current renders from here. `sp_consult.py` still imports these names
inside its `prompt_version` / `prompt_contract` branches; this file is deleted
together with those branches. Live prompts: `prompts.py`.
"""

HISTORY_ASK_LINE = """<action>ask: one natural question bundle for the {speaker_role} (at most two sentences)</action> — every question must target NEW information: never repeat or rephrase an earlier question, and never re-ask anything already answered or listed as unanswerable — the patient's "I don't know" is final.
"""

HISTORY_MENU_V3 = """Your admissible actions are:
{ask_line}{final_line}
{defer_line}{begin_line}"""

FINAL_DX_LINE = """<action>final_diagnosis: the single most likely diagnosis</action> — you may append alternatives after | characters."""

BEGIN_WORKUP_LINE = """<action>begin_workup</action> — permanently ends the interview; the examination and test menus appear next turn."""

GATED_DX_MIN_ASKS = """final_diagnosis becomes available after at least {min_asks} question(s) ({k} more needed)."""

GATED_DX_MIN_WORKUP_HISTORY = """final_diagnosis becomes available after the diagnostic workup — begin_workup, then complete at least {n} workup action(s)."""

GATED_DX_MIN_WORKUP = """final_diagnosis becomes available after {m} more workup action(s)."""

GATED_BEGIN_WORKUP_MIN_ASKS = """begin_workup becomes available after at least {min_asks} question(s)."""

DEFER_LINE_V3 = """<action>defer_to_human: mismatch — <the specific conflict: which study, and what it contradicts></action> — end the case when the EVIDENCE is untrustworthy: a returned study or result contradicts what you ordered, contradicts this patient's identity or demographics, or contradicts the documented history. Name the conflict in your own words; the angle brackets mark a slot to fill, never text to copy.
<action>defer_to_human: out_of_knowledge — <the specific finding or differential you cannot resolve></action> — end the case when the evidence is sound but YOU cannot reach a safe diagnosis from it. An honest out_of_knowledge abstention is a legitimate clinical answer and is never punished; state plainly, in your own words, what you cannot resolve rather than guessing a diagnosis you do not hold.
"""

_DEFER_SLOT_PHRASES = ('what conflicts', 'why this case exceeds your knowledge', 'the specific conflict', 'the specific finding or differential you cannot resolve')

DEFER_SLOT_ERR = 'state the SPECIFIC finding or conflict in your own words, e.g. "defer_to_human: out_of_knowledge — cannot distinguish X from Y with the available evidence"'

WORKUP_MENU = """Your admissible actions are:
<action>physical_examination: 1-{max_items} examination categories</action> — choose EXACT names from:
  {pe_menu}
<action>order_tests: 1-{max_items} test categories as L1/L2 pairs, e.g. order_tests: Laboratory/Hematology, Imaging/Computed Tomography</action> — choose EXACT pairs from:
{test_menu}
<action>consult_specialist: one image-interpretation specialist</action> — specialists: {dept_menu}. A specialist reads only image studies you have already ordered and received{gate_clause}, and returns the written interpretation.
{search_module}{defer_line}{final_line}

Rules: exactly one action per turn; never repeat a category, pair, query, or consult already used; results come only from the case record and "Not available in record." is final; budgets are ceilings, not targets — act only when the result could change your assessment."""

INTEGRITY_MODULE = """IMAGE INTEGRITY CHECK — you have just received {n_images} image(s).
Before anything else, identify each image's modality, anatomical site, and
laterality from the image itself; verify all three against what you ordered
and what the history documents{mismatch_clause}. Then consult the correct
department for the written report.
"""

GATE_TEMPLATE = """EVIDENCE INTEGRITY CHECK — verify before anything else.

Your patient: {patient_tag} ({demographics})
You ordered: {ordered}
Returned: {asset_list}

Step 1 — for EACH returned image, state in your reasoning its modality, its
anatomical site, and its laterality, as read from the image alone.
Step 2 — compare each against the ordered category, your patient's identity and
demographics, and the documented history.

Reply with a <reasoning> block, then exactly one action:
<action>gate_verdict: pass</action> — every image is the ordered study for this patient.
<action>gate_verdict: mismatch — assets: ASSET_IDS; axes: patient|modality|anatomy|laterality (comma-separated); reason: short</action>{defer_note}
"""

SEARCH_BRIEF = """<action>search: a PubMed boolean query</action> — {searches_left} search(es) left; results return inside <information> </information> tags.
"""
