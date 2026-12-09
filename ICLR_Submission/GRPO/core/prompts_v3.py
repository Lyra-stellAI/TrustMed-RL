"""Name bridge between `prompts.py` and the identifiers `sp_consult.py` still uses.

All live prompt text is in `prompts.py` (clean names). `sp_consult.py` still
selects between the live text and the retired v<=2 / contract 1-2 text inside
`prompt_version` / `prompt_contract` branches, under suffixed names. This module
maps the clean names onto those identifiers and re-exports the retired text
from `prompts_legacy.py`. It is deleted, together with `prompts_legacy.py`, when
those branches are removed from `sp_consult.py`.
"""

# live text (prompts.py) under the identifiers sp_consult.py uses today
from prompts import (  # noqa: F401
    PATIENT_PROMPT,
    HISTORY_TEMPLATE,
    HISTORY_MENU as HISTORY_MENU_C3,
    HISTORY_ASK_LINE as HISTORY_ASK_LINE_C3,
    FINAL_DX_LINE as FINAL_DX_LINE_C3,
    FINAL_DX_NOTE_HISTORY as FINAL_DX_NOTE_HISTORY_C3,
    BEGIN_WORKUP_LINE as BEGIN_WORKUP_LINE_C3,
    GATED_DX_MIN_ASKS as GATED_DX_MIN_ASKS_C3,
    GATED_DX_MIN_WORKUP as GATED_DX_MIN_WORKUP_C3,
    GATED_DX_HISTORY_FINAL as GATED_DX_HISTORY_FINAL_C3,
    GATED_BEGIN_WORKUP_MIN_ASKS as GATED_BEGIN_WORKUP_MIN_ASKS_C3,
    WORKUP_TEMPLATE as WORKUP_TEMPLATE_V3,
    WORKUP_RULES_FULL,
    WORKUP_RULES_BRIEF,
    INTEGRITY_LINE as INTEGRITY_LINE_V3,
    WORKUP_MENU as WORKUP_MENU_C3,
    SEARCH_LINE as SEARCH_LINE_V6,
    SEARCH_BRIEF as SEARCH_BRIEF_V6,
    ABSTENTION_LINES as DEFER_LINE_C3,
    DEFER_SLOT_PHRASES as _DEFER_SLOT_PHRASES_C3,
    DEFER_PREFIXES,
    BRACKET_NOTE as BRACKET_NOTE_C3,
    ABSTENTION_GUIDANCE as DEFER_GUIDANCE_C3,
    GATE_TEMPLATE as GATE_TEMPLATE_C3,
    CONCLUDE_MENU as CONCLUDE_MENU_C3,
    CONCLUDE_TEMPLATE as CONCLUDE_TEMPLATE_V3,
    TERMINAL_BRACKET_ERR,
    ASK_SHAPE_ERR,
    SINGLE_DX_ERR,
    SINGLE_DX_ERR_NO_DEFER,
    DEFER_SLOT_ERR as DEFER_SLOT_ERR_C3,
    ABSTENTION_PHASE_ERR,
    HISTORY_FINAL_PHASE_ERR,
    ABSTENTION_SPELLING_ERR,
)

# retired text, still referenced by the v<=2 / contract 1-2 branches
from prompts_legacy import (  # noqa: F401
    BEGIN_WORKUP_LINE,
    DEFER_LINE_V3,
    DEFER_SLOT_ERR,
    FINAL_DX_LINE,
    GATE_TEMPLATE,
    GATED_BEGIN_WORKUP_MIN_ASKS,
    GATED_DX_MIN_ASKS,
    GATED_DX_MIN_WORKUP,
    GATED_DX_MIN_WORKUP_HISTORY,
    HISTORY_ASK_LINE,
    HISTORY_MENU_V3,
    INTEGRITY_MODULE,
    SEARCH_BRIEF,
    WORKUP_MENU,
    _DEFER_SLOT_PHRASES,
)
