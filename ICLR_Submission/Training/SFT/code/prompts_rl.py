"""Prompt profile: RL ROLLOUT.

TODAY THIS IS THE SFT PROFILE, RE-EXPORTED 1:1 -- and that is a decision, not
an oversight. The student rolls out on the prompts it was tuned on: an RL
policy that meets a menu it never saw in SFT is off-distribution at step 1, and
the first thing it learns is the format, not the medicine. `prompt_contract 3`
is therefore one profile serving both phases, and the suites assert the
identity (every name below `is` the object in `prompts_sft`).

IF RL EVER NEEDS TO DIVERGE -- a shorter menu once the format is internalised,
a rules block trimmed for context, an exploration-shaped abstention line -- the
divergence is written HERE, as its own constants, and it BUMPS
`prompt_contract`: a new revision number, a new renderer branch, and the
records say which profile produced them (`budgets.prompt_contract`). It must
never be a quiet edit to the shared text, because then two phases would share
a contract number while rendering different prompts, and every replay -- the
SFT export, the GiGPO export, the viewers -- would rebuild the wrong one.

Nothing renders from this module today: `prompts_v3.py` (the compatibility
shim) imports the contract-3 names from their definition site in
`prompts_sft.py`. This file is the declaration that the RL profile IS that
text, and the place the first divergence goes.
"""

from prompts_sft import (  # noqa: F401  (1:1 re-export -- see the header)
    ABSTENTION_PHASE_ERR,
    ABSTENTION_SPELLING_ERR,
    ASK_SHAPE_ERR,
    BEGIN_WORKUP_LINE_C3,
    BRACKET_NOTE_C3,
    DEFER_GUIDANCE_C3,
    DEFER_LINE_C3,
    DEFER_SLOT_ERR_C3,
    FINAL_DX_NOTE_HISTORY_C3,
    FINAL_DX_LINE_C3,
    GATE_TEMPLATE_C3,
    GATED_BEGIN_WORKUP_MIN_ASKS_C3,
    GATED_DX_HISTORY_FINAL_C3,
    GATED_DX_MIN_ASKS_C3,
    GATED_DX_MIN_WORKUP_C3,
    HISTORY_ASK_LINE_C3,
    HISTORY_FINAL_PHASE_ERR,
    HISTORY_MENU_C3,
    SINGLE_DX_ERR,
    SINGLE_DX_ERR_NO_DEFER,
    TERMINAL_BRACKET_ERR,
    WORKUP_MENU_C3,
    _DEFER_SLOT_PHRASES_C3,
)
