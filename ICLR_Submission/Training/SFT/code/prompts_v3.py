"""Compatibility shim: the pv3 prompt namespace, re-exported by profile.

DO NOT EDIT PROMPTS HERE. This file exists so that `sp_consult.py`, the
exporters, the viewers and the suites keep resolving `prompts_v3.NAME` while
the text itself lives in one module per PROFILE:

    prompts_eval.py   contract 1-2 -- the baseline-experiment prompts
                      (byte-frozen), plus the scaffolding every contract
                      renders around its menu (templates, workup rules, gate
                      turn, search lines, patient agent)
    prompts_sft.py    contract 3 -- the SFT collection profile (`*_C3`)
    prompts_rl.py     the RL rollout profile -- today a 1:1 re-export of
                      prompts_sft (the student rolls out on the prompts it was
                      tuned on); any future RL-only divergence lives there and
                      bumps prompt_contract

Which file to edit is decided by which profile you mean to move, and the
renderers in `sp_consult.py` pick between them on `cfg.prompt_contract`
(`terminal_menu_lines`, `history_menu`, `workup_menu`, `defer_module`,
`contract3_trailer`). The contract-3 names are imported from their DEFINITION
site (`prompts_sft`) rather than from `prompts_rl`, so that the day RL diverges
it gets a contract number and a renderer branch instead of silently swapping
the text under SFT collection.
"""

from prompts_eval import (  # noqa: F401
    BEGIN_WORKUP_LINE,
    DEFER_LINE_V3,
    DEFER_PREFIXES,
    DEFER_SLOT_ERR,
    FINAL_DX_LINE,
    GATE_TEMPLATE,
    GATED_BEGIN_WORKUP_MIN_ASKS,
    GATED_DX_MIN_ASKS,
    GATED_DX_MIN_WORKUP,
    GATED_DX_MIN_WORKUP_HISTORY,
    HISTORY_ASK_LINE,
    HISTORY_MENU_V3,
    HISTORY_TEMPLATE,
    INTEGRITY_LINE_V3,
    INTEGRITY_MODULE,
    PATIENT_PROMPT,
    SEARCH_BRIEF,
    SEARCH_BRIEF_V6,
    SEARCH_LINE_V6,
    WORKUP_MENU,
    WORKUP_RULES_BRIEF,
    WORKUP_RULES_FULL,
    WORKUP_TEMPLATE_V3,
    _DEFER_SLOT_PHRASES,
)
from prompts_sft import (  # noqa: F401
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
    GATE_TEMPLATE_C3P,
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
