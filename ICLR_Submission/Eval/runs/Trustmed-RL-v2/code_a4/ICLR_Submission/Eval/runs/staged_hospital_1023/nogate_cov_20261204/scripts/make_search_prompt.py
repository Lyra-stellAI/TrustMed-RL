"""make_search_prompt.py -- writes ../prompts/Initial_Workup_PROMPT_search.txt: the user's Initial_Workup_PROMPT
(../prompts/Initial_Workup_PROMPT.txt, taken from their message by extract_prompt.py) with the search action.

The block and the place it goes are those of analysis/sft_order_cap_20261203/scripts/v2_prompt_search.py (made on
2026-12-04 for the same prompt: the environment's own search wording, between the consult_specialist block and
<action>abstention: out_of_knowledge</action>); that file is imported, not copied. ../prompts/search_block.txt is
the block alone: the only lines added to the user's text.

Checked here: with no search left the prompt renders byte for byte like the user's own text.
"""
import sys
from pathlib import Path

import jinja2

HERE = Path(__file__).resolve().parent
PROMPTS = HERE.parent / "prompts"
REPO = HERE.parents[5]
sys.path.insert(0, str(REPO / "analysis" / "sft_order_cap_20261203" / "scripts"))
import v2_prompt_search as V      # noqa: E402

FIELDS = dict(history_facts="H", workup_log="W", used_line="U", awaiting_line="A", remaining_workup_turns=7,
              first_workup_turn=False, max_categories=2)


def render(text: str, **more) -> str:
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)
    return env.from_string(text).render(**FIELDS, **more).rstrip("\n")


def main() -> int:
    own = (PROMPTS / "Initial_Workup_PROMPT.txt").read_text(encoding="utf-8")
    new = V.with_search(own)
    (PROMPTS / "Initial_Workup_PROMPT_search.txt").write_text(new, encoding="utf-8", newline="")
    (PROMPTS / "search_block.txt").write_text(V.BLOCK, encoding="utf-8", newline="")
    off = render(new, searches_left=0, searches_done=0)
    first = render(new, searches_left=3, searches_done=0)
    later = render(new, searches_left=2, searches_done=1)
    assert off == render(own), "with no search left the prompt must be the user's own text"
    assert new.replace(V.BLOCK, "") == own
    assert "<action>search:" in first and "<action>search:" in later and "<action>search:" not in off
    other = REPO / "analysis" / "sft_order_cap_20261203" / "prompts" / "CATEGORY_PROMPT_search.txt"
    same = other.is_file() and other.read_text(encoding="utf-8") == new
    print(f"user's prompt {len(own):,} chars -> with the search action {len(new):,} chars (+{len(V.BLOCK)} in one block)")
    print(f"identical to {other.name} of 12-04: {same}")
    print(f"rendered: no search left {len(off):,} chars (= the user's text), first search turn {len(first):,}, later {len(later):,}")
    print("---- the block (the only lines added) ----")
    print(V.BLOCK)
    print("---- as the doctor reads it before the first search ----")
    print(first[first.index("<action>search:"):first.index("<action>abstention: out_of_knowledge</action>")])
    print("---- and after one search ----")
    print(later[later.index("<action>search:"):later.index("<action>abstention: out_of_knowledge</action>")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
