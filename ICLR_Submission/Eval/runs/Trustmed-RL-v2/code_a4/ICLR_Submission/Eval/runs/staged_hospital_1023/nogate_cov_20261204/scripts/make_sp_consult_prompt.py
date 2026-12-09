"""make_sp_consult_prompt.py [--check] — the frozen sp_consult workup prompt as the two workup texts of nogate_run.py,
with the 82 categories of the hospital order list as its test menu, without the integrity check and without the
mismatch abstention.

Amber 2026-12-05 21:21 EST: "拿sp_consult的prompt + 82个tests，去掉integrity check 和 mismatch 跑同样100个，我想对比一下".

    prompts/sp_consult_82_nocheck.first_turn.txt       the first workup turn      (--prompt)
    prompts/sp_consult_82_nocheck.turn2_onward.txt     every later workup turn    (--prompt-later)

Each text is what the frozen code renders (Eval/code/sp_consult.py: render_workup_prompt, prompt version 3,
contract 3, search on, abstention allowed — the settings of every run of this folder), taken from the frozen
functions themselves, with these changes and no other:

  1. the four lines of the old test menu (42 L1/L2 pairs) -> the 82 lines of the hospital order list, each
     `L1/L2 — what it holds`, copied from Amber's own workup prompt (the catalogue block of
     runs/first_later_100_rsi_all_na/prompts/first_turn.txt). In the order line above them: "1-4 test categories"
     -> 1-3 (what one order takes in this environment, --max-categories), and the example is spelled as the list
     spells it (`Imaging/Computed tomography`, frozen: `Imaging/Computed Tomography`)
  2. gone: "Verify every returned result belongs to the test you ordered; a conflict between a result and your
     order is a mismatch abstention."                                                     (integrity check)
  3. gone: " and that passed the integrity check" in the line of consult_specialist       (integrity check)
  4. gone: the action `abstention: mismatch — [modality / anatomy]`                        (mismatch)
  5. gone: "Use mismatch only when ... An unexpected clinical finding is not, by itself, a mismatch."  (mismatch)
  6. the Rules line quotes the result line of an unavailable item: "Not available in record." -> "This test is
     not available.", this folder's wording since 2026-12-05 04:04 EST (na_wording.py; the launcher would
     reword the quote when it renders the file anyway — the file shows what the doctor is sent)

Nothing else is reworded: the rules block of the first turn still names categories of the OLD menu
(`Laboratory/Clinical Chemistry`, `Laboratory/Urinalysis`, microbiology, ultrasound): it is the frozen text.
What depends on the turn is written as the launcher's template fields: the case data ({{ history_facts }} ...),
`1-{{ max_categories }}` test categories, and the search line (the long one before the first search, the short
one with the number left after it, none when the three are spent) — the frozen search_module().

The script proves it before it writes: for every state (first turn or later; 0-4 searches made) the template,
rendered the way nogate_run.py renders it, equals the frozen rendering with the six changes applied.
--check: prove only, compare with the files on disk, write nothing. Nothing under Eval/code is edited.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]              # nogate_cov_20261204
CODE = HERE.parents[2] / "code"                         # Eval/code
CATALOGUE_FROM = HERE / "runs" / "first_later_100_rsi_all_na" / "prompts" / "first_turn.txt"
OUT = HERE / "prompts"
NAME = "sp_consult_82_nocheck"
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(HERE))
import jinja2                    # noqa: E402
import sp_consult as S           # noqa: E402  (frozen: read, never edited)
import na_wording as W           # noqa: E402  (how an unavailable item is said in this folder)

CFG = S.Config(profiles=Path("profiles"), out=Path("out"), doctor_model="doctor", patient_model="patient",
               prompt_version=3, prompt_contract=3, menu_version=2, max_asks=10, max_workup_turns=20, max_searches=3,
               min_asks=0, min_workup_actions=0, panel_policy="crops_only", allow_defer=True,
               search_url="http://127.0.0.1:18130", post_baseline=True, rule_violation="noop", refusal_text="terse")
SLOTS = ("history_facts", "workup_log", "used_line", "awaiting_line", "remaining_workup_turns")
MAX_CATEGORIES = 3

ORDER_HEAD_FROZEN = ("<action>order_tests: 1-4 test categories as L1/L2 pairs, e.g. order_tests: Laboratory/Hematology, "
                     "Imaging/Computed Tomography</action> — choose EXACT pairs from:\n")
ORDER_HEAD = ("<action>order_tests: 1-{cap} test categories as L1/L2 pairs, e.g. order_tests: Laboratory/Hematology, "
              "Imaging/Computed tomography</action> — choose EXACT pairs from:\n")
CONSULT_HEAD = "<action>consult_specialist:"
GATE_CLAUSE = " and that passed the integrity check"
MISMATCH_ACTION = "<action>abstention: mismatch — [modality / anatomy]</action>\n\n"
MISMATCH_GUIDE = ("Use mismatch only when a returned study is untrustworthy because it conflicts with the ordered "
                  "modality or anatomy.\nAn unexpected clinical finding is not, by itself, a mismatch.\n\n")


def catalogue() -> str:
    """The 82 lines `L1/L2 — what it holds`, a blank line between the groups: Amber's catalogue block."""
    text = CATALOGUE_FROM.read_text(encoding="utf-8")
    block = text.split("TEST CATEGORY CATALOGUE\n", 1)[1].split("\nCURRENT CLINICAL STATE", 1)[0].strip("\n")
    lines = [ln for ln in block.split("\n") if ln.strip()]
    bad = [ln for ln in lines if not re.match(r"^[A-Z][A-Za-z ]+/[^\n—]+ — \S", ln)]
    if bad or len(lines) != 82 or len({ln.split(" — ")[0] for ln in lines}) != 82:
        raise SystemExit(f"catalogue block of {CATALOGUE_FROM.name}: {len(lines)} lines, not 82 categories; odd: {bad[:3]}")
    if any(mark in block for mark in ("{{", "{%", "{#")):
        raise SystemExit("the catalogue block holds template syntax")
    return block + "\n"


def frozen(wk_used: int, searches_done: int, fill: dict) -> str:
    """render_workup_prompt (sp_consult.py) for this turn, the case data as given."""
    return S.WORKUP_TEMPLATE_V3.format(
        rules_module=S.workup_rules(CFG, wk_used),
        action_menu=S.workup_menu(CFG, searches_done, wk_used=wk_used, must_end=False),
        integrity_module=S.integrity_module(CFG, 0), **fill)


def once(text: str, old: str, new: str, what: str) -> str:
    if text.count(old) != 1:
        raise SystemExit(f"{what}: found {text.count(old)} times in the frozen text, expected once")
    return text.replace(old, new)


def adapt(text: str, cap: str) -> str:
    """The six changes of this file's head, each on a passage the frozen text holds exactly once."""
    a = text.index(ORDER_HEAD_FROZEN) if text.count(ORDER_HEAD_FROZEN) == 1 else -1
    b = text.find(CONSULT_HEAD)
    if a < 0 or b < a:
        raise SystemExit("the order line or the consult line of the frozen menu is not where it was")
    old_menu = text[a + len(ORDER_HEAD_FROZEN):b]
    if [ln.split(":")[0] for ln in old_menu.strip("\n").split("\n")] != ["  Imaging", "  Laboratory", "  Pathology", "  Physiologic"]:
        raise SystemExit(f"the frozen test menu is not the four lines expected: {old_menu[:200]!r}")
    text = text[:a] + ORDER_HEAD.format(cap=cap) + catalogue() + "\n" + text[b:]                       # 1
    text = once(text, "\n\n" + S.INTEGRITY_LINE_V3, "", "the integrity line")                          # 2
    text = once(text, GATE_CLAUSE, "", "the gate clause of consult_specialist")                        # 3
    text = once(text, MISMATCH_ACTION, "", "the mismatch abstention")                                  # 4
    text = once(text, MISMATCH_GUIDE, "", "the guidance on mismatch")                                  # 5
    text = once(text, f'"{W.FROZEN}" is final', f'"{W.TEST_LINE}" is final', "the quoted result line")    # 6
    for word in ("mismatch", "integrity", W.FROZEN.lower()):
        if word in text.lower():
            raise SystemExit(f"'{word}' is still in the text after the changes")
    return text


def template(wk_used: int) -> str:
    """The text of this turn as a template of nogate_run.py (fields: the case data, max_categories, searches)."""
    text = adapt(frozen(wk_used, 0, {name: "{{ " + name + " }}" for name in SLOTS}), "{{ max_categories }}")
    full, brief = S.search_module(CFG, 0), S.search_module(CFG, 1)
    left = str(CFG.max_searches - 1)
    if not full.endswith("\n") or not brief.endswith("\n") or brief.count(left) != 1:
        raise SystemExit("the frozen search lines are not shaped as expected")
    block = ("{% if searches_left and searches_done == 0 %}\n" + full + "{% elif searches_left %}\n"
             + brief.replace(left, "{{ searches_left }}") + "{% endif %}\n")
    return once(text, full, block, "the search line")


def render(tpl: str, **fields) -> str:
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)   # nogate_run.main
    return env.from_string(tpl).render(**fields).rstrip("\n")


def prove(first: str, later: str) -> int:
    fill = {"history_facts": "- 58-year-old woman.\n- topics the patient could not answer: itching, pain",
            "workup_log": "1. physical_examination: vital signs\n   vital signs: normal.", "used_line": "(none yet)",
            "awaiting_line": "(none)", "remaining_workup_turns": 17}
    n = 0
    for wk_used in (0, 1, 2, 19):
        for done in range(CFG.max_searches + 2):
            want = adapt(frozen(wk_used, done, fill), str(MAX_CATEGORIES))
            got = render(first if wk_used == 0 else later, **fill, first_workup_turn=wk_used == 0,
                         max_categories=MAX_CATEGORIES, max_tests=3, searches_done=done,
                         searches_left=max(0, CFG.max_searches - done))
            if got != want:
                i = next((k for k, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
                raise SystemExit(f"turn {'1' if wk_used == 0 else '2+'}, {done} searches made: the template differs from "
                                 f"the frozen text + the six changes at char {i}: {got[i - 60:i + 80]!r} / {want[i - 60:i + 80]!r}")
            n += 1
    return n


def main() -> int:
    first, later = template(0), template(1)
    if template(2) != later or template(19) != later:
        raise SystemExit("the frozen text of turn 2 onward is not one text")
    n = prove(first, later)
    print(f"proved: in {n} states (first turn / later, 0-{CFG.max_searches + 1} searches made) the template renders to the "
          "frozen sp_consult prompt with the six changes and nothing else")
    for name, text in (("first_turn", first), ("turn2_onward", later)):
        path = OUT / f"{NAME}.{name}.txt"
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if "--check" in sys.argv[1:]:
            on_disk = path.read_text(encoding="utf-8") if path.exists() else None
            print(f"{name:13s} {'same as the file' if on_disk == text else 'DIFFERS from the file' if on_disk is not None else 'no file'}  sha256 {sha[:12]}  {path}")
            continue
        if path.exists():
            path.chmod(0o644)
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"{name:13s} {len(text.split()):5d} words {len(text):6d} chars  sha256 {sha[:12]}  {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
