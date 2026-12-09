"""make_adaptive_prompt.py [--check] — the two workup texts of make_sp_consult_prompt.py (the frozen sp_consult prompt,
the 82 categories, no integrity check, no mismatch) as a prompt that adapts to the doctor.

Amber 2026-12-06 02:06 EST: "改成3个体检系统。 ... 如果doctor agent tends to over workup。 Add this to the prompt
[CHOOSING THE NEXT ACTION ... WHEN TO FINISH ...] Avoid premature diagnostic closure, unnecessary investigations,
and redundant evidence acquisition. We are making prompt adaptive to agent performance".

    prompts/sp_consult_82_adaptive.first_turn.txt       the first workup turn      (--prompt)
    prompts/sp_consult_82_adaptive.turn2_onward.txt     every later workup turn    (--prompt-later)

Each is the text of prompts/sp_consult_82_nocheck.* with three changes and no other:

  1. "physical_examination: 1-4 examination categories" -> "1-{{ max_exams }}": the launcher's --exam-cap (3)
  2. before "Your admissible actions are:", shown only while `over_workup` is true: her two sections CHOOSING THE
     NEXT ACTION and WHEN TO FINISH, word for word as she pasted them — the text of her own workup prompt
     (prompts/Initial_Workup_PROMPT_search.first_and_later.turn2_onward.txt, where they stand before the actions too)
  3. in the closing instruction, after "... which single action best advances or ends the workup.", shown only
     while `over_workup` is true: "Avoid premature diagnostic closure, unnecessary investigations, and redundant
     evidence acquisition." — where her own prompt has the sentence: last, before the answer format

`over_workup` is the launcher's (nogate_run.py, point 8 of its head): false until the guard decision model has
answered Skip to --over-workup-after of the doctor's orders in the episode (default 2), true after that. The frozen
rule lines stay as they are ("... under-ordering loses the diagnosis"): she said add.

The script proves it before it writes: with over_workup false and 4 examination systems each text renders to the
nocheck text, letter for letter, in every state (first turn or later; 0-4 searches made); with over_workup true it
renders to that text with the two passages put in. --check: prove only, compare with the files on disk.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_sp_consult_prompt as base                    # noqa: E402  (the proven nocheck templates; nothing is written by it here)

HERE = base.HERE
OUT = HERE / "prompts"
NAME = "sp_consult_82_adaptive"
HERS = OUT / "Initial_Workup_PROMPT_search.first_and_later.turn2_onward.txt"      # read only: where the sections come from

# what she pasted, 2026-12-06 02:06 EST (’: the apostrophe of her text)
SECTIONS = (
    "CHOOSING THE NEXT ACTION\n"
    "\n"
    "- If a credible alternative explains the same findings, identify what would distinguish them. Reconsider the "
    "differential when an important finding conflicts with it. Prioritize a plausible time-sensitive condition when "
    "delay matters.\n"
    "- Before ordering an examination or test, state the question that remains open and how a plausible result would "
    "change the diagnosis or the next diagnostic step. Obtain any required confirmation still missing. If the "
    "findings establish a syndrome, pursue a suspected cause or subtype when a focused investigation could establish "
    "it.\n"
    "- Use existing findings first. When two investigations answer the same question, choose the least burdensome one "
    "that can answer it reliably and in time. Order complementary investigations together only when each is needed "
    "now. If the need for one depends on another’s result, review that result first.\n"
    "\n"
    "WHEN TO FINISH\n"
    "\n"
    "- Finalize when the patient’s findings support the diagnosis over credible alternatives at the level of "
    "specificity claimed, any required criteria are met, and further investigation is unlikely to change the "
    "conclusion. Stop at that point even if tests or turns remain.\n"
    "- If no feasible action can establish the suspected cause or subtype, give the broader diagnosis when the "
    "evidence establishes it. If no diagnosis is adequately supported and no informative action remains, use "
    "out_of_knowledge abstention.\n"
)
SENTENCE = "Avoid premature diagnostic closure, unnecessary investigations, and redundant evidence acquisition."

EXAM_FROZEN = "<action>physical_examination: 1-4 examination categories</action>"
EXAM = "<action>physical_examination: 1-{{ max_exams }} examination categories</action>"
MENU_HEAD = "Your admissible actions are:\n"
CLOSING = "which single action best advances or ends the workup."
FIELD = "over_workup"


def adaptive(text: str) -> str:
    text = base.once(text, EXAM_FROZEN, EXAM, "the line of physical_examination")                        # 1
    text = base.once(text, "\n\n" + MENU_HEAD,                                                           # 2
                     "\n\n{% if " + FIELD + " %}\n" + SECTIONS + "\n{% endif %}\n" + MENU_HEAD, "the head of the action menu")
    return base.once(text, CLOSING, CLOSING + "{% if " + FIELD + " %} " + SENTENCE + "{% endif %}",       # 3
                     "the closing instruction")


def prove(first: str, later: str, old_first: str, old_later: str) -> int:
    fill = {"history_facts": "- 58-year-old woman.\n- topics the patient could not answer: itching, pain",
            "workup_log": "1. physical_examination: vital signs\n   vital signs: normal.", "used_line": "(none yet)",
            "awaiting_line": "(none)", "remaining_workup_turns": 17}
    n = 0
    for wk_used in (0, 1, 2, 19):
        for done in range(base.CFG.max_searches + 2):
            state = dict(fill, first_workup_turn=wk_used == 0, max_categories=base.MAX_CATEGORIES, max_tests=3,
                         searches_done=done, searches_left=max(0, base.CFG.max_searches - done))
            plain = base.render(old_first if wk_used == 0 else old_later, **state)
            new = first if wk_used == 0 else later
            for exams in (4, 3):
                said = plain if exams == 4 else base.once(plain, "1-4 examination categories",
                                                          f"1-{exams} examination categories", "the rendered exam line")
                if base.render(new, **state, max_exams=exams, **{FIELD: False}) != said:
                    raise SystemExit(f"over_workup false, {exams} systems, turn {wk_used + 1}, {done} searches: the text "
                                     "is not the nocheck text")
                want = base.once(said, "\n\n" + MENU_HEAD, "\n\n" + SECTIONS + "\n" + MENU_HEAD, "the rendered menu head")
                want = base.once(want, CLOSING, CLOSING + " " + SENTENCE, "the rendered closing instruction")
                got = base.render(new, **state, max_exams=exams, **{FIELD: True})
                if got != want:
                    i = next((k for k, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
                    raise SystemExit(f"over_workup true, turn {wk_used + 1}: differs at char {i}: "
                                     f"{got[i - 60:i + 80]!r} / {want[i - 60:i + 80]!r}")
                n += 2
    return n


def main() -> int:
    old_first, old_later = base.template(0), base.template(1)
    for name, text in (("first_turn", old_first), ("turn2_onward", old_later)):         # the texts of the run of 12-05
        on_disk = (OUT / f"{base.NAME}.{name}.txt").read_text(encoding="utf-8")
        if on_disk != text:
            raise SystemExit(f"prompts/{base.NAME}.{name}.txt is not what make_sp_consult_prompt.py builds today")
    hers = HERS.read_text(encoding="utf-8")
    print("her two sections: " + ("the same text, letter for letter, as in " if SECTIONS in hers else "NOT found as written in ")
          + HERS.name + "; the sentence: " + ("in it too" if " ".join(SENTENCE.split()) in " ".join(hers.split()) else "NOT in it"))
    first, later = adaptive(old_first), adaptive(old_later)
    n = prove(first, later, old_first, old_later)
    print(f"proved: {n} renderings (first turn / later, 0-{base.CFG.max_searches + 1} searches made, 4 or 3 examination systems, "
          "over_workup false / true): false = the nocheck text; true = that text + the two passages")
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
