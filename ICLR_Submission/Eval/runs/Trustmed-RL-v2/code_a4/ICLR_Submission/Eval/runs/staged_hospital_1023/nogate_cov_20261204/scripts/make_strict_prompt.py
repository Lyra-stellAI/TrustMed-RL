"""make_strict_prompt.py [--check] [--force] — the adaptive workup texts (make_adaptive_prompt.py) with strict mode.

Amber 2026-12-07 10:55 EST: "AT most 3 categroies, 连续两次有skip或者全部order的tests或者exams显示not available就用更严格的
prompt和更长的reasoning，要求模型carefully reevluate + deep thinking， + thorough clinical assessment and reasoning".

    prompts/sp_consult_82_strict.first_turn.txt       the first workup turn      (--prompt)
    prompts/sp_consult_82_strict.turn2_onward.txt     every later workup turn    (--prompt-later)

Each is the text of prompts/sp_consult_82_adaptive.* with two changes and no other:

  1. her sections CHOOSING THE NEXT ACTION / WHEN TO FINISH (before "Your admissible actions are:") are shown while
     `strict` is true, no longer while `over_workup` is true;
  2. the closing instruction. While `strict` is false it is the frozen one, as before. While `strict` is true it is
         Now it's your turn. {{ strict_text }}

         Avoid premature diagnostic closure, unnecessary investigations, and redundant evidence acquisition. This
         reasoning MUST be enclosed within <reasoning> </reasoning> tags. Then output exactly one admissible action
         within <action> </action> tags.
     (her sentence, which the adaptive text showed under over_workup, and the frozen sentences on the answer format).

`strict` and `strict_text` are the launcher's (nogate_run.py, point 12 of its head): strict is true once
--strict-after (2) of the doctor's orders or examinations in a row were answered Skip by the decision model or
returned no result, until one returns a result; strict_text is nogate_run.strict_text() — the words are defined
there, once, because the same text follows a Skip inside a turn. The limits are the launcher's too: at most
{{ max_categories }} (3) test categories an order, {{ max_exams }} (3) examination systems an examination.

The script proves it before it writes: with strict false each text renders to the adaptive text with over_workup
false, letter for letter, in every state (first turn or later; 0-4 searches made, searches left or not); with strict
true it renders to the adaptive text with over_workup true in which the closing instruction is the one above.
--check: prove only, and compare with the files on disk. A file on disk that differs is not overwritten without --force.
"""
from __future__ import annotations

import hashlib
import itertools
import sys
from pathlib import Path

import jinja2

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "prompts"
SOURCE, NAME = "sp_consult_82_adaptive", "sp_consult_82_strict"
PARTS = ("first_turn", "turn2_onward")

SECTIONS_IF = "{% if over_workup %}\nCHOOSING THE NEXT ACTION\n"
SECTIONS_IF_NEW = "{% if strict %}\nCHOOSING THE NEXT ACTION\n"
HERS = "Avoid premature diagnostic closure, unnecessary investigations, and redundant evidence acquisition."
OPEN = ("Now it's your turn. First reason step-by-step about the current situation — your leading diagnosis, the key "
        "alternatives, and which single action best advances or ends the workup.")
FORMAT = (" This reasoning MUST be enclosed within <reasoning> </reasoning> tags. Then output exactly one admissible "
          "action within <action> </action> tags.")
CLOSING = OPEN + "{% if over_workup %} " + HERS + "{% endif %}" + FORMAT
CLOSING_NEW = ("{% if strict %}\n"
               "Now it's your turn. {{ strict_text }}\n"
               "\n"
               + HERS + FORMAT + "\n"
               "{% else %}\n"
               + OPEN + FORMAT + "\n"
               "{% endif %}\n")
PROBE = "<<the strict text\n\nof the launcher>>"


def strict_template(adaptive: str) -> str:
    for old in (SECTIONS_IF, CLOSING):
        if adaptive.count(old) != 1:
            raise SystemExit(f"make_strict_prompt: expected once in the adaptive text, found {adaptive.count(old)} times: {old[:60]!r}")
    if not adaptive.rstrip("\n").endswith(CLOSING):
        raise SystemExit("make_strict_prompt: the closing instruction is not the end of the adaptive text")
    text = adaptive.replace(SECTIONS_IF, SECTIONS_IF_NEW).replace(CLOSING, CLOSING_NEW).rstrip("\n") + "\n"
    if "over_workup" in text:
        raise SystemExit("make_strict_prompt: the strict text still names over_workup")
    return text


def prove(adaptive: str, strict: str) -> int:
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)
    old, new = env.from_string(adaptive), env.from_string(strict)
    n = 0
    for first, done, left, exams in itertools.product((True, False), range(5), (0, 3), (3, 4)):
        base = dict(first_workup_turn=first, searches_done=done, searches_left=left, max_exams=exams, max_categories=3,
                    max_tests=3, history_facts="H\nH2", workup_log="W\nW2", used_line="U", awaiting_line="A",
                    remaining_workup_turns=7, rules_module="", action_menu="", integrity_module="")
        was_off = old.render(**base, over_workup=False).rstrip("\n")
        was_on = old.render(**base, over_workup=True).rstrip("\n")
        off = new.render(**base, strict=False, strict_text="").rstrip("\n")
        on = new.render(**base, strict=True, strict_text=PROBE).rstrip("\n")
        if off != was_off:
            raise SystemExit(f"make_strict_prompt: strict off is not the adaptive text with over_workup off ({first}, {done}, {left}, {exams})")
        tail_old = OPEN + " " + HERS + FORMAT
        tail_new = "Now it's your turn. " + PROBE + "\n\n" + HERS + FORMAT
        if not was_on.endswith(tail_old) or on != was_on[:-len(tail_old)] + tail_new:
            raise SystemExit(f"make_strict_prompt: strict on is not the adaptive text with the new closing ({first}, {done}, {left}, {exams})")
        n += 1
    return n


def main() -> int:
    check, force = "--check" in sys.argv, "--force" in sys.argv
    rc = 0
    for part in PARTS:
        src, dst = OUT / f"{SOURCE}.{part}.txt", OUT / f"{NAME}.{part}.txt"
        adaptive = src.read_text(encoding="utf-8")
        text = strict_template(adaptive)
        states = prove(adaptive, text)
        sha = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        on_disk = dst.read_text(encoding="utf-8") if dst.exists() else None
        if check:
            same = on_disk == text
            print(f"{dst.name}: proven in {states} states; on disk {'= the built text' if same else 'DIFFERS' if on_disk is not None else 'absent'} (sha {sha})")
            rc |= 0 if same else 1
        elif on_disk is not None and on_disk != text and not force:
            print(f"{dst.name}: on disk and different from the built text — not overwritten (--force to replace it)")
            rc |= 1
        else:
            dst.write_bytes(text.encode("utf-8"))
            print(f"{dst.name}: proven in {states} states, written ({len(text)} characters, sha {sha})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
