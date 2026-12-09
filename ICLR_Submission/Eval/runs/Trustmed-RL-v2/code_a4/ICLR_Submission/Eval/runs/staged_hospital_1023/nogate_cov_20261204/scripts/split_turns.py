"""split_turns.py PROMPT -- write the two texts a workup prompt holds: the first workup turn, and turn 2 onward.

    python scripts/split_turns.py prompts/Initial_Workup_PROMPT_search.first_and_later.txt

PROMPT is the template nogate_run.py takes with --prompt. Its lines `{% if first_workup_turn %}`,
`{% if not first_workup_turn %}`, `{% else %}` and `{% endif %}` (each alone on its line) choose between the two
turns. This script settles those lines only and leaves everything else as written (the {{ slots }}, the search
block), so each output is itself a prompt the launcher accepts, and it reads as the model gets it on that turn:

    <PROMPT>.first_turn.txt        the first workup turn
    <PROMPT>.turn2_onward.txt      every later workup turn

Before writing, both are checked against the launcher's own rendering of PROMPT (same Jinja settings), with search
on, used once, used up and off. An output that no longer equals what PROMPT gives (it was edited by hand, as
...first_turn.txt was on 2026-12-04) is left alone unless --force is given. The two outputs can also be run as they
are, each for its own turn:

    PROMPT=<...first_turn.txt> PROMPT_LATER=<...turn2_onward.txt> bash scripts/run_nogate.sh ...
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import jinja2

TURN_IF = re.compile(r"\{%-?\s*if\s+(not\s+)?first_workup_turn\s*-?%\}")
ANY_IF = re.compile(r"\{%-?\s*if\b.*%\}")
ELSE = re.compile(r"\{%-?\s*else\s*-?%\}")
ENDIF = re.compile(r"\{%-?\s*endif\s*-?%\}")
SLOTS = ("history_facts", "workup_log", "used_line", "awaiting_line", "remaining_workup_turns", "rules_module",
         "action_menu", "integrity_module")


def one_turn(text: str, first: bool) -> str:
    """The template with its first_workup_turn lines settled for one turn."""
    out, open_blocks = [], []                     # open_blocks: [is a turn block, its lines are kept]
    for line in text.split("\n"):
        tag = line.strip()
        turn_if = TURN_IF.fullmatch(tag)
        if turn_if:
            open_blocks.append([True, first != bool(turn_if.group(1))])
            continue
        if "first_workup_turn" in line:
            raise SystemExit(f"split_turns: first_workup_turn must stand in an `if` alone on its line: {line!r}")
        kept = all(keep for _, keep in open_blocks)
        if ANY_IF.fullmatch(tag):
            open_blocks.append([False, True])
        elif ELSE.fullmatch(tag) and open_blocks and open_blocks[-1][0]:
            open_blocks[-1][1] = not open_blocks[-1][1]
            continue
        elif ENDIF.fullmatch(tag):
            if not open_blocks:
                raise SystemExit("split_turns: an {% endif %} with no {% if %} before it")
            if open_blocks.pop()[0]:
                continue
        if kept:
            out.append(line)
    if open_blocks:
        raise SystemExit("split_turns: an {% if %} is never closed")
    return "\n".join(out)


def render(text: str, **fields) -> str:
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)   # as nogate_run.py
    return env.from_string(text).render(**{name: f"<{name}>" for name in SLOTS}, max_categories=3, max_tests=3, **fields)


def main() -> int:
    force = "--force" in sys.argv[1:]
    paths = [a for a in sys.argv[1:] if a != "--force"]
    if len(paths) != 1:
        raise SystemExit(__doc__)
    src = Path(paths[0])
    text = src.read_text(encoding="utf-8")
    for first, name in ((True, "first_turn"), (False, "turn2_onward")):
        part = one_turn(text, first)
        for left, done in ((3, 0), (2, 1), (0, 3), (0, 0)):
            state = dict(searches_left=left, searches_done=done)
            if render(part, first_workup_turn=not first, **state) != render(text, first_workup_turn=first, **state):
                raise SystemExit(f"split_turns: {name} differs from the launcher's rendering ({state}); nothing written")
        out = src.with_name(f"{src.stem}.{name}.txt")
        if out.exists() and out.read_text(encoding="utf-8") != part and not force:
            # Amber edited ...first_turn.txt itself on 2026-12-04 18:25 EST: a text changed by hand is never lost here
            print(f"{name:13s} NOT written: {out} differs from what PROMPT gives (edited by hand?); --force overwrites it")
            continue
        out.write_text(part, encoding="utf-8", newline="\n")
        words = len(render(part, first_workup_turn=first, searches_left=3, searches_done=0).split())
        print(f"{name:13s} {words:5d} words (slots empty, search not used yet)  {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
