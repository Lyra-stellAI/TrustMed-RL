"""nogate_run_course.py — nogate_run.py with course_notice.py switched on. Same flags, same output files.

    LAUNCHER=nogate_run_course.py bash scripts/run_nogate.sh own <out-subdir> <limit> <workers>

Amber 2026-12-04 18:46 EST: after the initial results the environment tells the doctor which procedure or treatment
came next, and the result recorded after it is ordered apart (`<category> — post-treatment`). See course_notice.py.

COURSE_SCRIPT=1 (with --standin, a test only, never a result): the scripted doctor orders every category the case
holds a record under, three an order, then every later result by the name the prompt lists it under, then ends.
That walks every notice and every later result of a case with no model.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import nogate_run as N          # noqa: E402
import course_notice            # noqa: E402

course_notice.switch_on(N)


def scripted(prompt: str, phase: str, calls: dict) -> str:
    import standin
    n = calls.get(phase, 0)
    if phase != "workup":
        return _STANDIN(prompt, phase, calls)
    calls[phase] = n + 1
    env = getattr(N._TL, "env", None)
    listed = re.search(re.escape(course_notice.HEAD) + r"([^\n]*)", prompt)
    if listed:                                                    # a later result is on record: order it as listed
        verb, _, names = listed.group(1).split("; ")[0].partition(": ")
        return standin._say("A later result is on record.", f"{verb}: " + ", ".join(names.split(", ")[:3]))
    if "todo" not in calls and env is not None:
        steps = getattr(env.ep, "steps", None) or {}
        calls["todo"] = [p for p in N.S.test_pairs(env.cfg.menu) if N.G.order_item("order_tests", p) in steps]
    todo = calls.get("todo") or []
    if todo:
        now, calls["todo"] = todo[:3], todo[3:]
        return standin._say("The record is read category by category.", "order_tests: " + ", ".join(now))
    return standin._say("Everything on record has been read.", "final_diagnosis: Cardiac arrhythmia")


if os.environ.get("COURSE_SCRIPT"):
    import standin
    _STANDIN = standin.answer
    standin.answer = scripted

if __name__ == "__main__":
    sys.exit(N.main())
