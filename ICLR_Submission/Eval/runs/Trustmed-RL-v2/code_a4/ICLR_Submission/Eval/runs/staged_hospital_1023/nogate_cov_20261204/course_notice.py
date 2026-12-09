"""course_notice.py — the course of the case told EARLY, and the later result ordered apart.

Amber 2026-12-04 18:46 EST: "test 100 cases with etiology results need to be seperated ordered (AFTER AGENT ORDER AN
INITIAL RESULTS that is before procedure or intervention, then environment will send the message to agent about the
intervention done which will show up in agnet prompt, then agent can use that information to order for example CT -
post-treatment)".

Switched on by the launcher nogate_run_course.py (`LAUNCHER=nogate_run_course.py` of scripts/run_nogate.sh). It sits
on nogate_run.py and changes nothing in it or under Eval/code.

What stays the frozen rule: one stage per order. The first order of a category (or body system) returns its earliest
results; what the record holds after them is returned only by another order.

What the frozen environment does about the course: it says THAT a later result exists ("Later results on record
(order again for the next): X (after a procedure or treatment)") and tells WHAT was done only above the later result
itself — that is, after the doctor has repeated the order without knowing what happened in between. In the pass of
2026-12-04 the doctor read 41 of the 1,159 later results on record (35 of 513 cases).

What changes here (my reading of the request above, told to Amber):
1. NOTICE. An order that returns results of an item whose NEXT results on record follow a procedure or treatment ends
   with what was done, at once:
       [Case course after the result above — Percutaneous drainage (5 days after presentation): Pus drained.]
       Results of Imaging/Computed tomography recorded after it are a separate order: order_tests: Imaging/Computed tomography — post-treatment
   It stays in the workup log, so every later workup prompt shows it. Each procedure or treatment is still said once
   in an episode: one told here is not repeated above the later result. Only the entries the frozen environment
   would report are reported (its guards against naming the definitive treatment are untouched), and only when a
   result on record follows them under an item the doctor has ordered.
2. HANDLE. The later result is ordered under its own name: `<item> — post-treatment` (a later result that follows no
   procedure or treatment: `<item> — later result`). The line under the used actions lists these names. The handle
   is read as "the next result of that item"; the same name without it is read the same way (frozen rule).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import sp_consult as S
import staged_consult as G

NOTICE_LINE = "[Case course after the result above — {what}]"
ORDER_LINE_NEW = "Results of {item} recorded after {it} are a separate order: {verb}: {item}{handle}"
ORDER_LINE_TOLD = "Results of {item} were also recorded after {names}: a separate order, {verb}: {item}{handle}"
HANDLE = " — post-treatment"                     # after a procedure or treatment
HANDLE_LATER = " — later result"                 # a later result with no procedure or treatment in between
FROZEN_HEAD = "Later results on record (order again for the next): "
HEAD = "Later results on record — not read yet. Each is a separate order, written exactly as here: "
# a handle in an order or an examination, however the dash is typed; cut before the frozen code reads the action
HANDLE_RE = re.compile(
    r"\s*(?:[—–-]|\()\s*(?:post[-\s]?(?:treatment|procedure|intervention|operative|op|therapy)"
    r"|after (?:the )?(?:treatment|procedure|intervention|surgery|therapy)|later results?|follow[-\s]?up)\s*\)?", re.I)
LIST_ACTION = re.compile(r"\s*(?:order_tests|physical_examination)\s*:", re.I)
SHA = hashlib.sha256("\n".join((NOTICE_LINE, ORDER_LINE_NEW, ORDER_LINE_TOLD, HANDLE, HANDLE_LATER, HEAD,
                                HANDLE_RE.pattern)).encode("utf-8")).hexdigest()[:12]


def strip_handles(text: str) -> str:
    """`order_tests: Imaging/Computed tomography — post-treatment` -> `order_tests: Imaging/Computed tomography`.
    Only inside the action of an order or an examination; every other answer is left as typed."""
    m = S.ACTION_RE.search(text or "")
    if not m or not LIST_ACTION.match(m.group(1)):
        return text
    body, n = HANDLE_RE.subn("", m.group(1))
    return text[:m.start(1)] + body + text[m.end(1):] if n else text


def handles_in_used_line(prompt: str) -> str:
    """The frozen line of later results, each item under the name it is ordered by here."""
    after = f" ({G.AFTER_COURSE})"

    def fix(m: re.Match) -> str:
        parts = []
        for part in m.group(1).split("; "):
            verb, _, names = part.partition(": ")
            items = [(name[:-len(after)] + HANDLE) if name.endswith(after) else (name + HANDLE_LATER)
                     for name in names.split(", ") if name]
            parts.append(f"{verb}: {', '.join(items)}")
        return HEAD + "; ".join(parts)
    return re.sub(re.escape(FROZEN_HEAD) + r"([^\n]*)", fix, prompt)


def switch_on(N) -> None:
    """N = the module nogate_run, before its main() is called."""

    class CourseNoticeEnv(N.NoGateEnv):
        def __init__(self, cfg, ep, swap_pool=()):
            super().__init__(cfg, ep, swap_pool)
            self.notices: list[dict] = []

        def _ahead(self, key: str) -> list[int]:
            """The procedures and treatments between what an ordered item has returned and its next result on
            record (the frozen follows_course(), as a list)."""
            course_of = getattr(self.ep, "course_of", None) or {}
            plan = (getattr(self.ep, "steps", None) or {}).get(key, ())
            back = {i for rids in plan for rid in rids if len(self._left(key, rid)) < len(self._units(key, rid))
                    for i in course_of.get(rid, ())}
            ahead = next(([rid for rid in rids if self._left(key, rid)] for rids in plan
                          if any(self._left(key, rid) for rid in rids)), [])
            return list(dict.fromkeys(i for rid in ahead for i in course_of.get(rid, ()) if i not in back))

        def execute(self, verb, payload):
            text, parts, extras = super().execute(verb, payload)
            if verb not in S.LIST_VERBS:
                return text, parts, extras
            lines = []
            for item, (key, _steps, _k, out) in self._turn.items():
                if not out or not self.has_later(key):
                    continue
                events = self._ahead(key)
                if not events:
                    continue                                   # a later result, nothing done in between: the used line
                new = [i for i in events if i not in self.course_shown]
                lines += [NOTICE_LINE.format(what=G.course_text(self.ep.course[i])) for i in new]
                if new:
                    lines.append(ORDER_LINE_NEW.format(item=item, verb=verb, handle=HANDLE,
                                                       it="it" if len(events) == 1 else "them"))
                else:
                    lines.append(ORDER_LINE_TOLD.format(item=item, verb=verb, handle=HANDLE, names=", ".join(
                        str(self.ep.course[i]["name"]) for i in events)))
                self.course_shown.update(new)                  # said once: not again above the later result
                self.notices.append({"item": item, "events": [str(self.ep.course[i]["name"]) for i in events],
                                     "new": len(new)})
                N._COUNT["course_notices"] += 1
            if lines:
                text = text.rstrip("\n") + "\n" + "\n".join(lines)
            return text, parts, extras

    base_prompt, base_install, base_make = N.workup_prompt, N.install, N.make

    def workup_prompt(*args, **kwargs) -> str:
        return handles_in_used_line(base_prompt(*args, **kwargs))

    def install(*args, **kwargs):
        state = base_install(*args, **kwargs)
        read = S.parse_doctor_ex                               # nogate_run's reading of an action (co.parse_order)

        def parse(text, *a, **k):
            return read(strip_handles(text), *a, **k)
        S.parse_doctor_ex = parse
        if N.OUT is not None:
            (N.OUT / "course_notice.json").write_text(json.dumps({
                "module": str(Path(__file__).resolve()),
                "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "wording_sha": SHA,
                "notice_line": NOTICE_LINE, "order_line": ORDER_LINE_NEW, "handle": HANDLE,
                "handle_later": HANDLE_LATER, "used_line_head": HEAD}, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"course_notice: on (wording {SHA}): a procedure or treatment is told after the result it follows; "
              f"the later result is ordered as `<item>{HANDLE}`")
        return state

    def make(original):
        run = base_make(original)

        def run_episode(cfg, row, doctor, patient, *args, **kwargs):
            rec = run(cfg, row, doctor, patient, *args, **kwargs)
            env = getattr(N._TL, "env", None)
            told = list(getattr(env, "notices", None) or [])
            rec.setdefault("budgets", {}).update(course_notice=True, course_notice_sha=SHA)
            rec.setdefault("metrics", {}).update(course_notices=len(told),
                                                 course_notice_events=sum(n["new"] for n in told))
            return rec
        return run_episode

    N.NoGateEnv, N.workup_prompt, N.install, N.make = CourseNoticeEnv, workup_prompt, install, make
