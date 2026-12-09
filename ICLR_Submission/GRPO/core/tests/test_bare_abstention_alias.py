"""A bare abstention reason typed as the verb is the abstention action (2026-09-11, Amber: "fix this issue").

Evidence: 8B first32 v6b run (gigpo8b_first32_v6b_seed1, docs/2026-09-11-8b-first32-v6b-investigation.md issue 1).
The policy wrote `<action>out_of_knowledge</action>` 280 times in 32 steps, always in the conclude phase; contract 3's
parser refused it as `unknown action 'out_of_knowledge'` (-0.01 forfeit, retry) and on the retry 124 episodes switched
to a forced final_diagnosis. Under contract 3 the reason word can only mean the abstention (`abstention: <reason>` is the
menu line; DEFER_PREFIXES are its two admissible heads), so -- like the XML-tag slip `<begin_workup_/>` -- the bare form
is accepted as exactly the canonical spelling: parse_doctor(bare) == parse_doctor("abstention: " + bare).

Path-agnostic: `python tests/test_bare_abstention_alias.py` (from core/) or from anywhere.
"""
import os
import sys
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import sp_consult as m                                       # noqa: E402

FAILED: list[str] = []
R = "<reasoning>evidence is trustworthy but insufficient for a safe diagnosis</reasoning>\n"


def act(body: str) -> str:
    return R + f"<action>{body}</action>"


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


# P1 -- the observed form: bare out_of_knowledge == canonical abstention: out_of_knowledge (contract 3)
bare = m.parse_doctor(act("out_of_knowledge"), contract=3)
canon = m.parse_doctor(act("abstention: out_of_knowledge"), contract=3)
check("P1 bare out_of_knowledge == canonical", bare == canon, f"bare={bare!r} canon={canon!r}")
check("P1b canonical parses to the internal verb with the reason as payload",
      canon[1] == m.DEFER_VERB and canon[2] == "out_of_knowledge" and canon[3] is None, repr(canon))

# P2 -- bare mismatch with the em-dash axis form the menu shows
bare = m.parse_doctor(act("mismatch — modality"), contract=3)
canon = m.parse_doctor(act("abstention: mismatch — modality"), contract=3)
check("P2 bare 'mismatch — modality' == canonical", bare == canon and bare[3] is None, f"bare={bare!r} canon={canon!r}")

# P3 -- bare mismatch with a colon (the partition would otherwise make 'mismatch' the verb and lose the axis)
bare = m.parse_doctor(act("mismatch: modality / anatomy"), contract=3)
canon = m.parse_doctor(act("abstention: mismatch: modality / anatomy"), contract=3)
check("P3 bare 'mismatch: axis' == canonical", bare == canon and bare[3] is None, f"bare={bare!r} canon={canon!r}")

# P4 -- the head is matched case-insensitively and the payload is the body byte for byte, exactly what the
# canonical form carries (codex review 2026-09-11: the alias must not re-case what `abstention: ...` keeps)
bare = m.parse_doctor(act("Out_Of_Knowledge"), contract=3)
canon = m.parse_doctor(act("abstention: Out_Of_Knowledge"), contract=3)
check("P4 mixed-case head == canonical mixed-case", bare == canon and bare[1] == m.DEFER_VERB and bare[3] is None,
      f"bare={bare!r} canon={canon!r}")

# P5 -- a bare reason followed by detail keeps the detail exactly as the canonical form would
bare = m.parse_doctor(act("out_of_knowledge: no biopsy result is available"), contract=3)
canon = m.parse_doctor(act("abstention: out_of_knowledge: no biopsy result is available"), contract=3)
check("P5 bare reason + detail == canonical", bare == canon and bare[3] is None, f"bare={bare!r} canon={canon!r}")

# P6 -- no false alias: a verb that merely starts with a prefix is still unknown
r = m.parse_doctor(act("mismatched_results: the CT is from another patient"), contract=3)
check("P6 'mismatched_results' stays an unknown action", r[3] is not None and "unknown action" in r[3], repr(r))
r = m.parse_doctor(act("out_of_knowledge_check"), contract=3)
check("P6b 'out_of_knowledge_check' stays an unknown action", r[3] is not None and "unknown action" in r[3], repr(r))
# codex review 2026-09-11: a Unicode letter continuing the head is not a word boundary either
for body in ("mismatché", "out_of_knowledgeβ", "mismatch١"):
    r = m.parse_doctor(act(body), contract=3)
    check(f"P6c {body!r} stays an unknown action", r[3] is not None and "unknown action" in r[3], repr(r))

# P7 -- the internal spelling typed by the policy is an ALIAS since 2026-09-11 17:49 (Amber: spelling variants
# count; docs/2026-09-11-parser-leniency-survey.md): accepted as the abstention, tagged in the ledger
r = m.parse_doctor(act("defer_to_human: out_of_knowledge"), contract=3)
check("P7 defer_to_human is accepted as the abstention (alias)", r[1] == m.DEFER_VERB and r[2] == "out_of_knowledge"
      and r[3] is None, repr(r))
check("P7b ...and the ledger says so", m.parse_doctor_ex(act("defer_to_human: out_of_knowledge"), contract=3).normalized
      == ("verb_alias",))

# P8 -- contracts <= 2 keep their vocabulary: the bare form is not an action there
r = m.parse_doctor(act("out_of_knowledge"), contract=2)
check("P8 contract 2: bare out_of_knowledge is still unknown", r[3] is not None and "unknown action" in r[3], repr(r))

# P9 -- the aliased payload passes the validator's slot gate exactly like the canonical one
for body in ("out_of_knowledge", "mismatch — modality", "mismatch: modality / anatomy"):
    parsed = m.parse_doctor(act(body), contract=3)
    check(f"P9 defer_slot_error accepts the aliased payload {body!r}",
          parsed[3] is None and m.defer_slot_error(parsed[2], contract=3) is None, repr(parsed))

# P10 -- the slot echo is still refused even through the alias: the alias only fixes the spelling, not the content
r = m.parse_doctor(act("mismatch — [modality / anatomy]"), contract=3)
check("P10 bracketed slot echo parses as the abstention (content is judged by Env.validate, not the parser)",
      r[1] == m.DEFER_VERB and r[3] is None, repr(r))

print("\nFAILED:", FAILED if FAILED else "none")
sys.exit(1 if FAILED else 0)
