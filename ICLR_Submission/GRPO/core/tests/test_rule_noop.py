"""rule_violation=noop -- GiGPO-style handling of a well-formed action the rules refuse (2026-09-11, Amber 18:33
"用B，和gigpo一致的处理"; docs/2026-09-11-parser-leniency-survey.md).

Under the lenient env a refused RULE (cap, repeat, unknown item, study nobody awaits, phase, budget) costs the turn and
nothing else: the reason is the observation, reward 0, no forfeit row is charged; a list executes its admissible part
and says what it left out; a repeated question is answered with the earlier answer. FORMAT failures (no tags, an empty
action, a verb without its argument, a template echo, section E's unusable terminals) stay forfeits in every mode.
The strict default (rule_violation=forfeit) is byte-identical to the pre-09-11 env.

Series U. Path-agnostic: `python tests/test_rule_noop.py` (from core/) or from anywhere.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402

FAILED: list[str] = []
PROFILES = Path(os.environ.get("TRUSTMED_PROFILES_SAMPLE",
                               str(LH.parent / "data" / "profiles_sample_30.jsonl")))
TMP = Path(tempfile.mkdtemp())
OPEN = json.dumps({"answer": "The swelling started weeks ago.", "used_fact_ids": [], "unknown_topics": []})
ROWS = {r["pmcid"]: r for r in m.load_profiles(PROFILES)}
ROW = ROWS["PMC555544"]
SR = "<reasoning>scripted</reasoning>\n"


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


def cfg_for(tag: str, max_asks: int = 1, max_workup_turns: int = 4, **extra) -> m.Config:
    kw = {"max_asks": max_asks, "max_workup_turns": max_workup_turns, "max_searches": 0, "search_enabled": False}
    base = dict(images_dir=TMP, anchor_mode=m.ANCHOR_V7)
    base.update(extra)
    return g.kwargs_to_config(kw, profiles=PROFILES, out=TMP / tag, **base)


class Scripted:
    def __init__(self, outputs):
        self.outputs, self.model = list(outputs), "scripted"

    def complete(self, messages, pmcid, phase, step=None):
        return self.outputs.pop(0)


def run(cfg: m.Config, acts: list[str]) -> dict:
    return m.run_episode(cfg, ROW, Scripted(acts), Scripted([OPEN] * 8), [])


def A(body: str) -> str:
    return SR + f"<action>{body}</action>"


BEGIN = A("begin_workup")
PE_GEN = A("physical_examination: general")
FINAL = A("final_diagnosis: Invasive Aspergillosis")

# --------------------------------------------------------------------------- #
# U1 the knob is stamped; the default is the strict env
# --------------------------------------------------------------------------- #
rec = run(cfg_for("u1", rule_violation="noop"), [BEGIN, PE_GEN, FINAL])
check("U1 budgets.rule_violation stamped 'noop'", rec["budgets"].get("rule_violation") == "noop", json.dumps(rec["budgets"])[:200])
rec_s = run(cfg_for("u1s"), [BEGIN, PE_GEN, FINAL])
check("U1 default stamps 'forfeit'", rec_s["budgets"].get("rule_violation") == "forfeit")
try:
    m.Env(cfg_for("u1x", rule_violation="lenient"), m.Episode("PMC1", [], [], {}, "patient", "", []))
    check("U1 an unknown mode is refused by Env", False)
except ValueError as e:
    check("U1 an unknown mode is refused by Env", "rule_violation" in str(e))

# --------------------------------------------------------------------------- #
# U2 the cap truncates instead of refusing
# --------------------------------------------------------------------------- #
PE5 = A("physical_examination: general, skin, head, eyes, neck")
rec = run(cfg_for("u2", rule_violation="noop"), [BEGIN, PE5, FINAL])
t = rec["turns"][1]
check("U2 over-cap list: the first 4 execute",
      t["verb"] == "physical_examination" and t["payload"] == ["general", "skin", "head", "eyes"] and t["reward"] == 0.0,
      json.dumps(t)[:300])
check("U2 the note names what was not taken",
      t.get("notes") == ["at most 4 per action: neck not taken"] and "[at most 4 per action: neck not taken]" in t.get("observation", ""),
      repr(t.get("notes")))
check("U2 metrics: partial_lists 1, no forfeit, no no-op",
      rec["metrics"]["partial_lists"] == 1 and rec["metrics"]["format_forfeits"] == 0 and rec["metrics"]["rule_noops"] == 0
      and rec["metrics"]["invalid_turns"] == 0, json.dumps({k: rec["metrics"].get(k) for k in ("partial_lists", "format_forfeits", "rule_noops", "invalid_turns")}))

# --------------------------------------------------------------------------- #
# U3 repeats are skipped, the new items execute; U4 all repeats -> a no-op turn
# --------------------------------------------------------------------------- #
rec = run(cfg_for("u3", rule_violation="noop"), [BEGIN, PE_GEN, A("physical_examination: general, skin"), FINAL])
t = rec["turns"][2]
check("U3 repeat skipped, new item executed", t["verb"] == "physical_examination" and t["payload"] == ["skin"]
      and t.get("notes") == ["general: already examined, skipped"] and t["reward"] == 0.0, json.dumps(t)[:300])
rec = run(cfg_for("u4", rule_violation="noop"), [BEGIN, PE_GEN, PE_GEN, FINAL])
t = rec["turns"][2]
check("U4 a list of only repeats is a no-op turn: reward 0, noop, reason in the observation",
      t["verb"] == "invalid" and t.get("noop") is True and t["reward"] == 0.0 and t["forfeit_class"] == "rule"
      and str(t.get("error", "")).startswith("nothing to execute") and t["observation"] == "No action taken: nothing to do.",
      json.dumps(t)[:300])
check("U4 metrics: rule_noops 1, invalid_turns 1, format_forfeits 0",
      rec["metrics"]["rule_noops"] == 1 and rec["metrics"]["invalid_turns"] == 1 and rec["metrics"]["format_forfeits"] == 0)
check("U4 the no-op turn spent a workup turn", rec["metrics"]["workup_turns"] == 2)

# --------------------------------------------------------------------------- #
# U5 an item the parser could not resolve is dropped with a note; the rest executes
# --------------------------------------------------------------------------- #
rec = run(cfg_for("u5", rule_violation="noop"), [BEGIN, A("order_tests: Imaging/Radiology, Laboratory/Hematology"), FINAL])
t = rec["turns"][1]
check("U5 unknown item dropped, the rest ordered", t["verb"] == "order_tests" and t["payload"] == ["Laboratory/Hematology"]
      and t.get("notes") == ["Imaging/Radiology: not on the menu, skipped"], json.dumps(t)[:300])
rec = run(cfg_for("u5b", rule_violation="noop"), [BEGIN, A("order_tests: Imaging/Radiology"), FINAL])
t = rec["turns"][1]
check("U5 a list with nothing resolvable is a no-op turn", t["verb"] == "invalid" and t.get("noop") is True and t["reward"] == 0.0,
      json.dumps(t)[:300])

# --------------------------------------------------------------------------- #
# U6 a repeated question gets the earlier answer back; the ask is spent; nothing is charged
# --------------------------------------------------------------------------- #
cfg6 = cfg_for("u6", max_asks=3, rule_violation="noop")
rec = run(cfg6, [A("ask: Do you have fever or chills?"), A("ask: Have you had any fever?"), BEGIN, PE_GEN, FINAL])
t1, t2 = rec["turns"][0], rec["turns"][1]
check("U6 first ask reaches the patient", t1["verb"] == "ask" and t1["patient"]["answer"] == "The swelling started weeks ago.")
check("U6 the repeat is answered by the env with the earlier answer",
      t2["verb"] == "ask" and t2.get("rule_noop") == "repeat_question" and t2["reward"] == 0.0
      and t2["patient"]["answer"] == "I already answered that: The swelling started weeks ago."
      and t2["patient"].get("repeat_of") == 0, json.dumps(t2)[:400])
check("U6 the ask budget was spent (2 of 3) and metrics count it",
      rec["metrics"]["asks_used"] == 2 and rec["metrics"]["repeat_answers"] == 1 and rec["metrics"]["invalid_turns"] == 0)
rec_s = run(cfg_for("u6s", max_asks=3), [A("ask: Do you have fever or chills?"), A("ask: Have you had any fever?"), BEGIN, PE_GEN, FINAL])
t2s = rec_s["turns"][1]
check("U6 strict default: the repeat is still a forfeit",
      t2s["verb"] == "invalid" and t2s["reward"] == cfg6.invalid_penalty and str(t2s["error"]).startswith("this substantially repeats"),
      json.dumps(t2s)[:300])

# --------------------------------------------------------------------------- #
# U7 FORMAT failures stay forfeits under noop
# --------------------------------------------------------------------------- #
rec = run(cfg_for("u7", rule_violation="noop"), [BEGIN, A("consult_specialist"), FINAL])
t = rec["turns"][1]
check("U7 consult_specialist with no department is charged (Amber: 必须罚)",
      t["verb"] == "invalid" and t["reward"] < 0 and t["forfeit_class"] == "format" and "noop" not in t
      and t["observation"].startswith("Invalid action ("), json.dumps(t)[:300])
rec = run(cfg_for("u7b", rule_violation="noop"), [BEGIN, "<reasoning>scripted</reasoning>\nphysical_examination: general", FINAL])
t = rec["turns"][1]
check("U7 a missing <action> block is charged", t["verb"] == "invalid" and t["reward"] < 0 and t["forfeit_class"] == "format",
      json.dumps(t)[:300])
rec = run(cfg_for("u7c", rule_violation="noop"), [BEGIN, A("physical_examination: [1-2 examination categories]"), FINAL])
t = rec["turns"][1]
check("U7 a list that is only the menu's [bracketed slot] echoed back is charged (template echo)",
      t["verb"] == "invalid" and t["reward"] < 0 and t["forfeit_class"] == "format"
      and str(t.get("error", "")).startswith("template echo"), json.dumps(t)[:300])
rec = run(cfg_for("u7d", rule_violation="noop"), [BEGIN, A("final_diagnosis: [the most likely diagnosis]"), FINAL])
t = rec["turns"][1]
check("U7 a bracketed final is charged", t["verb"] == "invalid" and t["reward"] < 0 and t["forfeit_class"] == "format",
      json.dumps(t)[:300])
check("U7 metrics.format_forfeits counts it", rec["metrics"]["format_forfeits"] == 1 and rec["metrics"]["rule_noops"] == 0)

# --------------------------------------------------------------------------- #
# U8 a RULE refusal is a no-op: consult with nothing awaiting
# --------------------------------------------------------------------------- #
rec = run(cfg_for("u8", rule_violation="noop"), [BEGIN, A("consult_specialist: radiology"), FINAL])
t = rec["turns"][1]
check("U8 consult with no study awaiting: no-op, reward 0, the reason is the observation",
      t["verb"] == "invalid" and t.get("noop") is True and t["reward"] == 0.0 and t["forfeit_class"] == "rule"
      and t["observation"] == "No action taken: no study is waiting for radiology.", json.dumps(t)[:300])
rec_s = run(cfg_for("u8s"), [BEGIN, A("consult_specialist: radiology"), FINAL])
t = rec_s["turns"][1]
check("U8 strict default: the same action is a forfeit", t["verb"] == "invalid" and t["reward"] < 0 and "noop" not in t)

# --------------------------------------------------------------------------- #
# U9 the conclude phase: a non-terminal is a no-op row, then one more sample, then the terminal
# --------------------------------------------------------------------------- #
cfg9 = cfg_for("u9", max_workup_turns=2, rule_violation="noop")
rec = run(cfg9, [BEGIN, PE_GEN, A("physical_examination: skin"), A("order_tests: Imaging/Computed Tomography"), FINAL])
t = rec["turns"][3]
check("U9 conclude-phase non-terminal under noop: no-op row (reward 0), conclude_retry, then the terminal lands",
      t["phase"] == "conclude" and t["verb"] == "invalid" and t.get("noop") is True and t["reward"] == 0.0
      and t.get("conclude_retry") is True and rec["final"]["kind"] == "final_diagnosis" and rec["final"]["source"] == "model",
      json.dumps(t)[:300])
check("U9 metrics: conclude_forfeits 1 (the counter keeps its name), rule_noops 1",
      rec["metrics"]["conclude_forfeits"] == 1 and rec["metrics"]["rule_noops"] == 1)

# --------------------------------------------------------------------------- #
# U10 the strict default is unchanged for the same scripts
# --------------------------------------------------------------------------- #
rec = run(cfg_for("u10"), [BEGIN, PE5, FINAL])
t = rec["turns"][1]
check("U10 strict: over-cap is a forfeit (-0.01), classed 'rule', no notes",
      t["verb"] == "invalid" and t["reward"] == m.INVALID_PENALTY and t["forfeit_class"] == "rule" and "notes" not in t
      and t["observation"].startswith("Invalid action (at most 4"), json.dumps(t)[:300])

# --------------------------------------------------------------------------- #
# U11 forfeit_class table
# --------------------------------------------------------------------------- #
for err in ("missing <reasoning> </reasoning> block; it is mandatory before the action", "missing <action> </action> block",
            "unknown action ''; admissible: ask", "unknown specialist ''; image-interpretation specialists: radiology",
            "the ask slot was echoed as written; ask a real question", "give 1-4 examination categories from the menu",
            "'ask' needs a payload after the colon", m.DEFER_SLOT_ERR_C3, m.TERMINAL_BRACKET_ERR, m.NO_DX_ERR_TAG,
            m.SINGLE_DX_ERR, m.EMPTY_LIST_ERR, "template echo: [1-2 examination categories]: not on the menu, skipped"):
    check(f"U11 format: {err[:40]!r}", m.forfeit_class(err) == "format")
for err in ("at most 4 pairs per action", "already ordered: ['Laboratory/Hematology']; never repeat a pair",
            "'radiology' has no studies awaiting interpretation — order the study first",
            "unknown action 'finish_workup'; admissible: ask", "this substantially repeats an earlier question",
            "the search budget (1) is exhausted", "identical query already searched", m.ABSTENTION_PHASE_ERR,
            "no workup actions remain: you must output final_diagnosis or abstention",
            "unknown category 'Laboratory/Pathology'; use exact names from the action menu",
            "nothing to execute: general: already examined, skipped"):
    check(f"U11 rule: {err[:40]!r}", m.forfeit_class(err) == "rule")

# --------------------------------------------------------------------------- #
# U12 terse no-op wording (Amber 2026-09-11 19:24): the fact, no instruction, no menu list; full = validator words
# --------------------------------------------------------------------------- #
for err, terse in (("'radiology' has no studies awaiting interpretation — order the study first; it must pass the integrity check", "no study is waiting for radiology"),
                   ("already ordered: ['Laboratory/Hematology']; never repeat a pair; if nothing informative remains, output final_diagnosis or abstention", "already done"),
                   ("nothing to execute: general: already examined, skipped", "nothing to do"),
                   ("at most 4 pairs per action", "over the per-action cap"),
                   ("unknown action 'finish_workup'; admissible: ask, begin_workup, physical_examination", "unknown action"),
                   ("unknown category 'Laboratory/Pathology'; use exact names from the action menu", "not on the menu"),
                   ("unknown specialist 'psychiatry'; image-interpretation specialists: radiology, pathology", "unknown specialist"),
                   ("the search budget (1) is exhausted; if nothing informative remains, output final_diagnosis", "search budget spent"),
                   ("identical query already searched; refine it or act on what you have", "already searched"),
                   (m.ABSTENTION_PHASE_ERR, "not available in this phase"),
                   ("no workup actions remain: you must output final_diagnosis or abstention", "no workup actions left"),
                   ("abstention is not available in this run; continue the workup or output final_diagnosis", "abstention is not available in this run"),
                   ("this substantially repeats an earlier question — answers already given are final", "repeated question"),
                   ("some new wording; with an instruction after the semicolon", "some new wording")):
    check(f"U12 terse {err[:38]!r} -> {terse!r}", m.terse_reason(err) == terse, repr(m.terse_reason(err)))
check("U12 noop_observation terse / full",
      m.noop_observation("at most 4 pairs per action") == "No action taken: over the per-action cap."
      and m.noop_observation("at most 4 pairs per action", "full") == "No action taken (at most 4 pairs per action).")
for obs in (rec["turns"][1]["observation"] for rec in (run(cfg_for("u12", rule_violation="noop"), [BEGIN, A("consult_specialist: radiology"), FINAL]),)):
    check("U12 a live no-op observation carries no instruction words", obs == "No action taken: no study is waiting for radiology."
          and "order" not in obs and "output" not in obs, obs)
rec = run(cfg_for("u12f", rule_violation="noop", refusal_text="full"), [BEGIN, A("consult_specialist: radiology"), FINAL])
check("U12 refusal_text=full keeps the validator's words",
      rec["turns"][1]["observation"].startswith("No action taken ('radiology' has no studies awaiting"), rec["turns"][1]["observation"][:120])
check("U12 budgets stamp refusal_text", rec["budgets"].get("refusal_text") == "full"
      and run(cfg_for("u12t", rule_violation="noop"), [BEGIN, PE_GEN, FINAL])["budgets"].get("refusal_text") == "terse")
rec = run(cfg_for("u12p", rule_violation="noop"), [BEGIN, A("consult_specialist"), FINAL])
check("U12 a charged forfeit keeps the validator's words in terse mode too",
      rec["turns"][1]["observation"].startswith("Invalid action (unknown specialist ''"), rec["turns"][1]["observation"][:120])

print("\nFAILED:", FAILED if FAILED else "none")
sys.exit(1 if FAILED else 0)
