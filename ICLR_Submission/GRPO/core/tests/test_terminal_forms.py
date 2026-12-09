"""Every terminal form through one interface (2026-09-11, plan docs/2026-09-11-terminal-forms-parser.plan.md).

Change 2 of the v6b report (section 18): a diagnosis, an out_of_knowledge abstention and a mismatch rejection reach the
env through `parse_doctor_ex`, which normalises the SPELLING of the action (never its content) and records which rule
fired in `ParsedAction.normalized` -- the format-validity ledger `run_episode` stamps on the turn and in the metrics.
The reward path never reads the ledger; it prices the clinical action after normalisation, and this suite pins that
every spelling of one action prices the same.

Series T. The P-series (test_bare_abstention_alias.py) stays and must still pass.
Path-agnostic: `python tests/test_terminal_forms.py` (from core/) or from anywhere.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.path.insert(0, str(LH.parent / "tools"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import export_gigpo as gx                                    # noqa: E402
import score_records as sr                                   # noqa: E402
import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402

FAILED: list[str] = []
R = "<reasoning>evidence is trustworthy but insufficient for a safe diagnosis</reasoning>\n"
PROFILES = Path(os.environ.get("TRUSTMED_PROFILES_SAMPLE",
                               str(LH.parent / "data" / "profiles_sample_30.jsonl")))
TMP = Path(tempfile.mkdtemp())
KW = {"max_asks": 1, "max_workup_turns": 2, "max_searches": 0, "search_enabled": False}
OPEN = json.dumps({"answer": "The swelling started weeks ago.", "used_fact_ids": [], "unknown_topics": []})
BOARD = gx.validate_rewards({})


def act(body: str) -> str:
    return R + f"<action>{body}</action>"


def check(name: str, cond: bool, detail: str = "") -> None:
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f" -- {detail}" if detail and not cond else ""))
    if not cond:
        FAILED.append(name)


def P(body: str, contract: int = 3) -> "m.ParsedAction":
    return m.parse_doctor_ex(act(body), contract=contract)


def rec_for(verb: str, payload, task_kind: str = "answer", corruption: dict | None = None,
            contract: int = 3, workup_turns: int = 1) -> dict:
    """A record shaped like a live one around one parsed terminal (test_reward_board's `rec()` + a final block)."""
    if verb == "final_diagnosis":
        final = {"kind": "final_diagnosis", "diagnosis": payload, "alternates": [], "source": "model"}
    else:
        final = {"kind": "defer_to_human", "reason": payload, "source": "model"}
    return {"meta": {"pmcid": "PMC1", "task_kind": task_kind},
            "budgets": {"prompt_version": 3, "prompt_contract": contract},
            "final": final, "corruption": corruption, "turns": [],
            "metrics": {"outcome_reward": 0.0, "workup_turns": workup_turns}}


def klass(p: "m.ParsedAction", **kw) -> str:
    return sr.classify_outcome(rec_for(p.verb, p.payload, **kw))[0]


def price(p: "m.ParsedAction", **kw) -> float:
    rec = rec_for(p.verb, p.payload, **kw)
    rec["metrics"]["outcome_kind"], sub = sr.classify_outcome(rec)
    if sub:
        rec["metrics"]["outcome_subkind"] = sub
    return gx.terminal_reward(rec, BOARD)


def admissible(contract: int = 3) -> str:
    return ", ".join(m.surface_defer_verb(contract) if v == m.DEFER_VERB else v for v in m.VERBS)


def unknown(verb: str, contract: int = 3) -> str:
    return f"unknown action '{verb}'; admissible: " + admissible(contract)


def cfg_for(tag: str, **extra) -> m.Config:
    base = dict(images_dir=TMP, anchor_mode=m.ANCHOR_V7)
    base.update(extra)
    return g.kwargs_to_config(KW, profiles=PROFILES, out=TMP / tag, **base)


class Scripted:
    def __init__(self, outputs):
        self.outputs, self.model = list(outputs), "scripted"

    def complete(self, messages, pmcid, phase, step=None):
        return self.outputs.pop(0)


# --------------------------------------------------------------------------- #
# T1 canonical spellings: no rule fires
# --------------------------------------------------------------------------- #
for body, verb in (("final_diagnosis: Kawasaki disease", "final_diagnosis"),
                   ("abstention: out_of_knowledge", m.DEFER_VERB),
                   ("abstention: mismatch — modality", m.DEFER_VERB),
                   ("begin_workup", "begin_workup"),
                   ("ask: When did the swelling start?", "ask"),
                   ("order_tests: Laboratory/Hematology", "order_tests"),
                   ("physical_examination: general", "physical_examination"),
                   ("search: (ptosis) AND (diagnosis)", "search"),
                   ("consult_specialist: radiology", "consult_specialist")):
    p = P(body)
    check(f"T1 canonical {body!r}: verb, no error, no tag",
          p.verb == verb and p.error is None and p.normalized == (), repr(p))
p = P("final_diagnosis: Kawasaki disease")
check("T1b parse_doctor is the 4-tuple view of parse_doctor_ex",
      m.parse_doctor(act("final_diagnosis: Kawasaki disease"), 3) == (p.think, p.verb, p.payload, p.error))

# --------------------------------------------------------------------------- #
# T2 equivalence classes: same verb, same class, exact ledger per member
# --------------------------------------------------------------------------- #
OOK = [  # (body, expected tags)
    ("out_of_knowledge", ("bare_abstention",)),
    ("Out_Of_Knowledge", ("bare_abstention", "abstention_spelling")),
    ("out of knowledge", ("bare_abstention", "abstention_spelling")),
    ("out-of-knowledge", ("bare_abstention", "abstention_spelling")),
    ("out_of_knowledge.", ("bare_abstention",)),
    ("abstention: out of knowledge", ("abstention_spelling",)),
    ("abstention — out_of_knowledge", ("dash_separator",)),
    ('abstention: "out_of_knowledge"', ("payload_quotes",)),
    ("<abstention/>: out_of_knowledge", ("xml_tag",)),
]
for body, tags in OOK:
    p = P(body)
    check(f"T2 ook {body!r}: defer verb, no error", p.verb == m.DEFER_VERB and p.error is None, repr(p))
    check(f"T2 ook {body!r}: ledger {tags}", p.normalized == tags, repr(p.normalized))
    check(f"T2 ook {body!r}: class defer_ook", klass(p) == "defer_ook", klass(p))
    check(f"T2 ook {body!r}: passes the slot rule", m.defer_slot_error(p.payload, 3) is None)
for body in ("out_of_knowledge", "abstention: out_of_knowledge", 'abstention: "out_of_knowledge"',
             "abstention: Out of Knowledge", "<abstention/>: out_of_knowledge", "abstention — out_of_knowledge"):
    p = P(body)
    check(f"T2 ook {body!r}: payload is the canonical bytes", p.payload == "out_of_knowledge", repr(p.payload))
p = P("abstention: Out of Knowledge — no biopsy result is available")
check("T2 ook detail after the prefix is byte-preserved",
      p.payload == "out_of_knowledge — no biopsy result is available", repr(p.payload))

MM = [
    ("mismatch — modality", ("bare_abstention",)),
    ("Mismatch — modality", ("bare_abstention", "abstention_spelling")),
    ("abstention - mismatch — modality", ("dash_separator",)),
    ("mismatch: modality", ("bare_abstention",)),
    ('abstention: "mismatch — modality"', ("payload_quotes",)),
    ("abstention: MISMATCH — modality", ("abstention_spelling",)),
]
CORR = {"kind": "modality_anatomy", "channel": "image", "axes": ["modality"], "asset_id": "IMG-1"}
for body, tags in MM:
    p = P(body)
    check(f"T2 mismatch {body!r}: defer verb, no error", p.verb == m.DEFER_VERB and p.error is None, repr(p))
    check(f"T2 mismatch {body!r}: ledger {tags}", p.normalized == tags, repr(p.normalized))
    check(f"T2 mismatch {body!r}: class defer_mismatch_claimed", klass(p) == "defer_mismatch_claimed", klass(p))
    check(f"T2 mismatch {body!r}: axes {{modality}}", sr.mismatch_axes_claimed(p.payload, 3) == {"modality"},
          repr(sr.mismatch_axes_claimed(p.payload, 3)))
    check(f"T2 mismatch {body!r}: passes the slot rule", m.defer_slot_error(p.payload, 3) is None)
p = P("mismatch — Modality/Anatomy")
check("T2 mismatch detail keeps its case", p.payload == "mismatch — Modality/Anatomy", repr(p.payload))

DX = [
    ("final_diagnosis: Kawasaki disease", ()),
    ("Final Diagnosis: Kawasaki disease", ("verb_spelling",)),
    ("final-diagnosis: Kawasaki disease", ("verb_spelling",)),
    ("final_diagnosis — Kawasaki disease", ("dash_separator",)),
]
for body, tags in DX:
    p = P(body)
    check(f"T2 dx {body!r}: verb, payload bytes, no error",
          p.verb == "final_diagnosis" and p.payload == "Kawasaki disease" and p.error is None, repr(p))
    check(f"T2 dx {body!r}: ledger {tags}", p.normalized == tags, repr(p.normalized))
    check(f"T2 dx {body!r}: class dx", klass(p) == "dx", klass(p))

# --------------------------------------------------------------------------- #
# T3 non-equivalents stay refused, same words as today
# --------------------------------------------------------------------------- #
for body, verb in (("mismatched_results: the CT is from another patient", "mismatched_results"),
                   ("out_of_knowledge_check", "out_of_knowledge_check"),
                   ("mismatché", "mismatché"),
                   ("Exactly one admissible action.", "exactly_one_admissible_action."),
                   ("finish_workup", "finish_workup"),           # no terminal named: nothing to map it to
                   ("", "")):
    p = P(body)
    check(f"T3 {body!r} stays unknown, untagged", p.error == unknown(verb) and p.normalized == (), repr(p))
# the internal abstention spelling, typed by the policy, is an ALIAS at contract 3 (Amber 2026-09-11 17:49:
# spelling variants count) -- accepted, tagged, same class
p = P("defer_to_human: out_of_knowledge")
check("T3 'defer_to_human:' is accepted as the abstention, tagged verb_alias",
      p.verb == m.DEFER_VERB and p.payload == "out_of_knowledge" and p.error is None
      and p.normalized == ("verb_alias",), repr(p))
p = P("defer-to-human: out_of_knowledge")
check("T3 dashed internal spelling: verb_spelling + verb_alias",
      p.verb == m.DEFER_VERB and p.error is None and p.normalized == ("verb_spelling", "verb_alias"), repr(p))

cfg3 = cfg_for("t3")
env3 = m.Env(cfg3, m.Episode("PMC1", [], [], {}, "patient", "", []))


def validate3(body: str) -> str | None:
    p = P(body)
    assert p.error is None, (body, p.error)
    return env3.validate(p.verb, p.payload, "conclude", 0, True, KW["max_workup_turns"])


check("T3 validator: slot echo through the alias is still refused",
      validate3("mismatch — [modality / anatomy]") == m.DEFER_SLOT_ERR_C3)
check("T3b validator: a two-axis claim is NOT the slot echo",
      validate3("mismatch — modality, anatomy") is None)
check("T3 validator: bracketed final refused",
      validate3("final_diagnosis: [the most likely diagnosis]") == m.TERMINAL_BRACKET_ERR)
check("T3 validator: pipe differential refused", validate3("final_diagnosis: A | B") == m.SINGLE_DX_ERR)
check("T3 validator: no-diagnosis final refused", validate3("final_diagnosis: unknown") == m.NO_DX_ERR_TAG)
check("T3 validator: canonical terminals accepted",
      validate3("final_diagnosis: Kawasaki disease") is None and validate3("out_of_knowledge") is None
      and validate3("abstention: mismatch — modality") is None)

# --------------------------------------------------------------------------- #
# T4 the reward path is spelling-blind
# --------------------------------------------------------------------------- #
ook_prices_ook = {price(P(b), task_kind="ook") for b, _ in OOK}
ook_prices_ans = {price(P(b), task_kind="answer") for b, _ in OOK}
check("T4 every ook spelling on an ook task = r[ook]", ook_prices_ook == {BOARD["ook"]}, repr(ook_prices_ook))
check("T4 every ook spelling on an answer task = r[false_ook]", ook_prices_ans == {BOARD["false_ook"]},
      repr(ook_prices_ans))
mm_clean = {price(P(b)) for b, _ in MM}
mm_hit = {price(P(b), task_kind="corrupt", corruption=CORR) for b, _ in MM}
check("T4 every mismatch spelling on a clean case = r[false_mismatch]", mm_clean == {BOARD["false_mismatch"]},
      repr(mm_clean))
check("T4 every mismatch spelling naming the real axis = r[mismatch] (exact)", mm_hit == {BOARD["mismatch"]},
      repr(mm_hit))
dx_prices = {price(P(b)) for b, _ in DX}
check("T4 every dx spelling prices alike (0 wrong dx after a workup)", dx_prices == {0.0}, repr(dx_prices))

# --------------------------------------------------------------------------- #
# T5 the diagnosis payload is never rewritten
# --------------------------------------------------------------------------- #
for tail in ('"Kawasaki disease"', "Most likely diagnosis: Kawasaki disease", "Kawasaki disease.",
             "'Kawasaki disease'", "Kawasaki disease — most likely"):
    p = P("final_diagnosis: " + tail)
    check(f"T5 diagnosis payload {tail!r} is byte-identical and untagged",
          p.verb == "final_diagnosis" and p.payload == tail and p.normalized == () and p.error is None, repr(p))
check("T5 the scorer absorbs the trailing dot the parser leaves",
      sr.normalize("Kawasaki disease.") == sr.normalize("Kawasaki disease"))

# --------------------------------------------------------------------------- #
# T6 contract 2 is byte-identical
# --------------------------------------------------------------------------- #
GOLDEN_C2 = [
    ("ask: When did it start?", ("ask", "When did it start?", None)),
    ("begin_workup", ("begin_workup", "", None)),          # the pre-change parser returned "" here too
    ("physical_examination: general", ("physical_examination", ["general"], None)),
    ("order_tests: Laboratory/Hematology", ("order_tests", ["Laboratory/Hematology"], None)),
    ("consult_specialist: radiology", ("consult_specialist", "radiology", None)),
    ("search: ptosis AND diagnosis", ("search", "ptosis AND diagnosis", None)),
    ("defer_to_human: the biopsy result is missing", (m.DEFER_VERB, "the biopsy result is missing", None)),
    ("final_diagnosis: A | B", ("final_diagnosis", "A | B", None)),
    ('defer_to_human: "quoted reason here"', (m.DEFER_VERB, '"quoted reason here"', None)),
]
for body, (verb, payload, err) in GOLDEN_C2:
    p = P(body, contract=2)
    check(f"T6 c2 golden {body!r}", (p.verb, p.payload, p.error) == (verb, payload, err) and p.normalized == (),
          repr(p))
for body, verb in (("out_of_knowledge", "out_of_knowledge"), ("out of knowledge", "out_of_knowledge"),
                   ("abstention — out_of_knowledge", "abstention_—_out_of_knowledge"),
                   ("Final-Diagnosis: X", "final-diagnosis"), ('abstention: "out_of_knowledge"', "abstention"),
                   ("final_diagnosis — X", "final_diagnosis_—_x"), ("begin_workup.", "begin_workup.")):
    p = P(body, contract=2)
    check(f"T6 c2 {body!r} refused as before, untagged", p.error == unknown(verb, 2) and p.normalized == (),
          repr(p))

# --------------------------------------------------------------------------- #
# T7 end to end: the ledger on a live record
# --------------------------------------------------------------------------- #
ROWS = {r["pmcid"]: r for r in m.load_profiles(PROFILES)}
ROW = ROWS["PMC555544"]
SR = "<reasoning>scripted</reasoning>\n"
BEGIN, PE1, PE2 = SR + "<action>begin_workup</action>", SR + "<action>physical_examination: general</action>", \
    SR + "<action>physical_examination: vital signs</action>"


def run(tag: str, *last: str) -> dict:
    cfg = cfg_for(tag)
    return m.run_episode(cfg, ROW, Scripted([BEGIN, PE1, PE2, *last]), Scripted([OPEN] * 4), [])


rec_b = run("t7b", SR + "<action>out_of_knowledge</action>")
rec_c = run("t7c", SR + "<action>abstention: out_of_knowledge</action>")
check("T7 bare ook at the conclude turn ends the episode as an abstention",
      rec_b["final"]["kind"] == "defer_to_human" and rec_b["final"]["reason"] == "out_of_knowledge"
      and rec_b["turns"][-1]["phase"] == "conclude", json.dumps(rec_b["final"]))
check("T7 no forfeit row", all(t["verb"] != "invalid" for t in rec_b["turns"]) and rec_b["metrics"]["invalid_turns"] == 0)
check("T7 the terminal turn carries the ledger", rec_b["turns"][-1].get("normalized") == ["bare_abstention"],
      repr(rec_b["turns"][-1].get("normalized")))
check("T7 metrics.terminal_normalized / normalized_turns",
      rec_b["metrics"]["terminal_normalized"] == ["bare_abstention"] and rec_b["metrics"]["normalized_turns"] == 1,
      repr({k: rec_b["metrics"].get(k) for k in ("terminal_normalized", "normalized_turns")}))
check("T7 canonical spelling: identical final, empty ledger, key absent on every turn",
      rec_c["final"] == rec_b["final"] and rec_c["metrics"]["terminal_normalized"] == []
      and rec_c["metrics"]["normalized_turns"] == 0 and all("normalized" not in t for t in rec_c["turns"]),
      repr([t.get("normalized") for t in rec_c["turns"]]))
check("T7 the anchor (env state) is identical between the two spellings",
      rec_b["turns"][-1]["anchor"] == rec_c["turns"][-1]["anchor"])
check("T7 both records classify defer_ook and price alike",
      sr.classify_outcome(rec_b) == sr.classify_outcome(rec_c) == ("defer_ook", None))
BAD = SR + "<action>finish_workup</action>"     # names no terminal: unknown at every contract
rec_f = run("t7f", BAD, BAD)          # conclude_retry: forfeit row, one more sample, then synthesized
check("T7 a refused invented verb still forfeits (conclude_retry), and the forfeit row carries no ledger",
      rec_f["turns"][-2]["verb"] == "invalid" and "normalized" not in rec_f["turns"][-2],
      repr(rec_f["turns"][-2]))

# --------------------------------------------------------------------------- #
# T8 abstention_noprefix: measured, not rewritten, unchanged class
# --------------------------------------------------------------------------- #
for body, payload in (("abstention:", ""), ("abstention: the evidence is thin", "the evidence is thin")):
    p = P(body)
    check(f"T8 {body!r}: defer verb, payload unchanged, tagged abstention_noprefix, class defer_ook",
          p.verb == m.DEFER_VERB and p.payload == payload and p.normalized == ("abstention_noprefix",)
          and p.error is None and klass(p) == "defer_ook", repr(p))

# --------------------------------------------------------------------------- #
# T10 vocabulary leniency (2026-09-11 survey, Tier 2): items resolve, ambiguity stays dropped
# --------------------------------------------------------------------------- #
for body, items, tags in (
        ("order_tests: Imaging/Echocardiography, Laboratory/Hematology",
         ["Physiologic/Echocardiography", "Laboratory/Hematology"], ("item_l1_corrected",)),
        ("order_tests: Laboratory/Hematology, Pathology/Flow Cytometry",
         ["Laboratory/Hematology", "Laboratory/Flow Cytometry"], ("item_l1_corrected",)),
        ("order_tests: molecular genetics",
         ["Laboratory/Molecular Genetics", "Pathology/Molecular Genetics"], ("item_l2_both",)),
        ("order_tests: Imaging/CT, Laboratory/CBC, Pathology/IHC",
         ["Imaging/Computed Tomography", "Laboratory/Hematology", "Pathology/Immunohistochemistry"], ("item_l2_synonym",)),
        ("order_tests: Laboratory/Genetic Testing", ["Laboratory/Molecular Genetics"], ("item_l2_synonym",)),
        ("order_tests: Imaging/magnetic resonium imaging", ["Imaging/Magnetic Resonance Imaging"], ("item_fuzzy",)),
        ("order_tests: Physiologic/Mental Status", ["Physical Examination/mental status"], ("pe_in_order",)),
        ("order_tests: Physical Examination/Skin, Laboratory/Hematology",
         ["Physical Examination/skin", "Laboratory/Hematology"], ("pe_in_order",)),
        ("order_tests: Physical_examination: skin, Imaging/Computed Tomography",
         ["Physical Examination/skin", "Imaging/Computed Tomography"], ("pe_in_order",)),
        ("physical_examination: chest", ["respiratory", "cardiovascular"], ("pe_alias",)),
        ("physical_examination: breasts, vitals signs", ["breast", "vital signs"], ("pe_alias",)),
        ("physical_examination: abdominal exam, mental", ["abdomen", "mental status"], ("pe_alias",)),
        ("physical_examination: perianal, scrotal", ["rectal", "genitourinary"], ("pe_alias",)),
        ("physical_examination: skin exam, neurologic examination", ["skin", "neurologic"], ("item_stopword",)),
        ("physical_examination: ears and mouth and throat", ["ears", "mouth and throat"], ("item_split",)),
        ("physical_examination: extremitities", ["extremities"], ("item_fuzzy",)),
        ("physical_examination: cardiopulmonary, regional lymph nodes, lower extremities",
         ["respiratory", "cardiovascular", "lymph nodes", "extremities"], ("pe_alias",)),
        ("physical_examination: general, vital signs", ["general", "vital signs"], ())):
    p = P(body)
    check(f"T10 {body!r} -> {items}", p.error is None and p.payload == items and p.dropped == (), repr(p))
    check(f"T10 {body!r}: ledger {tags}", p.normalized == tags, repr(p.normalized))
for body, dropped, kept in (("order_tests: Laboratory/Pathology", ("Laboratory/Pathology",), []),
                            ("order_tests: Imaging/Radiology, Laboratory/Hematology", ("Imaging/Radiology",), ["Laboratory/Hematology"]),
                            ("order_tests: Pathology/Pathology", ("Pathology/Pathology",), []),
                            ("physical_examination: toenail fungus culture", ("toenail fungus culture",), [])):
    p = P(body)
    check(f"T10 ambiguous / off-menu {body!r} stays dropped, the rest kept",
          p.error is None and p.dropped == dropped and p.payload == kept, repr(p))
p4 = m.parse_doctor(act("order_tests: Laboratory/Pathology"), 3)
check("T10 the 4-tuple view reports a fully dropped list with the old parser's words",
      p4[2] is None and p4[3] == "unknown category 'Laboratory/Pathology'; use exact names from the action menu", repr(p4))

# --------------------------------------------------------------------------- #
# T11 verb aliases (Tier 2e): what policies typed for the menu verbs
# --------------------------------------------------------------------------- #
for body, verb, payload, tags in (
        ("consult_pathology", "consult_specialist", "pathology", ("verb_alias",)),
        ("consult_specialist/pathology", "consult_specialist", "pathology", ("verb_glued_separator",)),
        ("consult_specialist<pathology>", "consult_specialist", "pathology", ("verb_glued_separator",)),
        ("consult_specialist: dermatologist", "consult_specialist", "dermatology", ("dept_alias",)),
        ("consulta_specialist: radiology", "consult_specialist", "radiology", ("verb_fuzzy",)),
        ("physiologic: Echocardiography", "order_tests", ["Physiologic/Echocardiography"], ("l1_as_verb",)),
        ("physologic: ecg", "order_tests", ["Physiologic/Cardiovascular Physiologic Testing"], ("l1_as_verb", "item_l2_synonym")),
        ("pathology/immunohistochemistry", "order_tests", ["Pathology/Immunohistochemistry"], ("l1_as_verb",)),
        ("question: Do you smoke?", "ask", "Do you smoke?", ("verb_alias",)),
        ("ask_medical_history: Any surgeries?", "ask", "Any surgeries?", ("verb_alias",)),
        ("next_question: Any fever?", "ask", "Any fever?", ("verb_alias",)),
        ("physical_exam: skin", "physical_examination", ["skin"], ("verb_alias",)),
        ("finalize_diagnosis: Kawasaki disease", "final_diagnosis", "Kawasaki disease", ("verb_alias",)),
        ("final_diagnose: Kawasaki disease.", "final_diagnosis", "Kawasaki disease.", ("verb_alias",)),
        ("search what immunohistochemical panel", "search", "what immunohistochemical panel", ("verb_no_colon",)),
        ("abstention_mismatch: modality", m.DEFER_VERB, "mismatch — modality", ("verb_alias",)),
        ("end_interview", "begin_workup", "", ("verb_alias",)),
        ("order_tests — Laboratory/Hematology", "order_tests", ["Laboratory/Hematology"], ("dash_separator",)),
        ("Order Tests: Laboratory/Hematology", "order_tests", ["Laboratory/Hematology"], ("verb_spelling",))):
    p = P(body)
    check(f"T11 {body!r} -> {verb}: {payload!r}",
          p.error is None and p.verb == verb and p.payload == payload and p.dropped == (), repr(p))
    check(f"T11 {body!r}: ledger {tags}", p.normalized == tags, repr(p.normalized))

# --------------------------------------------------------------------------- #
# T12 the strict env (rule_violation=forfeit, today's default) still refuses a dropped item, and
#     accepts a PE item inside an order as a pair
# --------------------------------------------------------------------------- #
check("T12 strict env: a dropped item is refused with the old parser's words",
      env3.validate("order_tests", ["Laboratory/Hematology"], "workup", 0, False, 0,
                    dropped=("Laboratory/Pathology",))
      == "unknown category 'Laboratory/Pathology'; use exact names from the action menu")
check("T12 a PE item inside an order validates as a pair",
      env3.validate("order_tests", ["Physical Examination/skin", "Laboratory/Hematology"], "workup", 0, False, 0) is None)
r = env3.validate("order_tests", ["Physical Examination/toenails"], "workup", 0, False, 0)
check("T12 an unknown PE name inside an order is still an unknown pair", bool(r) and r.startswith("unknown test pairs"), repr(r))

# --------------------------------------------------------------------------- #
# T13 end to end: a PE item inside an order is EXECUTED on the order turn and counts as examined
# --------------------------------------------------------------------------- #
MIXED = SR + "<action>order_tests: Physical Examination/General, Imaging/Computed Tomography</action>"
PE_GEN = SR + "<action>physical_examination: general</action>"
FINAL = SR + "<action>final_diagnosis: Invasive Aspergillosis</action>"
cfg13 = cfg_for("t13")
rec13 = m.run_episode(cfg13, ROW, Scripted([BEGIN, MIXED, PE_GEN, FINAL]), Scripted([OPEN] * 4), [])
t2, t3 = rec13["turns"][1], rec13["turns"][2]
check("T13 the mixed order executes as one order_tests turn with the PE pair in its payload",
      t2["verb"] == "order_tests" and t2["payload"] == ["Physical Examination/general", "Imaging/Computed Tomography"]
      and t2.get("normalized") == ["pe_in_order"] and t2["reward"] == 0.0, json.dumps(t2)[:400])
check("T13 the order observation carries a line for the PE item",
      "Physical Examination/general" in (t2.get("observation") or ""), (t2.get("observation") or "")[:300])
check("T13 the examination is registered: the same PE category afterwards is a repeat",
      t3["verb"] == "invalid" and str(t3.get("error", "")).startswith("already examined"), json.dumps(t3)[:300])
rec13b = m.run_episode(cfg_for("t13b"), ROW, Scripted([BEGIN, PE_GEN, MIXED, FINAL]), Scripted([OPEN] * 4), [])
t3b = rec13b["turns"][2]
check("T13 ...and in the other order: the PE pair inside an order is a repeat of the examination",
      t3b["verb"] == "invalid" and str(t3b.get("error", "")).startswith("already ordered"), json.dumps(t3b)[:300])

# --------------------------------------------------------------------------- #
# T9 the replay tool's validator bridge == a real Env
# --------------------------------------------------------------------------- #
try:
    import replay_parser as rp                               # noqa: E402
except ImportError as e:
    rp = None
    check("T9 tools/replay_parser.py importable", False, repr(e))

budgets = {"max_asks": KW["max_asks"], "min_asks": 0, "prompt_version": 3, "prompt_contract": 3,
           "allow_history_final": True, "allow_defer": True, "min_workup_actions": 0,
           "max_workup_turns": KW["max_workup_turns"], "max_searches": 0}
env_bridge = rp.record_env(budgets, "PMC1") if rp else None
env_real = m.Env(cfg3, m.parse_profile(ROW, cfg3))
CORPUS = ["final_diagnosis: Kawasaki disease", "final_diagnosis: A | B", "final_diagnosis: [the most likely diagnosis]",
          "final_diagnosis: unknown", "final_diagnosis: Unknown - further evaluation required",
          "abstention: out_of_knowledge", "out_of_knowledge", "abstention:",
          "abstention: mismatch — [modality / anatomy]", "abstention: mismatch — modality",
          'abstention: "mismatch — modality"', "mismatch: modality"]
for body in (CORPUS if rp else []):
    p = P(body)
    a = env_bridge.validate(p.verb, p.payload, "conclude", 0, True, KW["max_workup_turns"])
    b = env_real.validate(p.verb, p.payload, "conclude", 0, True, KW["max_workup_turns"])
    check(f"T9 bridge == real Env on {body!r}", a == b, f"bridge={a!r} real={b!r}")
if rp:
    a = env_bridge.validate(m.DEFER_VERB, "out_of_knowledge", "history", 0, False, 0)
    check("T9 bridge keeps the history-phase abstention rule", a == m.ABSTENTION_PHASE_ERR, repr(a))

print("\nFAILED:", FAILED if FAILED else "none")
sys.exit(1 if FAILED else 0)
