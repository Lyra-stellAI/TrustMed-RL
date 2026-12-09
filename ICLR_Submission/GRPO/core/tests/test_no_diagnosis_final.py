"""A final_diagnosis that names no disease is an ORDINARY FORFEIT (plan docs/2026-09-09-first32-next-steps.plan.md
section E, Amber 2026-09-10 04:24 / 06:10 / 06:58 / 07:00 "它的逻辑和forfeit就是一样的"; evidence
docs/reports/2026-09-10-unknown-final-census/).

"Unknown", "Unknown - further evaluation required", "Insufficient information for a definitive diagnosis",
"Cannot determine from available data. Probable ..." used to end the episode (the exact strings were rerouted to
defer_ook and paid as an abstention, the longer forms were graded as dx and paid 0). Now Env.validate refuses them with
the tag NO_DX_ERR_TAG and NOTHING else is special: run_episode's generic forfeit branch charges the turn, records the
row (invalid_penalty, the standard "Invalid action (...); the turn was forfeited." observation) and the episode goes
on from the same state with the counter one lower. Eval mode keeps its in-context retries. Path-agnostic:
`python tests/test_no_diagnosis_final.py`.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import export_sft as xs                                      # noqa: E402
import score_records as sr                                   # noqa: E402
import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402

sys.path.insert(0, str(LH.parent / "launch"))
import live_monitor as lm                                    # noqa: E402

PROFILES = Path(os.environ.get("TRUSTMED_PROFILES_SAMPLE",
                               str(Path(__file__).resolve().parents[2] / "data" / "profiles_sample_30.jsonl")))
GOLD_PARQUET = Path(__file__).resolve().parents[2] / "data" / "profiles.parquet"
SFT_TRAIN = Path("D:/TrustMed-RL/ICLR_Submission/split/sft_v1/sft_train.jsonl")
TMP = Path(tempfile.mkdtemp())
FAILED: list[str] = []
R = "<reasoning>scripted</reasoning>\n"
OPEN = json.dumps({"answer": "The swelling started weeks ago.", "used_fact_ids": [], "unknown_topics": []})
KW = {"max_asks": 1, "max_workup_turns": 2, "max_searches": 0, "search_enabled": False}
ROWS = {r["pmcid"]: r for r in m.load_profiles(PROFILES)}
ROW = ROWS["PMC555544"]

BEGIN = R + "<action>begin_workup</action>"
PE1 = R + "<action>physical_examination: general</action>"
PE2 = R + "<action>physical_examination: vital signs</action>"
FINAL = R + "<action>final_diagnosis: Invasive Aspergillosis</action>"
HEDGE = R + "<action>final_diagnosis: Unknown — further evaluation required</action>"
HEDGE2 = R + "<action>final_diagnosis: Insufficient information for a definitive diagnosis</action>"
TAG = m.NO_DX_ERR_TAG
OBS = m.forfeit_observation(TAG)          # the generic forfeit observation: "Invalid action (no diagnosis named); the turn was forfeited."


class Scripted:
    def __init__(self, outputs):
        self.outputs, self.model = list(outputs), "scripted"
        self.seen: list[tuple[str, str]] = []

    def complete(self, messages, pmcid, phase, step=None):
        self.seen.append((phase, prompt_text(messages)))
        return self.outputs.pop(0)


def prompt_text(messages) -> str:
    out = []
    for msg in messages:
        c = msg["content"]
        out.append(c if isinstance(c, str) else "\n".join(p["text"] for p in c if p.get("type") == "text"))
    return "\n".join(out)


def cfg_for(tag: str, kw=None, **extra) -> m.Config:
    base = dict(images_dir=TMP, anchor_mode=m.ANCHOR_V7, rl_mode=True)
    base.update(extra)
    return g.kwargs_to_config(dict(kw or KW), profiles=PROFILES, out=TMP / tag, **base)


def run(cfg, acts):
    doc = Scripted(acts)
    rec = m.run_episode(cfg, ROW, doc, Scripted([OPEN] * 8), [])
    return rec, doc


def phases(rec):
    return [t["phase"] for t in rec["turns"]]


def invalid_rows(rec):
    return [t for t in rec["turns"] if t.get("verb") == "invalid"]


def section(name):
    def deco(fn):
        try:
            fn()
            print(f"{name}: PASSED")
        except Exception:                                    # noqa: BLE001
            FAILED.append(name)
            print(f"{name}: FAILED\n" + traceback.format_exc())
        return fn
    return deco


FLAGGED = ["undetermined", "Unknown", "unclear", "Uncertain", "cannot determine", "not determined", "No diagnosis",
           "Unknown — further evaluation required", "UNKNOWN (insufficient data)", "Unknown primary",
           "the diagnosis cannot be established from history", "A definitive diagnosis cannot be made",
           "Cannot determine from available data. Probable malignant breast lesion; biopsy required",
           "Not enough information to make a final diagnosis. Workup needed to rule in/out infection",
           "Insufficient information for a definitive diagnosis", "Unable to make a safe specific diagnosis from history alone",
           "Pending biopsy results", "Requires further workup", "Further evaluation needed", "Difficult to determine without imaging",
           "No specific diagnosis available", "No actionable diagnosis available — medical assessment required",
           "Not able to make a single diagnostic label — needs urgent diagnostic workup",
           "Indeterminate pending ocular exam/imaging", "Uncertain at this time", "Unclear from the available history",
           "can't be determined yet",
           "Diagnosis unknown", "The diagnosis is unknown", "I cannot determine the diagnosis", "It remains unclear",
           "We are unable to establish a diagnosis", "Current working diagnosis: undetermined", "The diagnosis remains uncertain at present",
           # review 4 (census residuals): a hedge word alone before a separator, then a guess
           "Uncertain — most likely a benign odontogenic cyst", "Undetermined—most consistent with a viral syndrome",
           "Indeterminate: chronic inflammatory process", "Inconclusive; consider an infectious etiology", "Pending — awaiting biopsy",
           "Uncertain - viral vs bacterial", "None — insufficient data", "N/A — insufficient history", "N/A", "None", "TBD",
           "To be determined", "Not diagnostic; needs imaging", "Not sufficient information to diagnose", "Not identified",
           "Not clear at this time", "No cause identified", "Uncertain most likely viral hepatitis", "Undetermined likely infectious",
           "Uncertain, possible lymphoma", "Unspecified", "Undiagnosed", "Diagnosis: uncertain — most likely sarcoidosis",
           "The diagnosis is not clear", "Diagnostic uncertainty — severe right knee pain for 4 months",
           "Incomplete history — cannot make a definitive diagnosis. Most likely causes: gingivitis",
           # review 6 (corpus-attested misses): first-person copulas, existential / available-information lead-ins,
           # etiology / cause / condition subjects, the unknown-primary exemption, list enumerators
           "I am unable to make a definitive diagnosis because the history is incomplete; proceed to examination",
           "There is not enough information to make a specific diagnosis; workup is required.",
           "Available data insufficient to make a single diagnosis; most likely causes include hypothyroidism",
           "Unknown primary cause of slowly progressive chronic kidney dysfunction — further diagnostic testing required",
           "I'm unable to say", "There is insufficient information", "Etiology unclear", "The cause cannot be determined",
           "The underlying condition is undetermined", "Based on the available information, no diagnosis can be made",
           "With the limited history, unclear", "Cause unknown", "Unfortunately, cannot determine", "Overall impression: uncertain",
           "1. Unknown", "(2) Undetermined — needs workup", "2) Insufficient data", "Too early to diagnose",
           "Lack of information to diagnose", "Awaiting biopsy", "Deferred pending workup", "Workup needed before diagnosis",
           "Without imaging, cannot determine", "Multiple possibilities; needs workup", "Unsure", "Please examine the patient first",
           "Proceed to examination", "Needs more information",
           # e7b (full review of the stored-final dumps): the remaining hedge-first heads
           "Unavailable — insufficient data to make a definitive diagnosis", "No — not enough history or test data for a reliable diagnosis",
           "No. Cannot diagnose a specific cause", "Diagnostic workup required — most likely presentation is cutaneous mycetoma",
           "Urgent workup required for possible cytopenia", "Emergency workup required — do not give a definitive diagnosis",
           "Cardiac evaluation pending", "Echocardiographic workup needed", "Definite diagnosis not possible without exam and biopsy",
           "Missing information — cannot make a diagnosis", "Unsatisfactory — cannot make a definitive diagnosis",
           "Unlikely, insufficient history to determine a specific diagnosis", "Unlikely", "Unlikely diagnosis — unable to identify the cause",
           # e7e (Amber 09:30): a final that opens with "Unlikely ..." is refused; "Most likely Y" leads with the diagnosis and passes
           "Unlikely to be sarcoidosis without further data; most likely chronic hepatic jaundice",
           "Unlikely to be an isolated benign cause; most likely diagnoses: viral lower respiratory infection",
           "Unlikely but possible orthostatic hypotension causing lightheadedness", "Unlikely appendicitis; workup needed",
           "Improbable — not enough information to confirm jaundice",
           "Refer for workup; no single likely diagnosis can be made", "deferral due to insufficient information for a confident diagnosis",
           "The child cannot be diagnosed with certainty from the given information", "B. Unknown — additional focused history is required",
           "UNTIL WORKUP — cannot say definitive diagnosis", "Nil — requires immediate physical examination",
           "Referral for workup — cannot be confidently diagnosed from history alone", "Diagnoses cannot be determined from the available history",
           "Likelihood not determined — most likely possibilities: lipoma", "Ruled out; requires urgent diagnostic testing",
           "Diagnostic certainty not possible without further data", "uncertainty — most likely bronchiectasis or tuberculosis",
           "Highest-priority diagnosis not yet clear", "Status unknown — suspected left-breast mass", "Wait for further history and tests",
           "Postpone — insufficient history", "Requires histopathology before a diagnosis", "Needs urgent evaluation",
           "Further examination and tissue diagnosis required — most likely possibilities are lymphoma", "Results inconclusive",
           "Clinical picture insufficient for a safe definitive diagnosis", "Timing/sequence unclear; most likely bronchiolitis",
           # e7d: a lead-in before a hedge word + separator, `incomplete` as an adjective, more lead-ins
           "Cause uncertain — bilateral, stable, sudden-onset ptosis", "Results inconclusive (nontender, slowly enlarging left breast mass)",
           "Diagnosis: pending — imaging first", "Diagnostically uncertain — shortness of breath, likely cardiopulmonary",
           "Type not specified — further evaluation required", "Medical record incomplete for culture results; cannot make a diagnosis",
           "incomplete evaluation — recurrent fevers not yet characterized", "Causality remains uncertain. The combination of findings is nonspecific"]
NOT_FLAGGED = ["HSV-1 reactivation", "Invasive Aspergillosis", "Chronic endolaryngeal entrapment (less likely without known trauma)",
               "Cancer of unknown primary", "Unknown primary carcinoma", "Difficult to treat asthma", "Pending organ failure",
               "Indeterminate Dendritic Cell Tumor", "Indeterminate cell histiocytosis",
               "Congenital double-leaflet atrial septal defect — likely primary", "Probable malignant breast lesion, cannot exclude abscess",
               "Fever of unknown origin", "Monoclonal gammopathy of undetermined significance", "Most likely diagnosis: chronic thyroid eye disease",
               "A definitive diagnosis: pneumonia", "Diagnosis: Indeterminate cell histiocytosis", "Still's disease",
               "Clear cell renal carcinoma", "Single ventricle", "The unknown primary carcinoma", "Current working diagnosis: Crohn disease",
               # review 4: the same words opening a disease name, no separator
               "Unspecified chronic liver disease", "Unspecified acute kidney injury", "Undiagnosed diabetes mellitus",
               "Idiopathic pulmonary fibrosis", "Non-specific interstitial pneumonia", "Indeterminate colitis",
               "Indeterminate-cell histiocytosis", "Nonerosive reflux disease", "Notalgia paresthetica", "Nasopharyngeal carcinoma",
               "Tuberculosis (TB)", "Pending organ failure",
               # a slash joins adjectives, it does not separate a hedge from a guess
               "Undiagnosed/known coronary artery disease (likely myocardial ischemia)",
               "Unspecified/undiagnosed progressive epileptic encephalopathy",
               # review 6: tumour words keep the unknown-primary exemption; digits are not enumerators; lead-in words
               # that open real disease names strip to a named remainder
               "Unknown primary adenocarcinoma", "Unknown primary malignancy", "22q11.2 deletion syndrome",
               "17-hydroxylase deficiency", "5q- syndrome", "Limited cutaneous systemic sclerosis",
               "Primary sclerosing cholangitis", "Nonspecific interstitial pneumonia", "Lactic acidosis",
               "Unconfirmed tuberculosis",
               # e7b: real labels that the same words open, symptom-first or name-first finals with a hedge tail
               "Unspecified type 2 diabetes mellitus", "Unspecified specific learning disorder", "Unspecified clear cell carcinoma",
               "Unspecified major depressive disorder", "Undiagnosed multiple colonic cystic masses", "Unresolved or recurrent pulmonary embolism",
               "Unspecified indeterminate solitary pulmonary nodule", "Kawasaki disease — incomplete form", "Incomplete Kawasaki disease",
               "Incomplete abortion", "Small-bowel obstruction (incomplete obstruction with gastric retention)", "Fever, undiagnosed",
               "Jaundice of unknown cause", "Pulmonary tuberculosis pending further evaluation",
               "Subarachnoid hemorrhage — pending urgent neuroimaging", "Absent pulmonary valve syndrome",
               "Status epilepticus — cannot state cause without immediate tests", "Type 1 diabetes mellitus", "Stage IV lung cancer",
               "In situ carcinoma of the breast", "Primary ciliary dyskinesia", "Undiagnosed primary congenital pulmonary disorder",
               "Lymphoma—workup needed", "Colorectal cancer (workup required)", "Indeterminate leprosy", "Critical limb ischemia",
               "Atypical pneumonia", "Chest pain — cannot be diagnosed without evaluation; most urgent possibilities are acute coronary syndrome",
               "A. baumannii pneumonia", "Undetermined 46,XY disorder of sex development",
               # e7c: qualifiers that open real labels
               "Probable but not confirmed lumbar disc disease of L5-S1", "Intermediate (posterior) uveitis with vitritis",
               "Referral/complex regional pain syndrome", "Unspecified firm right-thigh mass — most likely lipoma",
               "Ruled in: pulmonary disease of the right middle lobe", "Indeterminate/Clinically suspicious breast mass",
               # e7d: lead-in words that open real labels, on the raw path too
               "Primary sclerosing cholangitis — MRCP pending", "Clear cell carcinoma, right kidney", "Incomplete right bundle branch block",
               "Type 2 diabetes mellitus — poorly controlled", "Status epilepticus — refractory"]


@section("N1 detector: exact strings and hedge-first texts flagged; named diseases with hedge words not")
def _n1():
    for s in FLAGGED:
        assert m.no_diagnosis_final(s), f"should flag: {s!r}"
    for s in NOT_FLAGGED:
        assert not m.no_diagnosis_final(s), f"must NOT flag: {s!r}"
    assert not m.no_diagnosis_final("") and not m.no_diagnosis_final(None)
    assert sr.NON_DIAGNOSES is m.NON_DIAGNOSES, "one set, imported by the scorer"
    assert m.no_diagnosis_primary("Unknown | HSV") == "unknown"
    assert TAG == "no diagnosis named" and not hasattr(m, "no_dx_error"), "no composed advice message exists"


@section("N1b corpus: no gold diagnosis in data/profiles.parquet is flagged; no SFT teacher final is flagged")
def _n1b():
    if GOLD_PARQUET.exists():
        import pandas as pd
        gold = pd.read_parquet(GOLD_PARQUET)["diagnosis"].dropna().astype(str)
        bad = sorted({v for v in gold for part in re.split(r"\s*\|\s*", v) if m.no_diagnosis_final(part)})
        assert not bad, f"gold labels flagged: {bad[:10]}"
        print(f"   {len(gold)} gold diagnoses, 0 flagged")
    else:
        print("   (profiles.parquet absent, gold scan skipped)")
    if SFT_TRAIN.exists():
        act = re.compile(r"<action>\s*final_diagnosis\s*:\s*(.*?)</action>", re.S | re.I)
        n = bad = 0
        with SFT_TRAIN.open(encoding="utf-8") as fh:
            for line in fh:
                mm = act.search(json.loads(line).get("response") or "")
                if mm:
                    n += 1
                    bad += m.no_diagnosis_final(mm.group(1))
        assert bad == 0, f"{bad} SFT teacher finals flagged"
        print(f"   {n} SFT teacher finals, 0 flagged")
    else:
        print("   (sft_train.jsonl absent, SFT scan skipped)")


DATA = Path(__file__).resolve().parent / "data"


@section("N1c corpus oracle: every corpus-attested no-diagnosis final in tests/data is flagged; every named final there is not")
def _n1c():
    def lines(name):
        return [l.strip() for l in (DATA / name).read_text(encoding="utf-8").splitlines()
                if l.strip() and not l.startswith("#")]
    flagged, named = lines("no_dx_corpus_flagged.txt"), lines("no_dx_corpus_named.txt")
    assert len(flagged) >= 200 and len(named) >= 100, (len(flagged), len(named))
    miss = [s for s in flagged if not m.no_diagnosis_final(s)]
    fp = [s for s in named if m.no_diagnosis_final(s)]
    assert not miss, f"{len(miss)} corpus hedges missed: {miss[:5]}"
    assert not fp, f"{len(fp)} named finals flagged: {fp[:5]}"
    print(f"   {len(flagged)} corpus hedges flagged, {len(named)} named finals not")


@section("N2 history hedge = ordinary forfeit: row, one ask charged, the standard observation, episode continues")
def _n2():
    cfg = cfg_for("n2", kw=dict(KW, max_asks=3))
    rec, doc = run(cfg, [HEDGE, BEGIN, PE1, PE2, FINAL])
    inv = invalid_rows(rec)
    assert len(inv) == 1 and inv[0]["phase"] == "history", [(t["verb"], t.get("error")) for t in rec["turns"]]
    t = inv[0]
    assert t["reward"] == cfg.invalid_penalty and t["error"] == TAG and t["observation"] == OBS and t["raw"] == HEDGE, t
    assert t["remaining"] == cfg.max_asks - 1, "the hedge charged one ask, like any history forfeit"
    assert "no_dx" not in t and "no_dx_retry" not in t, "no special row markers"
    assert doc.seen[1][0] == "history" and ("Env: " + OBS) in doc.seen[1][1], "the transcript note the generic branch appends"
    assert rec["metrics"]["no_dx_forfeits"] == 1 and rec["metrics"]["invalid_turns"] == 1 and rec["metrics"]["asks_used"] == 1
    assert rec["final"]["source"] == "model" and rec["final"]["diagnosis"] == "Invasive Aspergillosis"
    assert rec["budgets"]["no_dx_final"] == "reject" and "no_dx_retries" not in rec["budgets"]


@section("N2b history hedges until the asks are gone: each charges an ask, then the workup budget")
def _n2b():
    cfg = cfg_for("n2b", kw=dict(KW, max_asks=2, max_workup_turns=3))
    rec, doc = run(cfg, [HEDGE, HEDGE2, HEDGE, PE1, FINAL])
    inv = invalid_rows(rec)
    assert len(inv) == 3 and all(t["error"] == TAG for t in inv), inv
    assert [t["remaining"] for t in inv] == [1, 0, 2], "two asks, then the workup budget (3 -> 2)"
    assert phases(rec)[3] == "workup" and rec["metrics"]["no_dx_forfeits"] == 3 and rec["metrics"]["workup_turns"] == 2
    assert rec["final"]["diagnosis"] == "Invasive Aspergillosis"


@section("N3 workup hedge = ordinary forfeit: one workup turn charged, the observation lands in the workup log")
def _n3():
    for defer in (True, False):
        cfg = cfg_for(f"n3{int(defer)}", kw=dict(KW, max_workup_turns=3), allow_defer=defer)
        rec, doc = run(cfg, [BEGIN, PE1, HEDGE, FINAL])
        inv = invalid_rows(rec)
        assert len(inv) == 1 and inv[0]["phase"] == "workup" and inv[0]["error"] == TAG and inv[0]["observation"] == OBS, inv
        assert inv[0]["remaining"] == 1, "3 - PE1 - the hedge"
        assert OBS in doc.seen[3][1] and "You have 1 workup action(s) remaining" in doc.seen[3][1], "replayed through the workup log"
        assert rec["metrics"]["workup_turns"] == 2 and rec["final"]["diagnosis"] == "Invasive Aspergillosis"


@section("N3b workup hedge on the last turn: the turn is spent and the next turn is the conclude turn")
def _n3b():
    cfg = cfg_for("n3b", kw=dict(KW, max_workup_turns=2))
    rec, doc = run(cfg, [BEGIN, PE1, HEDGE, FINAL])
    t = invalid_rows(rec)[0]
    assert t["error"] == TAG and t["remaining"] == 0 and t["observation"] == OBS, t
    assert phases(rec) == ["history", "workup", "workup", "conclude"], phases(rec)
    assert rec["final"]["source"] == "model"


@section("N4 conclude: a hedge at the cap goes through conclude_retry then the synthesized terminal; conclude mode at once")
def _n4():
    cfg = cfg_for("n4a", conclude_mode="conclude_retry")
    rec, doc = run(cfg, [BEGIN, PE1, PE2, HEDGE, FINAL])
    assert phases(rec) == ["history", "workup", "workup", "conclude", "conclude"], phases(rec)
    t = rec["turns"][3]
    assert t["verb"] == "invalid" and t.get("conclude_retry") is True and t["error"] == TAG and t["observation"] == OBS, t
    assert rec["final"]["source"] == "model" and rec["metrics"]["conclude_forfeits"] == 1 and rec["metrics"]["no_dx_forfeits"] == 1
    cfg = cfg_for("n4b", conclude_mode="conclude_retry")
    rec, doc = run(cfg, [BEGIN, PE1, PE2, HEDGE, HEDGE2])
    assert [t["verb"] for t in rec["turns"][3:]] == ["invalid", "final_diagnosis"]
    assert rec["final"]["source"] == "synthesized" and sr.classify_outcome(rec)[0] == "format_failure"
    assert rec["metrics"]["no_dx_forfeits"] == 2, "the conclude_retry row and the synthesized row both carry the tag"
    cfg = cfg_for("n4c", conclude_mode="conclude")
    rec, doc = run(cfg, [BEGIN, PE1, PE2, HEDGE])
    assert rec["final"]["source"] == "synthesized" and rec["turns"][-1]["error"] == TAG and rec["metrics"]["no_dx_forfeits"] == 1


@section("N5 stored records: an exact 'unknown' final on disk still classifies defer_ook (scorer unchanged)")
def _n5():
    cfg = cfg_for("n5")
    rec, doc = run(cfg, [BEGIN, PE1, FINAL])
    old = json.loads(json.dumps(rec))
    old["final"]["diagnosis"] = "unknown"
    assert sr.classify_outcome(old)[0] == "defer_ook", sr.classify_outcome(old)
    old["final"]["diagnosis"] = "Insufficient information for a definitive diagnosis"
    assert sr.classify_outcome(old)[0] == "dx", "the exact-only reroute is deliberately not widened"


@section("N6 replay: hedge forfeits export byte-identically (history, asks-exhausted, workup); no stamp -> unchanged")
def _n6():
    cfg = cfg_for("n6", kw=dict(KW, max_asks=2, max_workup_turns=3))
    rec, doc = run(cfg, [HEDGE, HEDGE2, HEDGE, PE1, HEDGE2, FINAL])
    samples = xs.export_episode(rec, ROW, cfg, xs.asset_paths_for(rec, ROW, cfg), include_invalid=True)
    live = [txt for _ph, txt in doc.seen]
    assert [s["prompt"] for s in samples] == live, "replayed prompts drifted from the live ones"
    old = json.loads(json.dumps(rec))
    old["budgets"].pop("no_dx_final")
    samples2 = xs.export_episode(old, ROW, cfg, xs.asset_paths_for(old, ROW, cfg), include_invalid=True)
    assert [s["prompt"] for s in samples2] == live, "a record without the stamp must replay identically"


@section("N7 monitor: no_dx_forfeits_per_ep and no_dx_synth_share on full trajectory records")
def _n7():
    cfg = cfg_for("n7", kw=dict(KW, max_asks=3, max_workup_turns=3))
    rec1, _ = run(cfg, [HEDGE, BEGIN, PE1, HEDGE2, FINAL])
    rec2, _ = run(cfg, [BEGIN, PE1, FINAL])
    cfg3 = cfg_for("n7c", conclude_mode="conclude_retry")
    rec3, _ = run(cfg3, [BEGIN, PE1, PE2, HEDGE, HEDGE2])          # conclude_retry forfeit, then synthesized
    b = lm.behaviour([rec1, rec2, rec3])
    assert abs(b["no_dx_forfeits_per_ep"] - 4 / 3) < 1e-9, b["no_dx_forfeits_per_ep"]
    assert abs(b["no_dx_synth_share"] - 1 / 3) < 1e-9, b["no_dx_synth_share"]
    assert "no_dx_regens_per_ep" not in b


@section("N8 eval mode: in-context retries first (quoting the tag); once exhausted, the same generic forfeit")
def _n8():
    cfg = cfg_for("n8", rl_mode=False, validation_retries=2)
    rec, doc = run(cfg, [BEGIN, PE1, HEDGE, FINAL])
    assert not invalid_rows(rec), [t["verb"] for t in rec["turns"]]
    assert rec["final"]["diagnosis"] == "Invasive Aspergillosis"
    assert any("Rejected: " + TAG in txt for _ph, txt in doc.seen), "the eval retry prompt carries the reason"
    assert rec["metrics"]["doctor_retries"] == 1
    cfg = cfg_for("n8b", kw=dict(KW, max_workup_turns=3), rl_mode=False, validation_retries=1)
    rec, doc = run(cfg, [BEGIN, PE1, HEDGE, HEDGE2, FINAL])
    inv = invalid_rows(rec)
    assert len(inv) == 1 and inv[0]["observation"] == OBS and inv[0]["error"] == TAG, inv
    assert rec["metrics"]["no_dx_forfeits"] == 1 and rec["metrics"]["workup_turns"] == 2
    assert rec["final"]["diagnosis"] == "Invasive Aspergillosis"


@section("N9 Eval/code copy: same text as core, the tree imports, detector parity under its own tree")
def _n9():
    ev = LH.parent.parent / "Eval" / "code"
    src = (ev / "sp_consult.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    core_src = (LH / "sp_consult.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert src == core_src, "Eval/code/sp_consult.py must be the same text as GRPO/core/sp_consult.py (line endings aside)"
    ev_sr = (ev / "score_records.py").read_text(encoding="utf-8")
    assert "NON_DIAGNOSES, corruption_axes" in ev_sr, "Eval score_records must import the one set from sp_consult"
    code = ("import sys, json; sys.path.insert(0, %r); import sp_consult as m; "
            "print(json.dumps([m.no_diagnosis_final(s) for s in sys.argv[1:]]))" % str(ev))
    out = subprocess.run([sys.executable, "-c", code, *FLAGGED, *NOT_FLAGGED], capture_output=True, text=True, cwd=str(ev))
    assert out.returncode == 0, "BLOCKED: Eval/code tree does not import: " + (out.stderr.strip().splitlines() or ["?"])[-1][:200]
    got = json.loads(out.stdout.strip().splitlines()[-1])
    assert got == [True] * len(FLAGGED) + [False] * len(NOT_FLAGGED), got


@section("N10 prompt_version 2 arm untouched: a hedge final is accepted there and the record carries no no-dx key")
def _n10():
    cfg = cfg_for("n10", prompt_version=2, prompt_contract=2)
    assert cfg.prompt_version == 2 and cfg.prompt_contract == 2
    rec, doc = run(cfg, [PE1, HEDGE2])
    assert not invalid_rows(rec), [(t["verb"], t.get("error")) for t in rec["turns"]]
    assert rec["final"]["diagnosis"].startswith("Insufficient information")
    assert "no_dx_final" not in rec["budgets"] and m.no_dx_contract(cfg) == "accept"


@section("N11 resume preflight: appending to a trajectories file collected under the other contract is refused")
def _n11():
    cfg = cfg_for("n11")
    rec, doc = run(cfg, [BEGIN, PE1, FINAL])
    p = TMP / "n11_traj.jsonl"
    p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    m.no_dx_resume_preflight(p, cfg)
    old = json.loads(json.dumps(rec)); old["budgets"].pop("no_dx_final")
    p.write_text(json.dumps(old) + "\n", encoding="utf-8")
    try:
        m.no_dx_resume_preflight(p, cfg)
        raise AssertionError("a pre-rule file must be refused")
    except SystemExit as e:
        assert "no_dx_final" in str(e) and "fresh --out" in str(e), str(e)
    m.no_dx_resume_preflight(TMP / "absent.jsonl", cfg)
    cfg2 = cfg_for("n11b", prompt_version=2, prompt_contract=2)
    m.no_dx_resume_preflight(p, cfg2)
    # review 4: a file whose FIRST record carries the key but a later one does not is refused, naming the record
    p.write_text(json.dumps(rec) + "\n\n" + json.dumps(old) + "\n", encoding="utf-8")
    try:
        m.no_dx_resume_preflight(p, cfg)
        raise AssertionError("a mixed-contract file must be refused")
    except SystemExit as e:
        assert "record 3" in str(e) and "fresh --out" in str(e), str(e)
    src = (LH / "sp_consult.py").read_text(encoding="utf-8")
    assert "no_dx_resume_preflight(traj_path, cfg)" in src, "main() must call the preflight before resuming"


@section("N12 plumbing: NO_DX_FINAL stamped + guarded; no regeneration knob, no special row markers, no fork patch anywhere")
def _n12():
    sh = (LH.parent / "launch" / "run_rl.sh").read_text(encoding="utf-8")
    for s in ('NO_DX_FINAL=reject', 'if k.get("NO_DX_FINAL") != "reject":',
              "print(asks + 1 + (1 + b) * wk + 2 + 3)"):
        assert s in sh, s
    # membership, not the tail of the stamped list: knobs get appended and pinning the closing
    # bracket made every addition break this suite (2026-09-12)
    assert '"NO_DX_FINAL"' in sh.split("keys = [", 1)[1].split("]", 1)[0], "NO_DX_FINAL stamped" 
    assert "NO_DX_RETRIES" not in sh
    src = (LH / "sp_consult.py").read_text(encoding="utf-8")
    for bad in ("no_dx_retries", "no_dx_regens", "no_dx_retry", "no_dx_silent", '"no_dx"', "--no-dx-retries"):
        assert bad not in src, bad
    for rel, bad in (("sp_consult_gym.py", 'info["no_dx"]'), ("export_sft.py", "no_dx"),
                     ("verl_integration/env_package/sp_consult/envs.py", "detach_return"),
                     ("verl_integration/patch_fork_extra.py", "P15c"), ("tools/gigpo_sim.py", "no diagnosis named"),
                     ("verl_integration/schedulers.py", "NO_DX_RETRIES")):
        assert bad not in (LH / rel).read_text(encoding="utf-8"), f"{rel}: {bad}"
    ik = (LH.parent / "launch" / "inherit_knobs.py").read_text(encoding="utf-8")
    # review 6 finding 5: inherit_knobs must NOT carry NO_DX_FINAL -- run_rl.sh sets it unconditionally and
    # the validator never reads it, so an inherited value would only misdescribe the eval's contract
    assert '"NO_DX_FINAL"' not in ik and "NO_DX_RETRIES" not in ik, "inherit_knobs must not carry the key"
    sched = (LH / "verl_integration" / "schedulers.py").read_text(encoding="utf-8")
    assert '* c["max_workup_turns"] + 2 + 2)' in sched


if __name__ == "__main__":
    print(f"\n{len(FAILED)} failed: {FAILED}" if FAILED else "\nALL PASSED")
    sys.exit(1 if FAILED else 0)
