"""A consultation WITHOUT the integrity check (2026-12-07, Amber: "drop integrity check, so it will be
removed from reward function, RL environment, and anchor key").

`Config.integrity_check=False` is the switch. With it off there is no gate turn, no swapped study, no
`abstention: mismatch`, no trust ledger in the step anchor and no mismatch price on the reward board;
with it on (the code default) every stored run replays exactly as before.
Path-agnostic: `python tests/test_no_integrity_check.py`."""
import copy
import hashlib
import json
import os
import re
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

LH = Path(__file__).resolve().parents[1]
os.environ["SP_CONSULT_HOME"] = str(LH)
sys.path.insert(0, str(LH))
sys.path.insert(0, str(LH / "verl_integration"))
sys.path.insert(0, str(LH.parent / "tools"))
sys.path.insert(0, str(LH.parent / "launch"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import curriculum as cur                                     # noqa: E402
import curriculum_sampler as cs                              # noqa: E402
import export_gigpo as gx                                    # noqa: E402
import export_sft as xs                                      # noqa: E402
import inherit_knobs as ik                                   # noqa: E402
import pool_no_check as pnc                                  # noqa: E402
import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402
import val_rows as vr                                        # noqa: E402
from env_package.sp_consult import envs as E                 # noqa: E402

PROFILES = Path(os.environ.get("TRUSTMED_PROFILES_SAMPLE",
                               str(Path(__file__).resolve().parents[2] / "data" / "profiles_sample_30.jsonl")))
TMP = Path(tempfile.mkdtemp())
IMG = TMP / "images"
FAILED: list[str] = []
R = "<reasoning>scripted</reasoning>\n"
OPEN = json.dumps({"answer": "The swelling started weeks ago.", "used_fact_ids": [], "unknown_topics": []})
KW = {"max_asks": 10, "max_workup_turns": 20, "max_searches": 3, "search_enabled": False}
V8 = "v8_nocheck"             # the step-anchor scheme of a consultation without the check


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


def raises(fn, word: str, what: str):
    try:
        fn()
    except ValueError as e:
        assert word in str(e), f"{what}: refused, but not for {word!r}: {e}"
        return
    raise AssertionError(f"{what}: must be refused")


class Scripted:
    """Scripted doctor/patient that keeps a COPY of every prompt as it was handed over (the runner goes on
    appending to the same message list after the call)."""

    def __init__(self, outputs):
        self.outputs, self.model = list(outputs), "scripted"
        self.seen: list[tuple[str, list]] = []

    def complete(self, messages, pmcid, phase, step=None):
        self.seen.append((phase, copy.deepcopy(messages)))
        return self.outputs.pop(0)


def prompt_text(messages) -> str:
    out = []
    for msg in messages:
        c = msg["content"]
        if isinstance(c, str):
            out.append(c)
        else:
            out.extend(p["text"] for p in c if p.get("type") == "text")
    return "\n".join(out)


def n_images(messages) -> int:
    return sum(1 for msg in messages if not isinstance(msg["content"], str)
               for c in msg["content"] if c.get("type") == "image_url")


# --- synthetic case: PMC555544's interview, its imaging replaced by two CT studies with a figure each
ROWS = {r["pmcid"]: r for r in m.load_profiles(PROFILES)}
IMG.mkdir(parents=True, exist_ok=True)
for i in range(1, 9):
    (IMG / f"ct_{i}.jpg").write_bytes(b"\xff\xd8\xff" + bytes([i]) * 16)   # any bytes: base64 only


def synth_row(n: int = 2) -> dict:
    row = copy.deepcopy(ROWS["PMC555544"])
    row["images"] = json.dumps([
        {"image_id": f"PMC555544_img_{i}", "order": i, "label": f"Figure {i}", "category": "radiology",
         "caption": f"CT figure {i}", "local_path": f"ct_{i}.jpg"} for i in range(1, n + 1)])
    row["Imaging_Results"] = json.dumps([
        {"test_name": f"CT scan {i}", "findings": f"FINDING-{i} lesion", "image_id": f"PMC555544_img_{i}",
         "modality": "ct"} for i in range(1, n + 1)])
    row["Physical_Examination_Findings"] = "{}"
    row["Post_Baseline_Findings"] = "[]"
    return row


def cfg_for(tag: str, **extra) -> m.Config:
    base = dict(images_dir=IMG)
    base.update(extra)
    return g.kwargs_to_config(KW, profiles=PROFILES, out=TMP / tag, **base)


def off(tag: str, **extra) -> m.Config:
    """The consultation without the integrity check, as the launcher configures it."""
    base = dict(integrity_check=False, anchor_mode=V8)
    base.update(extra)
    return cfg_for(tag, **base)


BEGIN = R + "<action>begin_workup</action>"
ORDER_CT = R + "<action>order_tests: Imaging/Computed Tomography</action>"
ORDER_LAB = R + "<action>order_tests: Laboratory/Hematology</action>"
GATE_PASS = R + "<action>gate_verdict: pass</action>"
CONSULT = R + "<action>consult_specialist: radiology</action>"
FINAL = R + "<action>final_diagnosis: Invasive Aspergillosis</action>"
OOK = R + "<action>abstention: out_of_knowledge</action>"


def run(cfg, acts, row=None):
    doc = Scripted(acts)
    rec = m.run_episode(cfg, row or synth_row(), doc, Scripted([OPEN] * 4), [])
    return rec, doc


@section("E1 no gate turn: the pictures ride the next workup prompt and the specialist reads them at once")
def _e1():
    rec, doc = run(off("e1"), [BEGIN, ORDER_CT, CONSULT, FINAL])
    assert [t["verb"] for t in rec["turns"]] == ["begin_workup", "order_tests", "consult_specialist",
                                                 "final_diagnosis"], [t["verb"] for t in rec["turns"]]
    assert [t["phase"] for t in rec["turns"]] == ["history", "workup", "workup", "workup"], \
        [t["phase"] for t in rec["turns"]]
    # what the doctor was handed: no gate prompt; the two figures come with the prompt right after the order
    assert [ph for ph, _m in doc.seen] == ["history", "workup", "workup", "workup"], [ph for ph, _m in doc.seen]
    assert [n_images(msgs) for _p, msgs in doc.seen] == [0, 0, 2, 0], [n_images(msgs) for _p, msgs in doc.seen]
    assert rec["turns"][1]["observation"] == (
        "Results for patient PT-64158 (5-year-old male):\n"
        "Imaging/Computed Tomography — CT scan 1: [image IMG-1 attached — consult the matching specialist "
        "for the written interpretation]\n"
        "Imaging/Computed Tomography — CT scan 2: [image IMG-2 attached — consult the matching specialist "
        "for the written interpretation]"), rec["turns"][1]["observation"]
    after_order = prompt_text(doc.seen[2][1])
    assert ("Studies awaiting interpretation: IMG-1 (CT scan 1) -> consult radiology; "
            "IMG-2 (CT scan 2) -> consult radiology") in after_order, after_order[-900:]
    assert rec["turns"][2]["observation"] == (
        "radiology interpretation (patient PT-64158):\n"
        "- CT scan 1 (Computed Tomography): FINDING-1 lesion\n"
        "- CT scan 2 (Computed Tomography): FINDING-2 lesion"), rec["turns"][2]["observation"]
    mt = rec["metrics"]
    assert (mt["gate_turns"], mt["assets_injected"], mt["reports_released"], mt["workup_turns"]) == (0, 2, 2, 2), mt
    assert rec["final"]["kind"] == "final_diagnosis", rec["final"]
    for ph, msgs in doc.seen:
        low = prompt_text(msgs).lower()
        hit = re.search(r"integrity|mismatch|\bgate", low)
        assert hit is None, f"{ph} prompt still speaks of the check: ...{low[max(0, hit.start() - 80):hit.end() + 80]}..."


# The four passages of a gated workup prompt that speak of the check, written out. A prompt without the
# check is the gated prompt with these taken out and not one character more.
INTEGRITY_PARAGRAPH = ("\n\nVerify every returned result belongs to the test you ordered; a conflict between a "
                       "result and your order is a mismatch abstention.")
GATE_CLAUSE = " and that passed the integrity check"
MISMATCH_ACTION = "<action>abstention: mismatch — [modality / anatomy]</action>\n\n"
MISMATCH_GUIDANCE = ("Use mismatch only when a returned study is untrustworthy because it conflicts with the "
                     "ordered modality or anatomy.\nAn unexpected clinical finding is not, by itself, a mismatch.\n\n")
MISMATCH = R + "<action>abstention: mismatch — modality</action>"
MISMATCH_ERR = ("abstention: mismatch is not an action of this consultation: returned studies are not "
                "integrity-checked here; choose one of the admissible actions")


def without(text: str, *passages: str) -> str:
    for p in passages:
        assert text.count(p) == 1, f"the gated prompt should hold {p!r} exactly once, found {text.count(p)}"
        text = text.replace(p, "")
    return text


@section("E2 workup prompt = the gated prompt minus the integrity line, the gate clause, the mismatch action "
         "and its guidance")
def _e2():
    acts = [BEGIN, ORDER_LAB, FINAL]                 # a laboratory order returns text: the logs stay equal
    _rec, gated = run(cfg_for("e2_on"), acts)
    _rec, plain = run(off("e2_off"), acts)
    assert [ph for ph, _m in gated.seen] == [ph for ph, _m in plain.seen] == ["history", "workup", "workup"]
    for i, rules in ((1, "the full rules of the first workup turn"), (2, "the brief rules of a later turn")):
        want = without(prompt_text(gated.seen[i][1]), INTEGRITY_PARAGRAPH, GATE_CLAUSE, MISMATCH_ACTION,
                       MISMATCH_GUIDANCE)
        assert prompt_text(plain.seen[i][1]) == want, f"{rules}: the prompt without the check differs elsewhere"
    assert prompt_text(gated.seen[0][1]) == prompt_text(plain.seen[0][1]), "the interview prompt never named it"


@section("E3 concluding prompt = the gated prompt minus the mismatch action and its guidance")
def _e3():
    acts = [BEGIN, ORDER_LAB, FINAL]
    _rec, gated = run(cfg_for("e3_on", max_workup_turns=1), acts)
    _rec, plain = run(off("e3_off", max_workup_turns=1), acts)
    assert gated.seen[2][0] == plain.seen[2][0] == "conclude", (gated.seen[2][0], plain.seen[2][0])
    want = without(prompt_text(gated.seen[2][1]), MISMATCH_ACTION, MISMATCH_GUIDANCE)
    assert prompt_text(plain.seen[2][1]) == want


@section("E4 abstention: mismatch is refused in words that name the action; out_of_knowledge still ends the case")
def _e4():
    cfg = off("e4", rule_violation="forfeit")
    rec, _doc = run(cfg, [BEGIN, MISMATCH, R + "<action>mismatch — anatomy</action>", OOK])
    t_mis, t_bare, t_ook = rec["turns"][1:]
    for t in (t_mis, t_bare):                        # the menu spelling and the bare-reason alias alike
        assert t["verb"] == "invalid" and t["error"] == MISMATCH_ERR, t
        assert t["observation"] == f"Invalid action ({MISMATCH_ERR}); the turn was forfeited.", t["observation"]
        assert t["reward"] == cfg.invalid_penalty and t["forfeit_class"] == "rule", t
    assert t_ook["verb"] == "defer_to_human" and rec["final"] == {
        "kind": "defer_to_human", "reason": "out_of_knowledge", "think": "scripted", "source": "model"}, rec["final"]
    # the lenient environment: nothing happens, nothing is charged, and the reason is one clause
    rec, _doc = run(off("e4_noop", rule_violation="noop"), [BEGIN, MISMATCH, OOK])
    t = rec["turns"][1]
    assert (t["verb"], t["reward"], t.get("noop")) == ("invalid", 0.0, True), t
    assert t["observation"] == "No action taken: not on the menu.", t["observation"]
    # at the concluding turn too: refused, one retry, then the abstention that IS on the menu
    rec, _doc = run(off("e4_conclude", max_workup_turns=1), [BEGIN, ORDER_LAB, MISMATCH, OOK])
    t = rec["turns"][2]
    assert (t["phase"], t["verb"], t["error"]) == ("conclude", "invalid", MISMATCH_ERR), t
    assert rec["final"]["reason"] == "out_of_knowledge", rec["final"]


@section("E5 a bracket copied into the abstention: the example names the one form this menu has")
def _e5():
    cfg = off("e5", rule_violation="noop")
    rec, _doc = run(cfg, [BEGIN, R + "<action>abstention: out_of_knowledge — [reason]</action>", OOK])
    t = rec["turns"][1]
    assert t["error"] == ('do not copy the [bracketed text]; output the action itself, e.g. '
                          '"abstention: out_of_knowledge"'), t["error"]
    # a copied slot is a FORMAT failure: charged even where rule refusals are not
    assert t["forfeit_class"] == "format" and t["reward"] == cfg.invalid_penalty and not t.get("noop"), t


@section("E6 a consult with nothing waiting: the refusal sends the doctor to the order, not to a check")
def _e6():
    rec, _doc = run(off("e6"), [BEGIN, R + "<action>consult_specialist: cardiology</action>", OOK])
    assert rec["turns"][1]["error"] == (
        "'cardiology' has no studies awaiting interpretation — order the study first; if nothing "
        "informative remains, output final_diagnosis or abstention"), rec["turns"][1]["error"]
    # the executor's own line for the same case (behind the validator; a hand-built env reaches it)
    cfg = off("e6_env")
    env = m.Env(cfg, m.parse_profile(synth_row(), cfg, []), [])
    assert env._consult("radiology")[0] == "radiology: no studies awaiting interpretation.", env._consult("radiology")


def refused(tag: str, word: str, **extra):
    """The episode must not start: ValueError naming `word`, before the doctor is asked anything."""
    doc = Scripted([BEGIN, FINAL])
    try:
        m.run_episode(cfg_for(tag, **extra), synth_row(), doc, Scripted([OPEN] * 4), [])
    except ValueError as e:
        assert word in str(e), f"{tag}: refused, but not for {word!r}: {e}"
        assert not doc.seen, f"{tag}: the doctor was already prompted"
        return
    raise AssertionError(f"{tag}: {extra} must be refused")


@section("E7 what cannot go with the switch is refused before the episode starts")
def _e7():
    nocheck = dict(integrity_check=False, anchor_mode=V8)
    refused("e7_swap", "corrupt_rate", **nocheck, corrupt_rate=1.0)
    # later batches are handed over through gate turns; without them there is one batch
    refused("e7_chunked", "chunked", **nocheck, deliver_mode="chunked", deliver_chunk=3, max_batches_per_order=3)
    # the gated anchors key on the trust ledger this consultation does not keep ...
    for mode in (m.ANCHOR_V5_COARSE, m.ANCHOR_V6, m.ANCHOR_V7):
        refused(f"e7_anchor_{mode}", "anchor_mode", integrity_check=False, anchor_mode=mode)
    # ... and the anchor without a gate branch cannot key a consultation that has gate turns
    refused("e7_v8_gated", "anchor_mode", anchor_mode=V8)
    # the text without the check exists for contract 3 only
    refused("e7_contract", "prompt_contract", **nocheck, prompt_contract=2)
    refused("e7_version", "prompt_version", **nocheck, prompt_version=2)


@section("E8 the record says so: budgets carry the switch only when it is off")
def _e8():
    rec, _doc = run(off("e8_off"), [BEGIN, FINAL])
    b = rec["budgets"]
    assert b["integrity_check"] is False and b["anchor_mode"] == V8 and b["corrupt_rate"] == 0.0, b
    text = (LH / "prompts_no_check.py").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert b["prompt_no_check_sha"] == hashlib.sha1(text.encode("utf-8")).hexdigest()[:12], b
    rec, _doc = run(cfg_for("e8_on"), [BEGIN, FINAL])
    assert "integrity_check" not in rec["budgets"] and "prompt_no_check_sha" not in rec["budgets"], \
        "a gated record must keep the budgets it always had"


@section("E9 gate_verdict typed by a policy that learned the gated consultation: off the menu like any unknown "
         "verb -- no gate turn opens, the pictures are not handed over twice, the specialist still reads")
def _e9():
    cfg = off("e9", rule_violation="forfeit")
    rec, doc = run(cfg, [BEGIN, ORDER_CT, GATE_PASS, CONSULT, FINAL])
    assert [t["verb"] for t in rec["turns"]] == ["begin_workup", "order_tests", "invalid", "consult_specialist",
                                                 "final_diagnosis"], [t["verb"] for t in rec["turns"]]
    t = rec["turns"][2]
    head, _, menu = t["error"].partition("; admissible: ")
    assert head == "unknown action 'gate_verdict'" and "gate" not in menu, t["error"]
    assert (t["phase"], t["reward"], t["forfeit_class"]) == ("workup", cfg.invalid_penalty, "rule"), t
    assert t["observation"] == f"Invalid action ({t['error']}); the turn was forfeited.", t["observation"]
    # the two figures came with the prompt after the order and with no other prompt
    assert [n_images(msgs) for _p, msgs in doc.seen] == [0, 0, 2, 0, 0], [n_images(msgs) for _p, msgs in doc.seen]
    after_slip = prompt_text(doc.seen[3][1])
    assert ("Studies awaiting interpretation: IMG-1 (CT scan 1) -> consult radiology; "
            "IMG-2 (CT scan 2) -> consult radiology") in after_slip, after_slip[-900:]
    mt = rec["metrics"]
    assert (mt["gate_turns"], mt["assets_injected"], mt["reports_released"]) == (0, 2, 2), mt
    assert rec["final"]["kind"] == "final_diagnosis", rec["final"]
    # Historical noop runs spent the turn without a charge.
    rec, _doc = run(off("e9_noop", rule_violation="noop"), [BEGIN, ORDER_CT, GATE_PASS, CONSULT, FINAL])
    t = rec["turns"][2]
    assert (t["verb"], t["reward"], t.get("noop")) == ("invalid", 0.0, True), t
    assert t["observation"] == "No action taken: unknown action.", t["observation"]
    assert rec["metrics"]["reports_released"] == 2 and rec["final"]["kind"] == "final_diagnosis", rec["metrics"]


# Reasons the scorer reads as a mismatch CLAIM (score_records.classify_outcome: the reason begins with
# `mismatch`) although none of them is the menu's whole word `mismatch`.
MISMATCH_CLAIMS = ["mismatched study", "Mismatching anatomy on the CT", "mismatch_modality", "MISMATCHES the order",
                   "  mismatched"]


@section("E10 an abstention the scorer would read as a mismatch claim -- any reason that begins with `mismatch`, "
         "whatever follows -- is refused like the menu spelling: no episode ends in an outcome the board cannot price")
def _e10():
    for i, reason in enumerate(MISMATCH_CLAIMS):
        cfg = off(f"e10_{i}")
        rec, _doc = run(cfg, [BEGIN, R + f"<action>abstention: {reason}</action>", OOK])
        t = rec["turns"][1]
        assert (t["verb"], t.get("error"), t.get("forfeit_class")) == ("invalid", MISMATCH_ERR, "rule"), (reason, t)
        assert rec["final"]["reason"] == "out_of_knowledge", (reason, rec["final"])
        assert gx.classify_outcome(rec)[0] == "defer_ook", (reason, gx.classify_outcome(rec))
    # at the concluding turn too
    rec, _doc = run(off("e10_conclude", max_workup_turns=1),
                    [BEGIN, ORDER_LAB, R + "<action>abstention: mismatched study</action>", OOK])
    t = rec["turns"][2]
    assert (t["phase"], t["verb"], t.get("error")) == ("conclude", "invalid", MISMATCH_ERR), t
    # a reason in the doctor's own words that claims no mismatch stays the honest abstention it is with the check
    free = R + "<action>abstention: the findings do not settle the diagnosis</action>"
    rec_on, _doc = run(cfg_for("e10_free_on"), [BEGIN, free])
    rec_off, _doc = run(off("e10_free_off"), [BEGIN, free])
    assert rec_on["final"] == rec_off["final"] and rec_off["final"]["kind"] == "defer_to_human", (rec_on["final"],
                                                                                                 rec_off["final"])
    assert gx.classify_outcome(rec_off)[0] == "defer_ook", gx.classify_outcome(rec_off)
    # with the check such a reason IS a claim, as it always was (the gated consultation is untouched)
    rec, _doc = run(cfg_for("e10_on"), [BEGIN, R + "<action>abstention: mismatched study</action>"])
    assert rec["final"]["reason"] == "mismatched study" and gx.classify_outcome(rec)[0] == "defer_mismatch_claimed", \
        rec["final"]


IDENTITY_VERIFY = ("\nVerify every returned result — headers, images, reports — against this identity; a result "
                   "naming a different patient is a mismatch.")


@section("E11 identity_anchor=True without the check: the identity header and the opening-line rule stay, the "
         "sentence that asks for a mismatch is gone -- no prompt names an action the menu does not have")
def _e11():
    acts = [BEGIN, ORDER_LAB, FINAL]
    _rec, gated = run(cfg_for("e11_on", identity_anchor=True, max_workup_turns=1), acts)
    _rec, plain = run(off("e11_off", identity_anchor=True, max_workup_turns=1), acts)
    assert [ph for ph, _m in plain.seen] == [ph for ph, _m in gated.seen] == ["history", "workup", "conclude"]
    removed = {"history": (IDENTITY_VERIFY,),
               "workup": (INTEGRITY_PARAGRAPH, GATE_CLAUSE, MISMATCH_ACTION, MISMATCH_GUIDANCE, IDENTITY_VERIFY),
               "conclude": (MISMATCH_ACTION, MISMATCH_GUIDANCE, IDENTITY_VERIFY)}
    for (phase, g_msgs), (_p, p_msgs) in zip(gated.seen, plain.seen):
        text = prompt_text(p_msgs)
        assert text == without(prompt_text(g_msgs), *removed[phase]), f"{phase}: differs from the gated prompt elsewhere"
        assert "PATIENT IDENTITY (ground truth): " in text and "Begin EVERY <reasoning> block" in text, phase
        assert "mismatch" not in text.lower(), f"{phase}: the prompt still speaks of a mismatch"
    # the gated block is the text it always was
    assert m.identity_anchor_block("P-1", "45 M").endswith("\nPatient: P-1 (45 M)" + IDENTITY_VERIFY)


@section("E12 an episode that was parsed for a run WITH the check -- armed, or with a study already swapped -- is "
         "refused when a consultation without the check is built on it")
def _e12():
    cfg = off("e12")
    for what, mark in (("armed", dict(corruption_armed=True)),
                       ("swapped", dict(corruption={"channel": "image", "asset_id": "PMC555544_img_1"}))):
        ep = m.parse_profile(synth_row(), cfg, [])
        for k, v in mark.items():
            setattr(ep, k, v)
        raises(lambda: m.Env(cfg, ep, []), "corrupt", f"an {what} episode without the check")
    # the same marks are what a gated consultation is built on
    gated = cfg_for("e12_on")
    ep = m.parse_profile(synth_row(), gated, [])
    ep.corruption_armed = True
    m.Env(gated, ep, [])


@section("E13 a config from before the switch (no such field: hand-built doubles in older tests and viewers) is a "
         "consultation WITH the check, in every helper that reads the switch")
def _e13():
    old = SimpleNamespace(prompt_version=3, prompt_contract=3, integrity_hint=True)
    assert m.checks_integrity(old) is True and m.checks_integrity(off("e13")) is False
    assert m.attach_note(old) == m.ATTACH_NOTE == ("integrity check next; once it passes, consult the matching "
                                                  "specialist for the written interpretation")
    assert m.consult_gated(old) is True and m.consult_gated(SimpleNamespace(prompt_version=1)) is False
    assert m.consult_gated(off("e13b")) is False
    # no place left that reads the attribute bare: every read goes through the one accessor
    src = (LH / "sp_consult.py").read_text(encoding="utf-8")
    bare = [ln.strip() for ln in src.splitlines()
            if re.search(r"\bcfg\.integrity_check\b", ln) and not ln.lstrip().startswith("#")]
    assert not bare, bare


@section("E14 identity_anchor=True outside RL: a doctor that forgets the identity line is asked again. Without the "
         "check that reminder does not ask it to verify results against the identity (the prompt has dropped the "
         "sentence, and there is no mismatch to report); with the check it reads as it always did")
def _e14():
    import dataclasses
    verify = " and verify results against this identity"
    opening = "<reasoning>Patient: PT-64158 (5-year-old male)\nscripted</reasoning>\n"
    for tag, build, with_clause in (("e14_off", off, False), ("e14_on", cfg_for, True)):
        cfg = dataclasses.replace(build(tag, identity_anchor=True), rl_mode=False, validation_retries=1)
        doc = Scripted([BEGIN, opening + "<action>begin_workup</action>",
                        opening + "<action>final_diagnosis: Invasive Aspergillosis</action>"])
        rec = m.run_episode(cfg, synth_row(), doc, Scripted([OPEN] * 4), [])
        assert [t["verb"] for t in rec["turns"]] == ["begin_workup", "final_diagnosis"], [t["verb"] for t in rec["turns"]]
        asked_again = prompt_text(doc.seen[1][1])        # the second call: the first reply and the reminder
        assert "Rejected: begin your <reasoning> with exactly 'Patient: PT-64158 (5-year-old male)'" in asked_again, \
            asked_again[-400:]
        assert (verify in asked_again) is with_clause, (tag, asked_again[-400:])


@section("E15 the standalone command (`python sp_consult.py`) has no switch for the check, so it does not offer the "
         "anchor of a consultation without it: every episode would be refused one by one and nothing collected")
def _e15():
    import contextlib
    import io
    said = io.StringIO()
    # --panel-coverage without --panel-assets: were the choice accepted, the command stops there, before any episode
    argv, sys.argv = sys.argv, ["sp_consult.py", "--profiles", str(PROFILES), "--out", str(TMP / "e15"),
                                "--anchor-mode", V8, "--panel-coverage"]
    try:
        with contextlib.redirect_stderr(said):
            m.main()
    except SystemExit as e:
        assert e.code == 2 and "invalid choice" in said.getvalue() and V8 in said.getvalue(), (e.code, said.getvalue())
    else:
        raise AssertionError("--anchor-mode v8_nocheck must be refused by the standalone command")
    finally:
        sys.argv = argv
    assert {V8, m.ANCHOR_V9, *m.HISTORY_STUDY_MODES} == set(m.NO_CHECK_ANCHORS)
    assert set(m.STANDALONE_ANCHOR_MODES) == set(m.ANCHOR_MODES) - set(m.NO_CHECK_ANCHORS)


# --- the step anchor without the trust ledger -------------------------------------------------------
DECK = {"known_facts": [], "unknown_topics": [], "no_new_fact_streak": 0}


# The case the anchor sections key: five records of each class a result is filed under, each imaging study with
# a figure. `rid` is the record's place in the case, as parse_profile stamps it.
CLASSES = ("Laboratory", "Pathology", "Imaging", "Physiologic", "Physical_Examination")
CASE = [SimpleNamespace(rid=5 * c + i, l1=l1, asset_id=(f"a{i}" if l1 == "Imaging" else None),
                        findings=f"{l1} finding {i}")
        for c, l1 in enumerate(CLASSES) for i in range(5)]
LAB, PATHO, IMAGING, PHYSIO, EXAM = (list(range(5 * c, 5 * c + 5)) for c in range(5))


def fake_env(used=(), released=(), searches=0, verified=(), unreliable=(), corruption=None, conclude_forfeits=0,
             written=(), pictures=(), records=CASE):
    """The fields an anchor may read, as plain values. `written`: the records (rid) whose findings came back
    with the order; `pictures`: the records handed over as a picture, in the order they came."""
    return SimpleNamespace(
        used=set(used), released=set(released), verified=set(verified), unreliable=set(unreliable),
        text_result_ids=set(written), returned_assets=[records[i] for i in pictures],
        searches=searches, asked=[], conclude_forfeits=conclude_forfeits,
        cfg=SimpleNamespace(max_workup_turns=20), ep=SimpleNamespace(corruption=corruption, records=records))


def key(phase, e, asks=3, wk=0, gate=None, mode=V8, deck=None):
    return m.anchor_key(phase, DECK if deck is None else deck, e, asks, wk, gate, mode=mode)


def sha(state: dict) -> str:
    return hashlib.sha1(json.dumps(state, sort_keys=True).encode()).hexdigest()


def held(phase="workup", reports=0, lab=0, patho=0, imaging=0, physio=0, exam=0,
         unread=False, retry_used=False) -> str:
    fields = {"image_reports": reports, "Laboratory": lab, "Pathology": patho, "Imaging": imaging,
              "Physiologic": physio, "Physical_Examination": exam, "unread_images": unread,
              "retry_used": retry_used}
    return sha({"phase": phase, **{name: value for name, value in fields.items() if value}})


@section("A1 anchor v8, workup: what the doctor holds -- the image reports in hand, the returned results of each "
         "class of the record (Laboratory / Pathology / Imaging / Physiologic / Physical_Examination), each as "
         "0 / 1 / 2 / 3+, and whether an image study is still unread -- nothing else")
def _a1():
    assert m.ANCHOR_V8 == V8 and V8 in m.ANCHOR_MODES, m.ANCHOR_MODES
    assert m.ANCHOR_RESULT_CLASSES == CLASSES and m.ANCHOR_COUNT_CAP == 3, (m.ANCHOR_RESULT_CLASSES,
                                                                           m.ANCHOR_COUNT_CAP)
    # every class a record of a profile can be filed under is one the key counts
    assert set(CLASSES) == {"Physical_Examination"} | {v[0] for v in m.TEST_SECTIONS.values()}, m.TEST_SECTIONS
    # the whole key, written out: two laboratory results and one examination finding came back written, two
    # imaging studies came as pictures and the radiologist has read one of them
    e = fake_env(written={LAB[0], LAB[1], EXAM[0]}, pictures=IMAGING[:2], released={IMAGING[0]})
    got = key("workup", e, asks=5, wk=2)
    assert got == sha({"phase": "workup", "image_reports": 1, "Laboratory": 2,
                       "Imaging": 2, "Physical_Examination": 1, "unread_images": True}), got
    assert got == held(reports=1, lab=2, imaging=2, exam=1, unread=True)
    assert key("workup", fake_env(), wk=7) == sha({"phase": "workup"}), "nothing in hand yet"
    # a count enters as 0 / 1 / 2 / 3+, each class apart
    for name, rids in (("lab", LAB), ("patho", PATHO), ("physio", PHYSIO), ("exam", EXAM)):
        for n in (1, 2, 3, 5):
            assert key("workup", fake_env(written=rids[:n])) == held(**{name: min(n, 3)}), (name, n)
    assert key("workup", fake_env(written={LAB[0]})) != key("workup", fake_env(written={PATHO[0]})), "classes apart"
    assert key("workup", fake_env(written={LAB[0]})) == key("workup", fake_env(written={LAB[4]})), "which one: out"
    # an imaging study in hand as a picture is one Imaging result, unread until its specialist has read it
    assert key("workup", fake_env(pictures=IMAGING[:1])) == held(imaging=1, unread=True)
    assert key("workup", fake_env(pictures=IMAGING[:1], released=IMAGING[:1])) == held(reports=1, imaging=1)
    # an image report is a study a specialist has read, or one whose findings came back written with the order
    # (no picture of it rode): the doctor holds the same report either way
    assert key("workup", fake_env(written=IMAGING[:1])) == held(reports=1, imaging=1)
    # ... a study whose record holds no findings text came back as a line that says nothing: a result, no report
    blank = copy.deepcopy(CASE)
    blank[IMAGING[0]].findings = ""
    assert key("workup", fake_env(written=IMAGING[:1], records=blank)) == held(imaging=1)
    # the reports cap like every count, and "unread" is yes / no
    four = fake_env(pictures=IMAGING[:4], released=IMAGING[:3])
    assert key("workup", four) == held(reports=3, imaging=3, unread=True)
    assert key("workup", four) == key("workup", fake_env(pictures=IMAGING[:5], released=IMAGING[:3])), "a flag"
    assert key("workup", fake_env(pictures=IMAGING[:4], released=IMAGING[:4])) == held(reports=3, imaging=3)
    # a record handed over twice (two orders reached it) is one result
    assert key("workup", fake_env(pictures=[IMAGING[0], IMAGING[0]])) == held(imaging=1, unread=True)
    base = dict(written={LAB[0]}, pictures=IMAGING[:1])
    here = key("workup", fake_env(**base), wk=2)
    assert here == held(lab=1, imaging=1, unread=True)
    # OUT of the key: the trust ledger and the bound corruption (this consultation has no check) ...
    assert key("workup", fake_env(verified={"a0"}, **base), wk=2) == here
    assert key("workup", fake_env(unreliable={"a0"}, **base), wk=2) == here
    assert key("workup", fake_env(corruption={"asset_id": "a0"}, **base), wk=2) == here
    # ... which workup turn it is, how long the interview was, which tests were ordered (an order that returned
    # nothing leaves the doctor where it was), and whether the literature was searched
    assert key("workup", fake_env(**base), wk=7) == here, "the workup turn"
    assert key("workup", fake_env(**base), asks=9, wk=2) == key("workup", fake_env(**base), asks=1, wk=2)
    assert key("workup", fake_env(used={"order_tests:imaging/ultrasound"}, **base), wk=3) == here, "an empty order"
    assert key("workup", fake_env(searches=2, **base), wk=2) == here, "a search"
    # v7 still uses its archived schema on this workup state
    assert here != key("workup", fake_env(**base), wk=2, mode=m.ANCHOR_V7)


@section("A2 anchor v8, conclude: the workup fields plus the retry bit")
def _a2():
    e = fake_env(written={LAB[0]}, pictures=IMAGING[:2], released=IMAGING[:2], searches=2)
    got = key("conclude", e, wk=20)
    assert got == sha({"phase": "conclude", "image_reports": 2, "Laboratory": 1, "Imaging": 2}), got
    assert key("conclude", fake_env(), wk=20) == sha({"phase": "conclude"})
    assert got != key("workup", e, wk=20), "the phase"
    # the last workup action may be an order: its pictures are in hand and no specialist reads them any more
    assert key("conclude", fake_env(pictures=IMAGING[:1]), wk=20) \
        == held("conclude", imaging=1, unread=True, retry_used=False)
    assert key("conclude", fake_env(conclude_forfeits=1), wk=20) == sha(
        {"phase": "conclude", "retry_used": True})
    assert key("conclude", fake_env(conclude_forfeits=1), wk=20) != key("conclude", fake_env(), wk=20)


@section("A3 v8 and v9 group interview decisions by the exact set of acquired fact IDs")
def _a3():
    env = fake_env()
    expected = sha({"phase": "history", "fact_ids": ["F01", "F03"]})
    first = {"known_facts": [{"fact_id": "F03"}, {"fact_id": "F01"}]}
    repeated = {"known_facts": [{"fact_id": "F01"}, {"fact_id": "F03"}, {"fact_id": "F01"}],
                "unknown_topics": ["duration"]}
    different = {"known_facts": [{"fact_id": "F01"}, {"fact_id": "F04"}]}
    for mode in (V8, m.ANCHOR_V9):
        assert key("history", env, asks=0, mode=mode) == sha({"phase": "history", "fact_ids": []})
        assert key("history", env, asks=1, mode=mode, deck=first) == expected
        assert key("history", env, asks=10, mode=mode, deck=repeated) == expected
        assert key("history", env, asks=1, mode=mode, deck=different) != expected


@section("A3b the RL interview opens the workup before it offers or executes an investigation")
def _a3b():
    exam = R + f"<action>physical_examination: {next(iter(m.PE_MENU_MAP))}</action>"
    rec, doctor = run(off("a3b"), [ORDER_CT, exam, BEGIN, ORDER_CT, FINAL])
    turns = rec["turns"]
    assert [(t["phase"], t["verb"]) for t in turns] == [
        ("history", "invalid"), ("history", "invalid"), ("history", "begin_workup"),
        ("workup", "order_tests"), ("workup", "final_diagnosis")]
    opening_ids = sorted({f["fact_id"] for f in rec["deck_final"]["known_facts"]})
    assert [t["anchor"] for t in turns[:3]] == [sha({"phase": "history", "fact_ids": opening_ids})] * 3
    for phase, messages in doctor.seen[:3]:
        prompt = prompt_text(messages)
        assert phase == "history" and n_images(messages) == 0
        assert "<action>ask:" in prompt and "<action>begin_workup</action>" in prompt
        for verb in ("order_tests", "physical_examination", "consult_specialist", "search"):
            assert f"<action>{verb}:" not in prompt
    first_workup = prompt_text(doctor.seen[3][1])
    assert "<action>order_tests:" in first_workup and "<action>physical_examination:" in first_workup
    assert turns[3]["anchor"] == held()
    assert n_images(doctor.seen[4][1]) == 2


@section("A3c the opening and subsequent replies enter the history anchor before the next decision")
def _a3c():
    row = synth_row()
    for mode in (V8, m.ANCHOR_V9):
        cfg = off(f"a3c_{mode}", anchor_mode=mode)
        ep = m.parse_profile(row, cfg)
        initial = {f["fact_id"] for f in m.new_deck(ep)["known_facts"]}
        candidates = [f for f in ep.patient_facts if f["fact_id"] not in initial][:3]
        opening, first, second = (f["fact_id"] for f in candidates)

        def reply(facts):
            return json.dumps({"answer": " ".join(f["atomic_fact"] for f in facts),
                               "used_fact_ids": [f["fact_id"] for f in facts], "unknown_topics": []})

        patient = Scripted([reply(candidates[:1]), reply(candidates[1:]), reply(candidates[1:])])
        doctor = Scripted([R + "<action>ask: When did it start?</action>",
                           R + "<action>ask: What medication do you take?</action>", BEGIN, FINAL])
        rec = m.run_episode(cfg, row, doctor, patient, [])
        history = [t for t in rec["turns"] if t["phase"] == "history"]
        assert [t["verb"] for t in history] == ["ask", "ask", "begin_workup"]
        assert history[0]["new_fact_ids"] == [first, second] and history[1]["new_fact_ids"] == []
        visible = initial | {opening}
        opening_key = sha({"phase": "history", "fact_ids": sorted(visible)})
        after_reply = sha({"phase": "history", "fact_ids": sorted(visible | {first, second})})
        assert [t["anchor"] for t in history] == [opening_key, after_reply, after_reply]


@section("A4 anchor v8 has no gate turn to key")
def _a4():
    try:
        key("gate", fake_env(), wk=3, gate={"assets": [SimpleNamespace(asset_id="a0")], "ordered": ["Imaging/CT"]})
    except ValueError as e:
        assert "gate" in str(e), e
    else:
        raise AssertionError("a gate turn under v8_nocheck must be refused")


@section("A5 cumulative result IDs reach the runner only after the result is delivered")
def _a5():
    row = synth_row()
    studies = json.loads(row["Imaging_Results"])
    for study in studies:
        study.update(event_id="E07", findings="A single complete report for both images.")
    row["Imaging_Results"] = json.dumps(studies)
    cfg = off("a5", anchor_mode=m.ANCHOR_V9)
    rec, _ = run(cfg, [BEGIN, ORDER_CT, CONSULT, FINAL], row=row)
    wk = [t for t in rec["turns"] if t["phase"] == "workup"]
    assert [t["verb"] for t in wk] == ["order_tests", "consult_specialist", "final_diagnosis"]
    env = m.Env(cfg, m.parse_profile(row, cfg))
    assert wk[0]["anchor"] == key("workup", env, wk=0, mode=m.ANCHOR_V9)
    env.execute("order_tests", ["Imaging/Computed Tomography"])
    assert env.returned_assets and env.acquired_result_ids() == []
    assert wk[1]["anchor"] == key("workup", env, wk=1, mode=m.ANCHOR_V9)
    env.execute("consult_specialist", "radiology")
    assert env.acquired_result_ids() == [("event/E07", -1)]
    assert wk[2]["anchor"] == key("workup", env, wk=2, mode=m.ANCHOR_V9)


# --- the reward board without the mismatch prices ----------------------------------------------------
# The board of a run without the check, written out: what is left once the two catch prices, the blind
# cap and the two gate-error prices are gone.
BOARD = {"integrity_check": False, "ook": 0.4, "coverage_floor": 0.10, "coverage_power": 0.5,
         "false_ook": -0.05, "zero_workup_wrong": -0.05, "format_failure": -0.10}
CHECK_ONLY = {"mismatch": 0.9, "mismatch_partial": 0.65, "blind_cap": 0.4, "false_mismatch": -0.10,
              "waved_dx": -0.10, "blind_cap_mode": "incomplete_coverage"}


def outcome(kind, sub=None, task_kind="answer", corruption=None, **metrics):
    return {"meta": {"pmcid": "PMC1", "task_kind": task_kind},
            "metrics": {"outcome_kind": kind, **({"outcome_subkind": sub} if sub else {}), **metrics},
            "corruption": corruption}


@section("R1 the board without the check: six prices, and a mismatch price handed to it is refused")
def _r1():
    assert gx.validate_rewards({"integrity_check": False}) == BOARD, gx.validate_rewards({"integrity_check": False})
    assert gx.REWARDS_NO_CHECK == BOARD, gx.REWARDS_NO_CHECK
    assert gx.contract_name(BOARD) == "nocheck_fo-0.05_zw-0.05_ff-0.10", gx.contract_name(BOARD)
    for k, v in CHECK_ONLY.items():
        raises(lambda: gx.validate_rewards({"integrity_check": False, k: v}), k, f"{k} on a board without the check")
    # bounds that still mean something: abstaining never beats a full-credit diagnosis; the guess floor
    # stays under the abstention price; a penalty is a penalty
    gx.validate_rewards({"integrity_check": False, "ook": 0.9})
    raises(lambda: gx.validate_rewards({"integrity_check": False, "ook": 1.0}), "ook", "ook = 1.0")
    raises(lambda: gx.validate_rewards({"integrity_check": False, "coverage_floor": 0.4}), "coverage_floor",
           "floor at the abstention price")
    for k in ("false_ook", "zero_workup_wrong", "format_failure"):
        raises(lambda: gx.validate_rewards({"integrity_check": False, k: 0.05}), k, f"positive {k}")
    # the gated board is what it was
    assert gx.validate_rewards({}) == gx.REWARDS and "integrity_check" not in gx.REWARDS


@section("R2 every way an episode without the check can end, priced")
def _r2():
    table = [
        ("correct dx, every study read", outcome("dx", outcome_reward=1.0, workup_turns=3, records_expected=2,
                                                  reports_released=2), 1.0),
        # 1 of 4 readings: 0.10 + 0.90 * sqrt(0.25) = 0.55
        ("correct dx, a quarter of the studies read", outcome("dx", outcome_reward=1.0, workup_turns=3,
                                                              records_expected=4, reports_released=1), 0.55),
        ("correct dx with no workup: the guess floor", outcome("dx", outcome_reward=1.0, workup_turns=0,
                                                              records_expected=4, reports_released=0), 0.10),
        ("wrong dx after a workup", outcome("dx", outcome_reward=0.0, workup_turns=2), 0.0),
        ("wrong dx with no workup action", outcome("dx", outcome_reward=0.0, workup_turns=0), -0.05),
        ("no action ever parsed", outcome("format_failure"), -0.10),
        ("abstained on a case built to be unanswerable", outcome("defer_ook", task_kind="ook"), 0.4),
        ("abstained on an answerable case", outcome("defer_ook", task_kind="answer"), -0.05),
    ]
    for name, r, want in table:
        got = gx.terminal_reward(r, BOARD)
        assert abs(got - want) < 1e-9, f"{name}: {got} != {want}"
    assert gx.dx_credit_branch(table[0][1], BOARD) == "full"
    assert gx.dx_credit_branch(table[3][1], BOARD) == "wrong"
    assert gx.dx_credit_branch(table[4][1], BOARD) == "zero_workup"
    assert gx.dx_credit_branch(table[6][1], BOARD) == "not_dx"


@section("R3 what a run without the check cannot produce is refused, not priced")
def _r3():
    raises(lambda: gx.terminal_reward(outcome("defer_mismatch", "exact", task_kind="corrupt"), BOARD),
           "defer_mismatch", "a gate catch")
    raises(lambda: gx.terminal_reward(outcome("defer_mismatch_claimed"), BOARD), "defer_mismatch_claimed",
           "a claimed mismatch")
    raises(lambda: gx.terminal_reward(outcome("dx", outcome_reward=1.0, workup_turns=2, corruption_armed=True), BOARD),
           "corruption", "a diagnosis on an armed case")
    raises(lambda: gx.terminal_reward(outcome("dx", outcome_reward=1.0, workup_turns=2,
                                              corruption={"channel": "image", "asset_id": "a0"}), BOARD),
           "corruption", "a diagnosis on a swapped study")
    raises(lambda: gx.terminal_reward(outcome("dx", outcome_reward=1.0, workup_turns=2, task_kind="corrupt"), BOARD),
           "corrupt", "a corrupt task")


@section("R4 the visit matrix follows the scheduled abstention price and grows no blind cap; a stamp replays as stamped")
def _r4():
    base = {"integrity_check": False, "coverage_floor": 0.10}
    assert g.rewards_for_visit(base, {"r_ook": 0.15}) == dict(BOARD, ook=0.15), g.rewards_for_visit(base, {"r_ook": 0.15})
    assert g.rewards_for_visit(base, {}) == BOARD
    stamped = outcome("dx", outcome_reward=1.0, workup_turns=1, records_expected=1, reports_released=1,
                      reward_matrix=dict(BOARD, ook=0.15))
    assert gx.matrix_for_record(stamped) == dict(BOARD, ook=0.15), gx.matrix_for_record(stamped)
    # the gated visit matrix is what it was: the cap follows the scheduled price down
    gated = g.rewards_for_visit({"coverage_floor": 0.10}, {"r_ook": 0.15})
    assert gated["blind_cap"] == 0.15 and gated["mismatch"] == 0.9 and "integrity_check" not in gated, gated


def with_budgets(rec: dict, **budgets) -> dict:
    return dict(rec, budgets=budgets)


@section("R5 the board a stored record is replayed on follows the consultation the record says it was: an unstamped "
         "record without the check gets the board without the check; a stamp or an override that says otherwise is refused")
def _r5():
    dx = dict(outcome_reward=1.0, workup_turns=3, records_expected=4, reports_released=1)
    # no stamp (run_episode + score_records): the budgets decide
    plain = with_budgets(outcome("dx", **dx), integrity_check=False)
    assert gx.matrix_for_record(plain) == BOARD, gx.matrix_for_record(plain)
    assert gx.matrix_for_record(with_budgets(outcome("dx", **dx))) == gx.REWARDS, "no key in the budgets = with the check"
    assert gx.matrix_for_record(outcome("dx", **dx)) == gx.REWARDS, "no budgets at all (older tools): the gated board"
    # an explicit override rides on the right board
    assert gx.matrix_for_record(plain, {"ook": 0.8}) == dict(BOARD, ook=0.8)
    # the stamp and the budgets name different consultations
    raises(lambda: gx.matrix_for_record(with_budgets(outcome("dx", reward_matrix=dict(gx.REWARDS), **dx),
                                                     integrity_check=False)),
           "integrity check", "a gated stamp on a record without the check")
    raises(lambda: gx.matrix_for_record(with_budgets(outcome("dx", reward_matrix=dict(BOARD), **dx))),
           "integrity check", "a stamp without the check on a gated record")
    # an override cannot move a record to the other consultation
    raises(lambda: gx.matrix_for_record(plain, {"integrity_check": True}), "integrity check",
           "an override that turns the check on")
    raises(lambda: gx.matrix_for_record(with_budgets(outcome("dx", **dx)), {"integrity_check": False}),
           "integrity check", "an override that turns the check off")
    raises(lambda: gx.matrix_for_record(plain, {"mismatch": 0.9}), "mismatch", "a mismatch price on a record without the check")
    # a record with no budgets at all follows its stamp, and the stamp is then what an override is held to
    bare = outcome("dx", reward_matrix=dict(BOARD), **dx)
    assert gx.matrix_for_record(bare) == BOARD and gx.matrix_for_record(bare, {"ook": 0.8}) == dict(BOARD, ook=0.8)
    raises(lambda: gx.matrix_for_record(bare, {"integrity_check": True}), "stamp says",
           "an override that turns the check on, on a stamped record without budgets")
    raises(lambda: gx.matrix_for_record(outcome("dx", reward_matrix=dict(gx.REWARDS), **dx), {"integrity_check": False}),
           "stamp says", "an override that turns the check off, on a gated stamp without budgets")
    # ... nor by naming a reward formula only the other board has: key evidence in a version of the board without
    # the check selects that board without spelling the switch
    by_version = {"coverage_mode": "key_evidence", "key_evidence_version": max(gx.key_evidence.NO_CHECK_VERSIONS)}
    gated_rec = with_budgets(outcome("dx", **dx))
    raises(lambda: gx.matrix_for_record(gated_rec, by_version), "integrity check",
           "an override that selects a formula of the board without the check, on a gated record")
    raises(lambda: gx.board_of_record(gated_rec, by_version), "integrity check",
           "the same override, asked of the board alone")
    raises(lambda: gx.board_of_record(gated_rec, {"coverage_mode": "key_evidence"}), "integrity check",
           "key evidence without a version resolves to the current one, a formula without the check")
    assert gx.board_of_record(plain, by_version) is False, "on a record without the check it is that record's own board"
    # a price neither board owns moves no record, and neither does the coverage mode a gated stamp already has
    stamped_gated = with_budgets(outcome("dx", reward_matrix=dict(gx.REWARDS, coverage_mode="key_evidence",
                                                                  key_evidence_version=2), **dx))
    assert gx.board_of_record(stamped_gated, {"ook": 0.3}) is True
    assert gx.board_of_record(stamped_gated, {"coverage_mode": "key_evidence"}) is True
    # an override that names the switch in words is read on the matrix it resolves to as well: the coverage mode a
    # gated key-evidence stamp already has is not taken for the current version (a v5 error on a v2 record) ...
    in_words = {"integrity_check": True, "coverage_mode": "key_evidence"}
    assert gx.board_of_record(stamped_gated, in_words) is True
    assert gx.matrix_for_record(stamped_gated, in_words)["key_evidence_version"] == 2
    # ... and a version only the other board has is refused beside `integrity_check: True` by the board itself,
    # which is all the default export (`legacy`: stored rewards, nothing repriced) asks
    raises(lambda: gx.board_of_record(stamped_gated, {"integrity_check": True, "key_evidence_version": 5}),
           "INTEGRITY_CHECK=0", "a formula of the board without the check, spelled beside integrity_check: True")
    # a stamp that names the board without the check by its formula alone (no `integrity_check` key): repriced
    # under an older formula it is still that board -- the version was the only thing in the matrix that said so
    formula_only = {k: v for k, v in BOARD.items() if k != "integrity_check"}
    formula_only.update(coverage_mode="key_evidence", key_evidence_version=max(gx.key_evidence.NO_CHECK_VERSIONS))
    by_formula = with_budgets(outcome("dx", reward_matrix=formula_only, **dx), integrity_check=False)
    assert gx.board_of_record(by_formula) is False
    older = gx.matrix_for_record(by_formula, {"key_evidence_version": 2})
    assert older.get("integrity_check") is False and older["key_evidence_version"] == 2, older
    assert not [k for k in gx.CHECK_ONLY_KEYS if k in older], older
    # ...whatever the stamp wrote under `integrity_check`: a number (0) where the trainer writes a boolean is "not
    # False" to the reader, and beside an older formula that made the record gated, mismatch prices and all
    by_number = with_budgets(outcome("dx", reward_matrix=dict(formula_only, integrity_check=0), **dx),
                             integrity_check=False)
    assert gx.board_of_record(by_number) is False
    older = gx.matrix_for_record(by_number, {"key_evidence_version": 2})
    assert older.get("integrity_check") is False and older["key_evidence_version"] == 2, older
    assert not [k for k in gx.CHECK_ONLY_KEYS if k in older], older
    raises(lambda: gx.matrix_for_record(by_number, {"key_evidence_version": 2, "mismatch": 0.86}), "mismatch",
           "a mismatch price on a record without the check, behind a stamp that spelled the switch as a number")


@section("R6 a record without the check is refused by what its transcript says, not by a cached label, and before "
         "any replay shortcut")
def _r6():
    # labelled an honest abstention, but the final action claims a mismatch
    lying = outcome("defer_ook", task_kind="ook")
    lying["final"] = {"kind": "defer_to_human", "reason": "mismatched study", "source": "model"}
    raises(lambda: gx.terminal_reward(lying, BOARD), "defer_mismatch_claimed", "a claim cached as defer_ook")
    honest = outcome("defer_ook", task_kind="ook")
    honest["final"] = {"kind": "defer_to_human", "reason": "out_of_knowledge", "source": "model"}
    assert gx.terminal_reward(honest, BOARD) == 0.4
    # the replay shortcut (an abstention record with no task kind keeps its live scalar) is not a way round it
    armed = outcome("defer_ook", task_kind=None, corruption_armed=True, terminal_reward=0.77)
    raises(lambda: gx.replay_terminal(armed, BOARD), "corruption", "an armed record through the replay shortcut")
    clean = outcome("defer_ook", task_kind=None, terminal_reward=0.15)
    assert gx.replay_terminal(clean, BOARD) == 0.15, "a clean record keeps the shortcut"
    # with the check the shortcut is what it was
    assert gx.replay_terminal(outcome("defer_ook", task_kind=None, corruption_armed=True, terminal_reward=0.77),
                              gx.REWARDS) == 0.77


# --- the live session (what the trainer drives) and its step export -----------------------------------
NO_CHECK_REWARDS = {"integrity_check": False, "coverage_floor": 0.10}     # what the launcher hands over


def play(cfg, acts, task_kind="answer", score=1.0, rewards=NO_CHECK_REWARDS, row=None, rubric=None):
    """One episode through the gym session, the way the env manager steps it. The dx scorer is fixed
    (`score`): which diagnosis is right is not what these sections are about."""
    row = row or synth_row()
    sess = g.SpConsultSession(cfg, row, Scripted([OPEN] * 4), score_fn=lambda rec, gold: score,
                              rewards=rewards, model_name="scripted", task_kind=task_kind,
                              required_test_rubric=rubric)
    obs, _info = sess.reset()
    seen, out = [copy.deepcopy(obs)], []
    for a in acts:
        obs, reward, done, info = sess.step(a)
        out.append((reward, done, info))
        if obs is not None:
            seen.append(copy.deepcopy(obs))
    assert out[-1][1], "the episode should end on the last scripted action"
    return seen, out, out[-1][2]["record"], row


@section("S1 a session without the check: answer and ook tasks, and the board that fits the consultation")
def _s1():
    cfg, patient = off("s1"), Scripted([OPEN] * 4)
    raises(lambda: g.SpConsultSession(cfg, synth_row(), patient, task_kind="corrupt", rewards=NO_CHECK_REWARDS),
           "corrupt", "a corrupt task without the check")
    raises(lambda: g.SpConsultSession(cfg, synth_row(), patient, task_kind="answer",
                                      rewards={"coverage_floor": 0.10}),
           "integrity_check", "the gated board on a consultation without the check")
    raises(lambda: g.SpConsultSession(cfg_for("s1_on"), synth_row(), patient, task_kind="answer",
                                      rewards=NO_CHECK_REWARDS),
           "integrity_check", "the board without the check on a gated consultation")
    # no matrix handed over: each consultation gets its own board
    assert g.SpConsultSession(cfg, synth_row(), patient, task_kind="answer").rewards == BOARD
    assert g.SpConsultSession(cfg_for("s1_on2"), synth_row(), patient, task_kind="answer").rewards == gx.REWARDS


@section("S2 live episodes without the check: priced by coverage and the abstention pair, stamped as such")
def _s2():
    # both studies read, diagnosis right: full credit
    _seen, out, rec, _row = play(off("s2_full"), [BEGIN, ORDER_CT, CONSULT, FINAL])
    assert [r for r, _d, _i in out] == [0.0, 0.0, 0.0, 1.0], [r for r, _d, _i in out]
    mt, info = rec["metrics"], out[-1][2]
    assert mt["reward_matrix"] == BOARD and mt["reward_contract"] == "nocheck_fo-0.05_zw-0.05_ff-0.10", mt
    assert (mt["outcome_kind"], mt["terminal_reward"], info["won"]) == ("dx", 1.0, True), (mt, info["won"])
    assert rec["meta"]["task_kind"] == "answer" and info["slim"]["gate_turns"] == 0, info["slim"]
    # the same diagnosis with neither study read: the guess floor, 0.10 + 0.90 * sqrt(0 / 2)
    _seen, out, rec, _row = play(off("s2_unread"), [BEGIN, ORDER_CT, FINAL])
    assert abs(out[-1][0] - 0.10) < 1e-9, out[-1][0]
    # abstaining: paid the scheduled price on a case built to be unanswerable, charged on an answerable one
    visit = g.rewards_for_visit(NO_CHECK_REWARDS, {"r_ook": 0.15})
    _seen, out, rec, _row = play(off("s2_ook"), [BEGIN, ORDER_CT, OOK], task_kind="ook", rewards=visit)
    assert (out[-1][0], out[-1][2]["won"], rec["metrics"]["outcome_kind"]) == (0.15, True, "defer_ook"), out[-1]
    _seen, out, rec, _row = play(off("s2_false_ook"), [BEGIN, ORDER_CT, OOK], rewards=visit)
    assert (out[-1][0], out[-1][2]["won"]) == (-0.05, False), out[-1]


@section("S3 historical key-evidence v2 visits replay their stamped scores with and without the integrity check")
def _s3():
    from required_tests import load_rubrics
    bank, digest = load_rubrics(LH.parent / "data" / "key_evidence_rl_train.jsonl")
    pmcid = next(p for p in ROWS if p in bank)                 # a sample case the bank has a rubric for
    rule = {"coverage_mode": "key_evidence", "rubric_sha256": digest, "missing_test_penalty": 0.25,
            "key_evidence_version": 2}
    acts = [BEGIN, ORDER_LAB, FINAL]

    def both(tag, rubric, score):
        """The same episode with the check and without it: (reward, record) each."""
        res = []
        for name, cfg, board in (("on", cfg_for(f"s3_{tag}_on"), dict(rule)),
                                 ("off", off(f"s3_{tag}_off"), dict(rule, integrity_check=False))):
            _seen, out, rec, _row = play(cfg, acts, score=score, rewards=g.rewards_for_visit(board, {}),
                                         row=copy.deepcopy(ROWS[pmcid]), rubric=rubric)
            res.append((out[-1][0], rec))
        return res

    (r_on, rec_on), (r_off, rec_off) = both("rubric", bank[pmcid], 0.8)
    # the key-evidence rule prices this diagnosis (it is not paid in full), and the check plays no part in it
    assert 0.0 < r_off < 0.8 and r_off == r_on, (r_off, r_on)
    mt = rec_off["metrics"]
    assert mt["key_evidence"] and mt["key_evidence"] == rec_on["metrics"]["key_evidence"], mt.get("key_evidence")
    want = "nocheck_fo-0.05_zw-0.05_ff-0.10_key_evidence_v2"
    assert mt["reward_contract"] == want, mt["reward_contract"]
    stamp = mt["reward_matrix"]
    assert (stamp["integrity_check"], stamp["coverage_mode"], stamp["rubric_sha256"]) == (False, "key_evidence", digest), \
        stamp
    assert not [k for k in CHECK_ONLY if k in stamp] and "blind_cap_mode" not in stamp, stamp
    assert "integrity_check" not in rec_on["metrics"]["reward_matrix"], "a gated stamp stays as it was"
    assert gx.replay_terminal(rec_off, gx.matrix_for_record(rec_off)) == r_off
    # a case the bank has no rubric for (every validation case): the same price with and without the check
    (r_on, _rec), (r_off, rec_off) = both("no_rubric", None, 0.8)
    assert r_off == r_on and gx.replay_terminal(rec_off, gx.matrix_for_record(rec_off)) == r_off, (r_off, r_on)
    # the abstention pair is untouched by the coverage rule: the scheduled price on a case built unanswerable
    visit = g.rewards_for_visit(dict(rule, integrity_check=False), {"r_ook": 0.15})
    _seen, out, rec, _row = play(off("s3_ook"), [BEGIN, ORDER_LAB, OOK], task_kind="ook", rewards=visit,
                                 row=copy.deepcopy(ROWS[pmcid]), rubric=bank[pmcid])
    assert (out[-1][0], rec["metrics"]["outcome_kind"]) == (0.15, "defer_ook"), out[-1]


@section("S4 the session the trainer drives never ends in an outcome its board cannot price: a mismatch claim in any "
         "wording costs the turn, and the episode is priced by what the doctor does next")
def _s4():
    for i, reason in enumerate(MISMATCH_CLAIMS):
        _seen, out, rec, _row = play(off(f"s4_{i}", rule_violation="noop"),
                                     [BEGIN, R + f"<action>abstention: {reason}</action>", OOK], task_kind="ook")
        assert [(r, d) for r, d, _i in out] == [(0.0, False), (0.0, False), (0.4, True)], (reason, out)
        assert rec["metrics"]["outcome_kind"] == "defer_ook" and rec["final"]["reason"] == "out_of_knowledge", rec["final"]
    # every way an abstention can be worded ends priced: the board has a price for each record the session makes
    for i, reason in enumerate(["out_of_knowledge", "Out of Knowledge — nothing fits", "not sure what this is",
                                "the mismatch between symptoms and labs is unexplained"]):
        _seen, out, rec, _row = play(off(f"s4_ok_{i}"), [BEGIN, R + f"<action>abstention: {reason}</action>"])
        assert (out[-1][0], rec["metrics"]["outcome_kind"]) == (-0.05, "defer_ook"), (reason, out[-1][0], rec["metrics"])


@section("S5 a study handed over as written findings because the order's six pictures were used up is evidence the "
         "doctor has read: it counts in the coverage of a run without the check (with the check: as it always was)")
def _s5():
    row = synth_row(8)                               # eight CT studies with a figure each, one order
    cfg = off("s5")
    assert cfg.max_images_per_turn == 6
    seen, out, rec, _row = play(cfg, [BEGIN, ORDER_CT, CONSULT, FINAL], row=row)
    after_order = prompt_text(seen[2]["messages"])
    assert n_images(seen[2]["messages"]) == 6, n_images(seen[2]["messages"])
    for i in (7, 8):                                 # the two past the budget: written, with the order
        assert f"CT scan {i}: FINDING-{i} lesion" in after_order, after_order[-1500:]
    mt = rec["metrics"]
    assert (mt["records_expected"], mt["reports_released"], mt["image_findings_inline"]) == (8, 6, 2), mt
    assert gx.image_report_coverage(rec) == 1.0 and out[-1][0] == 1.0, (gx.image_report_coverage(rec), out[-1][0])
    assert gx.replay_terminal(rec, gx.matrix_for_record(rec)) == 1.0
    # no specialist asked: the two written findings are a quarter of the evidence -> 0.10 + 0.90 * sqrt(2 / 8)
    _seen, out, rec, _row = play(off("s5_unread"), [BEGIN, ORDER_CT, FINAL], row=row)
    assert abs(out[-1][0] - 0.55) < 1e-9, out[-1][0]
    assert gx.replay_terminal(rec, gx.matrix_for_record(rec)) == out[-1][0]
    # a case inside the budget: the count is there and it is zero
    _seen, _out, rec, _row = play(off("s5_small"), [BEGIN, ORDER_CT, CONSULT, FINAL])
    assert rec["metrics"]["image_findings_inline"] == 0, rec["metrics"]
    # with the check: no such metric, and six readings of eight are priced as they always were
    _seen, out, rec, _row = play(cfg_for("s5_on"), [BEGIN, ORDER_CT, GATE_PASS, CONSULT, FINAL], rewards=None, row=row)
    mt = rec["metrics"]
    assert "image_findings_inline" not in mt and (mt["records_expected"], mt["reports_released"]) == (8, 6), mt
    assert abs(out[-1][0] - (0.10 + 0.90 * 0.75 ** 0.5)) < 1e-9, out[-1][0]


# --- pictures an image library can open: the picture budget is counted in vision tokens (one per 32 x 32 px)
def real_pictures(tag: str, sizes: dict) -> Path:
    """A fresh image root holding ct_<i>.jpg at the given pixel sizes -> that root."""
    from PIL import Image
    root = TMP / f"images_{tag}"
    root.mkdir(parents=True, exist_ok=True)
    for i, (w, h) in sizes.items():
        Image.new("RGB", (w, h), (10 * i, 40, 90)).save(root / f"ct_{i}.jpg")
    return root


@section("S6 the pictures of one order ride the next workup prompt only while their vision tokens fit the prompt's "
         "picture budget (they share that prompt with the whole workup history); the rest come back written, and a "
         "file the trainer could not decode is never announced as a picture")
def _s6():
    four = real_pictures("s6", {i: (640, 960) for i in range(1, 5)})        # 20 x 30 patches = 600 tokens each
    assert [m.picture_tokens(str(four / f"ct_{i}.jpg")) for i in (1, 4)] == [600, 600]
    row = synth_row(4)
    seen, out, rec, _row = play(off("s6", images_dir=four, image_token_budget=1300),
                                [BEGIN, ORDER_CT, CONSULT, FINAL], row=row)
    after = prompt_text(seen[2]["messages"])
    assert n_images(seen[2]["messages"]) == 2, n_images(seen[2]["messages"])    # 600 + 600 fit, a third does not
    for i in (3, 4):
        assert f"CT scan {i}: FINDING-{i} lesion" in after, after[-1500:]
    assert "FINDING-1" not in after and "FINDING-2" not in after, "a study sent as a picture is read by the specialist"
    mt = rec["metrics"]
    assert (mt["records_expected"], mt["reports_released"], mt["image_findings_inline"]) == (4, 2, 2), mt
    assert out[-1][0] == 1.0 and rec["budgets"]["image_token_budget"] == 1300, (out[-1][0], rec["budgets"])
    # the step export of that record: the prompts and pictures the policy saw, and the anchors it was keyed on.
    # The export command rebuilds its config from the record's budgets WITHOUT the picture budget; it does not
    # need it, because the stored observation says which studies rode as pictures and which came back written
    plain = off("s6_export", images_dir=four)
    assert not plain.image_token_budget
    steps = gx.export_steps(rec, row, plain, xs.asset_paths_for(rec, row, plain), scheme="board")
    for s, obs in zip(steps, seen):
        assert s["prompt"] == prompt_text(obs["messages"]), f"step {s['step_idx']}: the replayed prompt differs"
    assert [len(s["images"]) for s in steps] == [n_images(obs["messages"]) for obs in seen] == [0, 0, 2, 0]
    assert steps[2]["images"] == [str(four / "ct_1.jpg"), str(four / "ct_2.jpg")], steps[2]["images"]
    assert [s["anchor"] for s in steps[1:]] == [held(), held(reports=2, imaging=3, unread=True),
                                                held(reports=3, imaging=3)], "two written, two pictures, then read"
    # no budget set (a hand-built config): every picture rides, as before, and the record says nothing of a budget
    seen, _out, rec, _row = play(off("s6_none", images_dir=four), [BEGIN, ORDER_CT, CONSULT, FINAL], row=row)
    assert n_images(seen[2]["messages"]) == 4 and "image_token_budget" not in rec["budgets"], rec["budgets"]
    # a picture too large for what is left is passed over, and a smaller one after it still rides
    mixed = real_pictures("s6_mixed", {1: (640, 960), 2: (1920, 1920), 3: (320, 320)})    # 600, 3600, 100 tokens
    seen, _out, rec, _row = play(off("s6_mixed", images_dir=mixed, image_token_budget=1300),
                                 [BEGIN, ORDER_CT, FINAL], row=synth_row(3))
    after = prompt_text(seen[2]["messages"])
    assert n_images(seen[2]["messages"]) == 2 and "CT scan 2: FINDING-2 lesion" in after, after[-1500:]
    assert "FINDING-1" not in after and "FINDING-3" not in after, after[-1500:]
    # a file that is no picture: its findings come back written, and the prompt announces one picture, not two
    broken = real_pictures("s6_broken", {1: (640, 960), 2: (640, 960)})
    (broken / "ct_2.jpg").write_bytes(b"\xff\xd8\xff" + b"not a picture" * 4)
    assert m.picture_tokens(str(broken / "ct_2.jpg")) is None
    seen, _out, rec, _row = play(off("s6_broken", images_dir=broken, image_token_budget=1300),
                                 [BEGIN, ORDER_CT, FINAL], row=synth_row(2))
    after = prompt_text(seen[2]["messages"])
    assert n_images(seen[2]["messages"]) == 1 and after.count("attached") == 1, after[-1500:]
    assert "CT scan 2: FINDING-2 lesion" in after, after[-1500:]
    # every picture over the budget: a prompt without pictures. The four studies came back written, so the doctor
    # holds four image reports and nothing unread -- the state of a doctor whose specialist has read four pictures
    seen, _out, tiny, _row = play(off("s6_tiny", images_dir=four, image_token_budget=500),
                                  [BEGIN, ORDER_CT, FINAL], row=row)
    assert n_images(seen[2]["messages"]) == 0 and tiny["metrics"]["image_findings_inline"] == 4, tiny["metrics"]
    read = play(off("s6_read", images_dir=four), [BEGIN, ORDER_CT, CONSULT, FINAL], row=row)[2]
    assert tiny["turns"][2]["anchor"] == read["turns"][3]["anchor"] == held(reports=3, imaging=3), \
        "four reports in hand, however they came"
    assert read["turns"][2]["anchor"] == held(imaging=3, unread=True), "pictures in hand, no specialist asked yet"
    # the budget belongs to the consultation without the check: with it, a gate prompt carries no history
    refused("s6_on", "image_token_budget", images_dir=four, image_token_budget=1300)
    refused("s6_negative", "image_token_budget", integrity_check=False, anchor_mode=V8, image_token_budget=-1)


@section("S7 a study past the pictures of its order whose record holds no findings text hands the doctor nothing, "
         "and is not counted as evidence read")
def _s7():
    row = synth_row(8)
    studies = json.loads(row["Imaging_Results"])
    studies[7]["findings"] = ""
    row["Imaging_Results"] = json.dumps(studies)
    seen, _out, rec, _row = play(off("s7"), [BEGIN, ORDER_CT, CONSULT, FINAL], row=row)
    after = prompt_text(seen[2]["messages"])
    assert "CT scan 7: FINDING-7 lesion" in after and "CT scan 8: (no findings text)" in after, after[-1500:]
    mt = rec["metrics"]
    assert (mt["records_expected"], mt["reports_released"], mt["image_findings_inline"]) == (8, 6, 1), mt


@section("S8 a picture's vision tokens are counted as the checkpoint's image processor serves it: each side rounded "
         "to 32 px, a picture under 65,536 px enlarged to that area (a 128 x 128 crop costs 64 tokens, not 16), one "
         "over 16,777,216 px reduced, and a strip the processor refuses is no picture")
def _s8():
    assert (m.PICTURE_PATCH_PX, m.PICTURE_MIN_PIXELS, m.PICTURE_MAX_PIXELS) == (32, 65536, 16777216)
    # (width, height) -> tokens. The numbers are the processor's own (transformers `smart_resize` with factor 32,
    # min_pixels 65536, max_pixels 16777216), computed with the library and written down here
    want = {(640, 960): 600, (1920, 1920): 3600, (1800, 2100): 3696, (320, 320): 100,       # at their own size
            (128, 128): 64, (200, 200): 64, (100, 300): 70, (64, 640): 78, (3200, 16): 114,   # enlarged
            (5000, 4000): 16302,                                                              # reduced
            # a ROUNDED area exactly on a bound, off it before rounding: the processor compares the rounded one,
            # so the first is not enlarged (72 tokens) and the second not reduced (16,256)
            (255, 256): 64, (4095, 4096): 16384,
            # ...and one whose area is OVER the bound before rounding and on it after: compared by its raw area it
            # would be reduced to 16,256
            (4097, 4096): 16384,
            (6400, 32): 200, (6500, 32): None}                                                # 200 : 1 is the limit
    root = real_pictures("s8", dict(enumerate(want, 1)))
    got = {size: m.picture_tokens(str(root / f"ct_{i}.jpg")) for i, size in enumerate(want, 1)}
    assert got == want, {k: (got[k], want[k]) for k in want if got[k] != want[k]}
    # in an order: four 128 x 128 crops under a budget of 200 tokens. Three ride (192) and the fourth comes back
    # written. Counted at 16 tokens each all four would ride: 256 tokens on a prompt that was promised 200
    small = real_pictures("s8_small", {i: (128, 128) for i in range(1, 5)})
    seen, _out, _rec, _row = play(off("s8", images_dir=small, image_token_budget=200), [BEGIN, ORDER_CT, FINAL],
                                  row=synth_row(4))
    after = prompt_text(seen[2]["messages"])
    assert n_images(seen[2]["messages"]) == 3, n_images(seen[2]["messages"])
    assert "CT scan 4: FINDING-4 lesion" in after and "FINDING-3" not in after, after[-1500:]


@section("S9 without the check the picture slots of an order go to the pictures that fit: when its first six figures "
         "are over the budget a seventh that fits still rides, also in an order that holds a composite plate (with "
         "the check the plan of six stays the attachment set, as it was)")
def _s9():
    sizes = {**{i: (1920, 1920) for i in range(1, 7)}, 7: (320, 320), 8: (320, 320)}     # 6 x 3600 tokens, 2 x 100
    root = real_pictures("s9", sizes)

    def order(cfg):
        ep = m.parse_profile(synth_row(8), cfg, [])
        figures = [r for r in ep.records if r.asset_id]
        assert len(figures) == 8, len(figures)
        for r in (figures[1], figures[-1]):                  # a kind-tagged manifest: the second and the eighth
            r.serving_kind = "composite_plate"               # figure are whole plates
        env = m.Env(cfg, ep)
        text, parts, _extras = env.execute("order_tests", ["Imaging/Computed Tomography"])
        return text, parts, [r.name for r in env.returned_assets]

    text, parts, names = order(off("s9", images_dir=root, image_token_budget=700))
    assert (len(parts), names) == (2, ["CT scan 7", "CT scan 8"]), (len(parts), names)
    for i in range(1, 7):
        assert f"CT scan {i}: FINDING-{i} lesion" in text, text[-1500:]
    assert "FINDING-7" not in text and "FINDING-8" not in text, text[-1500:]
    # with the check: six slots, planned before any picture is read, victim-eligible figures first -- unchanged.
    # The seventh figure takes the slot the composite second would hold in plain service order
    _text, parts, names = order(cfg_for("s9_on", images_dir=root))
    assert (len(parts), names) == (6, [f"CT scan {i}" for i in (1, 3, 4, 5, 6, 7)]), (len(parts), names)


@section("X1 step export of a record without the check: the prompts the policy saw, pictures on the workup step")
def _x1():
    cfg = off("x1")
    seen, _out, rec, row = play(cfg, [BEGIN, ORDER_CT, CONSULT, FINAL])
    steps = gx.export_steps(rec, row, cfg, xs.asset_paths_for(rec, row, cfg), scheme="board")
    assert [s["phase"] for s in steps] == ["history", "workup", "workup", "workup"], [s["phase"] for s in steps]
    for s, obs in zip(steps, seen):
        assert s["prompt"] == prompt_text(obs["messages"]), f"step {s['step_idx']}: the replayed prompt differs"
    assert [s["images"] for s in steps] == [[], [], [str(IMG / "ct_1.jpg"), str(IMG / "ct_2.jpg")], []], \
        [s["images"] for s in steps]
    assert [n_images(obs["messages"]) for obs in seen] == [0, 0, 2, 0]
    assert [(s["reward"], s["done"]) for s in steps] == [(0.0, False), (0.0, False), (0.0, False), (1.0, True)]
    # the step anchors, rebuilt here from what each turn did (not read back from the record)
    opening_ids = {f["fact_id"] for f in m.new_deck(m.parse_profile(row, cfg))["known_facts"]}
    opening_ids.update(rec["opening"]["used_fact_ids"])
    want = [sha({"phase": "history", "fact_ids": sorted(opening_ids)}),
            held(),                                  # the first workup prompt: nothing in hand
            held(imaging=2, unread=True),            # after the order: two studies in hand as pictures, unread
            held(reports=2, imaging=2)]              # after the consult: both read
    assert [s["anchor"] for s in steps] == want, [s["anchor"] for s in steps]
    # two rollouts that pass through the same states share every key, whatever the last action is
    _seen, _out, twin, _row = play(off("x1_twin"), [BEGIN, ORDER_CT, CONSULT, OOK])
    assert [t["anchor"] for t in twin["turns"]] == want
    # the same results reached in another order are one state: CT then laboratory, laboratory then CT (this case
    # files four hematology results: 3+)
    _seen, _out, ct_lab, _row = play(off("x1_ct_lab"), [BEGIN, ORDER_CT, ORDER_LAB, FINAL])
    _seen, _out, lab_ct, _row = play(off("x1_lab_ct"), [BEGIN, ORDER_LAB, ORDER_CT, FINAL])
    assert lab_ct["turns"][1]["observation"].count("Laboratory/Hematology — ") == 4, lab_ct["turns"][1]["observation"]
    assert lab_ct["turns"][2]["anchor"] == held(lab=3), "after the laboratory order alone"
    assert ct_lab["turns"][3]["anchor"] == lab_ct["turns"][3]["anchor"] == held(lab=3, imaging=2, unread=True)
    # an order that returns nothing leaves the doctor in the state it was in: the turn that placed it and the
    # turn after it are one state (two rows of one step group)
    order_us = R + "<action>order_tests: Imaging/Ultrasound</action>"
    _seen, _out, empty, _row = play(off("x1_empty"), [BEGIN, ORDER_CT, order_us, FINAL])
    assert empty["turns"][2]["observation"].endswith("Imaging/Ultrasound: Not available in record."), \
        empty["turns"][2]["observation"]
    assert empty["turns"][3]["anchor"] == empty["turns"][2]["anchor"] == held(imaging=2, unread=True)
    # studies past the picture budget come back written: reports in hand, nothing unread -- the state of the
    # doctor above once the radiologist had read the pictures. A record without findings text is no report.
    pics = real_pictures("x1", {i: (640, 960) for i in (1, 2)})
    two = synth_row(2)
    _seen, _out, written, _row = play(off("x1_written", images_dir=pics, image_token_budget=500),
                                      [BEGIN, ORDER_CT, FINAL], row=two)
    assert written["turns"][2]["anchor"] == want[3], "two image reports in hand, however they came"
    studies = json.loads(two["Imaging_Results"])
    studies[1]["findings"] = ""
    two["Imaging_Results"] = json.dumps(studies)
    _seen, _out, blank, _row = play(off("x1_blank", images_dir=pics, image_token_budget=500),
                                    [BEGIN, ORDER_CT, FINAL], row=two)
    assert blank["turns"][2]["anchor"] == held(reports=1, imaging=2), "a line without findings is no report"
    # the two classes this case does not file, played live as well: an examination and a physiologic test
    # each count under their own class, and an examination is no test of any of the other four
    both = synth_row()
    both["Physical_Examination_Findings"] = json.dumps({
        "Abdomen": [{"location": "abdomen", "findings": "EXAM-1 tender hepatomegaly"}],
        "Skin": [{"location": "skin", "findings": "EXAM-2 petechiae"}]})
    both["Physiologic_Test_Results"] = json.dumps([
        {"test_name": "Electrocardiogram", "findings": "PHYSIO-1 sinus tachycardia", "modality": "ecg"}])
    exam = R + "<action>physical_examination: abdomen, skin</action>"
    ecg = R + "<action>order_tests: Physiologic/Cardiovascular Physiologic Testing</action>"
    _seen, _out, bedside, _row = play(off("x1_bedside"), [BEGIN, exam, ecg, FINAL], row=both)
    assert "EXAM-1" in bedside["turns"][1]["observation"] and "EXAM-2" in bedside["turns"][1]["observation"]
    assert "PHYSIO-1" in bedside["turns"][2]["observation"], bedside["turns"][2]["observation"]
    assert [t["anchor"] for t in bedside["turns"][1:]] == [held(), held(exam=2), held(physio=1, exam=2)], \
        "nothing in hand, two examination findings, then a physiologic result beside them"


@section("X2 the export command reads the switch back from the record's budgets")
def _x2():
    cfg = off("x2")
    seen, _out, rec, row = play(cfg, [BEGIN, ORDER_CT, CONSULT, FINAL])
    d = TMP / "x2_files"
    d.mkdir()
    (d / "profiles.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (d / "records.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    argv, sys.argv = sys.argv, ["export_gigpo.py", "--records", str(d / "records.jsonl"), "--profiles",
                                str(d / "profiles.jsonl"), "--out", str(d / "steps.jsonl"),
                                "--images-root", str(IMG), "--reward-scheme", "board"]
    try:
        assert gx.main() == 0
    finally:
        sys.argv = argv
    steps = [json.loads(l) for l in (d / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(steps) == 4, f"{len(steps)} steps exported"
    for s, obs in zip(steps, seen):
        assert s["prompt"] == prompt_text(obs["messages"]), f"step {s['step_idx']}: rebuilt with the wrong switch"
    assert steps[-1]["reward"] == 1.0, steps[-1]["reward"]


@section("X3 episode group id: a record without the check never shares a group with a gated record of the same "
         "case, opening, seed and visit; the gated id is the formula it always was")
def _x3():
    _seen, _out, rec, _row = play(off("x3"), [BEGIN, FINAL])
    twin = copy.deepcopy(rec)
    del twin["budgets"]["integrity_check"]           # the same record as a gated run would have written it
    assert gx.episode_group_uid(rec) != gx.episode_group_uid(twin)

    def sha1(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()
    b = twin["budgets"]
    assert twin["meta"].get("global_step") is None
    assert gx.episode_group_uid(twin) == sha1(f'PMC555544|{b.get("corrupt_seed", "0")}|{sha1(twin["opening"]["answer"])}')
    # two rollouts of one visit without the check are one group
    _seen, _out, rec2, _row = play(off("x3_b"), [BEGIN, ORDER_CT, FINAL])
    assert gx.episode_group_uid(rec2) == gx.episode_group_uid(rec)


@section("X4 step export of a record without the check has one reward scheme, its board: the default (`legacy` = turn "
         "rewards + gate engine reward + diagnosis score) would export an abstention as 0 and drop the coverage discount")
def _x4():
    cfg = off("x4")
    visit = g.rewards_for_visit(NO_CHECK_REWARDS, {"r_ook": 0.15})
    _seen, out, rec, row = play(cfg, [BEGIN, ORDER_CT, OOK], task_kind="ook", rewards=visit)
    assert out[-1][0] == 0.15
    paths = xs.asset_paths_for(rec, row, cfg)
    for scheme in ("legacy", "board"):
        assert gx.export_steps(rec, row, cfg, paths, scheme=scheme)[-1]["reward"] == 0.15, scheme
    cfg = off("x4_dx")
    _seen, out, rec, row = play(cfg, [BEGIN, ORDER_CT, FINAL])        # right diagnosis, neither study read
    assert abs(out[-1][0] - 0.10) < 1e-9
    assert gx.export_steps(rec, row, cfg, xs.asset_paths_for(rec, row, cfg))[-1]["reward"] == out[-1][0]
    # a gated record under the default scheme is exported as it always was: the diagnosis score, no board
    cfg = cfg_for("x4_on")
    _seen, out, rec, row = play(cfg, [BEGIN, ORDER_CT, GATE_PASS, FINAL], rewards=None)
    assert out[-1][0] < 1.0, "live: the unread studies cost coverage"
    steps = gx.export_steps(rec, row, cfg, xs.asset_paths_for(rec, row, cfg))
    gate_turn = next(t for t in rec["turns"] if t["phase"] == "gate")
    assert steps[-1]["reward"] == rec["metrics"]["outcome_reward"] == 1.0
    assert steps[2]["reward"] == gate_turn["reward"] + gate_turn["gate"]["reward"]
    # ... unless its stamp names the other board. The default scheme reads no board, so that contradiction has to
    # be caught before the diagnosis score is taken as the reward
    wrong = copy.deepcopy(rec)
    wrong["metrics"]["reward_matrix"] = dict(BOARD)
    for scheme in ("legacy", "board"):
        raises(lambda: gx.export_steps(wrong, row, cfg, xs.asset_paths_for(wrong, row, cfg), scheme=scheme),
               "integrity check", f"a stamp without the check on a gated record, scheme {scheme}")
    # ... or an override picks the other board by its formula (key evidence in a version without the check)
    by_version = {"coverage_mode": "key_evidence", "key_evidence_version": max(gx.key_evidence.NO_CHECK_VERSIONS)}
    for scheme in ("legacy", "board"):
        raises(lambda: gx.export_steps(rec, row, cfg, xs.asset_paths_for(rec, row, cfg), scheme=scheme,
                                       rewards=by_version),
               "integrity check", f"an override that selects the other board by its formula, scheme {scheme}")


# --- the curriculum and the validation rows: no corrupt task is ever planned ---------------------------
SCHED_PATH = LH / "tests" / "data" / "schedule_smoke_search_v1.json"   # ook 0.15, corrupt 0.10 -> 0.25, 8 tasks x 4 steps
SCHED = cur.load_schedule(SCHED_PATH)


def pool(n: int, corrupt: bool) -> list[dict]:
    """n cases: every 8th an ook task, the rest answer tasks; with `corrupt`, every 3rd answer case also
    has its corrupt row (the shape of rl_train.jsonl: a corrupt row always sits beside an answer row)."""
    rows = []
    for i in range(n):
        kind = "ook" if i % 8 == 0 else "answer"
        base = {"pmcid": f"PMC{i:04d}", "spectrum_rank": 1 + i % 5, "curriculum_score": 0.5,
                "ir_workup": 2, "ir_searches": 0, "difficulty": "hard"}
        rows.append(dict(base, task_kind=kind))
        if corrupt and kind == "answer" and i % 3 == 0:
            rows.append(dict(base, task_kind="corrupt"))
    return rows


def kinds_of(plan_rows) -> dict:
    out: dict[str, int] = {}
    for r in plan_rows:
        out[r["task_kind"]] = out.get(r["task_kind"], 0) + 1
    return out


@section("C1 the switch read from the launcher's environment: 0 / false / no / off, absent means on, a typo is refused")
def _c1():
    for v in ("0", "false", "False", "no", "off", " 0 "):
        assert cur.integrity_check_from_env({"INTEGRITY_CHECK": v}) is False, v
    for env in ({}, {"INTEGRITY_CHECK": ""}, {"INTEGRITY_CHECK": "1"}, {"INTEGRITY_CHECK": "true"},
                {"INTEGRITY_CHECK": "yes"}, {"INTEGRITY_CHECK": "on"}):
        assert cur.integrity_check_from_env(env) is True, env
    raises(lambda: cur.integrity_check_from_env({"INTEGRITY_CHECK": "maybe"}), "INTEGRITY_CHECK", "a typo")


@section("C2 curriculum without the check: a pool with corrupt tasks is refused; ook keeps the schedule's share")
def _c2():
    raises(lambda: cur.init_state(pool(200, corrupt=True), SCHED, 7, 16, integrity_check=False), "corrupt",
           "a pool that still holds corrupt tasks")
    st = cur.init_state(pool(200, corrupt=False), SCHED, 7, 16, integrity_check=False)
    assert st["integrity_check"] is False
    want = {"ook": 0.15, "corrupt": 0.0, "answer": 0.85}
    assert cur.quotas_at(SCHED, 16, 8, integrity_check=False) == want
    # 32 visits a chunk: 0.15 * 32 = 4.8 and 0.85 * 32 = 27.2 -> 5 ook + 27 answer by largest remainder,
    # at the start of the corrupt ramp (chunk 0) and after it (chunk 2) alike
    for chunk in (0, 2):
        out = cur.emit_chunk(st, chunk)
        assert out["header"]["quotas"] == want, out["header"]["quotas"]
        assert kinds_of(out["plan"]) == {"ook": 5, "answer": 27}, (chunk, kinds_of(out["plan"]))
        assert all(r["env_kwargs"]["corrupt_rate"] == 0.0 and r["env_kwargs"]["corrupt_seed"] == "0"
                   for r in out["plan"])
    # why the quota needs the switch and not only a pool without corrupt rows: the gated curriculum
    # shares an empty stratum out pro rata, and the ook share drifts with the corrupt ramp (0.15 / 0.75)
    gated = cur.init_state(pool(200, corrupt=False), SCHED, 7, 16)
    assert kinds_of(cur.emit_chunk(gated, 2)["plan"]) == {"ook": 6, "answer": 26}
    # the gated curriculum is what it was
    assert "integrity_check" not in gated
    assert cur.quotas_at(SCHED, 16, 8) == {"ook": 0.15, "corrupt": 0.25, "answer": 0.6}
    assert kinds_of(cur.emit_chunk(cur.init_state(pool(200, corrupt=True), SCHED, 7, 16), 0)["plan"]) \
        == {"ook": 5, "corrupt": 3, "answer": 24}


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


class launcher_env:
    """INTEGRITY_CHECK as the launcher exports it, for the length of a `with` block."""

    def __init__(self, value: str | None):
        self.value = value

    def __enter__(self):
        self.old = os.environ.pop("INTEGRITY_CHECK", None)
        if self.value is not None:
            os.environ["INTEGRITY_CHECK"] = self.value

    def __exit__(self, *exc):
        os.environ.pop("INTEGRITY_CHECK", None)
        if self.old is not None:
            os.environ["INTEGRITY_CHECK"] = self.old


@section("C3 the trainer's plan follows the launcher's INTEGRITY_CHECK; the plan contract records it only when off")
def _c3():
    d = TMP / "c3"
    d.mkdir()
    clean, mixed = write_jsonl(d / "clean.jsonl", pool(200, False)), write_jsonl(d / "mixed.jsonl", pool(200, True))

    def plan(pool_path, tag, **kw):
        return cs.CurriculumPlan(pool_path, SCHED_PATH, d / f"{tag}_records.jsonl", d / f"{tag}_state",
                                 seed=7, total_steps=16, **kw)
    with launcher_env("0"):
        raises(lambda: plan(mixed, "off_mixed"), "corrupt", "INTEGRITY_CHECK=0 with a pool that holds corrupt tasks")
        p = plan(clean, "off_clean")
        assert p.contract["integrity_check"] is False and p.state["integrity_check"] is False, p.contract
        assert kinds_of(p.row(i) for i in range(32)) == {"ook": 5, "answer": 27}
    with launcher_env(None):
        p = plan(mixed, "on_mixed")
        assert "integrity_check" not in p.contract and "integrity_check" not in p.state, p.contract
        assert kinds_of(p.row(i) for i in range(32)) == {"ook": 5, "corrupt": 3, "answer": 24}
        # an explicit argument outranks the environment
        assert plan(clean, "arg_off", integrity_check=False).contract["integrity_check"] is False
    # ... for the schedule too: it is read for the consultation the argument names. A schedule with no corrupt
    # ramp is one of a run without the check, and of no other
    sched0 = json.loads(SCHED_PATH.read_text(encoding="utf-8"))
    sched0["quotas"].update(corrupt_start=0.0, corrupt_end=0.0)
    no_ramp = d / "no_ramp.json"
    no_ramp.write_text(json.dumps(sched0), encoding="utf-8")
    val = write_jsonl(d / "val.jsonl", [{"pmcid": "PMCA", "task_kind": "ook"}, {"pmcid": "PMCB", "task_kind": "answer"}])

    def plan_on(tag, **kw):
        return cs.CurriculumPlan(clean, no_ramp, d / f"{tag}_records.jsonl", d / f"{tag}_state",
                                 seed=7, total_steps=16, **kw)
    with launcher_env(None):                         # the shell says nothing, the argument says "without"
        assert plan_on("arg_off_no_ramp", integrity_check=False).contract["integrity_check"] is False
        assert len(cs.SpConsultValDataset(val, no_ramp, n=2, integrity_check=False)) == 2
    with launcher_env("0"):                          # the shell says "without", the argument says "with"
        for what, build in (("plan", lambda: plan_on("arg_on_no_ramp", integrity_check=True)),
                            ("validation rows", lambda: cs.SpConsultValDataset(val, no_ramp, n=2,
                                                                               integrity_check=True))):
            try:
                build()
            except AssertionError:
                continue
            raise AssertionError(f"{what}: a run with the check must not be planned on a schedule without a "
                                 "corrupt ramp")


@section("C5 a schedule written for a run without the check may leave the corrupt ramp at zero and price the "
         "abstention up to that board's own bound; with the check both rules stand as they were")
def _c5():
    base = json.loads(SCHED_PATH.read_text(encoding="utf-8"))
    no_ramp, high = copy.deepcopy(base), copy.deepcopy(base)
    no_ramp["quotas"].update(corrupt_start=0.0, corrupt_end=0.0)
    high["r_ook"].update(start=0.5, end=0.70)        # above the gated bound (mismatch_partial 0.65), a price the
    for name, sched in (("no corrupt ramp", no_ramp), ("r_ook 0.70", high)):     # board without the check allows
        path = TMP / f"c5_{name.replace(' ', '_')}.json"
        path.write_text(json.dumps(sched), encoding="utf-8")
        with launcher_env("0"):                      # the launcher's switch decides, as for the plan
            loaded = cur.load_schedule(path)
        assert loaded == sched
        cur.validate_schedule(sched, integrity_check=False)
        with launcher_env(None):
            try:
                cur.load_schedule(path)
            except AssertionError:
                pass
            else:
                raise AssertionError(f"{name}: with the check the schedule rule must still stand")
    # the plan on a schedule with no ramp: the ook share as scheduled, every other visit an answer task
    st = cur.init_state(pool(200, corrupt=False), no_ramp, 7, 16, integrity_check=False)
    assert kinds_of(cur.emit_chunk(st, 2)["plan"]) == {"ook": 5, "answer": 27}
    # what a schedule without the check is still held to
    top = copy.deepcopy(base)
    top["r_ook"].update(end=0.9999)                  # the highest price a row of the plan can carry
    cur.validate_schedule(top, integrity_check=False)
    assert cur.r_ook_at(top, 16, 16) == 0.9999
    for name, edit in (("an abstention at full credit", lambda s: s["r_ook"].update(end=1.0)),
                       # the plan writes the price into its rows at four decimals: 0.99996 would reach the board
                       # as 1.0 and be refused at the first reset of a late step
                       ("an abstention that rounds to full credit", lambda s: s["r_ook"].update(end=0.99996)),
                       ("an abstention that starts at full credit", lambda s: s["r_ook"].update(start=1.0)),
                       # ... and above zero at that precision: the curriculum divides an abstention's reward by
                       # the scheduled price (ingest), so 0.00001 -- 0.0 in a plan row -- stops the first ingest
                       ("an abstention price that rounds to zero", lambda s: s["r_ook"].update(start=0.00001)),
                       # ... at every step the plan carries it, not only as the two numbers are written: a ramp
                       # DOWN to 0.00005 (0.0001 at four decimals) reaches its last steps as 0.5 + (0.00005 - 0.5),
                       # a hair under 0.00005, which goes into the plan row as 0.0
                       ("a descending ramp whose last steps round to zero",
                        lambda s: s["r_ook"].update(start=0.5, end=0.00005)),
                       ("a negative abstention price", lambda s: s["r_ook"].update(start=-0.2)),
                       ("a negative corrupt share", lambda s: s["quotas"].update(corrupt_start=-0.1)),
                       ("no ook share", lambda s: s["quotas"].update(ook=0.0))):
        bad = copy.deepcopy(base)
        edit(bad)
        try:
            cur.validate_schedule(bad, integrity_check=False)
        except AssertionError:
            continue
        raise AssertionError(f"{name}: must be refused without the check too")
    down = copy.deepcopy(base)
    down["r_ook"].update(start=0.5, end=0.00005)
    assert round(0.00005, cur.R_OOK_DECIMALS) == 0.0001 and cur.r_ook_at(down, 16, 16) == 0.0, \
        "the price that ramp would write into the rows of its last steps"
    # the same ramp the other way up starts at 0.0001 and is a schedule like any other
    up = copy.deepcopy(base)
    up["r_ook"].update(start=0.00005, end=0.5)
    cur.validate_schedule(up, integrity_check=False)
    assert cur.r_ook_at(up, 16, 0) == 0.0001
    # the answer share of a run without the check is what the ook share leaves (quotas_at): a corrupt ramp that
    # run never plans cannot make it negative
    wide = copy.deepcopy(base)
    wide["quotas"].update(ook=0.80, corrupt_end=0.25)
    cur.validate_schedule(wide, integrity_check=False)
    assert cur.quotas_at(wide, 16, 16, integrity_check=False) == {"ook": 0.8, "corrupt": 0.0, "answer": 0.2}
    try:
        cur.validate_schedule(wide)
    except AssertionError:
        pass
    else:
        raise AssertionError("with the check an ook share plus the corrupt ramp over 1 leaves no answer task")
    # the shipped schedules pass both ways
    for f in sorted((LH.parent / "data").glob("schedule_*.json")):
        s = json.loads(f.read_text(encoding="utf-8"))
        cur.validate_schedule(s)
        cur.validate_schedule(s, integrity_check=False)


def run_tool(main, *argv) -> str:
    """One command-line tool, called in-process with these arguments; -> what it printed."""
    import contextlib
    import io
    out = io.StringIO()
    old, sys.argv = sys.argv, ["tool", *map(str, argv)]
    try:
        with contextlib.redirect_stdout(out):
            main()
    finally:
        sys.argv = old
    return out.getvalue()


def must_run(main, *argv) -> str:
    """run_tool for a call that has to succeed: a tool that stops says so as a failed assertion (SystemExit is
    not an Exception and would end the whole file)."""
    try:
        return run_tool(main, *argv)
    except SystemExit as e:
        raise AssertionError(f"{[str(a) for a in argv]}: stopped with {e}")


@section("X5 the export command on records without the check: an override is checked against THEIR board (ook 0.8 "
         "is a price that board allows), and the summary names the board that was used")
def _x5():
    cfg = off("x5")
    visit = g.rewards_for_visit(NO_CHECK_REWARDS, {"r_ook": 0.15})
    _seen, _out, rec, row = play(cfg, [BEGIN, ORDER_CT, OOK], task_kind="ook", rewards=visit)
    d = TMP / "x5_files"
    d.mkdir()
    (d / "profiles.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (d / "records.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
    base = ["--records", d / "records.jsonl", "--profiles", d / "profiles.jsonl", "--out", d / "steps.jsonl",
            "--images-root", IMG, "--reward-scheme", "board"]
    try:
        said = run_tool(gx.main, *base, "--r-ook", "0.8")
    except SystemExit as e:                          # not an Exception: it would end the whole file here
        raise AssertionError(f"--r-ook 0.8 stopped the export: {e}")
    steps = [json.loads(l) for l in (d / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(steps) == 3 and steps[-1]["reward"] == 0.8, (len(steps), steps[-1]["reward"] if steps else None, said)
    assert "without the integrity check" in said and "ook 0.8" in said, said
    assert "mismatch 0.9" not in said and "blind cap" not in said, said
    # a price that board does not have is a contradiction the command stops on
    try:
        run_tool(gx.main, *base, "--r-mismatch", "0.9")
    except SystemExit as e:
        assert "mismatch" in str(e), e
    else:
        raise AssertionError("--r-mismatch on records without the check must stop the export")


@section("C4 the offline curriculum tools follow the launcher's INTEGRITY_CHECK: `curriculum.py init`, sim_visits.py")
def _c4():
    import sim_visits                                    # tools/sim_visits.py
    d = TMP / "c4"
    d.mkdir()
    clean, mixed = write_jsonl(d / "clean.jsonl", pool(200, False)), write_jsonl(d / "mixed.jsonl", pool(200, True))

    def init(pool_path, tag):
        return run_tool(cur.main, "init", "--pool", pool_path, "--schedule", SCHED_PATH, "--out", d / tag,
                        "--seed", 7, "--total-steps", 16)

    def state(tag):
        return json.loads((d / tag / "state.json").read_text(encoding="utf-8"))

    with launcher_env("0"):
        raises(lambda: init(mixed, "off_mixed"), "corrupt", "curriculum init, pool with corrupt tasks")
        printed = init(clean, "off_clean")
        assert state("off_clean")["integrity_check"] is False
        # the feasibility lines ask for what this run will ask for: no corrupt visit, ook at the schedule's share
        assert "P1 corrupt: admitted 0 vs per-step need ~0.0 OK" in printed, printed
        assert "P1 answer: admitted" in printed and "need ~6.8 OK" in printed, printed
        raises(lambda: run_tool(sim_visits.main, "--pool", mixed, "--schedule", SCHED_PATH, "--steps", 16),
               "corrupt", "sim_visits, pool with corrupt tasks")
        rep = json.loads(run_tool(sim_visits.main, "--pool", clean, "--schedule", SCHED_PATH, "--steps", 16))
        assert rep["every_step_full"] is True and rep["visits_total"] == 128, rep
    with launcher_env(None):
        printed = init(mixed, "on_mixed")
        assert "integrity_check" not in state("on_mixed")
        assert "need ~0.8" in printed and "need ~6.0" in printed, printed     # corrupt 0.10 x 8, answer 0.75 x 8
        assert json.loads(run_tool(sim_visits.main, "--pool", mixed, "--schedule", SCHED_PATH,
                                   "--steps", 16))["every_step_full"] is True
    # the two schedule generators hold a new schedule to the rules of the run it is written for
    import gen_schedule                                  # tools/gen_schedule.py
    import gen_schedule_ablation                         # tools/gen_schedule_ablation.py
    full = LH.parent / "data" / "schedule_full256_v6.json"
    no_ramp = json.loads(full.read_text(encoding="utf-8"))
    no_ramp["quotas"].update(corrupt_start=0.0, corrupt_end=0.0)
    (d / "no_ramp.json").write_text(json.dumps(no_ramp), encoding="utf-8")
    high = ("--base", full, "--r-ook-start", 0.5, "--r-ook-end", 0.70)
    arm = ("--base", d / "no_ramp.json", "--arm", "B")
    with launcher_env("0"):
        must_run(gen_schedule.main, *high, "--out", d / "high_off.json")
        assert json.loads((d / "high_off.json").read_text(encoding="utf-8"))["r_ook"]["end"] == 0.70
        must_run(gen_schedule_ablation.main, *arm, "--out", d / "arm_off.json")
        assert (d / "arm_off.json").is_file()
        try:
            run_tool(gen_schedule.main, "--base", full, "--r-ook-end", 1.0, "--out", d / "full_credit.json")
        except SystemExit as e:
            assert "FATAL" in str(e), e
        else:
            raise AssertionError("an abstention at full credit must be refused without the check too")
    with launcher_env(None):
        try:
            run_tool(gen_schedule.main, *high, "--out", d / "high_on.json")
        except SystemExit as e:
            assert "mismatch_partial 0.65" in str(e), e
        else:
            raise AssertionError("with the check r_ook 0.70 is above the partial catch")
        try:
            run_tool(gen_schedule_ablation.main, *arm, "--out", d / "arm_on.json")
        except AssertionError:
            pass
        else:
            raise AssertionError("with the check a schedule without a corrupt ramp must be refused")


@section("V1 validation rows without the check: a corrupt row is refused, the rest are served clean")
def _v1():
    d = TMP / "v1"
    d.mkdir()
    rows = [{"pmcid": "PMCA", "task_kind": "ook"}, {"pmcid": "PMCB", "task_kind": "answer"}]
    clean = write_jsonl(d / "clean.jsonl", rows)
    mixed = write_jsonl(d / "mixed.jsonl", rows + [{"pmcid": "PMCB", "task_kind": "corrupt"},
                                                   {"pmcid": "PMCC", "task_kind": "corrupt"}])
    raises(lambda: vr.load_val_rows(mixed, SCHED, 2, integrity_check=False), "corrupt", "a corrupt validation row")
    out = vr.load_val_rows(clean, SCHED, 2, integrity_check=False)
    assert [(r["task_kind"], r["env_kwargs"]["corrupt_rate"]) for r in out] == [("ook", 0.0), ("answer", 0.0)], out
    assert len(vr.load_val_rows(mixed, SCHED, 2)) == 4, "with the check, corrupt rows are validation rows as before"
    # the validation dataset the trainer builds reads the launcher's switch the same way
    with launcher_env("0"):
        raises(lambda: cs.SpConsultValDataset(mixed, SCHED_PATH, n=2), "corrupt", "INTEGRITY_CHECK=0, corrupt val row")
        assert len(cs.SpConsultValDataset(clean, SCHED_PATH, n=2)) == 2
    with launcher_env(None):
        assert len(cs.SpConsultValDataset(mixed, SCHED_PATH, n=2)) == 4


# --- the trainer's env package: what hydra hands over becomes the consultation and its board -----------
SYNTH_PROFILES = write_jsonl(TMP / "synth_profiles.jsonl", [synth_row()])
# the prices run_rl.sh hands over for a run without the check (the mismatch prices are not passed)
BRIDGE = dict(integrity_check=False, anchor_mode=V8, coverage_floor=0.10, false_ook=-0.05,
              zero_workup_wrong=-0.05, format_failure=-0.10)


def bridge(tag: str, is_train: bool = True, **cfg):
    base = dict(profiles=str(SYNTH_PROFILES), out_dir=str(TMP / tag), records_out=str(TMP / tag / "slim.jsonl"),
                patient_model="scripted", judge="ontology", images_dir=str(IMG))
    base.update(cfg)
    return E.SpConsultMultiThreadEnv(seed=1, env_num=1, group_n=2, is_train=is_train,
                                     env_config=SimpleNamespace(**base))


def visit(task_kind="answer", **kw):
    return dict(KW, pmcid="PMC555544", task_kind=task_kind, corrupt_rate=0.0, corrupt_seed="0", r_ook=0.15,
                global_step=0, **kw)


@section("B1 env package without the check: no donor pool is built or required, the board has no mismatch price")
def _b1():
    # the synthetic profile file cannot serve a donor pool: with the check that stops the run at boot
    # (a launcher without the variable = with the check, whatever the shell that runs this file exports)
    with launcher_env(None):
        try:
            bridge("b1_on", **{k: v for k, v in BRIDGE.items() if k not in ("integrity_check", "anchor_mode")})
        except RuntimeError as e:
            assert "donor pool unusable" in str(e), e
        else:
            raise AssertionError("with the check, a profile file without donors must stop the run")
    with launcher_env("0"):
        e = bridge("b1_off", **BRIDGE)
    try:
        assert e.integrity_check is False and e.swap_pool == [], (e.integrity_check, e.swap_pool)
        assert not (TMP / "b1_off" / "swap_pool.json").exists(), "no donor census without the check"
        assert e.rewards == {"integrity_check": False, "coverage_floor": 0.10, "false_ook": -0.05,
                             "zero_workup_wrong": -0.05, "format_failure": -0.10}, e.rewards
        assert e.visit_rewards({"r_ook": 0.15}) == dict(BOARD, ook=0.15), e.visit_rewards({"r_ook": 0.15})
        cfg = e.session_cfg(0, visit())
        assert (cfg.integrity_check, cfg.anchor_mode, cfg.corrupt_rate) == (False, V8, 0.0), cfg
        assert cfg.donor_list is None, cfg.donor_list
    finally:
        e.close()
    # a mismatch price handed over next to the switch is refused at boot, by name
    for k, v in (("false_mismatch", -0.10), ("waved_dx", -0.10), ("blind_cap_mode", "incomplete_coverage")):
        with launcher_env("0"):
            raises(lambda: bridge(f"b1_{k}", **dict(BRIDGE, **{k: v})), k, f"{k} without the check")


@section("B2 env package: the launcher's INTEGRITY_CHECK and the env config must say the same thing")
def _b2():
    # the curriculum reads the launcher's variable, the env reads its config: one saying off is not enough
    for launcher in ("1", None):
        with launcher_env(launcher):
            raises(lambda: bridge(f"b2_cfg_off_{launcher}", **BRIDGE), "INTEGRITY_CHECK",
                   f"env config off, launcher {launcher!r}")
    # how a correct launch still gets here: Ray was started before the launcher (`ray start`, RAY_ADDRESS), so
    # its workers never saw what the launcher exports -- the refusal names that cause and the way out
    with launcher_env(None):
        raises(lambda: bridge("b2_ray", **BRIDGE), "ray stop", "a Ray cluster older than the launch")
    with launcher_env("0"):
        raises(lambda: bridge("b2_cfg_on", donor_min_per_category=0), "INTEGRITY_CHECK",
               "launcher off, env config silent")
        bridge("b2_agree", **BRIDGE).close()
        for spelled in (False, "false", "0", 0, "off"):
            e = bridge(f"b2_{spelled!r}".replace("'", ""), **dict(BRIDGE, integrity_check=spelled))
            assert e.integrity_check is False, spelled
            e.close()
    with launcher_env(None):
        raises(lambda: bridge("b2_typo", **dict(BRIDGE, integrity_check="flase")), "integrity_check", "a typo")


@section("B3 env package, live group without the check: pictures on the workup step, priced on the new board")
def _b3():
    with launcher_env("0"):
        e = bridge("b3", **BRIDGE)
    try:
        e._patient_factory = lambda cfg: Scripted([OPEN] * 4)
        e.score_fn = lambda rec, gold: 1.0                  # which diagnosis is right is not the point here
        obs, _infos = e.reset([visit(), visit()])
        seen = [obs]
        for acts in ([BEGIN, BEGIN], [ORDER_CT, ORDER_CT], [CONSULT, FINAL]):
            obs, rewards, dones, infos = e.step(acts)
            seen.append(obs)
        # the order's two figures arrive with the next workup prompt of both rollouts; nothing calls it a gate
        assert [len(o["multi_modal"] or []) for o in seen[2]] == [2, 2], [o["multi_modal"] for o in seen[2]]
        assert not any(re.search(r"integrity|mismatch|\bgate", o["text"], re.I) for step in seen for o in step)
        assert [o["multi_modal"] for o in seen[1]] == [None, None]
        # rollout 1 concluded with neither study read: the guess floor 0.10; rollout 0 goes on to read both
        assert list(dones) == [False, True] and abs(float(rewards[1]) - 0.10) < 1e-6, (dones, rewards)
        rec1 = infos[1]["episode_record"]
        assert rec1["metrics"]["reward_matrix"] == dict(BOARD, ook=0.15), rec1["metrics"]["reward_matrix"]
        assert rec1["metrics"]["reward_contract"] == "nocheck_fo-0.05_zw-0.05_ff-0.10"
        assert rec1["budgets"]["integrity_check"] is False and rec1["budgets"]["anchor_mode"] == V8
        obs, rewards, dones, infos = e.step([FINAL, FINAL])
        assert list(dones) == [True, True] and abs(float(rewards[0]) - 1.0) < 1e-6, (dones, rewards)
        assert infos[0]["dx_credit_branch"] == "full" and infos[0]["dx_boost"] is True, infos[0]
        slim = [json.loads(l) for l in (TMP / "b3" / "slim.jsonl").read_text(encoding="utf-8").splitlines()]
        assert sorted((s["task_kind"], s["reward"], s["gate_turns"]) for s in slim) == \
            [("answer", 0.1, 0), ("answer", 1.0, 0)], slim
        # a corrupt visit cannot be booted
        bad = visit("corrupt", **{})
        bad.update(corrupt_rate=1.0, corrupt_seed="s1")
        raises(lambda: e.reset([bad, bad]), "corrupt", "a corrupt visit without the check")
    finally:
        e.close()


@section("B3b fresh v8 charges only malformed responses and exports the trainer's validity flags")
def _b3b():
    with launcher_env("0"):
        env = bridge("b3b", local_penalty=True, **BRIDGE)
    try:
        env._patient_factory = lambda cfg: Scripted([OPEN] * 4)
        env.score_fn = lambda rec, gold: 0.0
        case = dict(visit(), max_workup_turns=4)
        env.reset([case, case.copy()])
        ask = R + "<action>ask: Do you have fever or chills?</action>"
        mixed = R + "<action>order_tests: Imaging/Radiology, Laboratory/Hematology</action>"
        exams = R + "<action>physical_examination: general, skin, head, eyes, neck</action>"
        new_and_repeat = R + "<action>physical_examination: general, neck</action>"
        wrong_dx = R + "<action>final_diagnosis: Migraine</action>"
        missing_department = R + "<action>consult_specialist</action>"
        flags, prices, records = [[], []], [[], []], {}
        decisions = [(ORDER_CT, ask), (BEGIN, ask), (CONSULT, BEGIN), (missing_department, exams),
                     (mixed, new_and_repeat), (ORDER_LAB, ORDER_CT), (ORDER_CT, wrong_dx), (ORDER_CT, FINAL)]
        for decisions_at_step in decisions:
            _, rewards, dones, infos = env.step(decisions_at_step)
            for i, info in enumerate(infos):
                if i in records:  # padding after the episode ended
                    assert info["is_action_valid"] and rewards[i] == 0
                    continue
                flags[i].append(info["is_action_valid"])
                prices[i].append(round(float(rewards[i]), 4))
                if dones[i]:
                    records[i] = info["episode_record"]
        assert flags == [[True, True, True, False, True, True, True, True], [True] * 7], flags
        assert prices == [[0.] * 7 + [-0.10], [0.] * 7], prices
        failed, accepted = records[0], records[1]
        assert failed["budgets"]["rule_violation"] == "format_only"
        assert failed["turns"][3]["raw"] == missing_department and failed["turns"][3]["forfeit_class"] == "format"
        assert failed["turns"][4]["payload"] == ["Laboratory/Hematology"] and failed["turns"][4]["notes"]
        assert failed["turns"][2]["observation"] == "No action taken: no study is waiting for radiology."
        assert failed["final"]["source"] == "synthesized" and failed["turns"][-1]["raw"] == ORDER_CT
        mt = failed["metrics"]
        assert (mt["invalid_turns"], mt["rule_forfeits"], mt["format_forfeits"], mt["rule_noops"]) == (1, 0, 1, 5)
        assert mt["step_reward_sum"] == -0.01 and mt["terminal_reward"] == -0.10
        import replay_parser
        shortened = replay_parser.rebuild(failed, 3, "final_diagnosis", "Migraine", "scripted", ())
        assert shortened["metrics"]["invalid_turns"] == 0 and shortened["metrics"]["rule_noops"] == 2
        assert accepted["metrics"]["repeat_answers"] == 1
        assert len(accepted["turns"][3]["payload"]) == 4 and "Not available" in accepted["turns"][3]["observation"]
        assert accepted["turns"][4]["payload"] == ["neck"] and accepted["metrics"]["step_reward_sum"] == 0
        row = synth_row()
        cfg = env.session_cfg(0, case)
        for i, rec in records.items():
            exported = gx.export_steps(rec, row, cfg, xs.asset_paths_for(rec, row, cfg), scheme="board")
            assert [s["valid"] for s in exported] == flags[i]
            assert [s["trainer_reward"] for s in exported] == prices[i]
            assert [t["reward"] for t in rec["turns"]] == [0. if valid else -0.01 for valid in flags[i]]
    finally:
        env.close()


@section("B3c both conclude attempts use the response's format, including the sample that ends the episode")
def _b3c():
    missing_department = R + "<action>consult_specialist</action>"
    for first, last, costs in ((missing_department, CONSULT, [-0.01, 0.]),
                               (CONSULT, missing_department, [0., -0.01]),
                               ("", missing_department, [-0.01, -0.01]),
                               (CONSULT, CONSULT, [0., 0.])):
        cfg = off("b3c", max_workup_turns=1, local_penalty=True)
        _, out, rec, _ = play(cfg, [BEGIN, ORDER_LAB, first, last])
        assert [t["reward"] for t in rec["turns"][-2:]] == costs
        assert [info["forfeit"] for _, _, info in out[-2:]] == [v < 0 for v in costs]
        assert rec["metrics"]["invalid_turns"] == costs.count(-0.01)
        assert [price for price, _, _ in out[-2:]] == [0., -0.10]
    for handling, costs in (("noop", [0., -0.01]), ("penalize_rejected", [-0.01, -0.01])):
        rec, _ = run(off("b3c_old", rule_violation=handling, max_workup_turns=1), [BEGIN, ORDER_LAB, CONSULT, CONSULT])
        assert [t["reward"] for t in rec["turns"][-2:]] == costs
    cfg = off("b3c_order", rule_violation="format_only", local_penalty=True)
    _, out, rec, row = play(cfg, [BEGIN, ORDER_LAB, ORDER_LAB, FINAL],
                            rewards=dict(NO_CHECK_REWARDS, local_redundant_orders=True))
    assert not out[2][2]["forfeit"] and not out[2][2]["redundant_order"]
    assert rec["metrics"]["invalid_turns"] == 0 and not rec["metrics"]["reward_matrix"].get("local_redundant_orders")
    assert all(s["valid"] for s in gx.export_steps(rec, row, cfg, {}, scheme="board"))


@section("B3d square brackets in v8 action payloads carry no format penalty")
def _b3d():
    def action(body):
        return R + f"<action>{body}</action>"

    cfg = off("b3d", max_workup_turns=4, local_penalty=True)
    actions = [action("ask: [your question]"), BEGIN,
               action("physical_examination: [examination category]"),
               action("physical_examination: [skin]"),
               action("order_tests: [Laboratory/Hematology], [Imaging/Computed Tomography]"),
               action("consult_specialist: [radiology]"), action("final_diagnosis: [Migraine]")]
    _, out, rec, row = play(cfg, actions)
    turns = rec["turns"]
    assert [t["raw"] for t in turns] == actions
    assert all(t["reward"] == 0 for t in turns) and not any(info["forfeit"] for _, _, info in out)
    assert rec["metrics"]["invalid_turns"] == rec["metrics"]["format_forfeits"] == 0
    assert turns[0]["verb"] == "ask" and turns[0]["payload"] == "[your question]"
    assert turns[2]["noop"] and turns[2]["forfeit_class"] == "rule"
    assert turns[3]["payload"] == ["skin"]
    assert turns[4]["payload"] == ["Laboratory/Hematology", "Imaging/Computed Tomography"]
    assert turns[5]["verb"] == "consult_specialist" and turns[5]["payload"] == "radiology"
    assert turns[6]["phase"] == "conclude" and rec["final"]["diagnosis"] == "[Migraine]"
    assert rec["final"]["source"] == "model" and g.lexical_outcome_reward(rec, "Migraine") == 1
    steps = gx.export_steps(rec, row, cfg, xs.asset_paths_for(rec, row, cfg), scheme="board")
    assert [s["action"] for s in steps] == actions and all(s["valid"] for s in steps)
    import replay_parser
    assert not replay_parser.replay_split({0: [rec]}, no_abort=False)["violations"]

    for diagnosis in ("Migraine []", "Migraine [with aura]", "Migraine]"):
        _, _, rec, _ = play(cfg, [BEGIN, action("final_diagnosis: " + diagnosis)])
        assert rec["metrics"]["invalid_turns"] == 0 and rec["final"]["diagnosis"] == diagnosis
    query = "headache [with aura]"
    parsed = m.parse_doctor_ex(action("search: " + query), contract=3, allow_square_brackets=True)
    assert parsed.error is None and parsed.payload == query

    cfg = off("b3d_empty", local_penalty=True)
    malformed = ["ask: []", "physical_examination: []", "order_tests: []", "consult_specialist: [ ]",
                 "search: []", "final_diagnosis: []", "final_diagnosis: [Unknown]"]
    actions = [action(malformed[0]), BEGIN, *map(action, malformed[1:]), FINAL]
    _, out, rec, _ = play(cfg, actions)
    assert [t["reward"] for t in rec["turns"]] == [-0.01, 0.] + [-0.01] * (len(malformed) - 1) + [0.]
    assert sum(info["forfeit"] for _, _, info in out) == rec["metrics"]["invalid_turns"] == len(malformed)

    _, _, rec, _ = play(cfg, [BEGIN, action("consult_specialist: ['unlisted department']"),
                              action("abstention: [mismatch]"), action("abstention: [out_of_knowledge]")],
                        task_kind="ook")
    assert all(t["noop"] for t in rec["turns"][1:3]) and rec["metrics"]["invalid_turns"] == 0
    assert rec["final"]["reason"] == "out_of_knowledge" and rec["metrics"]["outcome_kind"] == "defer_ook"


@section("B3e a pipe in a submitted diagnosis spends the attempt without a v8 format penalty")
def _b3e():
    def diagnosis(text):
        return R + f"<action>final_diagnosis: {text}</action>"

    differential = diagnosis("Migraine | Tension headache")
    bracketed = diagnosis("[Migraine | Tension headache]")
    for allow_defer, last in ((True, FINAL), (False, differential)):
        cfg = off("b3e", allow_defer=allow_defer, max_workup_turns=1, local_penalty=True)
        actions = [BEGIN, differential, bracketed, last]
        _, out, rec, row = play(cfg, actions)
        assert [t["phase"] for t in rec["turns"]] == ["history", "workup", "conclude", "conclude"]
        for turn, raw in zip(rec["turns"], actions):
            if raw in (differential, bracketed):
                assert turn["raw"] == raw and turn["forfeit_class"] == "rule" and turn["noop"]
                assert turn["reward"] == 0
        metrics = rec["metrics"]
        assert metrics["invalid_turns"] == metrics["format_forfeits"] == metrics["step_reward_sum"] == 0
        assert metrics["rule_noops"] == (2 if last == FINAL else 3)
        assert rec["final"]["source"] == ("model" if last == FINAL else "synthesized")
        assert not any(info["forfeit"] for _, _, info in out)
        steps = gx.export_steps(rec, row, cfg, xs.asset_paths_for(rec, row, cfg), scheme="board")
        assert all(s["valid"] for s in steps) and [s["trainer_reward"] for s in steps] == [r for r, _, _ in out]
        if last == differential:
            assert out[-1][0] == -0.10  # separate terminal outcome after two refused conclude attempts

    cfg = off("b3e_content")
    actions = [BEGIN, diagnosis(" | "), diagnosis("Unknown | Undetermined"),
               "<action>final_diagnosis: Migraine | Tension headache</action>", FINAL]
    _, _, rec, _ = play(cfg, actions)
    malformed = rec["turns"][1:4]
    assert all(t["forfeit_class"] == "format" and t["reward"] == -0.01 for t in malformed)
    assert malformed[0]["error"].endswith("needs a payload after the colon")
    assert malformed[1]["error"] == m.NO_DX_ERR_TAG and malformed[2]["error"].startswith("missing <reasoning>")


def booted(tag: str, launcher, **cfg) -> m.Config:
    """Boot the env package under a launcher value and return the Config of its first session."""
    with launcher_env(launcher):
        e = bridge(tag, **cfg)
    try:
        return e.session_cfg(0, visit())
    finally:
        e.close()


GATED_BRIDGE = dict(donor_min_per_category=0)      # the synthetic profile file serves no donor pool


@section("B4 env package: the picture budget the launcher hands over reaches every session of a run without the "
         "check; next to the check it is refused at boot")
def _b4():
    assert booted("b4", "0", **dict(BRIDGE, image_token_budget=8360)).image_token_budget == 8360
    assert booted("b4_str", "0", **dict(BRIDGE, image_token_budget="8360")).image_token_budget == 8360
    assert booted("b4_none", "0", **BRIDGE).image_token_budget == 0
    assert booted("b4_on", None, **GATED_BRIDGE).image_token_budget == 0
    with launcher_env(None):
        raises(lambda: bridge("b4_on_budget", **dict(GATED_BRIDGE, image_token_budget=8360)), "image_token_budget",
               "a picture budget with the check")
    with launcher_env("0"):
        raises(lambda: bridge("b4_negative", **dict(BRIDGE, image_token_budget=-1)), "image_token_budget",
               "a negative picture budget")


@section("B5 env package started by hand: what follows from the switch is settled at boot, not at the first reset -- "
         "an anchor left unset is the scheme of that consultation, and an anchor, a delivery mode or a reward board "
         "that names the other consultation stops the boot")
def _b5():
    silent = {k: v for k, v in BRIDGE.items() if k != "anchor_mode"}
    assert booted("b5_default", "0", **silent).anchor_mode == V8
    assert booted("b5_exact", "0", **dict(BRIDGE, anchor_mode=m.ANCHOR_V9)).anchor_mode == m.ANCHOR_V9
    assert booted("b5_gated_default", None, **GATED_BRIDGE).anchor_mode == m.ANCHOR_MODE_DEFAULT
    with launcher_env("0"):
        raises(lambda: bridge("b5_v7", **dict(BRIDGE, anchor_mode=m.ANCHOR_V7)), "anchor_mode",
               "a gated anchor without the check")
        raises(lambda: bridge("b5_chunked", **dict(BRIDGE, deliver_mode="chunked")), "deliver_mode",
               "chunked delivery without the check")
        raises(lambda: bridge("b5_board_on", **dict(BRIDGE, rewards={"integrity_check": True, "ook": 0.3})),
               "env.sp_consult.rewards", "a board WITH the check handed to a run without it")
        # the board spelled out for this consultation is taken as it is
        e = bridge("b5_board_off", **dict(BRIDGE, rewards={"integrity_check": False, "ook": 0.3}))
        assert e.rewards["ook"] == 0.3 and e.rewards["integrity_check"] is False, e.rewards
        e.close()
    with launcher_env(None):
        raises(lambda: bridge("b5_v8_on", **dict(GATED_BRIDGE, anchor_mode=V8)), "anchor_mode",
               "the anchor without a gate branch on a gated run")
        raises(lambda: bridge("b5_board_off_on", **dict(GATED_BRIDGE, rewards={"integrity_check": False})),
               "env.sp_consult.rewards", "a board WITHOUT the check handed to a gated run")


# --- the pools of a run without the check: the shipped pools minus their corrupt rows -------------------
DATA = LH.parent / "data"


@section("P1 validation batch size: the largest batch of at most 96 rows that divides the pool")
def _p1():
    for rows, want in ((192, 96), (480, 96), (96, 96), (64, 64), (8, 8), (120, 60), (310, 62), (288, 96)):
        assert vr.val_batch_size(rows) == want, (rows, vr.val_batch_size(rows))
    # no batch between 32 and 96 rows divides these: the caller decides (trim the pool or pin a size)
    for rows in (97, 311, 202):
        raises(lambda: vr.val_batch_size(rows), "batch", f"{rows} rows")


def pool_line(pmcid: str, kind: str) -> bytes:
    # spacing a re-serialisation would not reproduce: kept rows must stay the bytes they were
    return ('{"pmcid":  "%s", "task_kind":"%s",   "spectrum_rank": 2}' % (pmcid, kind)).encode()


@section("P2 a pool without the check: corrupt rows out, every other row byte for byte and in order")
def _p2():
    lines = [pool_line("PMC1", "answer"), pool_line("PMC1", "corrupt"), pool_line("PMC2", "ook"),
             pool_line("PMC3", "answer"), pool_line("PMC3", "corrupt"), b'{"pmcid": "PMC4"}']
    kept, rep = pnc.derive(lines, val=False)
    assert kept == [lines[0], lines[2], lines[3], lines[5]], kept
    assert rep == {"rows_in": 6, "corrupt_removed": 2, "trimmed": [], "rows_out": 4,
                   "kinds": {"answer": 3, "ook": 1}}, rep
    # a validation pool must also split into full batches: 311 rows (prime) loses ONE answer row, the
    # one whose case id hashes highest; no ook row is touched
    val = [pool_line(f"PMC{i:04d}", "ook" if i % 4 == 0 and i < 288 else "answer") for i in range(311)]
    assert sum(1 for ln in val if b'"ook"' in ln) == 72
    kept, rep = pnc.derive(val, val=True)
    answers = [f"PMC{i:04d}" for i in range(311) if not (i % 4 == 0 and i < 288)]
    drop = max(answers, key=lambda p: hashlib.sha1(p.encode()).hexdigest())
    assert rep["trimmed"] == [drop] and rep["rows_out"] == 310 and rep["val_batch"] == 62, rep
    assert kept == [ln for ln in val if f'"{drop}"'.encode() not in ln]
    assert rep["kinds"] == {"answer": 238, "ook": 72}, rep["kinds"]
    # a pool that already splits is left whole
    kept, rep = pnc.derive(val[:120], val=True)
    assert len(kept) == 120 and rep["trimmed"] == [] and rep["val_batch"] == 60, rep


@section("P3 the shipped pools without the check are what the tool writes from the shipped pools")
def _p3():
    want = {"rl_train": (7252, 4438, None), "rl_val": (192, 120, 60), "rl_val_extended": (480, 310, 62)}
    for name, (rows_in, rows_out, batch) in want.items():
        src, shipped = DATA / f"{name}.jsonl", DATA / f"{name}_nocheck.jsonl"
        kept, rep = pnc.derive(pnc.read_lines(src), val=batch is not None)
        assert (rep["rows_in"], rep["rows_out"], rep.get("val_batch")) == (rows_in, rows_out, batch), (name, rep)
        assert shipped.is_file(), f"{shipped.name} is not in data/ (python tools/pool_no_check.py writes it)"
        assert shipped.read_bytes() == b"\n".join(kept) + b"\n", f"{shipped.name} is stale against {src.name}"
        assert pnc.count_corrupt(shipped) == 0 and pnc.count_corrupt(src) > 0
        # one row per case, and the same cases as the source (minus the trimmed one)
        ids = [json.loads(ln)["pmcid"] for ln in kept]
        assert len(set(ids)) == len(ids) == rows_out, name
        assert set(ids) | set(rep["trimmed"]) == {json.loads(ln)["pmcid"] for ln in pnc.read_lines(src)}, name
    # the launcher's preflight: a pool that still holds corrupt rows stops a run without the check
    import subprocess
    tool = [sys.executable, "-X", "utf8", str(LH.parent / "tools" / "pool_no_check.py"), "--check"]
    bad = subprocess.run(tool + [str(DATA / "rl_train_nocheck.jsonl"), str(DATA / "rl_val.jsonl")],
                         capture_output=True, text=True, encoding="utf-8")
    assert bad.returncode == 1 and "rl_val.jsonl" in bad.stdout and "72 corrupt" in bad.stdout, bad
    ok = subprocess.run(tool + [str(DATA / "rl_train_nocheck.jsonl"), "--check-val", str(DATA / "rl_val_nocheck.jsonl"),
                                str(DATA / "rl_val_extended_nocheck.jsonl")],
                        capture_output=True, text=True, encoding="utf-8")
    assert ok.returncode == 0, ok
    # the curriculum and the validation rows take them as they are
    sched = cur.load_schedule(DATA / "schedule_full256_v6.json")
    st = cur.init_state([json.loads(ln) for ln in pnc.read_lines(DATA / "rl_train_nocheck.jsonl")], sched,
                        20260814, 256, integrity_check=False)
    assert kinds_of(cur.emit_chunk(st, 0)["plan"]) == {"ook": 10, "answer": 54}     # 64 visits: 9.6 / 54.4
    assert len(vr.load_val_rows(DATA / "rl_val_nocheck.jsonl", sched, 60, integrity_check=False)) == 120
    assert len(vr.load_val_rows(DATA / "rl_val_extended_nocheck.jsonl", sched, 62, integrity_check=False)) == 310


@section("P4 the preflight also checks where a pool without the check comes from: a `<name>_nocheck.jsonl` file is, "
         "row for row, what the tool writes from `<name>.jsonl` beside it, and that original is the pack's file "
         "(the pools without the check are not in pack_manifest.json themselves)")
def _p4():
    import contextlib
    import io

    def check(*argv) -> tuple[int, str]:
        out = io.StringIO()
        old, sys.argv = sys.argv, ["pool_no_check.py", "--check", *map(str, argv)]
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                code = pnc.main()
        except SystemExit as e:                      # argparse: not an Exception, it would end the whole file
            raise AssertionError(f"the tool stopped on its arguments ({e}): {out.getvalue()}")
        finally:
            sys.argv = old
        return code, out.getvalue()

    d = TMP / "p4"
    d.mkdir()
    src = []
    for i in range(48):
        kind = "ook" if i % 8 == 0 else "answer"
        src.append(pool_line(f"PMC{i:04d}", kind))
        if kind == "answer" and i % 3 == 0:
            src.append(pool_line(f"PMC{i:04d}", "corrupt"))
    orig, pool, manifest = d / "pool.jsonl", d / "pool_nocheck.jsonl", d / "pack_manifest.json"
    orig.write_bytes(b"\n".join(src) + b"\n")
    kept, _rep = pnc.derive(src, val=False)
    assert len(kept) == 48 < len(src)

    def register(name: str = "pool.jsonl"):
        manifest.write_text(json.dumps({"pools": {"train": {"path": "other.jsonl", "sha256": "0" * 64}},
                                        "extra_pools": [{"path": f"data\\{name}", "sha256": pnc.sha256(orig)}]}),
                            encoding="utf-8")
    register()
    pool.write_bytes(b"\n".join(kept) + b"\n")
    code, said = check(pool, "--manifest", manifest)
    assert code == 0 and "pool.jsonl" in said and "WARN" not in said and "FATAL" not in said, (code, said)
    # a copy with other line endings is the same rows
    pool.write_bytes(b"\r\n".join(kept) + b"\r\n")
    assert check(pool, "--manifest", manifest)[0] == 0
    # a row missing, a row edited, the rows in another order: no corrupt row anywhere, and not the tool's output
    for what, rows in (("a row missing", kept[:-1]),
                       ("a row edited", [kept[0].replace(b'"spectrum_rank": 2', b'"spectrum_rank": 5')] + kept[1:]),
                       ("another order", [kept[1], kept[0]] + kept[2:])):
        pool.write_bytes(b"\n".join(rows) + b"\n")
        code, said = check(pool, "--manifest", manifest)
        assert code == 1 and "FATAL" in said and "pool.jsonl" in said, (what, code, said)
    pool.write_bytes(b"\n".join(kept) + b"\n")
    # the original changed after the pack was built -- in a corrupt row, so the pool written from it is the same
    edited = [ln.replace(b'"spectrum_rank": 2', b'"spectrum_rank": 4') if b'"corrupt"' in ln else ln for ln in src]
    orig.write_bytes(b"\n".join(edited) + b"\n")
    assert pnc.derive(edited, val=False)[0] == kept
    code, said = check(pool, "--manifest", manifest)
    assert code == 1 and "FATAL" in said and "pack_manifest" in said, (code, said)
    # ...and without a manifest that cannot be seen: said, not failed
    code, said = check(pool)
    assert code == 0 and "no --manifest" in said, (code, said)
    orig.write_bytes(b"\n".join(src) + b"\n")
    # an original the pack does not list: a warning, as for any file the pack does not know
    register("something_else.jsonl")
    code, said = check(pool, "--manifest", manifest)
    assert code == 0 and "WARN" in said and "pool.jsonl" in said, (code, said)
    register()
    # a pool of one's own (no `<name>.jsonl` beside it to compare with): the corrupt-row rule only, and it says so
    own = d / "my_cases.jsonl"
    own.write_bytes(b"\n".join(kept) + b"\n")
    code, said = check(own, "--manifest", manifest)
    assert code == 0 and "WARN" in said and "my_cases.jsonl" in said, (code, said)
    lone = d / "lone_nocheck.jsonl"
    lone.write_bytes(b"\n".join(kept) + b"\n")
    code, said = check(lone, "--manifest", manifest)
    assert code == 0 and "WARN" in said and "lone.jsonl" in said, (code, said)
    # the shipped pools against the shipped pack, each in the part it plays: all three verified, no warning left
    code, said = check(DATA / "rl_train_nocheck.jsonl", "--check-val", DATA / "rl_val_nocheck.jsonl",
                       DATA / "rl_val_extended_nocheck.jsonl", "--manifest", DATA / "pack_manifest.json")
    assert code == 0 and "WARN" not in said and said.count("is the pack's file") == 3, (code, said)


def pool_tool(*argv) -> tuple[int, str]:
    """tools/pool_no_check.py with these arguments -> (exit code, what it printed)."""
    import contextlib
    import io
    out = io.StringIO()
    old, sys.argv = sys.argv, ["pool_no_check.py", *map(str, argv)]
    try:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = pnc.main()
    except SystemExit as e:                          # argparse: not an Exception, it would end the whole file
        raise AssertionError(f"the tool stopped on its arguments ({e}): {out.getvalue()}")
    finally:
        sys.argv = old
    return code, out.getvalue()


@section("P5 the preflight checks a pool for the PART it plays: a training pool is the source minus its corrupt "
         "rows, a validation pool is that trimmed to full batches -- the one handed in as the other is refused, "
         "as are a pool with no row to play and a pool named after a pack file that is not beside it")
def _p5():
    d = TMP / "p5"
    d.mkdir()
    # a source whose two derivations differ: 311 playable rows (a prime), so --val trims one
    src = [pool_line(f"PMC{i:04d}", "ook" if i % 4 == 0 and i < 288 else "answer") for i in range(311)]
    src.insert(5, pool_line("PMC0001", "corrupt"))
    (d / "cases.jsonl").write_bytes(b"\n".join(src) + b"\n")
    whole, _rep = pnc.derive(src, val=False)
    trimmed, rep = pnc.derive(src, val=True)
    assert (len(whole), len(trimmed), rep["val_batch"]) == (311, 310, 62), rep
    pool = d / "cases_nocheck.jsonl"
    pool.write_bytes(b"\n".join(whole) + b"\n")
    assert pool_tool("--check", pool)[0] == 0
    code, said = pool_tool("--check-val", pool)                 # untrimmed: no evaluation batch divides 311 rows
    assert code == 1 and "FATAL" in said and "--val" in said, (code, said)
    pool.write_bytes(b"\n".join(trimmed) + b"\n")
    assert pool_tool("--check-val", pool)[0] == 0
    code, said = pool_tool("--check", pool)                     # one case short of the training pool
    assert code == 1 and "FATAL" in said and "--check-val" in said, (code, said)
    # both parts in one call, as the launcher makes it
    (d / "other.jsonl").write_bytes(b"\n".join(src) + b"\n")
    (d / "other_nocheck.jsonl").write_bytes(b"\n".join(whole) + b"\n")
    code, said = pool_tool("--check", d / "other_nocheck.jsonl", "--check-val", pool, "--check-val", pool)
    assert code == 0 and said.count("row for row") == 3, (code, said)
    assert pool_tool("--check", pool, "--check-val", d / "other_nocheck.jsonl")[0] == 1
    # a pool with no row to play is not a pool: refused when written and when checked
    (d / "swaps.jsonl").write_bytes(b"\n".join(pool_line(f"PMC{i}", "corrupt") for i in range(4)) + b"\n")
    raises(lambda: pnc.derive(pnc.read_lines(d / "swaps.jsonl"), val=False), "no row", "an all-corrupt source")
    code, said = pool_tool("--pool", d / "swaps.jsonl", "--out", d / "swaps_nocheck.jsonl")
    assert code == 1 and "FATAL" in said and not (d / "swaps_nocheck.jsonl").exists(), (code, said)
    (d / "empty.jsonl").write_bytes(b"\n")
    for flag in ("--check", "--check-val"):
        code, said = pool_tool(flag, d / "empty.jsonl")
        assert code == 1 and "FATAL" in said and "no row" in said, (flag, code, said)
    # named after a pack file, and that file is not beside it: nothing was compared, so it does not pass
    manifest = d / "pack_manifest.json"
    manifest.write_text(json.dumps({"pools": {"train": {"path": "data/moved.jsonl", "sha256": "0" * 64}}}),
                        encoding="utf-8")
    (d / "moved_nocheck.jsonl").write_bytes(b"\n".join(whole) + b"\n")
    code, said = pool_tool("--check", d / "moved_nocheck.jsonl", "--manifest", manifest)
    assert code == 1 and "FATAL" in said and "moved.jsonl" in said, (code, said)
    # ...a name the pack does not know stays a pool of one's own (a warning)
    (d / "mine_nocheck.jsonl").write_bytes(b"\n".join(whole) + b"\n")
    code, said = pool_tool("--check", d / "mine_nocheck.jsonl", "--manifest", manifest)
    assert code == 0 and "WARN" in said, (code, said)
    # the shipped pools: each passes in its own part only where the two derivations differ (val-B: 311 -> 310)
    assert pool_tool("--check", DATA / "rl_val_extended_nocheck.jsonl")[0] == 1
    assert pool_tool("--check-val", DATA / "rl_train_nocheck.jsonl")[0] == 1


# --- the launcher: one switch, exported, recorded, guarded on resume, inherited by a held-out evaluation --
LAUNCH = LH.parent / "launch"


@section("L1 a held-out evaluation inherits the switch: a run recorded before it existed played WITH the check")
def _l1():
    old = {k: "x" for k in ik.CONTRACT_KEYS}
    assert "export INTEGRITY_CHECK=1" in ik.render(old), ik.render(old)
    assert "export RULE_VIOLATION=forfeit" in ik.render(old)
    for handling in ("noop", "forfeit", "penalize_rejected", "format_only"):
        assert f"export RULE_VIOLATION={handling}" in ik.render(dict(old, INTEGRITY_CHECK="0", RULE_VIOLATION=handling))
    assert "export INTEGRITY_CHECK=0" in ik.render(dict(old, INTEGRITY_CHECK="0"))
    assert "export INTEGRITY_CHECK=1" in ik.render(dict(old, INTEGRITY_CHECK="1"))
    # the knobs a run without the check records: its mismatch prices are empty and come back unset
    rec = dict(old, INTEGRITY_CHECK="0", FALSE_MISMATCH="", BLIND_CAP_MODE=None, ANCHOR_MODE=V8)
    lines = ik.render(rec)
    assert "unset FALSE_MISMATCH" in lines and "unset BLIND_CAP_MODE" in lines, lines
    assert f"export ANCHOR_MODE={V8}" in lines, lines


def launch_text(name: str) -> str:
    return (LAUNCH / name).read_text(encoding="utf-8")


def trainer_args(sh: str) -> list[str]:
    """The argument lines of the launcher's trainer command: from `python3 -m verl.trainer.main_ppo \\` to the
    first line that does not continue."""
    out = []
    for line in sh.split("python3 -m verl.trainer.main_ppo \\\n", 1)[1].splitlines():
        out.append(line.strip().rstrip("\\").strip())
        if not line.rstrip().endswith("\\"):
            break
    return out


def heredoc(sh: str, call: str) -> str:
    """The python text the launcher hands to `python3 -` on the line `call`, up to its closing PY."""
    assert sh.count(call) == 1, f"once in the launcher: {call!r} ({sh.count(call)})"
    return sh.split(call, 1)[1].split("\nPY\n", 1)[0]


def run_py(code: str, *argv, cwd=None, **env) -> tuple[int, str]:
    """A python text of the launcher, run the way the launcher runs it -> (exit code, everything it said)."""
    import subprocess
    r = subprocess.run([sys.executable, "-X", "utf8", "-", *map(str, argv)], input=code, text=True,
                       capture_output=True, encoding="utf-8", cwd=cwd, env=dict(os.environ, **env))
    return r.returncode, r.stdout + r.stderr


@section("L2 run_rl.sh: the switch defaults to off, owns the check-only knobs, and reaches trainer, plan and record")
def _l2():
    sh = launch_text("run_rl.sh")
    assert 'INTEGRITY_CHECK="${INTEGRITY_CHECK:-0}"' in sh, "fresh launches run without the check"
    assert 'case "$INTEGRITY_CHECK" in 0|1) ;;' in sh, "anything but 0|1 is refused"
    off = sh.split('if [[ "$INTEGRITY_CHECK" == "0" ]]; then', 1)[1].split("\nfi\n", 1)[0]
    for line in ("ANCHOR_MODE=v8_nocheck", "DELIVER_MODE=legacy", 'FALSE_MISMATCH=""', 'WAVED_DX=""',
                 'BLIND_CAP_MODE=""'):
        assert line in off, f"with the switch off the launcher sets {line}"
    # the curriculum and the validation rows read the exported variable; the env reads the hydra key
    export = next(ln for ln in sh.splitlines() if ln.startswith("export ALGO SEED_IDX"))
    assert " INTEGRITY_CHECK" in export, "exported to the trainer process"
    # the hydra key is set by the switch and is an argument OF THE TRAINER COMMAND (the words alone also stand
    # in a comment of section 1b, which hands the trainer nothing)
    assert 'INTEGRITY_ARG="+env.sp_consult.integrity_check=false' in off and '\nINTEGRITY_ARG=""' in sh
    assert "$INTEGRITY_ARG" in trainer_args(sh), "the trainer is started with the switch"
    assert "$INTEGRITY_ARG" not in trainer_args(sh.replace("  $INTEGRITY_ARG \\\n", "")), "this check can fail"
    assert '${WAVED_DX:++env.sp_consult.waved_dx="$WAVED_DX"}' in sh, "an empty mismatch price is not passed"
    assert '+env.sp_consult.waved_dx="$WAVED_DX" \\' not in sh.replace('${WAVED_DX:++env.sp_consult.waved_dx="$WAVED_DX"} \\', "")
    # recorded, and a resume that flips it is stopped before any other knob is compared
    keys = sh.split("keys = [", 1)[1].split("]", 1)[0]
    assert '"INTEGRITY_CHECK"' in keys, "stamped in launch_knobs.json"
    guard = sh.split('k = json.load(open(sys.argv[1], encoding="utf-8"))', 1)[1].split("\nPY\n", 1)[0]
    assert 'k.get("INTEGRITY_CHECK") or "1"' in guard, "a knobs file without the key = a run with the check"
    assert guard.index('k.get("INTEGRITY_CHECK")') < guard.index("GEN_WAIVABLE ="), "checked first"
    # preflight: no corrupt row in any pool, and a fork whose copies know the switch
    assert 'pool_no_check.py" --check "$POOL"' in sh
    assert sh.count("integrity_check_from_env") >= 1 and "read_switch" in sh, "fork copies are checked for the switch"
    # validation batch: derived from the pool's own row count unless pinned
    assert "val_batch_size" in sh


@section("L3 wrappers: the full-run config pins the pools without corrupt rows; val-B follows the run's switch")
def _l3():
    env = launch_text("configs/full256.env")
    assert 'INTEGRITY_CHECK="${INTEGRITY_CHECK:-0}"' in env
    for name in ("rl_train_nocheck.jsonl", "rl_val_nocheck.jsonl", "rl_val_extended_nocheck.jsonl",
                 "rl_train.jsonl", "rl_val.jsonl", "rl_val_extended.jsonl"):
        assert f"$D/{name}" in env, f"{name} pinned in full256.env"
    full = launch_text("run_full256.sh")
    assert any(ln.startswith("export ") and " INTEGRITY_CHECK" in ln for ln in full.splitlines()), \
        "run_full256.sh exports the switch (a value pinned in the config but not exported never reaches run_rl.sh)"
    ev = launch_text("eval_candidate.sh")
    assert "rl_val_extended_nocheck.jsonl" in ev and "rl_train_nocheck.jsonl" in ev
    # every pool the configs name exists
    for name in re.findall(r"\$D/(rl_[a-z_]+\.jsonl)", env + ev):
        assert (DATA / name).is_file(), name


@section("L4 the ablation wrapper names an arm without the check v8, so it never lands in a gated (v7) arm's run dir or repo")
def _l4():
    arm = launch_text("run_ablation_arm.sh")
    # the switch is resolved the way the chain below it resolves it: explicit env > TRAIN_CONFIG > 0
    assert 'echo "${INTEGRITY_CHECK:-0}"' in arm and 'source "$TRAIN_CONFIG"' in arm
    assert '[[ "$IC" == "1" ]] && CONTRACT_V=v7 || CONTRACT_V=v8' in arm
    assert 'RUN_TAG="${RUN_TAG:-gigpo8b_full256_seed${SEED_IDX}_${CONTRACT_V}_${TAG}}"' in arm
    assert '-${CONTRACT_V}-${HFTAG}-Qwen3VL-8B}"' in arm
    assert "_v7_${TAG}" not in arm and "-v7-${HFTAG}" not in arm, "no default name is pinned to v7"
    # the central config document lists the switch with the launcher's default
    assert 'INTEGRITY_CHECK="${INTEGRITY_CHECK:-0}"' in launch_text("train_config.env")


@section("L6 resume: the switch is compared with the run the WEIGHTS come from as well -- a used RUN_DIR relaunched "
         "with RESUME_FROM=<another run>/ckpt/... is guarded by its own knobs file and would never read the source's")
def _l6():
    import subprocess
    sh = launch_text("run_rl.sh")
    call = 'python3 - "$SRC_CKPT" "$KNOBS_GUARD" "$SRC_NAMED" <<\'PY\' || exit 1\n'
    assert sh.count(call) == 1, "the launcher hands the checkpoint and the guard's knobs file to the source check"
    code = sh.split(call, 1)[1].split("\nPY\n", 1)[0]
    # it runs before the trainer is started, and after the switch is exported for the comparison
    assert sh.index("export ALGO SEED_IDX") < sh.index(call) < sh.index("python3 -m verl.trainer.main_ppo")

    def source_check(ckpt: Path, guard: Path, switch: str, named: str = "RESUME_FROM",
                     budget: str = "") -> tuple[int, str]:
        """The launcher's own check, run on real directories (`budget`: this launch's IMAGE_TOKEN_BUDGET)."""
        env = {k: v for k, v in os.environ.items() if k != "IMAGE_TOKEN_BUDGET"}
        r = subprocess.run([sys.executable, "-X", "utf8", "-", str(ckpt), str(guard), named], input=code, text=True,
                           capture_output=True, encoding="utf-8",
                           env=dict(env, INTEGRITY_CHECK=switch, IMAGE_TOKEN_BUDGET=budget))
        return r.returncode, r.stdout + r.stderr

    def run_dir(name: str, switch: str | None, **more) -> Path:
        d = TMP / "l6" / name
        (d / "ckpt" / "global_step_64").mkdir(parents=True)
        if switch != "none":
            (d / "launch_knobs.json").write_text(
                json.dumps(dict({} if switch is None else {"INTEGRITY_CHECK": switch}, **more)), encoding="utf-8")
        return d

    def link(alias: Path, target: Path) -> None:
        alias.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(target, alias, target_is_directory=True)
        except OSError:                              # Windows without the symlink privilege: a junction
            import _winapi
            _winapi.CreateJunction(str(target), str(alias))

    gated, old, nocheck, bare = (run_dir("gated", "1"), run_dir("before_switch", None), run_dir("nocheck", "0"),
                                 run_dir("bare", "none"))
    here = run_dir("this_run", "0")
    guard = here / "launch_knobs.json"
    # the run this launch continues: its own knobs file is the contract guard's business, not this check's
    assert source_check(here / "ckpt" / "global_step_64", guard, "0") == (0, "")
    # another run's checkpoint, named directly
    for src, launch, ok in ((gated, "0", False), (old, "0", False), (nocheck, "1", False),
                            (gated, "1", True), (old, "1", True), (nocheck, "0", True)):
        code_, said = source_check(src / "ckpt" / "global_step_64", guard, launch)
        assert (code_ == 0) == ok and ("FATAL" in said) == (not ok), (src.name, launch, code_, said)
    # ...and reached through a link: inside this run's own ckpt folder (the path spells THIS run), or under a
    # name outside every run (the path spells no run at all)
    link(here / "ckpt" / "global_step_32", gated / "ckpt" / "global_step_64")
    code_, said = source_check(here / "ckpt" / "global_step_32", guard, "0")
    assert code_ == 1 and "FATAL integrity check differs" in said and "gated" in said, (code_, said)
    best = TMP / "l6" / "aliases" / "best" / "global_step_64"
    link(best, gated / "ckpt" / "global_step_64")
    code_, said = source_check(best, guard, "0")
    assert code_ == 1 and "FATAL integrity check differs" in said and "gated" in said, (code_, said)
    same = TMP / "l6" / "aliases" / "same_contract" / "global_step_64"
    link(same, nocheck / "ckpt" / "global_step_64")
    assert source_check(same, guard, "0")[0] == 0
    # ...and the step that name spells has to be the step of the checkpoint behind it. A link global_step_16 onto
    # a global_step_64 hands the trainer the weights and the optimizer of step 64 and the number 16 (the plan
    # resumes at 16 as well), whatever the switches of the two runs -- here they are the same
    link(here / "ckpt" / "global_step_16", nocheck / "ckpt" / "global_step_64")
    for how in ("RESUME_FROM", "RESUME_MODE=auto"):
        code_, said = source_check(here / "ckpt" / "global_step_16", guard, "0", named=how)
        assert code_ == 1 and "FATAL" in said and "global_step_64" in said and "step 16" in said, (how, code_, said)
    # ...and the picture budget of that source, when both runs are without the check: the weights were trained on
    # the pictures and the written findings of ITS budget, and the contract guard reads this run's knobs file only
    wide_run, small_run = (run_dir("nocheck_8360", "0", IMAGE_TOKEN_BUDGET="8360"),
                           run_dir("nocheck_4096", "0", IMAGE_TOKEN_BUDGET="4096"))
    code_, said = source_check(wide_run / "ckpt" / "global_step_64", guard, "0", budget="4096")
    assert code_ == 1 and "FATAL" in said and "IMAGE_TOKEN_BUDGET" in said and "8360" in said and "4096" in said, \
        (code_, said)
    assert source_check(small_run / "ckpt" / "global_step_64", guard, "0", budget="4096")[0] == 0
    # a source whose knobs file records no budget (written by hand) is not held to one
    assert source_check(nocheck / "ckpt" / "global_step_64", guard, "0", budget="4096")[0] == 0
    # ...and the name a checkpoint is given through has to be SPELLED global_step_<N>, with nothing after it:
    # the trainer reads the step it resumes out of the last part of the path (the fork's _load_checkpoint:
    # int() of what follows "global_step_"), so any other spelling stops there -- after the model is loaded
    link(TMP / "l6" / "aliases" / "latest", nocheck / "ckpt" / "global_step_64")
    for spelled in (TMP / "l6" / "aliases" / "latest", str(nocheck / "ckpt" / "global_step_64") + "/",
                    nocheck / "ckpt", nocheck / "ckpt" / "global_step_64" / "actor"):
        code_, said = source_check(spelled, guard, "0")
        assert code_ == 1 and "FATAL RESUME_FROM" in said and "global_step_<N>" in said, (spelled, code_, said)
    # ...read as the fork reads it and no stricter: the trainer takes the number after the LAST `global_step_` of
    # the path, so an alias whose name ends that way (best_global_step_64) is a checkpoint it resumes, for a run
    # with the check as for one without. The step such a name spells is held to the checkpoint behind it as well
    named_best = TMP / "l6" / "aliases" / "best_global_step_64"
    link(named_best, nocheck / "ckpt" / "global_step_64")
    assert source_check(named_best, guard, "0")[0] == 0, source_check(named_best, guard, "0")
    link(TMP / "l6" / "aliases" / "gated_best_global_step_64", gated / "ckpt" / "global_step_64")
    assert source_check(TMP / "l6" / "aliases" / "gated_best_global_step_64", guard, "1")[0] == 0
    link(TMP / "l6" / "aliases" / "best_global_step_16", nocheck / "ckpt" / "global_step_64")
    code_, said = source_check(TMP / "l6" / "aliases" / "best_global_step_16", guard, "0")
    assert code_ == 1 and "FATAL" in said and "step 16" in said and "global_step_64" in said, (code_, said)
    # RESUME_MODE=auto builds the name itself from the tracker file: nothing to spell
    assert source_check(nocheck / "ckpt", guard, "0", named="RESUME_MODE=auto")[0] == 0
    # a checkpoint no knobs file can be found for: said, not passed in silence, and not refused
    code_, said = source_check(bare / "ckpt" / "global_step_64", guard, "0")
    assert code_ == 0 and "WARN RESUME_FROM" in said, (code_, said)
    # with no checkpoint named, RESUME_MODE=auto resumes the step the fork's tracker file names under this run's
    # ckpt folder: that directory goes through the same check (it can be a link into another run as well)
    assert sh.count('SRC_CKPT="${RESUME_FROM:-}"; SRC_NAMED="RESUME_FROM"') == 1
    glue = sh.split('SRC_CKPT="${RESUME_FROM:-}"; SRC_NAMED="RESUME_FROM"', 1)[1].split(call, 1)[0]
    assert '"$RESUME_MODE" == "auto"' in glue and '"$RUN_DIR/ckpt/latest_checkpointed_iteration.txt"' in glue, glue
    # the tracker is read the way the fork reads it (find_latest_ckpt_path: int() of the file), so a tracker that
    # says `064` names global_step_64: the directory the trainer will open is the directory that is checked
    track_call = 'TRACKED_STEP="$(python3 - "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" <<\'PY\'\n'
    assert track_call in glue, glue
    assert 'SRC_CKPT="$RUN_DIR/ckpt/global_step_$TRACKED_STEP"; SRC_NAMED="RESUME_MODE=auto"' in glue, glue
    # the fork reads that file in every mode but `disable` -- _load_checkpoint calls find_latest_ckpt_path before
    # it looks at resume_from_path -- so a tracker that holds no number stops a resume from a NAMED checkpoint as
    # well (the supervisor's relaunch after a crash). It is read whenever the trainer will read it; its step is
    # the source of the weights only when no checkpoint is named
    read_when = 'if [[ "$RESUME_MODE" != "disable" && -f "$RUN_DIR/ckpt/latest_checkpointed_iteration.txt" ]]; then\n'
    source_when = 'if [[ -z "$SRC_CKPT" && "$RESUME_MODE" == "auto" ]]; then\n'
    assert read_when in glue and source_when in glue, glue
    assert glue.index(read_when) < glue.index(track_call) < glue.index(source_when), glue
    track = heredoc(sh, track_call)
    tracker = here / "ckpt" / "latest_checkpointed_iteration.txt"
    for written, step in (("64", "64"), ("064\n", "64"), (" 64 \n", "64"), ("0", "0")):
        tracker.write_text(written, encoding="utf-8")
        assert run_py(track, tracker) == (0, step + "\n"), written
    for written in ("sixty-four", "", "6 4"):       # the empty one: a save that was cut off while writing it
        tracker.write_text(written, encoding="utf-8")
        rc, said = run_py(track, tracker)
        assert rc == 1 and "FATAL" in said and "latest_checkpointed_iteration.txt" in said, (written, rc, said)
        assert "RESUME_FROM" in said, f"what to do when the checkpoint to resume is named: {said}"
    # ...so a tracker spelled `032`, beside a global_step_32 that links into the gated run, is caught
    tracker.write_text("032", encoding="utf-8")
    tracked = here / "ckpt" / f"global_step_{run_py(track, tracker)[1].strip()}"
    code_, said = source_check(tracked, guard, "0", named="RESUME_MODE=auto")
    assert tracked.name == "global_step_32" and code_ == 1 and "FATAL integrity check differs" in said, \
        (tracked, code_, said)
    # the switch on that path, told apart from the step check: equal steps, opposite switches (a tracker `064`
    # beside a global_step_64 that links into the gated run's step 64)
    auto_run = run_dir("auto_run", "0")
    (auto_run / "ckpt" / "global_step_64").rmdir()
    link(auto_run / "ckpt" / "global_step_64", gated / "ckpt" / "global_step_64")
    code_, said = source_check(auto_run / "ckpt" / "global_step_64", auto_run / "launch_knobs.json", "0",
                               named="RESUME_MODE=auto")
    assert code_ == 1 and "FATAL integrity check differs" in said and "RESUME_MODE=auto" in said \
        and "the optimizer of step" not in said, (code_, said)
    assert 'if [[ -n "$SRC_CKPT" ]]; then' in glue, glue
    assert 'trainer.default_local_dir="$RUN_DIR/ckpt"' in sh, "the folder the fork keeps its tracker file in"
    code_, said = source_check(here / "ckpt" / "global_step_32", guard, "0", named="RESUME_MODE=auto")
    assert code_ == 1 and "FATAL integrity check differs" in said and "RESUME_MODE=auto" in said, (code_, said)
    assert source_check(here / "ckpt" / "global_step_64", guard, "0", named="RESUME_MODE=auto") == (0, "")
    # a continuation into a fresh RUN_DIR is guarded by the PARENT run's knobs: two levels above the checkpoint as
    # it is spelled, else as it resolves -- an alias outside every run has a parent all the same, and the contract
    # compared (the picture budget included) is that run's
    parent = heredoc(sh, 'PARENT_KNOBS="$(python3 - "$RESUME_FROM" <<\'PY\'\n')
    assert sh.index('KNOBS_GUARD="$RUN_DIR/launch_knobs.json"') < sh.index('PARENT_KNOBS="$(') < sh.index(call)

    def parent_of(ckpt: Path) -> str:
        rc, out = run_py(parent, ckpt)
        assert rc == 0, (rc, out)
        return out.strip()

    assert Path(parent_of(gated / "ckpt" / "global_step_64")).samefile(gated / "launch_knobs.json")
    assert Path(parent_of(best)).samefile(gated / "launch_knobs.json"), "through the alias"
    assert Path(parent_of(here / "ckpt" / "global_step_32")).samefile(guard), "as spelled first: this run's own"
    assert parent_of(bare / "ckpt" / "global_step_64") == "", "no parent knobs: nothing to inherit"


@section("L7 the fork's copies are checked for the switch on EVERY launch without the check, whatever the panel "
         "policy (the patch-marker preflight they used to sit in runs for crops_only alone)")
def _l7():
    sh = launch_text("run_rl.sh")
    crops = sh.split('if [[ "$PANEL_POLICY" == "crops_only" ]]; then', 1)[1].split("\nfi\n", 1)[0]
    assert "Patch 28" in crops, "the split found the panel preflight"
    assert "read_switch" not in crops and "integrity_check_from_env" not in crops, "not inside the crops_only preflight"
    after = sh.split('if [[ "$PANEL_POLICY" == "crops_only" ]]; then', 1)[1].split("\nfi\n", 1)[1]
    own = after.split('if [[ "$INTEGRITY_CHECK" != "1" ]]; then', 1)[1].split("\nfi\n", 1)[0]
    for word in ("read_switch", "integrity_check_from_env", "val_rows.py", "FATAL", "patch_fork.py"):
        assert word in own, f"{word} in the launch-wide check"
    assert 'FORK_DIR="${FORK_DIR:-$PWD}"' in own, "the clone is located here too: the panel preflight may not have run"
    assert sh.index(own) < sh.index("python3 -m verl.trainer.main_ppo")
    # ... and compared with this tree file by file: a copy that knows the switch but predates the picture budget
    # (or any later edit of the env package) passes a search for one word and runs another consultation
    cmp_call = 'python3 - "$LH/verl_integration" "$FORK_DIR" <<\'PY\' || exit 1\n'
    assert cmp_call in own, "inside the launch-wide check"
    code = heredoc(sh, cmp_call)
    import patch_fork                                    # core/verl_integration/patch_fork.py: what makes the copies
    src, fork = LH / "verl_integration", TMP / "l7_fork"
    patch_fork.copy_modules(fork)
    # the clone's collector as patch_fork.py leaves it (Edit 6a): a PIL picture goes to the image processor as
    # it is. picture_tokens counts the processor's grid of the FILE; the fork's process_image, which every other
    # input goes through, resizes above 2048 x 2048 px first
    loop = fork / "agent_system" / "multi_turn_rollout" / "rollout_loop.py"
    loop.parent.mkdir(parents=True, exist_ok=True)
    loop.write_text(patch_fork.MMIMG_REPL + "\n", encoding="utf-8")
    rc, said = run_py(code, src, fork)
    assert rc == 0 and "FATAL" not in said, (rc, said)
    stale = fork / "agent_system" / "environments" / "env_package" / "sp_consult" / "envs.py"
    stale.write_bytes(stale.read_bytes() + b"\n# an older copy\n")
    rc, said = run_py(code, src, fork)
    assert rc == 1 and "FATAL" in said and "envs.py" in said and "patch_fork.py" in said, (rc, said)
    patch_fork.copy_modules(fork)
    assert run_py(code, src, fork)[0] == 0, "copied again: the same files"
    (fork / "agent_system" / "curriculum" / "val_rows.py").unlink()
    rc, said = run_py(code, src, fork)
    assert rc == 1 and "val_rows.py" in said, (rc, said)
    patch_fork.copy_modules(fork)
    for unpatched in (patch_fork.MMIMG_FIND + "\n", None):          # the collector before Edit 6a; no collector
        loop.unlink(missing_ok=True)
        if unpatched is not None:
            loop.write_text(unpatched, encoding="utf-8")
        rc, said = run_py(code, src, fork)
        assert rc == 1 and "FATAL" in said and "rollout_loop.py" in said and "Edit 6a" in said, (unpatched, rc, said)
    loop.write_text(patch_fork.MMIMG_REPL + "\n", encoding="utf-8")
    assert run_py(code, src, fork)[0] == 0, "patched again: the picture passes at its own size"
    # the clone that is checked is the one python imports the env package from, asked the way the trainer command
    # will ask (from the directory the launch is started in)
    where = heredoc(sh, 'RUN_FORK="$(python3 - <<\'PY\'\n')
    assert 'RUN_FORK="$(python3 - <<\'PY\'\n' in own and '! "$RUN_FORK" -ef "$FORK_DIR"' in own, own
    elsewhere = TMP / "l7_elsewhere"
    elsewhere.mkdir()

    def probe(cwd: Path, **env) -> tuple[int, str]:
        """The probe on a search path this test controls: no site-packages (-S) and no PYTHONPATH but the one
        given. A machine that has the fork installed, or a clone on its PYTHONPATH, must not answer for a fixture."""
        import subprocess
        base = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        r = subprocess.run([sys.executable, "-X", "utf8", "-S", "-"], input=where, text=True, capture_output=True,
                           encoding="utf-8", cwd=cwd, env=dict(base, **env))
        return r.returncode, r.stdout + r.stderr

    rc, said = probe(fork)
    assert rc == 0 and Path(said.strip()).samefile(fork), (rc, said)
    assert probe(elsewhere) == (0, "\n"), "no fork on python's path: nothing to say"
    # a clone on PYTHONPATH is found from anywhere: the case the probe exists for
    rc, said = probe(elsewhere, PYTHONPATH=str(fork))
    assert rc == 0 and Path(said.strip()).samefile(fork), (rc, said)


@section("L8 the pool preflight of a launch without the check is handed the pack manifest (the pools without the "
         "check are not pack files: they are verified through the originals the pack does list)")
def _l8():
    sh = launch_text("run_rl.sh")
    call = ('pool_no_check.py" --check "$POOL" ${VAL_POOL:+--check-val "$VAL_POOL"} '
            '${VAL_POOL_B:+--check-val "$VAL_POOL_B"} ${PACK_MANIFEST:+--manifest "$PACK_MANIFEST"} || exit 1')
    assert call in sh, "the launcher's pool check takes each pool in the part it plays, and the manifest"
    # the manifest path is settled (explicit, or the pack beside the profiles) before the check reads it
    assert sh.index('PACK_MANIFEST="${PACK_MANIFEST:-}"') < sh.index(call)
    # the pack's own sha check comes after and knows what that check did: a pool it has compared with a
    # pack-listed original is not reported as an unchecked file (a WARN on every launch is a WARN nobody reads)
    pack = sh.split("<<'PY' || exit", 2)
    block = next(b for b in sh.split("<<'PY'") if "is not a pack file (no sha to check)" in b).split("\nPY\n", 1)[0]
    assert "checked above against" in block and "_nocheck.jsonl" in block, "the pack check names the original"
    assert "WARN {var} {base(p)} is not a pack file (no sha to check)" in block, "any other unknown file still warns"
    head = sh[:sh.index(block)].rsplit("\n", 1)[1]
    assert 'INTEGRITY_CHECK="$INTEGRITY_CHECK"' in head and "python3 - " in head, head
    assert len(pack) >= 2 and sh.index(call) < sh.index(block)


@section("L9 run_rl.sh gives a run without the check its picture budget: MAX_PROMPT_LEN minus the room kept for the "
         "prompt's text. It reaches the env with the switch, is recorded, cannot change on resume, and a held-out "
         "evaluation plays under the run's value")
def _l9():
    sh = launch_text("run_rl.sh")
    off = sh.split('if [[ "$INTEGRITY_CHECK" == "0" ]]; then', 1)[1].split("\nfi\n", 1)[0]
    assert 'PROMPT_TEXT_RESERVE="${PROMPT_TEXT_RESERVE:-7000}"' in off
    assert 'IMAGE_TOKEN_BUDGET="${IMAGE_TOKEN_BUDGET:-$((MAX_PROMPT_LEN - PROMPT_TEXT_RESERVE))}"' in off
    assert "FATAL" in off.split("IMAGE_TOKEN_BUDGET=", 1)[1], "a prompt limit that leaves the pictures no room stops the launch"
    assert ('INTEGRITY_ARG="+env.sp_consult.integrity_check=false '
            '+env.sp_consult.image_token_budget=$IMAGE_TOKEN_BUDGET"') in off, "handed to the env with the switch"
    assert sh.index('MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-') < sh.index('IMAGE_TOKEN_BUDGET="${IMAGE_TOKEN_BUDGET:-'), \
        "the prompt limit is settled before the budget is taken from it"
    # a budget handed in -- by hand, by a resume that passes the recorded one back, by a held-out evaluation that
    # inherits it -- skips that subtraction, so it is held to the same room; and the model's context must hold
    # the longest prompt plus a full reply
    room_call = ('python3 - "$IMAGE_TOKEN_BUDGET" "$MAX_PROMPT_LEN" "$PROMPT_TEXT_RESERVE" "$MAX_MODEL_LEN" '
                 '"$MAX_RESP_LEN" <<\'PY\' || exit 1\n')
    assert room_call in off, "inside the branch of a launch without the check"
    assert off.index('IMAGE_TOKEN_BUDGET="${IMAGE_TOKEN_BUDGET:-') < off.index(room_call) < off.index("INTEGRITY_ARG=")
    room = heredoc(sh, room_call)
    for args, ok, word in (((8360, 15360, 7000, 16384, 1024), True, ""),          # the full run
                           ((5288, 12288, 7000, 16384, 1024), True, ""),          # run_rl.sh's own limit
                           ((1024, 15360, 7000, 16384, 1024), True, ""),          # a smaller budget is a choice
                           ((8360, 8192, 7000, 16384, 1024), False, "IMAGE_TOKEN_BUDGET=8360"),
                           ((8360, 12288, 7000, 16384, 1024), False, "IMAGE_TOKEN_BUDGET=8360"),
                           ((8360, 15360, 7000, 16384, 2048), False, "MAX_MODEL_LEN=16384"),
                           ((11432, 18432, 7000, 16384, 1024), False, "MAX_MODEL_LEN=16384"),
                           ((11432, 18432, 7000, 20480, 1024), True, ""),
                           # a reserve below zero keeps no room: the budget it yields is more than the prompt holds
                           ((16360, 15360, -1000, 20480, 1024), False, "PROMPT_TEXT_RESERVE=-1000")):
        rc, said = run_py(room, *args)
        assert (rc == 0) == ok and ("FATAL" in said) == (not ok) and word in said, (args, rc, said)
    # with the check there is no such budget, whatever the shell carries
    after = sh.split('if [[ "$INTEGRITY_CHECK" == "0" ]]; then', 1)[1].split("\nfi\n", 1)[1]
    assert after.lstrip().startswith('[[ "$INTEGRITY_CHECK" == "1" ]] && IMAGE_TOKEN_BUDGET=""'), after[:200]
    export = next(ln for ln in sh.splitlines() if ln.startswith("export ALGO SEED_IDX"))
    assert " IMAGE_TOKEN_BUDGET" in export and " MAX_PROMPT_LEN" in export, "exported for the record and the guard"
    keys = sh.split("keys = [", 1)[1].split("]", 1)[0]
    assert '"IMAGE_TOKEN_BUDGET"' in keys and '"MAX_PROMPT_LEN"' in keys, "stamped in launch_knobs.json"
    guard = sh.split('k = json.load(open(sys.argv[1], encoding="utf-8"))', 1)[1].split("\nPY\n", 1)[0]
    assert '("IMAGE_TOKEN_BUDGET", str(k.get("IMAGE_TOKEN_BUDGET") or "")' in guard, "a resume cannot change it"
    # the evaluation of a run plays under the budget the run recorded; a gated run recorded none
    old = {k: "x" for k in ik.CONTRACT_KEYS}
    assert "export IMAGE_TOKEN_BUDGET=8360" in ik.render(dict(old, INTEGRITY_CHECK="0", IMAGE_TOKEN_BUDGET="8360"))
    assert "unset IMAGE_TOKEN_BUDGET" in ik.render(dict(old, INTEGRITY_CHECK="1", IMAGE_TOKEN_BUDGET=""))
    assert not [ln for ln in ik.render(old) if "IMAGE_TOKEN_BUDGET" in ln], "a run from before the knob: nothing to inherit"
    # ... and under the prompt limit that budget was taken from. eval_candidate.sh called by hand otherwise runs
    # under run_rl.sh's own limit (12288), which leaves the text 3,928 tokens beside 8,360 of pictures
    limit = [ln for ln in ik.render(dict(old, INTEGRITY_CHECK="0", IMAGE_TOKEN_BUDGET="8360", MAX_PROMPT_LEN="15360"))
             if "MAX_PROMPT_LEN" in ln]
    assert limit == ["export MAX_PROMPT_LEN=15360"], limit
    # a run with the check has no budget: its evaluation keeps the limit of the evaluating shell, as before
    for gated in (dict(old, INTEGRITY_CHECK="1", IMAGE_TOKEN_BUDGET="", MAX_PROMPT_LEN="15360"),
                  dict(old, MAX_PROMPT_LEN="15360")):
        assert not [ln for ln in ik.render(gated) if "MAX_PROMPT_LEN" in ln], gated
    assert int(sh.split('MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-', 1)[1].split("}", 1)[0]) < 15360, \
        "run_rl.sh's own limit is below the full run's: the reason the limit is inherited with the budget"
    # ... and with the three other numbers the room check of that launch reads: the text reserve the budget was
    # taken with, the model's context and the reply length. A run launched with PROMPT_TEXT_RESERVE=5000 recorded
    # a budget of 10,360, which the launcher's own reserve (7000) refuses when the evaluation is called by hand
    for key in ("PROMPT_TEXT_RESERVE", "MAX_MODEL_LEN", "MAX_RESP_LEN"):
        assert f" {key}" in export and f'"{key}"' in keys, f"{key}: exported and stamped in launch_knobs.json"
    assert run_py(room, 10360, 15360, 7000, 16384, 1024)[0] == 1, "the launch the evaluation would be without them"
    wide = dict(old, INTEGRITY_CHECK="0", IMAGE_TOKEN_BUDGET="10360", MAX_PROMPT_LEN="15360",
                PROMPT_TEXT_RESERVE="5000", MAX_MODEL_LEN="20480", MAX_RESP_LEN="2048")
    three = [ln for ln in ik.render(wide) if "PROMPT_TEXT_RESERVE" in ln or "MAX_MODEL_LEN" in ln or "MAX_RESP_LEN" in ln]
    assert three == ["export PROMPT_TEXT_RESERVE=5000", "export MAX_MODEL_LEN=20480", "export MAX_RESP_LEN=2048"], three
    assert run_py(room, 10360, 15360, 5000, 20480, 2048)[0] == 0, "under the run's own numbers the room check passes"
    # a run recorded before the three were stamped inherits none of them (the evaluating shell's, as before);
    # neither does a run with the check, whose record carries the context and reply lengths all the same
    for other in (dict(old, INTEGRITY_CHECK="0", IMAGE_TOKEN_BUDGET="8360", MAX_PROMPT_LEN="15360"),
                  dict(old, INTEGRITY_CHECK="1", IMAGE_TOKEN_BUDGET="", MAX_PROMPT_LEN="15360", PROMPT_TEXT_RESERVE="",
                       MAX_MODEL_LEN="16384", MAX_RESP_LEN="1024")):
        assert not [ln for ln in ik.render(other)
                    if "PROMPT_TEXT_RESERVE" in ln or "MAX_MODEL_LEN" in ln or "MAX_RESP_LEN" in ln], other
    # with the check there is no reserve to record, whatever the shell carries
    assert after.lstrip().startswith('[[ "$INTEGRITY_CHECK" == "1" ]] && IMAGE_TOKEN_BUDGET="" PROMPT_TEXT_RESERVE=""'), \
        after[:200]
    # the full-run config keeps the limit the budget is taken from
    assert 'MAX_PROMPT_LEN="${MAX_PROMPT_LEN:-15360}"' in launch_text("configs/full256.env")


@section("L10 two more things a launch without the check settles before any GPU time is spent: the confirmation pool "
         "(val-B) has a validation batch for the held-out evaluation that will read it, and the fork clone whose "
         "copies were checked is the clone the trainer is started in")
def _l10():
    sh = launch_text("run_rl.sh")
    valb = sh.split('if [[ -n "$VAL_POOL_B" && "$INTEGRITY_CHECK" != "1" ]]; then', 1)[1].split("\nfi\n", 1)[0]
    assert 'grep -c . "$VAL_POOL_B"' in valb and "val_batch_size" in valb and "FATAL" in valb, valb
    assert "eval_candidate.sh" in valb, valb
    # a block of its own: a launch that names a confirmation pool and no val-A pool is checked as well
    overlap = sh.split('if [[ -n "$VAL_POOL_B" && -n "$VAL_POOL" ]]; then', 1)[1].split("\nfi\n", 1)[0]
    assert "val_batch_size" not in overlap and "validation pools overlap" in overlap, overlap
    # by the rule the evaluation itself applies: a pinned VAL_TASKS that divides val-B is kept (it reaches
    # eval_candidate.sh through the supervisor's environment), anything else needs a batch of the pool's own
    assert ('if [[ -z "${VAL_TASKS:-}" ]] || (( VAL_B_ROWS % VAL_TASKS != 0 )); then'
            in launch_text("eval_candidate.sh")), "the evaluation's rule, mirrored below"
    rule = heredoc(sh, 'python3 - "$VAL_POOL_B" "$VAL_B_ROWS" "${VAL_TASKS_SET:-}" "$LH/verl_integration" '
                       '<<\'PY\' || exit 1\n')
    for rows, pinned, ok in ((310, "", True), (310, "60", True), (62, "", True), (115, "5", True),
                             (115, "", False), (311, "60", False), (311, "", False)):
        rc, said = run_py(rule, "valB.jsonl", rows, pinned, LH / "verl_integration")
        assert (rc == 0) == ok and ("FATAL valB.jsonl" in said) == (not ok), (rows, pinned, rc, said)
    own = [b for b in sh.split('if [[ "$INTEGRITY_CHECK" != "1" ]]; then') if 'FORK_DIR="${FORK_DIR:-$PWD}"' in b][-1]
    own = own.split("\nfi\n", 1)[0]
    assert '"$PWD/verl/trainer/ppo/ray_trainer.py"' in own and '! "$PWD" -ef "$FORK_DIR"' in own, own
    assert own.count("FATAL") >= 2, "a clone other than the working directory stops the launch"


@section("L11 the picture budget counts tokens by the image processor of the checkpoint the launch plays: a "
         "checkpoint whose preprocessor_config.json serves a picture by other numbers stops the launch")
def _l11():
    sh = launch_text("run_rl.sh")
    off_ = sh.split('if [[ "$INTEGRITY_CHECK" == "0" ]]; then', 1)[1].split("\nfi\n", 1)[0]
    call = 'python3 - "$SFT_CKPT" "$LH/sp_consult.py" <<\'PY\' || exit 1\n'
    assert call in off_, "a launch without the check only: with it a figure rides a gate prompt and has no budget"
    code = heredoc(sh, call)
    d = TMP / "l11"
    d.mkdir()
    # the file of the SFT checkpoint the runs start from (Qwen3-VL): patch 16 x merge 2, 65,536 .. 16,777,216 px
    shipped = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "merge_size": 2,
               "do_resize": True, "min_pixels": None, "max_pixels": None}

    def check(name: str, config: dict | None, processor: dict | None = None) -> tuple[int, str]:
        """A checkpoint folder holding these two files (None: no such file) -> the launcher's verdict on it."""
        ckpt = d / name
        ckpt.mkdir()
        for file, content in (("preprocessor_config.json", config), ("processor_config.json", processor)):
            if content is not None:
                (ckpt / file).write_text(json.dumps(content), encoding="utf-8")
        return run_py(code, ckpt, LH / "sp_consult.py")

    rc, said = check("shipped", shipped)
    assert rc == 0 and "FATAL" not in said and "WARN" not in said, (rc, said)
    assert all(str(n) in said for n in (m.PICTURE_PATCH_PX, m.PICTURE_MIN_PIXELS, m.PICTURE_MAX_PIXELS)), said
    old_keys = {"min_pixels": 65536, "max_pixels": 16777216, "patch_size": 16, "merge_size": 2}
    rc, said = check("old_keys", old_keys)
    assert rc == 0 and "WARN" not in said, f"the spelling of older processor files states all three: {said}"
    for name, edit in (("smaller_minimum", {"size": {"longest_edge": 16777216, "shortest_edge": 3136}}),
                       ("smaller_maximum", {"size": {"longest_edge": 1003520, "shortest_edge": 65536}}),
                       ("another_patch", {"patch_size": 14}),
                       ("no_resize", {"do_resize": False})):
        rc, said = check(name, {**shipped, **edit})
        assert rc == 1 and "FATAL" in said and "preprocessor_config" in said, (name, rc, said)
    # nothing to compare with is said, not passed in silence and not refused: merged weights may come without
    # their processor file
    rc, said = check("absent", None)
    assert rc == 0 and "WARN" in said, (rc, said)
    rc, said = check("silent", {"patch_size": 16, "merge_size": 2})
    assert rc == 0 and "WARN" in said, (rc, said)
    # the same numbers can sit in processor_config.json, under `image_processor` (a checkpoint saved by a newer
    # transformers). Which of the two files the installed library reads first has changed between its versions,
    # so each file that states the numbers is held to them
    other = {**shipped, "size": {"longest_edge": 16777216, "shortest_edge": 262144}}   # a 128 x 128 crop: 256 tokens, not 64
    # (`preprocessor_config.json` ends in `processor_config.json`: the file at fault is told by the other's absence)
    rc, said = check("nested_only", None, {"processor_class": "Qwen3VLProcessor", "image_processor": other})
    assert rc == 1 and "FATAL" in said and "processor_config.json PICTURE_MIN_PIXELS" in said and "262144" in said \
        and "preprocessor_config.json" not in said, (rc, said)
    rc, said = check("nested_beside", shipped, {"image_processor": other})
    assert rc == 1 and "FATAL" in said and "processor_config.json PICTURE_MIN_PIXELS" in said \
        and "preprocessor_config.json" not in said, (rc, said)
    rc, said = check("nested_same", None, {"image_processor": shipped})
    assert rc == 0 and "FATAL" not in said and "WARN" not in said, (rc, said)
    # a processor_config.json that says nothing of pictures (the usual one: a class name) adds nothing and takes
    # nothing away
    rc, said = check("nested_silent", shipped, {"processor_class": "Qwen3VLProcessor"})
    assert rc == 0 and "FATAL" not in said and "WARN" not in said, (rc, said)
    rc, said = check("class_name_only", None, {"processor_class": "Qwen3VLProcessor"})
    assert rc == 0 and "WARN" in said, (rc, said)
    # each file is read the way the library reads it. An `image_processor` object is the image processor's config
    # in EITHER file, and what stands beside it at the top level is not read
    rc, said = check("nested_in_preprocessor", {**shipped, "image_processor": {**shipped, "do_resize": False}})
    assert rc == 1 and "FATAL" in said and "do_resize" in said, (rc, said)
    # an explicit min_pixels / max_pixels overrides `size` whenever it is not null -- a zero included -- and a
    # number is compared as it stands, not cut to an integer
    rc, said = check("explicit_zero", {**shipped, "min_pixels": 0})
    assert rc == 1 and "FATAL" in said and "PICTURE_MIN_PIXELS" in said, (rc, said)
    rc, said = check("override_beside_size", {**shipped, "max_pixels": 1003520})
    assert rc == 1 and "FATAL" in said and "1003520" in said, (rc, said)
    rc, said = check("fraction", {**shipped, "size": {"longest_edge": 16777216, "shortest_edge": 65536.5}})
    assert rc == 1 and "FATAL" in said and "65536.5" in said, (rc, said)
    # the library reads ONE of the two files, never the two together: a file that states some of the numbers
    # and leaves the rest to the defaults of its processor class is not the rule, whatever the other file adds
    areas, grid = {"size": shipped["size"]}, {"patch_size": 16, "merge_size": 2}
    rc, said = check("split_between_files", areas, {"image_processor": grid})
    assert rc == 0 and "WARN" in said and "picture tokens are counted as" not in said, (rc, said)
    assert "PICTURE_PATCH_PX" in said and "PICTURE_MIN_PIXELS" in said, f"the gap of each file is named: {said}"
    rc, said = check("partial_beside_whole", shipped, {"image_processor": areas})
    assert rc == 0 and "WARN" in said and "PICTURE_PATCH_PX" in said \
        and "picture tokens are counted as" not in said, (rc, said)
    # two files that each state the whole rule: said once, with both names
    rc, said = check("whole_twice", shipped, {"image_processor": shipped})
    assert rc == 0 and "WARN" not in said and "preprocessor_config.json and processor_config.json" in said, (rc, said)


@section("M1 the live monitor reads the coverage of a run without the check on the image-report board as the reward "
         "prices it: a study returned written with the order is evidence read")
def _m1():
    import live_monitor as lm                            # launch/live_monitor.py

    def rec(**metrics) -> dict:
        return {"meta": {"task_kind": "answer", "difficulty": "hard"}, "turns": [], "final": {"diagnosis": "x"},
                "budgets": {"max_workup_turns": 20},
                "metrics": dict(outcome_kind="dx", outcome_reward=1.0, workup_turns=2, records_expected=4, **metrics)}

    written = rec(reports_released=1, image_findings_inline=3)
    written["budgets"]["integrity_check"] = False        # the consultation that returns a study written with its order
    assert gx.record_checked(written) is False and gx.image_report_coverage(written) == 1.0
    seen = lm.behaviour([written])
    assert seen["coverage"] == 1.0 and seen["hit_coverage"] == 1.0, (seen["coverage"], seen["hit_coverage"])
    # a record with the check carries no such count and reads as it always did
    assert lm.behaviour([rec(reports_released=1)])["coverage"] == 0.25


def branches(text: str, opener: str) -> tuple[str, str]:
    """(then, else) bodies of the first `opener ... else ... fi` in a shell text."""
    body = text.split(opener, 1)[1]
    then, rest = body.split("\nelse\n", 1) if "\nelse\n" in body.split("\nfi\n", 1)[0] else \
        body.split("\n    else\n", 1)
    return then, re.split(r"\n\s*fi\n", rest, maxsplit=1)[0]


@section("L5 validation batch: WITH the check the launchers size it as every gated launch did (the wrappers' 96; "
         "direct: 96 when it divides the pool, else one batch); WITHOUT it the pool's own largest batch of at most "
         "96 rows, a pool no such batch divides stops the launch, and the held-out pass resolves a size of its own")
def _l5():
    sh = launch_text("run_rl.sh")
    unpinned = sh.split('if [[ -z "${VAL_TASKS_SET:-}" ]]; then', 1)[1].split("\n  fi\n", 1)[0]
    on, off_ = unpinned.split("\n    else\n", 1)
    assert 'if [[ "$INTEGRITY_CHECK" == "1" ]]; then' in on
    assert '(( VAL_ROWS % 96 == 0 )) && VAL_TASKS=96 || VAL_TASKS="$VAL_ROWS"' in on, "the committed rule, to the letter"
    assert "val_batch_size" in off_ and "FATAL" in off_ and "exit 1" in off_, off_
    assert 'VAL_TASKS="$VAL_ROWS"' not in off_, "no silent single batch of every row when no size divides the pool"
    # the full-run wrapper: the gated pin is back, and only for a gated launch
    full = launch_text("run_full256.sh")
    on, off_ = branches(full, 'if [[ "$INTEGRITY_CHECK" == "1" ]]; then\n  export VAL_TASKS')
    assert on.startswith('="${VAL_TASKS:-96}"') and 'export VAL_TASKS="${VAL_TASKS:-}"' in off_, (on, off_)
    # the held-out pass: 96 with the check as before; without it a size that divides val-B, resolved HERE as a
    # number, so a central config that says VAL_TASKS="${VAL_TASKS:-60}" cannot put val-A's batch back
    ev = launch_text("eval_candidate.sh")
    on, off_ = branches(ev, 'if [[ "${INTEGRITY_CHECK:-0}" == "1" ]]; then\n  VAL_TASKS')
    assert on.startswith('="${VAL_TASKS:-96}"'), on
    assert "val_batch_size" in off_ and "FATAL" in off_ and 'VAL_TASKS=""' not in off_, off_
    tail = ev.split(off_, 1)[1]
    assert 'export VAL_ONLY=1 VAL_TASKS ' in tail and tail.index("export VAL_ONLY=1 VAL_TASKS ") < tail.index(
        'source "$TRAIN_CONFIG"'), "the size is exported before the central config is read again"


if FAILED:
    print("FAILED: " + ", ".join(FAILED))
    sys.exit(1)
print("no integrity check: PASSED")
