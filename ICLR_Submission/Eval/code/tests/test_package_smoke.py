"""Package smoke test — the whole chain, no network, no API keys.

    cd code && python tests/test_package_smoke.py      (exit 0 = pass)

Proves the package resolves and runs STANDALONE: imports find each other
with NO environment variables set, the environment serves evidence and
enforces its menus, and an episode is classified and scored.

Not covered (they need credentials or many GB of data): the three judges,
the ontology database, the retrieval server. `run_eval.py` reports which
ontology backend it resolved before it does anything.
"""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

# --- 1: the canon sits flat beside the modules that import it -------------
# That is what makes the package configuration-free: panel_judge and
# judge_adapter put their OWN directory on sys.path and then do
# `from Reward import ...`, so no TRUSTMED_EVAL_DIR is needed and no import
# order can defeat it. Assert the layout that guarantees it.
pkg = HERE.parent
for f in ("Reward.py", "verdict_fusion.py", "ontology_check.py",
          "ontology_local.py", "build_ontology_db.py",
          "diagnostic_eval_accuracy.py"):
    assert (pkg / f).exists(), f"scoring canon must be flat in code/: {f}"
assert not (pkg / "eval_canon").exists(), \
    "a second copy of the canon would drift from the flat one"

import sp_consult as m           # noqa: E402
import score_records as sr       # noqa: E402
from Reward import compute_diagnosis_reward  # noqa: E402

# ontology_check must be the CURRENT one — the older copy has no backend
# dispatcher and would silently degrade every lookup to the network
import ontology_check as oc      # noqa: E402
assert hasattr(oc, "default_check_pair"), \
    "stale ontology_check: no default_check_pair() — local backend unreachable"
assert oc.WEIGHT["FULL"] == 1.0 and oc.WEIGHT["CORE"] == 0.85

# --- 2: the frozen contract the base runner pins --------------------------
sys.argv = ["run_baseline.py"]
import run_baseline as rb        # noqa: E402
assert rb.FROZEN["--prompt-version"] == "3"
assert rb.FROZEN["--max-workup-turns"] == "20"
assert rb.FROZEN["--min-asks"] == "0", "no action floors anywhere"
assert rb.looks_text_only("meta-llama/Llama-3-70B-Instruct")
assert not rb.looks_text_only("Qwen/Qwen3-VL-8B-Instruct")
# the frozen values, spelled out: a change here is a change to every arm
assert rb.FROZEN == {"--prompt-version": "3", "--prompt-contract": "3",
                     "--menu-version": "2", "--max-asks": "10",
                     "--max-workup-turns": "20", "--max-searches": "3",
                     "--min-asks": "0", "--min-workup-actions": "0",
                     "--panel-policy": "crops_only"}, rb.FROZEN
# --- 2b: the baseline-experiment flags round-trip through the runner's parser
_pf = Path(tempfile.mkdtemp()) / "pmcids.txt"
_pf.write_text("PMC1  # comment\n\n# whole-line comment\nPMC2\nPMC1\n",
               encoding="utf-8")
assert rb.read_pmcids_file(_pf) == ["PMC1", "PMC2"]
_ns = rb.build_parser().parse_args([
    "--doctor-model", "x", "--profiles", "p.parquet", "--out", "o",
    "--doctor-seed", "20260815", "--patient-seed", "20260815",
    "--doctor-extra-body", '{"temperature": 0.7}',
    "--corrupt-rate", "1.0", "--corrupt-seed", "20260814",
    "--corrupt-channel-weights", "text=1.0", "--corrupt-axis", "patient",
    "--pmcids-file", str(_pf), "--limit", "125"])
assert (_ns.doctor_seed, _ns.patient_seed) == (20260815, 20260815)
assert _ns.corrupt_axis == "patient" and _ns.pmcids_file == _pf
# sp_consult.py is NOT edited: seeds/extra_body ride on its request seam
import sp_consult_baseline as sb  # noqa: E402
assert sb.decorate({"model": "gpt-5-chat-latest"}, "doctor",
                   {"doctor_seed": 1, "patient_seed": 2,
                    "doctor_extra_body": {"temperature": 0.7}}) == \
    {"model": "gpt-5-chat-latest", "seed": 1, "extra_body": {"temperature": 0.7}}
assert sb.decorate({"model": "gpt-4.1-mini"}, "patient",
                   {"doctor_seed": 1, "patient_seed": 2,
                    "doctor_extra_body": {"temperature": 0.7}}) == \
    {"model": "gpt-4.1-mini", "seed": 2}

# --- 3: a scripted episode, end to end ------------------------------------
# a self-contained one-case profile: no dataset needed
TMP = Path(tempfile.mkdtemp())
CASE = {
    "pmcid": "PMC0000001",
    "diagnosis": "acute cholecystitis",
    "orpha_name": "acute cholecystitis",
    "case_report": "A 54-year-old with right upper quadrant pain.",
    "images": [], "tables": [],
    "OSCE_Examination": {
        "Objective_for_Doctor": "Identify the cause of the pain.",
        "Encounter_Context": "Emergency department.",
        "Patient_Actor": {"Chief_Complaint": [
            {"fact_id": "CC-01",
             "atomic_fact": "Right upper quadrant pain for two days."}]},
    },
    "Physical_Examination_Findings": {},
    "Laboratory_Test_Results": [
        {"test_name": "Complete blood count",
         "findings": "Leukocytosis, 15.2 x10^9/L."}],
    "Physiologic_Test_Results": [], "Imaging_Results": [],
    "Pathology_Results": [], "Post_Baseline_Findings": [],
}
prof = TMP / "profiles.jsonl"
prof.write_text(json.dumps(CASE), encoding="utf-8")
rows = m.load_profiles(prof)
assert len(rows) == 1


class Scripted:
    """Stands in for the model: returns queued outputs in order."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.model = "scripted"

    def complete(self, messages, pmcid, phase, step=None):
        return self.outputs.pop(0)


cfg = m.Config(profiles=prof, out=TMP / "run", prompt_version=3,
               prompt_contract=3, menu_version=2, allow_defer=True,
               max_asks=10, max_workup_turns=20, max_searches=3)
R = "<reasoning>scripted</reasoning>\n"
doctor = Scripted([
    R + "<action>ask: When did the pain start?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Laboratory/Hematology</action>",
    R + "<action>final_diagnosis: acute cholecystitis</action>"])
patient = Scripted([json.dumps({"answer": "Two days ago.",
                                "used_fact_ids": ["CC-01"],
                                "unknown_topics": []})] * 3)
rec = m.run_episode(cfg, rows[0], doctor, patient, [])

assert rec["schema"] == "sp_consult/v3"
assert rec["final"]["kind"] == "final_diagnosis"
assert rec["metrics"]["asks_used"] == 1 and rec["metrics"]["workup_turns"] == 1
# the frozen contract is recorded in every episode, so a reader can always
# prove which harness produced a number
b = rec["budgets"]
assert (b["max_asks"], b["max_workup_turns"], b["max_searches"]) == (10, 20, 3)
assert b["prompt_version"] == 3 and b["menu_version"] == 2

# --- 4: menus never advertise an action the validator would reject --------
ep = m.parse_profile(rows[0], cfg)
env = m.Env(cfg, ep)
assert env.validate("order_tests", ["Laboratory/Hematology"],
                    "workup", 3, False) is None
assert env.validate("order_tests", ["Not/AMenuPair"], "workup", 3, False)
assert env.validate("ask", "q?", "workup", 3, False)      # asks close with history

# --- 4b: evidence is served as SINGLE-PANEL CROPS, never composite plates --
# A journal figure carries several studies. This harness serves each record
# its own crop, under an asset id that names the PARENT figure — and under the
# pinned `crops_only` policy it refuses to hand over the uncropped plate when a
# figure has no crop, releasing the written report instead.
import pandas as pd                     # noqa: E402
assert rb.FROZEN["--panel-policy"] == "crops_only", \
    "the frozen contract must pin crops-only evidence"

PCASE = dict(CASE, pmcid="PMC0000002", images=[
    {"image_id": "PMC0000002_img_1", "order": 1, "category": "radiology",
     "local_path": "PMC0000002/fig1.jpg"},
    {"image_id": "PMC0000002_img_2", "order": 2, "category": "radiology",
     "local_path": "PMC0000002/fig2.jpg"}],
    Imaging_Results=[
        {"test_name": "CT abdomen", "modality": "ct", "findings": "Gallstones.",
         "image_id": "PMC0000002_img_1", "panel_id": "FIG1A"},
        {"test_name": "CT chest", "modality": "ct", "findings": "Clear lungs.",
         "image_id": "PMC0000002_img_1", "panel_id": "FIG1B"},
        # figure 2 has no crop: the "part not yet delivered" case
        {"test_name": "MRI abdomen", "modality": "mri", "findings": "Wall oedema.",
         "image_id": "PMC0000002_img_2", "panel_id": "FIG2A"}])
CROPS = TMP / "panels"
(CROPS / "PMC0000002").mkdir(parents=True)
man = []
for pid in ("FIG1A", "FIG1B"):
    rel = f"PMC0000002/fig1__{pid}.jpg"
    (CROPS / rel).write_bytes(b"\xff\xd8\xff\xd9")        # existence is enough
    man.append({"image_id": "PMC0000002_img_1", "panel_id": pid,
                "panel_asset_id": f"PMC0000002_img_1#{pid}", "crop_path": rel})
MAN = TMP / "panel_assets.parquet"
pd.DataFrame(man).to_parquet(MAN, index=False)

cfg_crop = m.Config(profiles=prof, out=TMP / "run", prompt_version=3,
                    prompt_contract=3, menu_version=2, allow_defer=True,
                    panel_assets=MAN, panel_assets_dir=CROPS,
                    panel_policy="crops_only")
ep_p = m.parse_profile(PCASE, cfg_crop)
imaged = [r for r in ep_p.records if r.parent_image_id]
assert len(imaged) == 3
crops = [r for r in imaged if r.panel_status == "crop"]
gaps = [r for r in imaged if r.panel_status == "unbound"]
assert len(crops) == 2 and len(gaps) == 1
for r in crops:
    # EVERY CROP NAMES ITS PARENT: "<image_id>#<panel_id>"
    assert r.asset_id == f"{r.parent_image_id}#{r.panel_id}"
    assert Path(r.asset_path).is_file() and str(CROPS) in r.asset_path
for r in gaps:
    # no crop => no picture. Not the plate, and not silence either: the
    # study's written report is still what comes back
    assert r.asset_id is None and r.asset_path is None
    assert r.parent_image_id == "PMC0000002_img_2" and r.findings
assert not [r for r in imaged
            if r.asset_path and str(cfg_crop.images_dir) in r.asset_path], \
    "crops_only must never serve an uncropped figure"
# a manifest whose ids do not name their parent is refused at load
BAD = TMP / "panel_assets_bad.parquet"
pd.DataFrame([dict(man[0], panel_asset_id="ELSEWHERE#FIG1A")]).to_parquet(
    BAD, index=False)
try:
    m.load_panel_assets(BAD)
    raise AssertionError("a crop that does not name its parent must be refused")
except ValueError as e:
    assert "parent" in str(e)
# coverage is reportable before a run, and strict refuses an incomplete tree
cov = m.panel_coverage([PCASE], cfg_crop)
assert cov["by_status"] == {"crop": 2, "unbound": 1} and cov["crop_rate"] == 0.6667

# --- 5: deterministic scoring, then the reward arithmetic -----------------
kind, _sub = sr.classify_outcome(rec)
assert kind == "dx", kind
# a perfect single-concept match scores 1.0 under Tversky(0.3, 0.7)
perfect = compute_diagnosis_reward(
    {"gt_count": 1, "pred_count": 1,
     "matches": [{"level": "FULL", "gt": "acute cholecystitis",
                  "pred": "acute cholecystitis"}]}, return_details=True)
assert abs(perfect["t_reward"] - 1.0) < 1e-9, perfect["t_reward"]
# ...and a CORE match is the 0.85 rung, not a full credit
core = compute_diagnosis_reward(
    {"gt_count": 1, "pred_count": 1,
     "matches": [{"level": "CORE", "gt": "acute cholecystitis",
                  "pred": "cholecystitis"}]}, return_details=True)
assert 0.0 < core["t_reward"] < perfect["t_reward"], core["t_reward"]
# a miss scores 0.0 (bare scalar when details are not requested)
assert compute_diagnosis_reward(
    {"gt_count": 1, "pred_count": 1, "matches": []}) == 0.0

# --- 6: the summary table the eval chain emits ----------------------------
import run_eval  # noqa: E402
assert run_eval.ontology_backend() in ("local", "missing")
rec["metrics"]["outcome_kind"] = kind
rec["metrics"]["fused_t_reward"] = 1.0
rec["metrics"]["panel"] = {"judges": {
    "gpt-4.1-mini": {"t_reward": 1.0}, "claude-sonnet-5": {"t_reward": 0.85},
    "medgemma-27b": {"t_reward": 1.0}}}
s = run_eval.summarize([rec])
assert s["episodes"] == 1 and s["outcome_kind"] == {"dx": 1}
assert s["pass_at_0.85"] == 1.0 and s["mean_asks"] == 1.0
# no LOJO (2026-08-24): claude-sonnet-5 is not an evaluated arm and the
# MedGemma-27B arm is graded by the full panel, own vote included
import inspect  # noqa: E402
assert "lojo" not in s and "lojo" not in inspect.signature(run_eval.summarize).parameters
assert "--lojo" not in Path(run_eval.__file__).read_text(encoding="utf-8")

print("PACKAGE SMOKE TESTS PASSED "
      f"(ontology backend: {run_eval.ontology_backend()})")
