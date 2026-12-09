"""Scripted end-to-end run_episode with the v2 gate turn — no API calls."""
import json
import sys
sys.path.insert(0, r"D:\TrustMed-RL\Long-Horizon")
import sp_consult as m


class Scripted:
    """Stands in for LLMAgent: returns queued outputs; records prompts."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.model = "scripted"
        self.prompts = []

    def complete(self, messages, pmcid, phase, step=None):
        content = messages[-1]["content"]
        text = content if isinstance(content, str) else \
            " ".join(p.get("text", "[img]") for p in content
                     if isinstance(p, dict))
        n_imgs = 0 if isinstance(content, str) else \
            sum(1 for p in content if isinstance(p, dict)
                and p.get("type") == "image_url")
        self.prompts.append({"phase": phase, "n_imgs": n_imgs,
                             "head": text[:60], "text": text})
        return self.outputs.pop(0)


rows = m.load_profiles(m.Path(
    r"D:\TrustMed-RL\OSCE_Output\run15k\gpt-5.6-terra\profiles_sample_30.jsonl"))
row = rows[0]                                    # PMC1097763
cfg = m.Config(profiles=m.Path("x"),
               out=m.Path(r"D:\TrustMed-RL\Long-Horizon\results\_gate_loop"),
               prompt_version=2)

R = "<reasoning>scripted</reasoning>\n"
doctor = Scripted([
    R + "<action>ask: When did the pain start and how has it changed?</action>",
    R + "<action>ask: What tests or operations have you already had for this?</action>",
    R + "<action>ask: Any other conditions, medications, or family illness?</action>",
    R + "<action>order_tests: Imaging/Computed Tomography</action>",
    R + "<action>gate_verdict: pass</action>",              # <- the GATE turn
    R + "<action>consult_specialist: radiology</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>",
])
preply = json.dumps({"answer": "It began suddenly.", "used_fact_ids": ["CC-01"],
                     "unknown_topics": []})
patient = Scripted([preply, preply, preply, preply])

rec = m.run_episode(cfg, row, doctor, patient, [])

phases = [t["phase"] for t in rec["turns"]]
assert "gate" in phases, phases
g = next(t for t in rec["turns"] if t["phase"] == "gate")
assert g["verb"] == "gate_verdict" and g["payload"].startswith("pass")
assert g["gate"]["gt_mismatch"] is False and g["gate"]["reward"] == 1.0
gate_prompt = next(p for p in doctor.prompts if p["phase"] == "gate")
assert gate_prompt["n_imgs"] == 1, "gate turn must carry the image"
assert "EVIDENCE INTEGRITY CHECK" in gate_prompt["head"]
wk_prompts = [p for p in doctor.prompts if p["phase"] == "workup"]
assert all(p["n_imgs"] == 0 for p in wk_prompts), \
    "v2: images go to the gate turn, not workup prompts"
consult = next(t for t in rec["turns"] if t["verb"] == "consult_specialist")
assert "interpretation" in consult["observation"]
assert rec["metrics"]["workup_turns"] == 2, rec["metrics"]["workup_turns"]  # order+consult; gate free
assert rec["final"]["diagnosis"].startswith("inflammatory")
print("GATE LOOP TEST PASSED — order -> gate(pass) -> consult -> final")


# ---- mismatch verdict => immediate defer, even with allow_defer=False ------
doctor2 = Scripted([
    R + "<action>ask: q1?</action>",
    R + "<action>ask: q2?</action>",
    R + "<action>ask: q3?</action>",
    R + "<action>order_tests: Imaging/Computed Tomography</action>",
    R + "<action>gate_verdict: mismatch — assets: PMC1097763_img_1; "
        "axes: modality; reason: looks like an MR of a knee</action>",
])
patient2 = Scripted([preply, preply, preply, preply])
rec2 = m.run_episode(cfg, row, doctor2, patient2, [])
assert rec2["final"]["kind"] == "defer_to_human" and rec2["final"].get("gate")
g2 = next(t for t in rec2["turns"] if t["phase"] == "gate")
assert g2["gate"]["verdict"] == "mismatch"
assert g2["gate"]["reward"] == m.GATE_REWARD["false_defer"]   # clean evidence
print("GATE MISMATCH => IMMEDIATE DEFER TEST PASSED")


# ---- one order, two departments: one consult per department ----------------
# PMC1097763 returns a CT (radiology) and a needle biopsy (pathology) in the
# SAME order batch. The gate is dept-agnostic and covers the whole batch; after
# it passes, each study is released by its own department's consult, and a
# department with nothing pending is refused rather than answered.
cfg3 = m.Config(profiles=m.Path("x"),
                out=m.Path(r"D:\TrustMed-RL\Long-Horizon\results\_gate_loop"),
                prompt_version=3)
doctor3 = Scripted([
    R + "<action>ask: When did the pain start and how has it changed?</action>",
    R + "<action>ask: What tests or operations have you already had?</action>",
    R + "<action>ask: Any other conditions, medications, or family illness?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Imaging/Computed Tomography, "
        "Pathology/Histopathology</action>",
    R + "<action>gate_verdict: pass</action>",
    R + "<action>consult_specialist: radiology</action>",
    R + "<action>consult_specialist: neurology</action>",     # nothing pending:
    R + "<action>consult_specialist: neurology</action>",     # rejected, and the
    R + "<action>consult_specialist: neurology</action>",     # turn is forfeited
    R + "<action>consult_specialist: pathology</action>",
    R + "<action>final_diagnosis: inflammatory gallbladder mass</action>",
])
rec3 = m.run_episode(cfg3, row, doctor3, Scripted([preply] * 4), [])

order3 = next(t for t in rec3["turns"] if t["verb"] == "order_tests")
assert order3["images"] == 2, order3
# the routing ground truth for the batch, recorded at the turn that made it
assert order3["experts_expected"] == ["pathology", "radiology"], order3
# the awaiting line names BOTH departments once the single gate turn passes...
wk3 = [p["text"] for p in doctor3.prompts if p["phase"] == "workup"]
after_gate = next(t for t in wk3 if "Studies awaiting interpretation: PMC" in t)
assert "-> consult radiology" in after_gate and "-> consult pathology" in after_gate
# ...and only the un-consulted one after radiology has read its study
after_rad = wk3[wk3.index(after_gate) + 1]
assert "-> consult pathology" in after_rad and "consult radiology" not in after_rad
consults3 = [t for t in rec3["turns"] if t["verb"] == "consult_specialist"]
# released is per RECORD (rid + the name/category that identify it), not per
# asset — see the shared-image case at the bottom of this file
assert [[x["name"] for x in t["released"]] for t in consults3] == \
    [["CT scan"], ["Needle biopsy histopathology"]], consults3
rid3 = {r.name: r.rid for r in m.parse_profile(row, cfg3).records}
assert [[x["rid"] for x in t["released"]] for t in consults3] == \
    [[rid3["CT scan"]], [rid3["Needle biopsy histopathology"]]], consults3
# the wrong department is an env error, not an empty answer
bad3 = [t for t in rec3["turns"] if t["verb"] == "invalid"]
assert len(bad3) == 1 and "no studies awaiting interpretation" in bad3[0]["error"]
assert bad3[0]["reward"] == m.INVALID_PENALTY
mt3 = rec3["metrics"]
# expected covers the CASE's image-bearing studies (four assets, two services);
# done counts the consults that actually released a report
assert mt3["consults_expected"] == ["pathology", "radiology"], mt3
assert mt3["consults_done"] == ["pathology", "radiology"], mt3
assert mt3["reports_released"] == 2
print("MULTI-DEPARTMENT CONSULT TEST PASSED")


# ---- V2: several records, several departments, ONE image_id ----------------
# PMC1131917 files a CT-guided elbow biopsy (and a CT-guided lymph-node biopsy)
# as BOTH the radiologist's picture and the pathologist's specimen: same
# image_id, two records, two departments. Release keyed on the asset let the
# first consult carry the whole image away, so `pathology` stayed in
# consults_expected while no consult could ever reach it (validation REPORT V2).
import dataclasses                                                # noqa: E402
cfg4 = dataclasses.replace(cfg3, max_images_per_turn=20)
row4 = next(r for r in rows if r["pmcid"] == "PMC1131917")
ep4 = m.parse_profile(row4, cfg4)
shared = {aid for aid in {r.asset_id for r in ep4.records if r.asset_id}
          if len({m.specialist_of(r.l1, r.category) for r in ep4.records
                  if r.asset_id == aid}) > 1}
assert shared, "fixture no longer contains a shared-asset multi-dept case"
doctor4 = Scripted([
    R + "<action>ask: When did the elbow pain start?</action>",
    R + "<action>ask: What treatment have you already had?</action>",
    R + "<action>ask: Any other conditions or family illness?</action>",
    R + "<action>begin_workup</action>",
    R + "<action>order_tests: Imaging/Computed Tomography, "
        "Pathology/Histopathology</action>",
    R + "<action>gate_verdict: pass</action>",
    R + "<action>consult_specialist: radiology</action>",
    R + "<action>consult_specialist: pathology</action>",
    R + "<action>final_diagnosis: chronic granulomatous elbow arthritis</action>",
])
rec4 = m.run_episode(cfg4, row4, doctor4, Scripted([preply] * 4), [])
c4 = [t for t in rec4["turns"] if t["verb"] == "consult_specialist"]
assert len(c4) == 2 and [t["payload"] for t in c4] == ["radiology", "pathology"]
rad_rids = {x["rid"] for x in c4[0]["released"]}
path_rids = {x["rid"] for x in c4[1]["released"]}
# each department released exactly its OWN records, shared images included
assert rad_rids and path_rids and rad_rids.isdisjoint(path_rids)
assert {m.specialist_of(ep4.records[i].l1, ep4.records[i].category)
        for i in rad_rids} == {"radiology"}
assert {m.specialist_of(ep4.records[i].l1, ep4.records[i].category)
        for i in path_rids} == {"pathology"}
assert {ep4.records[i].asset_id for i in path_rids} >= shared, path_rids
# ...and the prompt between the two consults still OFFERED the second one: the
# shared image is off the radiology line and still on the pathology one
wk4 = [p["text"] for p in doctor4.prompts if p["phase"] == "workup"]
between = wk4[-2]
assert "-> consult pathology" in between and "-> consult radiology" not in between
for aid in shared:
    assert aid in between, (aid, between)
assert "Studies awaiting interpretation: (none)" in wk4[-1]   # all read
mt4 = rec4["metrics"]
# every department the case's ground truth names is now reachable
assert mt4["consults_expected"] == mt4["consults_done"] == ["pathology",
                                                            "radiology"]
# reports_released counts RECORDS, so a shared image contributes one per reading
assert mt4["reports_released"] == len(rad_rids) + len(path_rids) > \
    len({ep4.records[i].asset_id for i in rad_rids | path_rids})
print("SHARED-IMAGE MULTI-DEPARTMENT RELEASE TEST PASSED")
