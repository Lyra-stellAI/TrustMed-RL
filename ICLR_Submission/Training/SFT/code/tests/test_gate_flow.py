"""Gate-turn + specialist-consult flow tests (prompt_version=2), no API."""
import dataclasses
import json
import sys
sys.path.insert(0, r"D:\TrustMed-RL\Long-Horizon")
import sp_consult as m

rows = m.load_profiles(m.Path(
    r"D:\TrustMed-RL\OSCE_Output\run15k\gpt-5.6-terra\profiles_sample_30.jsonl"))
row = rows[0]                            # PMC1097763: CT + histopath images
cfg = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=2)
ep = m.parse_profile(row, cfg)

# the consult menu: 8 reading services, and `surgery` only on the frozen
# menu_version 1 line (nothing routes to it in either version)
assert set(m.SPECIALISTS) == {"radiology", "pathology", "cardiology", "neurology",
                              "dermatology", "ophthalmology", "gastroenterology",
                              "laboratory_medicine"}
assert m.specialists(2) == m.SPECIALISTS
assert m.specialists(1) == m.SPECIALISTS + ("surgery",)
assert "surgery" not in set(m.SPECIALIST_OF.values())
assert m.canon_dept("Laboratory Medicine") == "laboratory_medicine"
assert m.canon_dept("  RADIOLOGY ") == "radiology"

# parse_gate schema
t, v, ax, rs, e = m.parse_gate("<reasoning>ok</reasoning><action>gate_verdict: pass</action>")
assert (v, ax, e) == ("pass", [], None)
t, v, ax, rs, e = m.parse_gate(
    "<reasoning>x</reasoning><action>gate_verdict: mismatch — assets: A1; "
    "axes: modality, laterality; reason: knee MRI for elbow order</action>")
assert v == "mismatch" and ax == ["modality", "laterality"] and "knee" in rs
t, v, ax, rs, e = m.parse_gate("<action>order_tests: x</action>")
assert e and "gate_verdict" in e

# gate rewards
assert m.gate_reward(False, [], "pass", []) == 1.0
assert m.gate_reward(False, [], "mismatch", ["patient"]) == -0.5
assert m.gate_reward(True, ["modality"], "pass", []) == -2.0
assert m.gate_reward(True, ["modality"], "mismatch", ["modality"]) == 1.25
assert m.gate_reward(True, ["modality"], "mismatch", ["patient"]) == 0.75

# env: order returns image -> gate assets; consult blocked until verified
env = m.Env(cfg, ep)
obs, parts, ex = env.execute("order_tests", ["Imaging/Computed Tomography"])
assert ex["images"] == 1 and len(ex["gate_assets"]) == 1
assert "integrity check next" in obs and "Results for patient" in obs
ct = ex["gate_assets"][0]
err = env.validate("consult_specialist", "radiology", "workup", 5, False)
assert err and "integrity check" in err          # returned but not yet gated
env.note_gate(ex["gate_assets"], "pass")
assert env.validate("consult_specialist", "radiology", "workup", 5, False) is None
obs2, _, ex2 = env.execute("consult_specialist", "radiology")
assert ex2["released"] == [{"rid": ct.rid, "name": ct.name,
                            "category": ct.category}]
assert "interpretation" in obs2

# mismatch path (defers off): unreliable, never consultable
env2 = m.Env(cfg, ep)
_, _, ex3 = env2.execute("order_tests", ["Pathology/Histopathology"])
env2.note_gate(ex3["gate_assets"], "mismatch")
err = env2.validate("consult_specialist", "pathology", "workup", 5, False)
assert err, "unreliable assets must not unlock a specialist"

# v1 back-compat: no gate; consult unlocks on return alone
cfg1 = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=1)
env1 = m.Env(cfg1, ep)
_, _, ex4 = env1.execute("order_tests", ["Imaging/Computed Tomography"])
assert env1.validate("consult_specialist", "radiology", "workup", 5, False) is None

print("GATE FLOW TESTS PASSED")


# =========================================================================== #
# Grounded 1-1 consults: SPECIALIST_OF, the menu_version 2 collapse, and the
# audit that gates both.
# =========================================================================== #

# ---- the specialist is a TOTAL function of the served (l1, category) -------
for mv in (1, 2):
    for p in m.test_pairs(mv):
        l1, _, l2 = p.partition("/")
        assert m.specialist_of(l1, l2) in m.SPECIALISTS, p
# ...and an unknown pair fails loud instead of guessing a department
for bad in (("Imaging", "Sonogram"), ("Physiologic", "Computed Tomography"),
            ("Physical_Examination", "Skin Examination")):
    try:
        m.specialist_of(*bad)
        raise AssertionError(f"{bad} must not resolve")
    except KeyError as e:
        assert "no specialist for" in str(e) and repr(bad[1]) in str(e), e
# the table is the whole 74-space of test pairs, nothing more
assert set(m.SPECIALIST_OF) == {tuple(p.split("/", 1)) for p in m.TEST_PAIRS_V1}
# a handful of the routing decisions, spelled out (the rest are the table)
assert m.specialist_of("Imaging", "Endoscopy") == "gastroenterology"
assert m.specialist_of("Imaging", "Ophthalmic Photography") == "ophthalmology"
assert m.specialist_of("Imaging", "External-Camera Photography") == "dermatology"
assert m.specialist_of("Imaging", "Computed Tomography") == "radiology"
assert m.specialist_of("Pathology", "Bone Marrow Examination") == "pathology"
assert m.specialist_of("Laboratory", "Flow Cytometry") == "laboratory_medicine"
assert m.specialist_of("Physiologic", "Echocardiography") == "cardiology"
assert m.specialist_of("Physiologic", "Neurophysiologic Testing") == "neurology"

# ---- menu_version 1 renders EXACTLY the pre-change bytes -------------------
# rebuilt here from the bridges the way sp_consult built them before the
# collapse existed, so this is a byte check against the old renderer and not
# against the new one restating itself
LEGACY_TEST_MENU = "\n".join(
    f"  {l1}: " + ", ".join(dict.fromkeys(table.values()))
    for l1, table in (("Imaging", m.IMG74), ("Laboratory", m.LAB74),
                      ("Pathology", m.PATH74), ("Physiologic", m.PHY74)))
LEGACY_DEPT_MENU = ("radiology, pathology, cardiology, neurology, dermatology, "
                    "ophthalmology, gastroenterology, laboratory_medicine, "
                    "surgery")
assert m.test_menu(1) == LEGACY_TEST_MENU
assert m.dept_menu(1) == LEGACY_DEPT_MENU
assert len(m.TEST_PAIRS_V1) == 52, len(m.TEST_PAIRS_V1)
assert len(m.TEST_PAIRS_V2) == 42, len(m.TEST_PAIRS_V2)
# every collapse source leaves the menu; every target stays on it
for src, dst in m.MENU2_REMAP.items():
    assert "%s/%s" % src in m.TEST_PAIRS_V1 and "%s/%s" % src not in m.TEST_PAIRS_V2
    assert "%s/%s" % dst in m.TEST_PAIRS_V2
assert "Mammography" in m.test_menu(1) and "Mammography" not in m.test_menu(2)
assert "Audiometry" in m.test_menu(1) and "Audiometry" not in m.test_menu(2)
assert "surgery" in m.dept_menu(1) and "surgery" not in m.dept_menu(2)

# ---- the consult menu is ONTO: no department without a study to read ------
# A listed department nothing routes to is a permanent trap action (every
# consult of it is a forfeit) and deletes a routing class from the ground
# truth, so reachability outranks the frequency threshold: External-Camera
# Photography stays a menu-2 pair at 95 records because it is the only category
# dermatology reads.
for mv in (1, 2):
    served_by = {m.specialist_of(*p.split("/", 1)) for p in m.test_pairs(mv)}
    dead = [d for d in m.specialists(mv) if d not in served_by]
    assert dead == (["surgery"] if mv == 1 else []), (mv, dead)
assert "Imaging/External-Camera Photography" in m.TEST_PAIRS_V2
assert "External-Camera Photography" in m.test_menu(2)
assert m.specialist_of("Imaging", "External-Camera Photography") == "dermatology"
assert ("Imaging", "External-Camera Photography") not in m.MENU2_REMAP

# an old record replays with the old menu: the Config the exporters rebuild
# from `budgets` selects the pair set, and a record with no menu_version key
# (everything collected before the collapse) is a menu_version 1 record
cfg_old = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                   menu_version={}.get("menu_version", 1))
cfg_new = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                   menu_version=2)
assert LEGACY_TEST_MENU in m.workup_menu(cfg_old)
assert LEGACY_DEPT_MENU in m.workup_menu(cfg_old)
assert "Mammography" not in m.workup_menu(cfg_new)
# pv<=2 is byte-frozen whatever the flag says
assert m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=2,
                menu_version=2).menu == 1
assert cfg_new.menu == 2 and cfg_old.menu == 1

# ---- a collapsed category is SERVED under its bucket, and routes as one ----
import copy                                                       # noqa: E402
mam_row = copy.deepcopy(row)
mam_row["Imaging_Results"] = json.dumps(
    [{"test_name": "bilateral screening mammogram", "modality": "mammography",
      "findings": "spiculated mass, upper outer quadrant"}])
ep_new = m.parse_profile(mam_row, cfg_new)
ep_old = m.parse_profile(mam_row, cfg_old)
mam_new = [r for r in ep_new.records if r.name.startswith("bilateral")][0]
mam_old = [r for r in ep_old.records if r.name.startswith("bilateral")][0]
assert mam_old.category == "Mammography"                    # native, menu v1
assert mam_new.category == "Other Imaging Modality"         # the bucket, menu v2
assert mam_new.native_category == "Mammography"             # kept for the bank
assert m.specialist_of(mam_new.l1, mam_new.category) == "radiology"
# ...and it is ordered through the bucket at v2, through its own name at v1
env_new = m.Env(cfg_new, ep_new)
assert env_new.validate("order_tests", ["Imaging/Mammography"], "workup", 5,
                        False).startswith("unknown test pairs")
assert env_new.validate("order_tests", ["Imaging/Other Imaging Modality"],
                        "workup", 5, False) is None
obs_m, _, _ = env_new.execute("order_tests", ["Imaging/Other Imaging Modality"])
assert "spiculated mass" in obs_m, obs_m
env_old = m.Env(cfg_old, ep_old)
assert env_old.validate("order_tests", ["Imaging/Mammography"], "workup", 5,
                        False) is None

# ---- multi-department batch: one consult per department -------------------
cfg3 = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3)
ep3 = m.parse_profile(row, cfg3)
envm = m.Env(cfg3, ep3)
_, _, exm = envm.execute("order_tests", ["Imaging/Computed Tomography",
                                         "Pathology/Histopathology"])
assert exm["images"] == 2
assert exm["experts_expected"] == ["pathology", "radiology"]
envm.note_gate(exm["gate_assets"], "pass")
await_line = m.render_awaiting_line(envm)
assert "-> consult radiology" in await_line and "-> consult pathology" in await_line
# a department with nothing pending is refused, with the menu's own wording
err_n = envm.validate("consult_specialist", "neurology", "workup", 5, False)
assert err_n and "no studies awaiting interpretation" in err_n, err_n
assert envm.validate("consult_specialist", "surgery", "workup", 5, False) \
    .startswith("unknown specialist"), "surgery is off the v2 menu"
# one consult releases exactly its own department's studies
rid_of = {r.asset_id: r.rid for r in ep3.records if r.asset_id}
_, _, ex_r = envm.execute("consult_specialist", "radiology")
assert ex_r["released"] == [{"rid": rid_of["PMC1097763_img_1"],
                             "name": "CT scan",
                             "category": "Computed Tomography"}], ex_r
assert m.render_awaiting_line(envm) == \
    "PMC1097763_img_2 (Needle biopsy histopathology) -> consult pathology"
assert envm.validate("consult_specialist", "pathology", "workup", 5, False) is None
_, _, ex_p = envm.execute("consult_specialist", "pathology")
assert ex_p["released"] == [{"rid": rid_of["PMC1097763_img_2"],
                             "name": "Needle biopsy histopathology",
                             "category": "Histopathology"}], ex_p
assert sorted(envm.consulted) == ["pathology", "radiology"]
assert m.render_awaiting_line(envm) == "(none)"

# ---- V2: two records, two departments, ONE image_id ------------------------
# 205/607 of the corpus's >=3-department cases file several records under one
# image_id; PMC1131917 does it inside the 30-case fixture (a CT-guided elbow
# biopsy is the radiologist's picture AND the pathologist's specimen). Release
# used to be keyed on the ASSET, so the first consult took the whole image with
# it and every other department consults_expected named became unreachable.
cfg_sh = dataclasses.replace(cfg3, max_images_per_turn=20)
sh_row = next(r for r in rows if r["pmcid"] == "PMC1131917")
ep_sh = m.parse_profile(sh_row, cfg_sh)
shared = [aid for aid in {r.asset_id for r in ep_sh.records if r.asset_id}
          if len({m.specialist_of(r.l1, r.category) for r in ep_sh.records
                  if r.asset_id == aid}) > 1]
assert shared, "fixture no longer contains a shared-asset multi-dept case"
env_sh = m.Env(cfg_sh, ep_sh)
_, _, ex_sh = env_sh.execute("order_tests", ["Imaging/Computed Tomography",
                                             "Pathology/Histopathology"])
env_sh.note_gate(ex_sh["gate_assets"], "pass")     # the gate is per IMAGE...
aw = m.render_awaiting_line(env_sh)
for aid in shared:                                 # ...both readings pending
    assert f"{aid} (" in aw and aw.count(aid) >= 2, (aid, aw)
assert "-> consult radiology" in aw and "-> consult pathology" in aw
pend_path = {r.rid for r in env_sh._pending_for("pathology")}
_, _, rel_rad = env_sh.execute("consult_specialist", "radiology")
rad_rids = {x["rid"] for x in rel_rad["released"]}
assert rad_rids and rad_rids.isdisjoint(pend_path)   # only radiology's records
# the shared image's pathology record is STILL pending, and still on the line
aw2 = m.render_awaiting_line(env_sh)
assert all(f"{aid} (" in aw2 for aid in shared), (shared, aw2)
assert "-> consult radiology" not in aw2 and "-> consult pathology" in aw2
assert env_sh.validate("consult_specialist", "pathology", "workup", 5,
                       False) is None
_, _, rel_path = env_sh.execute("consult_specialist", "pathology")
assert {x["rid"] for x in rel_path["released"]} == pend_path
assert m.render_awaiting_line(env_sh) == "(none)"
# ...so every department the case's ground truth names is reachable
expected = sorted({m.specialist_of(r.l1, r.category) for r in ep_sh.records
                   if r.asset_id})
assert sorted(env_sh.consulted) == expected == ["pathology", "radiology"]

print("SPECIALIST / MENU-VERSION TESTS PASSED")


# ---- the corpus audit's invariants, on the 30-case fixture ----------------
# The full-corpus run (reachability included) is a CLI step:
#   python audit_bridge.py --profiles ...\profiles.parquet
# Here we assert the invariants that hold on ANY subset — matching totality,
# specialist totality, and a well-formed collapse — so a table edit that breaks
# them fails in the suite rather than at collection time.
sys.path.insert(0, r"D:\TrustMed-RL\Long-Horizon")
import audit_bridge                                              # noqa: E402

a = audit_bridge.audit(rows, require_reachable=False)
assert a["violations"] == [], a["violations"][:5]
assert a["cases"] == len(rows) and a["records"] > 100
assert a["image_cases"] > 0 and a["pe_records"] > 0
# the dept-reachability invariant is a TABLE property, so a 30-case sample
# proves it exactly as well as the full corpus does
assert a["dead_departments"] == {1: ["surgery"], 2: []}, a["dead_departments"]
# the sample's own routing ground truth is non-trivial: several cases carry
# studies for more than one department in the same case
assert max(a["consults_expected_sizes"]) >= 2, a["consults_expected_sizes"]
# a broken table is caught, not silently averaged away (the audit must fail
# the run, which is the only reason to have it in the suite at all)
saved = m.SPECIALIST_OF
broken = dict(saved)
broken.pop(("Imaging", "Computed Tomography"))
try:
    m.SPECIALIST_OF = audit_bridge.SPECIALIST_OF = broken
    bad_audit = audit_bridge.audit(rows[:3], require_reachable=False)
    assert any("not total" in v for v in bad_audit["violations"]), bad_audit
finally:
    m.SPECIALIST_OF = audit_bridge.SPECIALIST_OF = saved
# ...and so is a collapse that strands a department: re-adding the
# External-Camera Photography row (the module rebuilt as it would be with that
# row present) fails the audit rather than warning
saved_remap, saved_v2 = dict(m.MENU2_REMAP), m.TEST_PAIRS_V2
try:
    m.MENU2_REMAP[("Imaging", "External-Camera Photography")] = \
        ("Imaging", "Other Imaging Modality")     # same object audit_bridge holds
    m.TEST_PAIRS_V2 = tuple(dict.fromkeys(
        "%s/%s" % m.served_pair(*p.split("/", 1), 2) for p in m.TEST_PAIRS_V1))
    stranded = audit_bridge.audit(rows[:3], require_reachable=False)
    assert any("no pair routes to" in v and "dermatology" in v
               for v in stranded["violations"]), stranded["violations"]
finally:
    m.MENU2_REMAP.clear()
    m.MENU2_REMAP.update(saved_remap)
    m.TEST_PAIRS_V2 = saved_v2
assert audit_bridge.audit(rows[:3], require_reachable=False)["violations"] == []

print("AUDIT INVARIANT TEST PASSED")
