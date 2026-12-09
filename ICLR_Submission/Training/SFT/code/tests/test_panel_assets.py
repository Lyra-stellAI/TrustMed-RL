"""Panel-assets overlay tests: parse resolution, serving, corruption GT,
prompt selection, replay backcompat surfaces. Style of test_v4_redesign.py:
module-level asserts over the 30-row profile sample + synthetic crops."""
import json
import sys
import tempfile

import pandas as pd
from PIL import Image

sys.path.insert(0, r"D:\TrustMed-RL\Long-Horizon")
import sp_consult as m
import export_sft as x
import qc_filter as qc
import viewer_assets as va

PROFILES = m.Path(
    r"D:\TrustMed-RL\OSCE_Output\run15k\gpt-5.6-terra\profiles_sample_30.jsonl")
rows = m.load_profiles(PROFILES)

# --- pick a case with a multi-panel figure (>=2 distinct panel_ids on one
# image_id) so the overlay has something to separate ---------------------------
target_row, target_img, target_panels = None, None, None
for row in rows:
    by_img: dict[str, set[str]] = {}
    for section in ("Laboratory_Test_Results", "Physiologic_Test_Results",
                    "Imaging_Results", "Pathology_Results"):
        for it in m._as_list(m._j(row.get(section)) or []):
            if it.get("image_id") and it.get("panel_id"):
                by_img.setdefault(it["image_id"], set()).add(str(it["panel_id"]))
    for img, pids in by_img.items():
        if len(pids) >= 2:
            target_row, target_img, target_panels = row, img, sorted(pids)
            break
    if target_row is not None:
        break
assert target_row is not None, "sample has no multi-panel figure"

# --- synthetic frozen artifact: manifest parquet + crop files ----------------
TMP = m.Path(tempfile.mkdtemp())
CROPS = TMP / "panels"
pmcid = target_row["pmcid"]
(CROPS / pmcid).mkdir(parents=True)
man_rows = []
for i, pid in enumerate(target_panels):
    rel = f"{pmcid}/fig__{pid}.jpg"
    Image.new("RGB", (60 + i, 50), (40, 40, 40)).save(CROPS / rel, "JPEG")
    man_rows.append({"image_id": target_img, "panel_id": pid,
                     "panel_asset_id": f"{target_img}#{pid}",
                     "crop_path": rel, "bbox": "[0,0,60,50]",
                     "source_order": i + 1, "src_sha1": "s", "registry_sha1": "r",
                     "detector_version": 1})
MAN = TMP / "panel_assets.parquet"
pd.DataFrame(man_rows).to_parquet(MAN, index=False)

cfg_p = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                 prompt_contract=3, panel_assets=MAN, panel_assets_dir=CROPS)
cfg_plain = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                     prompt_contract=3)

# --- A: overlay resolves panel records to their own crop asset ---------------
ep_p = m.parse_profile(target_row, cfg_p)
panel_recs = [r for r in ep_p.records
              if r.asset_id and r.asset_id.startswith(f"{target_img}#")]
assert {r.asset_id for r in panel_recs} == \
    {f"{target_img}#{p}" for p in target_panels
     if any(r.panel_id == p and r.asset_id for r in ep_p.records)}
for r in panel_recs:
    assert r.asset_path.endswith(f"fig__{r.panel_id}.jpg")
    assert m.Path(r.asset_path).exists()
    assert r.panel_id in target_panels and r.panel_modality is not None
# records on OTHER figures still resolve to the original tree
others = [r for r in ep_p.records
          if r.asset_id and not r.asset_id.startswith(f"{target_img}#")]
for r in others:
    assert "#" not in r.asset_id and str(cfg_p.images_dir) in r.asset_path

# --- B: no manifest => byte-identical to the pre-overlay shape ---------------
ep_0 = m.parse_profile(target_row, cfg_plain)
assert all("#" not in (r.asset_id or "") for r in ep_0.records)
assert [r.asset_id for r in ep_0.records] == \
    [(r.asset_id.split("#")[0] if r.asset_id else r.asset_id)
     for r in ep_p.records]
# panel metadata is carried either way (additive fields, no serving effect)
assert any(r.panel_id for r in ep_0.records)

# --- C: missing crop file fails open to the whole figure ---------------------
MAN2 = TMP / "panel_assets_hole.parquet"
hole = [dict(r) for r in man_rows]
hole[0]["crop_path"] = f"{pmcid}/does_not_exist.jpg"
pd.DataFrame(hole).to_parquet(MAN2, index=False)
cfg_hole = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                    prompt_contract=3, panel_assets=MAN2, panel_assets_dir=CROPS)
ep_h = m.parse_profile(target_row, cfg_hole)
missing_pid = man_rows[0]["panel_id"]
for r in ep_h.records:
    if r.panel_id == missing_pid and r.asset_id:
        assert "#" not in r.asset_id          # fell back to the original figure
    if r.panel_id and r.panel_id != missing_pid and r.asset_id \
            and r.panel_id in target_panels:
        assert "#" in r.asset_id              # siblings still serve their crop

# --- D: contract guard — panel assets below contract 3 refuse loudly ---------
cfg_bad = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                   prompt_contract=1, panel_assets=MAN, panel_assets_dir=CROPS)
try:
    m.parse_profile(target_row, cfg_bad)
    raise AssertionError("panel_assets under contract 1 must raise")
except ValueError as e:
    assert "prompt_contract" in str(e)

# --- E: attach plan separates panels, dedupes same-panel records -------------
env = m.Env(cfg_p, ep_p)
r1, r2 = panel_recs[0], panel_recs[1]
plan = env._attach_plan(["X"], lambda c: [r1, r2])
assert [p.asset_id for p in plan] == [r1.asset_id, r2.asset_id]   # two figures now
plan_same = env._attach_plan(["X"], lambda c: [r1, r1])
assert len(plan_same) == 1                                        # same panel: one

# --- F: gate asset list groups claims per PANEL ------------------------------
ident = lambda a: a or "?"                                        # noqa: E731
gl = m.gate_asset_list(ident, [r1, r2], serving_version=2)
assert r1.asset_id in gl and r2.asset_id in gl
gl_same = m.gate_asset_list(ident, [r1, r1], serving_version=2)
assert gl_same.count(r1.asset_id) == 1

# --- G: gate ground truth is panel-keyed for free ----------------------------
corr = {"channel": "image", "asset_id": r1.asset_id, "axes": ["modality"],
        "kind": "gate_engine"}
gt, axes = m.gate_ground_truth(corr, [r1, r2])
assert gt is True and axes == ["modality"]
gt2, axes2 = m.gate_ground_truth(corr, [r2])                      # sibling panel batch
assert gt2 is False and axes2 == []

# --- H: gate template selection ----------------------------------------------
crop_sentence = "single panels cropped"
assert crop_sentence in m.gate_template(cfg_p)
assert crop_sentence not in m.gate_template(cfg_plain)            # C3 bytes frozen
assert m.gate_template(cfg_plain) == m.GATE_TEMPLATE_C3
cfg_c2 = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=2)
assert m.gate_template(cfg_c2) == m.GATE_TEMPLATE

# --- I: loader memo + sha ----------------------------------------------------
pa1, pa2 = m.load_panel_assets(MAN), m.load_panel_assets(MAN)
assert pa1 is pa2 and len(pa1["sha1"]) == 40
assert pa1["map"][(target_img, target_panels[0])]["panel_asset_id"] == \
    f"{target_img}#{target_panels[0]}"

# --- J: export path map resolves panel assets + corruption override ----------
rec_budget = {"budgets": {"panel_assets": str(MAN),
                          "panel_assets_dir": str(CROPS),
                          "serving_version": 2, "prompt_contract": 3},
              "corruption": None}
paths = x.asset_paths_for(rec_budget, target_row, cfg_p)
assert paths[r1.asset_id].endswith(f"fig__{r1.panel_id}.jpg")
assert target_img in paths                                        # figure id kept too
rec_corr = dict(rec_budget)
rec_corr["corruption"] = {"asset_id": r1.asset_id, "swap_path": "SWAP.jpg"}
assert x.asset_paths_for(rec_corr, target_row, cfg_p)[r1.asset_id] == "SWAP.jpg"

# --- K: config rebuild from budgets (replay surface) -------------------------
cfg_rb = qc.config_from_budgets(rec_budget, m.Path("x"), m.Path("x"))
assert str(cfg_rb.panel_assets) == str(MAN) \
    and str(cfg_rb.panel_assets_dir) == str(CROPS)
cfg_old = qc.config_from_budgets({"budgets": {"serving_version": 2}},
                                 m.Path("x"), m.Path("x"))
assert cfg_old.panel_assets is None                               # old records: no overlay

# --- L: viewer helpers -------------------------------------------------------
assert va.panel_paths_of({"budgets": {}}) == {}
pp = va.panel_paths_of(rec_budget)
assert pp[r1.asset_id]["path"].endswith(f"fig__{r1.panel_id}.jpg")
sp = va.served_paths(m._as_list(m._j(target_row.get("images")) or []),
                     cfg_p.images_dir, None, panels=pp)
assert sp[r1.asset_id] == pp[r1.asset_id]["path"]
assets = va.build_case_assets(m._as_list(m._j(target_row.get("images")) or []),
                              cfg_p.images_dir, panels=pp)
assert r1.asset_id in assets and r1.panel_id in (assets[r1.asset_id]["label"] or "")

# --- M: crops_only NEVER serves an uncropped plate ---------------------------
# PARTIAL DELIVERY FIXTURE: a manifest that covers every panel but the last, so
# the case carries both a bound record and an unbound one — the state a crop
# delivery leaves the corpus in until it is complete. Under crops_only the
# unbound record must lose its picture and keep everything else.
MAN_PART = TMP / "panel_assets_partial.parquet"
pd.DataFrame(man_rows[:-1]).to_parquet(MAN_PART, index=False)
cfg_only = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                    prompt_contract=3, panel_assets=MAN_PART,
                    panel_assets_dir=CROPS, panel_policy="crops_only")
ep_only = m.parse_profile(target_row, cfg_only)
imgroot = str(cfg_only.images_dir).lower()
assert not [r for r in ep_only.records
            if r.asset_path and imgroot in r.asset_path.lower()], \
    "crops_only served a whole figure"
withheld = [r for r in ep_only.records if r.panel_status == "unbound"]
assert withheld, "sample has no unbound figure to withhold"
for r in withheld:
    assert r.asset_id is None and r.asset_path is None
    # the STUDY is still returned — only the picture is refused. The serving
    # loop releases `findings` for any record with no attachable path.
    assert r.parent_image_id and r.panel_id
served = [r for r in ep_only.records if r.panel_status == "crop"]
assert served and all(r.asset_path.endswith(f"fig__{r.panel_id}.jpg")
                      for r in served)

# --- N: every served crop names its PARENT figure ----------------------------
for r in served:
    assert r.asset_id == f"{r.parent_image_id}#{r.panel_id}" == \
        f"{target_img}#{r.panel_id}"
# ...and a manifest whose ids do not decompose is rejected at load, not served
MAN3 = TMP / "panel_assets_orphan.parquet"
orphan = [dict(r) for r in man_rows]
orphan[0]["panel_asset_id"] = "SOME_OTHER_FIGURE#" + orphan[0]["panel_id"]
pd.DataFrame(orphan).to_parquet(MAN3, index=False)
try:
    m.load_panel_assets(MAN3)
    raise AssertionError("a crop that does not name its parent must be refused")
except ValueError as e:
    assert "parent" in str(e)

# --- O: whole_figure is still the fail-open, and the default -----------------
assert m.Config(profiles=m.Path("x"), out=m.Path("x")).panel_policy == \
    "whole_figure"                      # absent from budgets => the old shape
ep_fo = m.parse_profile(target_row, m.Config(
    profiles=m.Path("x"), out=m.Path("x"), prompt_version=3, prompt_contract=3,
    panel_assets=MAN_PART, panel_assets_dir=CROPS,
    panel_policy="whole_figure"))
assert all(r.asset_path and imgroot in r.asset_path.lower()
           for r in ep_fo.records if r.panel_status == "unbound")
# no manifest at all: no status, no parent-derived ids, the pre-overlay shape
assert all(r.panel_status is None for r in ep_0.records)

# --- P: coverage + strict ----------------------------------------------------
cov = m.panel_coverage([target_row], cfg_only)
assert cov["by_status"]["crop"] == len(served)
assert cov["by_status"]["unbound"] == len(withheld)
assert cov["cases_imaged"] == 1 and cov["cases_partially_cropped"] == 1
cfg_strict = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                      prompt_contract=3, panel_assets=MAN_PART,
                      panel_assets_dir=CROPS, panel_policy="strict")
try:
    m.panel_preflight([target_row], cfg_strict)
    raise AssertionError("strict must refuse an incomplete crop tree")
except SystemExit as e:
    assert "strict" in str(e)
# ...and the COMPLETE manifest passes strict on the same case: the delivery
# landing is the only thing that has to change for the gate to open
cfg_strict_full = m.Config(profiles=m.Path("x"), out=m.Path("x"),
                           prompt_version=3, prompt_contract=3,
                           panel_assets=MAN, panel_assets_dir=CROPS,
                           panel_policy="strict")
assert m.panel_preflight([target_row], cfg_strict_full)["crop_rate"] == 1.0

# --- Q: the corruption donor pool is crops too -------------------------------
# A composite donor under panel serving would be a free tell ("the plate is the
# swap") AND the uncropped image this policy exists to refuse.
pool = m.build_swap_pool([target_row], m.Config(
    profiles=m.Path("x"), out=m.Path("x"), prompt_version=3, prompt_contract=3,
    panel_assets=MAN, panel_assets_dir=CROPS, panel_policy="crops_only",
    corrupt_rate=0.5))
assert pool and not [p for p in pool if imgroot in p[1].lower()]
assert all(str(CROPS).lower() in p[1].lower() for p in pool)
# ...and with no manifest it is the original whole-figure pool, unchanged
pool0 = m.build_swap_pool(rows, m.Config(profiles=m.Path("x"), out=m.Path("x"),
                                         corrupt_rate=0.5))
assert pool0 and all(imgroot in p[1].lower() for p in pool0)

# --- R: policy survives the replay round trip --------------------------------
rec_only = {"budgets": {"panel_assets": str(MAN), "panel_assets_dir": str(CROPS),
                        "panel_policy": "crops_only", "serving_version": 2,
                        "prompt_contract": 3},
            "corruption": None}
assert qc.config_from_budgets(rec_only, m.Path("x"),
                              m.Path("x")).panel_policy == "crops_only"
# a record collected BEFORE the policy existed replays as the fail-open
assert qc.config_from_budgets(rec_budget, m.Path("x"),
                              m.Path("x")).panel_policy == "whole_figure"

# --- S: group columns serve sibling panels as ONE integrated study -----------
# Two panels of the same (test, modality) on one figure are one piece of
# evidence: the manifest's group columns point both at one stitched image
# under one asset id, so they cost one budget slot and get one gate verdict.
GID = "".join([target_panels[0]] + [p[len(target_panels[0]) - 1:]
                                    for p in target_panels[1:2]])  # e.g. FIG1AB
grp_rel = f"{pmcid}/fig__{GID}.jpg"
Image.new("RGB", (120, 50), (40, 40, 40)).save(CROPS / grp_rel, "JPEG")
grp_rows = [dict(r) for r in man_rows]
for r in grp_rows[:2]:
    r.update(group_id=GID, group_asset_id=f"{target_img}#{GID}",
             group_crop_path=grp_rel, group_crop_sha1="g")
MAN_G = TMP / "panel_assets_grouped.parquet"
pd.DataFrame(grp_rows).to_parquet(MAN_G, index=False)
cfg_g = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                 prompt_contract=3, panel_assets=MAN_G, panel_assets_dir=CROPS)
ep_g = m.parse_profile(target_row, cfg_g)
in_group = [r for r in ep_g.records if r.panel_id in target_panels[:2]
            and r.asset_id]
assert in_group and {r.asset_id for r in in_group} == {f"{target_img}#{GID}"}
assert all(r.asset_path.endswith(f"fig__{GID}.jpg") for r in in_group)
assert all(r.parent_image_id == target_img for r in in_group)  # '#' recovery
ungrouped = [r for r in ep_g.records if r.panel_id in target_panels[2:]
             and r.asset_id]
for r in ungrouped:                       # siblings outside the group: own crop
    assert r.asset_id == f"{target_img}#{r.panel_id}"

# one budget slot and one gate claim for the whole group
env_g = m.Env(cfg_g, ep_g)
if len(in_group) >= 2:
    plan_g = env_g._attach_plan(["X"], lambda c: in_group[:2])
    assert len(plan_g) == 1
    gl_g = m.gate_asset_list(lambda a: a or "?", in_group[:2],
                             serving_version=2)
    assert gl_g.count(in_group[0].asset_id) == 1

# the donor pool face: a grouped panel donates its stitched study image, once
pa_g = m.load_panel_assets(MAN_G)
assert pa_g["by_image"][target_img].count(grp_rel) == 1
assert all(x == grp_rel or not x.endswith(f"__{GID}.jpg")
           for x in pa_g["by_image"][target_img])

# --- T: a missing group image falls back to the panel's own crop --------------
grp_hole = [dict(r) for r in grp_rows]
for r in grp_hole[:2]:
    r["group_crop_path"] = f"{pmcid}/group_gone.jpg"
MAN_GH = TMP / "panel_assets_grouphole.parquet"
pd.DataFrame(grp_hole).to_parquet(MAN_GH, index=False)
cfg_gh = m.Config(profiles=m.Path("x"), out=m.Path("x"), prompt_version=3,
                  prompt_contract=3, panel_assets=MAN_GH,
                  panel_assets_dir=CROPS)
ep_gh = m.parse_profile(target_row, cfg_gh)
for r in ep_gh.records:
    if r.panel_id in target_panels[:2] and r.asset_id:
        assert r.asset_id == f"{target_img}#{r.panel_id}"   # panel crop again
        assert r.asset_path.endswith(f"fig__{r.panel_id}.jpg")

# --- U: a group id that does not name its parent is refused at load -----------
grp_bad = [dict(r) for r in grp_rows]
grp_bad[0]["group_asset_id"] = "SOME_OTHER_FIGURE#" + GID
MAN_GB = TMP / "panel_assets_groupbad.parquet"
pd.DataFrame(grp_bad).to_parquet(MAN_GB, index=False)
try:
    m.load_panel_assets(MAN_GB)
    raise AssertionError("a group that does not name its parent must be refused")
except ValueError as e:
    assert "parent" in str(e)

print("test_panel_assets: all assertions passed")
