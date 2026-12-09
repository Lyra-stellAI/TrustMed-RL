"""Deterministic corruption-donor pool (2026-08-29, plan v2 WI-1.1/1.2):
- Config.donor_list -> build_swap_pool returns the file's rows in FILE ORDER,
  resolved against panel_assets_dir, dropping rows whose crop is not on disk;
- a row without a category is refused; a missing file is refused;
- the legacy profile-derived path is untouched when donor_list is None;
- the env's boot census refuses to train when the image channel is on and a
  main category has fewer servable donors than donor_min_per_category, and
  writes episodes/swap_pool.json either way.
Path-agnostic: `python tests/test_donor_pool.py` (no torch, no network)."""
import json
import os
import sys
import tempfile
from pathlib import Path

LH = Path(__file__).resolve().parents[1]
os.environ.setdefault("SP_CONSULT_HOME", str(LH))
sys.path.insert(0, str(LH))
sys.path.insert(0, str(LH / "verl_integration" / "env_package" / "sp_consult"))
import sp_consult as m  # noqa: E402

fails: list[str] = []


def check(cond, msg):
    if not cond:
        fails.append(msg)


tmp = Path(tempfile.mkdtemp(prefix="donor_pool_"))
crops = tmp / "Image"
for rel in ("PMCA/a1.jpg", "PMCB/b1.jpg", "PMCC/c1.jpg"):
    (crops / rel).parent.mkdir(parents=True, exist_ok=True)
    (crops / rel).write_bytes(b"x")
rows = [
    {"pmcid": "PMCB", "crop_path": "PMCB/b1.jpg", "category": "pathology"},
    {"pmcid": "PMCA", "crop_path": "PMCA/a1.jpg", "category": "radiology"},
    {"pmcid": "PMCZ", "crop_path": "PMCZ/missing.jpg", "category": "radiology"},   # not on disk
    {"pmcid": "PMCC", "crop_path": "PMCC/c1.jpg", "category": "clinical_photo"},
]
donors = tmp / "donors.jsonl"
donors.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

cfg = m.Config(profiles=tmp / "p.parquet", out=tmp / "out", panel_assets_dir=crops,
               donor_list=donors, corrupt_rate=1.0)
pool = m.build_swap_pool([{"pmcid": "PMCX", "images": []}], cfg)
check([p[0] for p in pool] == ["PMCB", "PMCA", "PMCC"], f"file order kept, missing file dropped: {pool}")
check(all(Path(p[1]).is_file() for p in pool), "every pool path exists")
check([p[2] for p in pool] == ["pathology", "radiology", "clinical_photo"], "categories carried")
check(pool == m.build_swap_pool([], cfg), "pool is independent of the profile rows (pure function of the file)")

bad = tmp / "bad.jsonl"
bad.write_text(json.dumps({"pmcid": "PMCA", "crop_path": "PMCA/a1.jpg"}) + "\n", encoding="utf-8")
try:
    m.build_swap_pool([], m.Config(profiles=tmp / "p.parquet", out=tmp / "out",
                                   panel_assets_dir=crops, donor_list=bad))
    fails.append("a donor row without a category must be refused")
except ValueError:
    pass
try:
    m.build_swap_pool([], m.Config(profiles=tmp / "p.parquet", out=tmp / "out",
                                   panel_assets_dir=crops, donor_list=tmp / "nope.jsonl"))
    fails.append("a missing donor file must be refused")
except FileNotFoundError:
    pass

# legacy path: no donor_list -> profile-derived pool (whole_figure branch, no manifest)
imgs = tmp / "imgs"
(imgs / "PMCL").mkdir(parents=True)
(imgs / "PMCL" / "l1.jpg").write_bytes(b"x")
legacy_cfg = m.Config(profiles=tmp / "p.parquet", out=tmp / "out", images_dir=imgs)
legacy = m.build_swap_pool([{"pmcid": "PMCL", "images": [{"image_id": "PMCL_img_1", "local_path": "PMCL/l1.jpg",
                                                          "category": "radiology"}]}], legacy_cfg)
check(legacy == [("PMCL", str(imgs / "PMCL/l1.jpg"), "radiology")], f"legacy pool unchanged: {legacy}")

# P8 (2026-08-30): a validation env binds from a held-out donor file when configured
import envs as E  # noqa: E402
check(E.pick_donor_list(True, Path("shared.jsonl"), Path("val.jsonl")) == Path("shared.jsonl"),
      "a TRAIN env ignores donor_list_val")
check(E.pick_donor_list(False, Path("shared.jsonl"), Path("val.jsonl")) == Path("val.jsonl"),
      "a VAL env takes the held-out file")
check(E.pick_donor_list(False, Path("shared.jsonl"), None) == Path("shared.jsonl"),
      "a VAL env without a val file keeps the shared one (pre-P8 packs)")
check(E.pick_donor_list(True, Path("shared.jsonl"), None) == Path("shared.jsonl"), "train, no val file")

# the env's boot census (bare instance: no verl, no judge, no network)
env = object.__new__(E.SpConsultMultiThreadEnv)
env.donor_list = donors
env.donor_min_per_category = 1
env.out_root = tmp / "episodes"
env.is_train = True
env.swap_pool = pool
env._donor_census(cfg)
census = json.loads((tmp / "episodes" / "swap_pool.json").read_text(encoding="utf-8"))
check(census["servable_by_category"] == {"pathology": 1, "radiology": 1, "clinical_photo": 1}, f"census: {census}")
env.donor_min_per_category = 2
try:
    env._donor_census(cfg)
    fails.append("census must refuse a main category under the minimum when the image channel is on")
except RuntimeError as e:
    check("radiology" in str(e), "refusal names the short categories")
env.donor_min_per_category = 0
env._donor_census(cfg)          # opt-out knob -> census only
# a VAL env censuses ITS donor file into swap_pool_val.json
env.is_train = False
env.donor_min_per_category = 1
env._donor_census(cfg)
census_val = json.loads((tmp / "episodes" / "swap_pool_val.json").read_text(encoding="utf-8"))
check(census_val["is_train"] is False and census_val["pool_rows"] == len(pool),
      f"val census written to swap_pool_val.json: {census_val}")

if fails:
    print("FAILED:\n - " + "\n - ".join(fails))
    sys.exit(1)
print("donor pool: PASSED (file order, existence filter, category/file refusals, legacy path unchanged, boot census + refusal)")
