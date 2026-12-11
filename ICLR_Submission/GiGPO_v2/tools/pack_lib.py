"""Shared helpers for the RL data builders (build_rl_pool.py, build_pack.py).

Ground rules (Amber 2026-08-30 17:55 EDT, plan section 9 -- superseding the
serve-side half of the 08-29/08-30 single-panel rule; D7/D8 unchanged):
- SERVING and CORRUPTION-ELIGIBILITY are separate axes. The manifest handed to
  a GiGPO/GRPO run serves EVERYTHING a case's records cite: real crops of cut
  figures, whole plates of registry-SINGLE figures, AND whole plates of uncut
  multi-panel figures (`composite_plate`) -- with no figure served both ways
  (a cut figure serves only its crops). `group_*` columns stay dropped (a
  stitched same-study composite is never served). Only the cases the run needs
  -- never a test-split case, never a kept-SFT case;
- a corruption VICTIM or DONOR must be a crop or a SINGLE plate (D7): a
  composite plate is served evidence only. `VICTIM_KINDS` below mirrors
  `sp_consult.VICTIM_SERVING_KINDS` (env-owned; equality is tested);
- corruption donors are drawn deterministically from victim-eligible rows of
  cases outside test / SFT / val / train (sorted candidates, seeded sample,
  per category, one row per case);
- every derived file is content-hashed into pack_manifest.json so the launcher
  can refuse a manifest that is not the one the pack was built from.

Path-agnostic: `GRPO/core` is put on sys.path so sp_consult / sp_consult_gym import.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from pathlib import Path

GRPO_HOME = Path(__file__).resolve().parents[1]
CORE = GRPO_HOME / "core"
os.environ.setdefault("SP_CONSULT_HOME", str(CORE))
if str(CORE) not in sys.path:
    sys.path.insert(0, str(CORE))

GROUP_COLUMNS = ("group_id", "group_asset_id", "group_crop_path", "group_crop_sha1")
MAIN_CATEGORIES = ("radiology", "pathology", "clinical_photo")
EXCLUDED_BUCKETS = ("sft_used",)          # the kept SFT set
EXCLUDED_LABELS = ("pending_evidence",)
# the FROZEN test set (Amber 2026-08-29: never changed, never served to a run):
# baseline_bundle/data/test_pmcids.FROZEN.txt == the tiered split == test, asserted
FROZEN_TEST_DEFAULT = Path("D:/TrustMed-RL/baseline_bundle/data/test_pmcids.FROZEN.txt")
# the panel registry the serving manifest was exported from (code/panel_clean/build_panel_registry.py):
# one row per figure with the detector/annotation status. Its sha1 is the manifest's `registry_sha1`.
REGISTRY_DEFAULT = Path("D:/TrustMed-RL/Dataset/rarearena_runs/panel_registry_v1/panel_registry.parquet")
# Serving kinds (plan section 9, Amber 2026-08-30 17:55 EDT): every pack-manifest
# row is tagged with what it physically is --
#   crop             real crop of a cut (BOUND) figure: crop_sha1 != src_sha1
#   single_plate     whole plate of a registry-SINGLE figure (one semantic panel)
#   composite_plate  whole plate of an uncut multi-panel figure (UNCERTAIN_COUNT /
#                    CONTENT_MISMATCH / UNLABELED_MONTAGE / UNCERTAIN_DETECT):
#                    SERVED as evidence, never a corruption victim or donor
# VICTIM_KINDS mirrors sp_consult.VICTIM_SERVING_KINDS (env-owned; a test
# asserts the two tuples are equal so the tools never import the env module at
# load time).
SERVING_KINDS = ("crop", "single_plate", "composite_plate")
VICTIM_KINDS = ("crop", "single_plate")
SINGLE_PLATE_STATUS = "SINGLE"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_file(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()


def pmcid_of_image_id(image_id: str) -> str:
    """'PMC1097763_img_1' -> 'PMC1097763' (the RareArena image-id contract)."""
    s = str(image_id)
    if "_img_" not in s:
        raise ValueError(f"image_id {s!r} does not follow '<pmcid>_img_<n>'")
    return s.split("_img_", 1)[0]


def as_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:
            return []
    try:
        return list(x)
    except Exception:
        return []


def load_tiered(path: Path):
    import pandas as pd
    cols = ["pmcid", "split", "bucket", "difficulty", "mismatch_eligible", "truthrl_ook",
            "label", "spectrum_rank", "curriculum_score", "profile_n_test_items",
            "n_images", "n_panels"]
    t = pd.read_parquet(path)
    missing = [c for c in cols if c not in t.columns]
    if missing:
        raise SystemExit(f"tiered table {path} lacks columns {missing}")
    return t[cols]


def load_frozen_test(path: Path | None = None) -> set[str]:
    p = Path(path) if path else FROZEN_TEST_DEFAULT
    if not p.is_file():
        raise SystemExit(f"frozen test list not found: {p}")
    return {l.strip() for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}


def forbidden_pmcids(tiered, frozen_test: Path | None = None) -> set[str]:
    """Cases that must never reach a run's image data: the FROZEN test set (the
    file is authoritative; the tiered `split == test` column must agree with it
    or the tiered table has drifted) and the kept SFT set."""
    t = tiered
    frozen = load_frozen_test(frozen_test)
    tiered_test = set(t[t["split"] == "test"]["pmcid"])
    if tiered_test != frozen:
        raise SystemExit(f"tiered split==test ({len(tiered_test)}) != frozen test list ({len(frozen)}): "
                         f"only-tiered {len(tiered_test - frozen)}, only-frozen {len(frozen - tiered_test)}")
    return frozen | set(t[t["bucket"].isin(EXCLUDED_BUCKETS)]["pmcid"])


def rl_candidates(tiered):
    """train_val minus kept-SFT minus pending-evidence, sorted by pmcid."""
    t = tiered
    c = t[(t["split"] == "train_val") & (~t["bucket"].isin(EXCLUDED_BUCKETS))
          & (~t["label"].isin(EXCLUDED_LABELS))]
    return c.sort_values("pmcid").reset_index(drop=True)


def test_label_mix(tiered) -> dict[str, float]:
    te = tiered[tiered["split"] == "test"]
    vc = te["label"].value_counts(normalize=True)
    return {str(k): float(v) for k, v in vc.items() if str(k) not in EXCLUDED_LABELS}


def strip_group_columns(df):
    """Serving manifest -> no stitched-composite serving (group columns dropped).
    NOT yet single-panel: the whole-plate rows of uncut multi-panel figures are
    still in here -- `single_panel_rows` removes those."""
    drop = [c for c in GROUP_COLUMNS if c in df.columns]
    return df.drop(columns=drop)


def load_registry(path: Path | None = None):
    """The panel registry (one row per figure): image_id, pmcid, status, src_sha1."""
    import pandas as pd
    p = Path(path) if path else REGISTRY_DEFAULT
    if not p.is_file():
        raise SystemExit(f"panel registry not found: {p}")
    reg = pd.read_parquet(p, columns=["image_id", "pmcid", "status", "src_sha1"])
    if reg["image_id"].duplicated().any():
        raise SystemExit(f"panel registry {p} has duplicate image_id rows")
    return reg


def single_panel_rows(df, registry):
    """Keep the rows a run may serve / donate / corrupt (single-panel rule):

        crop          a real crop of a cut figure: crop_sha1 != src_sha1
        single_plate  the whole plate of a registry-SINGLE figure (one semantic
                      panel, detector sees one panel): crop_sha1 == src_sha1

    Every other whole-plate row is a multi-panel composite served under a panel
    id (UNCERTAIN_COUNT / CONTENT_MISMATCH / UNLABELED_MONTAGE / UNCERTAIN_DETECT)
    and is dropped. -> (rows with a `serving_kind` column, {status: rows dropped}).
    A manifest row whose figure the registry does not know is a generation
    mismatch between the two files and is refused; so is a SINGLE figure with
    more than one whole-plate row (the registry says one panel, the manifest
    says several)."""
    df = df.reset_index(drop=True)
    status = df["image_id"].map(dict(zip(registry["image_id"], registry["status"])))
    unknown = sorted(set(df["image_id"][status.isna()]))
    if unknown:
        raise SystemExit(f"single_panel_rows: {len(unknown)} manifest figures have no registry row "
                         f"(registry/manifest generation mismatch): {unknown[:5]}")
    whole = df["crop_sha1"] == df["src_sha1"]
    is_single = whole & (status == SINGLE_PLATE_STATUS)
    n_rows = df.groupby("image_id")["image_id"].transform("size")
    contradiction = sorted(set(df["image_id"][is_single & (n_rows > 1)]))
    if contradiction:
        raise SystemExit(f"single_panel_rows: {len(contradiction)} SINGLE figures carry more than one "
                         f"whole-plate row: {contradiction[:5]}")
    keep = (~whole) | is_single
    dropped = {str(k): int(v) for k, v in status[~keep].value_counts().sort_index().items()}
    out = df[keep].copy()
    out["serving_kind"] = ["crop" if not w else "single_plate" for w in whole[keep]]
    return out.reset_index(drop=True), dropped


def serving_rows(df, registry):
    """Tag EVERY manifest row with its `serving_kind` -- nothing dropped (plan
    section 9): crops and SINGLE plates as in `single_panel_rows`, and the
    whole plate of an uncut multi-panel figure as `composite_plate` (served
    evidence, never victim/donor). Same generation checks: a figure the
    registry does not know is refused, so is a SINGLE figure with several
    whole-plate rows. A cut figure never has a whole-plate row (0 on the source
    manifest, re-asserted here), so no figure is served both ways.
    -> (rows with `serving_kind`, {kind: rows})."""
    df = df.reset_index(drop=True)
    status = df["image_id"].map(dict(zip(registry["image_id"], registry["status"])))
    unknown = sorted(set(df["image_id"][status.isna()]))
    if unknown:
        raise SystemExit(f"serving_rows: {len(unknown)} manifest figures have no registry row "
                         f"(registry/manifest generation mismatch): {unknown[:5]}")
    whole = df["crop_sha1"] == df["src_sha1"]
    is_single = whole & (status == SINGLE_PLATE_STATUS)
    n_rows = df.groupby("image_id")["image_id"].transform("size")
    contradiction = sorted(set(df["image_id"][is_single & (n_rows > 1)]))
    if contradiction:
        raise SystemExit(f"serving_rows: {len(contradiction)} SINGLE figures carry more than one "
                         f"whole-plate row: {contradiction[:5]}")
    per_fig_whole = whole.groupby(df["image_id"]).transform("any")
    per_fig_crop = (~whole).groupby(df["image_id"]).transform("any")
    overlap = sorted(set(df["image_id"][per_fig_whole & per_fig_crop]))
    if overlap:
        raise SystemExit(f"serving_rows: {len(overlap)} figures carry BOTH crop and whole-plate "
                         f"rows (a cut figure must serve only its crops): {overlap[:5]}")
    out = df.copy()
    out["serving_kind"] = ["crop" if not w else ("single_plate" if s else "composite_plate")
                           for w, s in zip(whole, is_single)]
    counts = {str(k): int(v) for k, v in out["serving_kind"].value_counts().sort_index().items()}
    return out.reset_index(drop=True), counts


def forbidden_image_sha1s(registry, manifest, forbidden: set[str]) -> set[str]:
    """Every image hash a run must never touch: the registry's `src_sha1` of
    every figure of a forbidden case (the registry knows figures the serving
    manifest omits, e.g. NO_SEMANTIC) plus the `src_sha1` / `crop_sha1` of every
    manifest row of a forbidden case."""
    out = {str(s) for s in registry["src_sha1"][registry["pmcid"].isin(forbidden)] if s}
    pm = manifest["image_id"].map(pmcid_of_image_id)
    sub = manifest[pm.isin(forbidden)]
    for col in ("src_sha1", "crop_sha1"):
        if col in sub.columns:
            out |= {str(s) for s in sub[col] if s}
    return out


def filter_manifest(df, keep_pmcids: set[str], forbidden: set[str], forbidden_sha1s: set[str] | None = None):
    """Rows whose parent case is needed by the run; refuses any forbidden case
    and (when `forbidden_sha1s` is given) any row whose bytes -- source figure
    or crop -- belong to a forbidden case's image."""
    pm = df["image_id"].map(pmcid_of_image_id)
    bad = sorted(set(pm[pm.isin(forbidden)]) & keep_pmcids)
    if bad:
        raise SystemExit(f"manifest filter: {len(bad)} forbidden cases requested "
                         f"(test / kept SFT): {bad[:5]} ...")
    out = df[pm.isin(keep_pmcids) & ~pm.isin(forbidden)].copy()
    if forbidden_sha1s:
        hit = None
        for col in ("src_sha1", "crop_sha1"):
            if col in out.columns:
                h = out[out[col].astype(str).isin(forbidden_sha1s)]
                if len(h):
                    hit = (col, sorted(set(h["image_id"]))[:5])
                    break
        if hit:
            raise SystemExit(f"manifest filter: kept rows share a forbidden image ({hit[0]}) with a "
                             f"test / kept-SFT case: {hit[1]}")
    return out.sort_values(["image_id", "panel_id"]).reset_index(drop=True)


def image_categories(profiles_rows: list[dict]) -> dict[str, tuple[str, str, str]]:
    """image_id -> (pmcid, category, local_path) from the profiles' `images`."""
    out = {}
    for row in profiles_rows:
        for im in as_list(row.get("images")):
            if isinstance(im, dict) and im.get("image_id"):
                out[str(im["image_id"])] = (str(row["pmcid"]), str(im.get("category") or ""),
                                            str(im.get("local_path") or ""))
    return out


DONOR_KEY = ("pmcid", "image_id", "panel_id", "panel_asset_id", "crop_path")


def load_victim_deny(path: Path | None) -> set[str]:
    """panel_asset_ids that must never be a corruption victim or donor (visual
    audit 2026-08-30: gpt-4.1-mini composite sweep + eye spot-checks found ~6%
    of registry-SINGLE plates are montage/stacked/grid/inset false negatives).
    The `__meta__` row documents the audit and is skipped."""
    if path is None or not Path(path).is_file():
        return set()
    return {str(r["panel_asset_id"]) for r in read_jsonl(Path(path))
            if r.get("panel_asset_id") and r["panel_asset_id"] != "__meta__"}


def retag_denied(df, denied: set[str]):
    """serving_rows output -> denied rows become `composite_plate` (still served
    as evidence, never victim/donor); -> (df, n_hit)."""
    if not denied or "serving_kind" not in df.columns:
        return df, 0
    hit = df["panel_asset_id"].astype(str).isin(denied)
    if hit.any():
        df = df.copy()
        df.loc[hit, "serving_kind"] = "composite_plate"
    return df, int(hit.sum())


MODALITY_SOURCE = "profile_item_modality"
# modality -> donor class (Amber 2026-08-30 19:54: donor categories come from the per-record
# `modality` field of the profile test items, not from the figure-level images[].category, which
# mislabels ~8% of clinical_photo donors as photos when they are scans). Keyword rules over the
# controlled-ish vocabulary; first hit wins, order matters (e.g. 'fluorescein_angiography' is an
# ophthalmic photo, checked before the generic 'angiogra' radiology rule). Unmapped values
# (molecular/genetic testing, flow cytometry, karyotype, pedigree, western blot, audiometry,
# visual fields, lab_figure ...) are plot-like non-images: an image whose only modalities are
# unmapped never donates.
MODALITY_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("trace", ("ecg", "ekg", "eeg", "emg", "electrocard", "electroenceph", "electromyo",
               "nerve_conduction", "holter")),
    # ultrasound family BEFORE the scope rule: an endoscopic_ultrasound is a scan, not a scope photo
    ("radiology", ("ultraso", "sonogra", "echocardio", "doppler")),
    ("clinical_photo", ("fluorescein", "clinical_photo", "photograph", "endoscop", "colonoscop",
                        "gastroscop", "bronchoscop", "laryngoscop", "arthroscop", "cystoscop",
                        "hysteroscop", "laparoscop", "thoracoscop", "fundus", "slit_lamp",
                        "slit-lamp", "dermoscop", "dermatoscop", "otoscop", "gross")),
    ("pathology", ("histopath", "histolog", "immunohistochem", "immunocyto", "cytolog", "cytopath",
                   "microscop", "blood_smear", "patholog", "biopsy", "fish",
                   "fluorescence_in_situ", "in_situ_hybridization", "giemsa", "gram_stain",
                   "culture", "bone_marrow", "autopsy", "necropsy", "immunofluor", "tzanck", "koh")),
    ("radiology", ("ct", "mri", "mra", "x-ray", "xray", "radiograph", "ultraso", "sonogra",
                   "doppler", "echocardio", "pet", "spect", "scintigra", "angiogra", "fluoroscop",
                   "barium", "myelogra", "urogra", "mammogra", "dexa", "densitometr", "tomograph",
                   "venogra", "arteriogra", "cisternogra", "cholangio", "enterogra", "discogra",
                   "sialogra", "dacryocystogra", "ventriculogra", "ercp", "nuclear_medicine")),
)


def modality_class(value: str) -> str | None:
    """Donor class for one modality value, or None (plot-like / unknown -> never donates)."""
    v = str(value).lower()
    for klass, keys in MODALITY_RULES:
        if any(k in v for k in keys):
            return klass
    return None


def _profile_items(row: dict):
    for sec in ("Imaging_Results", "Pathology_Results", "Physiologic_Test_Results",
                "Laboratory_Test_Results", "Post_Baseline_Findings", "Physical_Examination_Findings"):
        d = row.get(sec)
        if isinstance(d, str):
            try:
                d = json.loads(d)
            except Exception:
                continue
        if isinstance(d, list):
            items = d
        elif isinstance(d, dict):
            items = [it for v in d.values() for it in (v if isinstance(v, list) else [])]
        else:
            continue
        for it in items:
            if isinstance(it, dict):
                yield it


def image_modality_cats(profiles_rows: list[dict]):
    """image_id -> (pmcid, donor class, local_path) from the per-record `modality`
    fields (ground truth for what the picture IS), plus the audit maps.

    An image is donor-classable only when every mapped modality of its records
    agrees on ONE class; conflicting images (e.g. a figure referenced as both ct
    and histopathology) and images whose modalities are all unmapped are OMITTED
    -> they never donate. Returns (cats, modalities_by_image, test_names_by_image,
    census)."""
    paths: dict[str, tuple[str, str]] = {}
    for row in profiles_rows:
        for im in as_list(row.get("images")):
            if isinstance(im, dict) and im.get("image_id"):
                paths[str(im["image_id"])] = (str(row["pmcid"]), str(im.get("local_path") or ""))
    mods: dict[str, set] = {}
    tnames: dict[str, list] = {}
    for row in profiles_rows:
        for it in _profile_items(row):
            iid = it.get("image_id")
            if not iid:
                continue
            iid = str(iid)
            if it.get("modality"):
                mods.setdefault(iid, set()).add(str(it["modality"]).lower())
            if it.get("test_name") and str(it["test_name"]) not in tnames.setdefault(iid, []):
                tnames[iid].append(str(it["test_name"]))
    cats: dict[str, tuple[str, str, str]] = {}
    census = {"classed": 0, "conflict": 0, "unmapped_only": 0, "no_modality_field": 0,
              "unmapped_values": {}}
    for iid, (pmcid, lp) in paths.items():
        vals = mods.get(iid)
        if not vals:
            census["no_modality_field"] += 1
            continue
        classes = {modality_class(v) for v in vals}
        for v in vals:
            if modality_class(v) is None:
                census["unmapped_values"][v] = census["unmapped_values"].get(v, 0) + 1
        classes.discard(None)
        if not classes:
            census["unmapped_only"] += 1
        elif len(classes) > 1:
            census["conflict"] += 1
        else:
            cats[iid] = (pmcid, classes.pop(), lp)
            census["classed"] += 1
    census["unmapped_values"] = dict(sorted(census["unmapped_values"].items(),
                                            key=lambda kv: -kv[1])[:30])
    return cats, mods, tnames, census


def sample_donors(manifest_df, cats: dict, allowed_pmcids: set[str], panel_dir: Path,
                  per_category: dict[str, int], seed: int,
                  exclude_cases: set[str] | None = None) -> list[dict]:
    """Deterministic donor set: single-panel rows (`single_panel_rows` output --
    a manifest without `serving_kind` is refused) of allowed cases, only files
    that exist on disk. 2026-08-30 P8: at most ONE donor row per case, in any
    category (a patient never donates twice); each category's candidates are the
    cases with >= 1 eligible row there (the case's first such row in sorted
    order is what it donates); categories are drawn in ascending order of
    initial availability (scarce first -- 1,452 of the 3,389 eligible cases
    span several categories, so a rich category drawing first would starve a
    scarce one), each as a seeded shuffle taking the first `want` cases not
    already used; a category short of its target takes what exists.
    `exclude_cases` seeds the used-set (the train draw excludes the val draw's
    cases, giving disjoint files under one seed)."""
    if "serving_kind" not in manifest_df.columns:
        raise SystemExit("sample_donors: manifest lacks `serving_kind` -- pass it through serving_rows first")
    first_row: dict[tuple[str, str], dict] = {}       # (category, pmcid) -> the case's first eligible row
    for r in manifest_df.sort_values(["image_id", "panel_id"]).itertuples(index=False):
        if str(r.serving_kind) not in VICTIM_KINDS:   # a composite plate never donates (D7)
            continue
        iid = str(r.image_id)
        meta = cats.get(iid)
        if meta is None:
            continue
        pmcid, cat, _ = meta
        if pmcid not in allowed_pmcids or not cat:
            continue
        if (cat, pmcid) in first_row:
            continue
        if not (panel_dir / str(r.crop_path)).is_file():
            continue
        first_row[(cat, pmcid)] = {"pmcid": pmcid, "image_id": iid, "panel_id": str(r.panel_id),
                                   "panel_asset_id": str(r.panel_asset_id), "crop_path": str(r.crop_path),
                                   "category": cat, "serving_kind": str(r.serving_kind)}
    by_cat: dict[str, list[str]] = {}
    for (cat, pmcid) in first_row:
        by_cat.setdefault(cat, []).append(pmcid)
    for cat in by_cat:
        by_cat[cat].sort()
    used: set[str] = set(exclude_cases or ())
    wanted = {c: per_category.get(c, per_category.get("*", 0)) for c in by_cat}
    order = sorted((c for c in by_cat if wanted[c] > 0),
                   key=lambda c: (sum(1 for p in by_cat[c] if p not in used), c))
    out: list[dict] = []
    for cat in order:
        pool = [p for p in by_cat[cat] if p not in used]
        rng = random.Random(f"donors::{seed}::{cat}")
        rng.shuffle(pool)
        take = pool[:wanted[cat]]
        used.update(take)
        out.extend(sorted((first_row[(cat, p)] for p in take),
                          key=lambda d: (d["pmcid"], d["image_id"], d["panel_id"])))
    return out


def validate_reused_donors(donors: list[dict], manifest_df) -> list[dict]:
    """A donor file reused verbatim (`build_pack.py --donors-from`) is never
    trusted: every row must be exactly one row of the FINAL single-panel
    manifest on (pmcid, image_id, panel_id, panel_asset_id, crop_path), and its
    `serving_kind` is re-derived from that row. A stale donor naming a composite
    plate, or a row the manifest no longer carries, is refused."""
    if "serving_kind" not in manifest_df.columns:
        raise SystemExit("validate_reused_donors: manifest lacks `serving_kind`")
    index: dict[tuple, str] = {}
    for r in manifest_df.itertuples(index=False):
        key = (pmcid_of_image_id(str(r.image_id)), str(r.image_id), str(r.panel_id),
               str(r.panel_asset_id), str(r.crop_path))
        if key in index:
            raise SystemExit(f"validate_reused_donors: duplicate manifest row {key}")
        index[key] = str(r.serving_kind)
    out = []
    bad = []
    for d in donors:
        key = tuple(str(d.get(k, "")) for k in DONOR_KEY)
        kind = index.get(key)
        if kind is None or kind not in VICTIM_KINDS:
            bad.append(key + ((kind,) if kind else ()))
            continue
        row = dict(d)
        row["serving_kind"] = kind
        out.append(row)
    if bad:
        raise SystemExit(f"{len(bad)} reused donor rows are not victim-eligible rows of this pack "
                         f"manifest (composite, moved or dropped): {bad[:3]}")
    return out


def derive_smoke_pool(train_rows: list[dict], n_corrupt: int = 24, n_answer: int = 24,
                      n_ook: int = 10) -> list[dict]:
    """The smoke pool is a prefix-by-kind slice of a real train pool, in file
    order, so every row keeps `records_expected` (strict coverage on the box)
    and every corrupt row has a victim-eligible asset to bind to
    (`victims_expected > 0`, plan section 9)."""
    picked: list[dict] = []
    for kind, n in (("corrupt", n_corrupt), ("answer", n_answer), ("ook", n_ook)):
        if kind == "corrupt" and any("victims_expected" not in r for r in train_rows
                                     if r.get("task_kind") == "corrupt"):
            raise SystemExit("derive_smoke_pool: corrupt train rows carry no victims_expected "
                             "(pre-section-9 pool) -- rebuild the pool first")
        rows = [r for r in train_rows if r.get("task_kind") == kind
                and (kind != "corrupt" or int(r.get("victims_expected", 0) or 0) > 0)]
        if "records_expected" not in (rows[0] if rows else {}):
            raise SystemExit(f"derive_smoke_pool: train rows carry no records_expected ({kind})")
        if len(rows) < n:
            raise SystemExit(f"derive_smoke_pool: only {len(rows)} eligible {kind} rows, need {n}")
        picked.extend(dict(r) for r in rows[:n])
    return picked


def eligibility_config(profiles: Path, out_dir: Path, manifest: Path, panel_dir: Path,
                       images_dir: Path):
    """The Config a run serves under (crops_only + single-panel manifest), built
    through the same factory the env uses (contract 3, rl_mode, post_baseline)."""
    import sp_consult_gym as g
    kw = {"max_asks": 10, "max_workup_turns": 20, "max_searches": 0,
          "search_enabled": False, "corrupt_rate": 0.0, "corrupt_seed": "0"}
    return g.kwargs_to_config(kw, profiles=profiles, out=out_dir, images_dir=images_dir,
                              post_baseline=True, panel_policy="crops_only",
                              panel_assets=manifest, panel_assets_dir=panel_dir)


def records_expected(row: dict, cfg) -> int:
    """Image-bearing records the doctor can be handed for this case under `cfg`
    -- the exact count sp_consult writes as `records_expected` (no LLM calls)."""
    import sp_consult as m
    ep = m.parse_profile(row, cfg, None)
    return sum(1 for r in ep.records if r.asset_id)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                    encoding="utf-8", newline="\n")   # LF everywhere: these bytes are hashed


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
