"""Build the v2 integrity-gate donor bank: eval-only, disjoint from every train surface.

    python baselines/build_donor_bank_v2.py --out <work_dir>              # draw + freeze
    python baselines/build_donor_bank_v2.py --out <work_dir> --supply-only  # just the census

WHY A REBUILD (2026-08-30). The v1 bank was drawn for TRAINING: 721 images
feeding every training cell's base/donor needs. Re-used as the EVAL mismatch
donor pool it collides with the model's own training data -- 594 of its 721
donors (82.4 %) appear on some v4 train surface, and 107 of its images are
literally the same pictures the RL policy trained on as donors. A donor the
policy has been trained to flag is not a test of the integrity gate.

THE RULE. A donor may not appear, at pmcid level, on ANY train-side surface:
the seven v4 RL task pools, both RL donor pools, SFT train -- and, made
explicit here rather than left to luck, the frozen 2,500-case test split. The
v1 exclusions carry over unchanged (prior probe runs, gate benchmark base and
donor cases, the v1 veto list, and the standing policy that a clinical photo is
never evidence). 12,238 pmcids excluded; 1,746 single-panel candidates survive.

WHAT CHANGED FROM v1 BESIDES THE RULE.
  * ~330 donors, not 721: this bank serves 250 image-axis episodes
    (mm_modality 125 + mm_anatomy 125), not a training run.
  * the `chiral` stratum is RETIRED. It existed to feed laterality, and
    contract 3 does not grade laterality (see sp_consult.gate_axes). Its clean
    survivors are re-filed by body context rather than dropped.
  * a modality/site-family FLOOR runs before the general draw. Applying the
    exclusion rule to the v1 bank had zeroed nine modality classes and the
    breast site-family; the floor makes that failure impossible to repeat
    silently -- a class the supply cannot fill is reported, not skipped.
  * the one-image-per-case representative is the scarcest modality, not the
    first image_id. Alphabetical order threw away whole classes
    (electron_microscopy 13 -> 1, immunofluorescence 5 -> 0).

The schema stays notation_gt (gt_modality / gt_site / gt_site_family /
gt_laterality) because that is what CorruptionEngine._image_donor matches on.
The v4 pack_lib donor scheme is a different labelling with no controlled
anatomy vocabulary and is NOT interchangeable here.

Composite images are rejected by `sweep_donor_composites.py` (gpt-4.1-mini,
same prompt as the GRPO v4 donor sweep) between the draw and the freeze; run
draw -> sweep -> draw until the draw stops changing, then --freeze.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]                     # D:\TrustMed-RL
GATE = PROJECT / "code" / "rarearena_vl" / "evaluation" / "integrity_gate"
GRPO = PROJECT / "ICLR_Submission" / "GRPO" / "data"
SPLIT = PROJECT / "ICLR_Submission" / "split"
V1 = PROJECT / "Dataset" / "rarearena_runs" / "integrity_gate_v1"

for p in (GATE, GATE.parent / "notation_probe"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_gate_benchmark as B                                   # noqa: E402
from build_sample import PRIOR_RUNS, candidates, prior_pmcids      # noqa: E402

SEED = 20260830
TARGET = {"body_context": 235, "other_modality": 65}
# classes the exclusion rule zeroed out of v1, plus the thin ones
MODALITY_FLOOR = {"pet": 6, "endoscopy": 8, "electron_microscopy": 6,
                  "immunohistochemistry": 6, "fundus_photography": 6,
                  "blood_marrow_smear": 4, "immunofluorescence": 4, "mammography": 3,
                  "cytology": 6, "ecg": 8, "echocardiography": 8, "gross_pathology": 8,
                  "fluoroscopy": 8, "scintigraphy": 8, "angiography": 10}
FAMILY_FLOOR = {"breast": 6, "whole_body": 2, "haem_lymph": 8, "skin": 8, "vascular": 8}

RL_POOLS = ("rl_train.jsonl", "tasks_train_v4.jsonl",
            "tasks_val_full256_v4.jsonl", "rl_val.jsonl",
            "rl_val_extended.jsonl", "tasks_val_v4.jsonl", "tasks_smoke_v4.jsonl")
DONOR_POOLS = ("donors_v3.jsonl", "donors_val_v3.jsonl")


def train_surfaces() -> dict[str, set[str]]:
    """Every pmcid the model has seen on any train-side surface, by surface."""
    out: dict[str, set[str]] = {}
    for name in RL_POOLS + DONOR_POOLS:
        pm = set()
        with (GRPO / name).open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    pm.add(json.loads(line)["pmcid"])
        out[name] = pm
    out["sft_train"] = set(
        pd.read_parquet(SPLIT / "sft_v1" / "sft_train.parquet",
                        columns=["pmcid"])["pmcid"].astype(str))
    out["frozen_test"] = set(
        pd.read_parquet(SPLIT / "test.parquet", columns=["pmcid"])["pmcid"].astype(str))
    return out


def v1_exclusions(work_v1: Path) -> tuple[set[str], set[str]]:
    """(pmcids, banned image ids) the v1 build already refused."""
    prior = prior_pmcids(PRIOR_RUNS)
    nb = PRIOR_RUNS / "notation_8b" / "sample.json"
    if nb.exists():
        prior |= {r["pmcid"] for r in json.loads(nb.read_text(encoding="utf-8"))}
    bench: set[str] = set()
    for name in ("gate_items.jsonl", "gate_lab_items.jsonl"):
        p = work_v1 / name
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            it = json.loads(line)
            bench.add(it["provenance"]["base_pmcid"])
            if it["provenance"].get("donor_pmcid"):
                bench.add(it["provenance"]["donor_pmcid"])
    banned = set(json.loads((work_v1 / "veto.json").read_text(encoding="utf-8"))["banned_image_ids"])
    return prior | bench, banned


def supply(work_v1: Path) -> list[dict]:
    """Single-panel, notation-keyed images that survive every exclusion."""
    excl_v1, banned = v1_exclusions(work_v1)
    surfaces = train_surfaces()
    exclude = set(excl_v1)
    for pm in surfaces.values():
        exclude |= pm
    print(f"[supply] excluded pmcids: {len(exclude)}")
    rows, drop = candidates(exclude)
    rows = [r for r in rows if r["gt_modality"] != "clinical_photo"]
    rows = [r for r in rows if r["image_id"] not in banned]
    single = [r for r in rows if B.single_panel(r)]
    print(f"[supply] {len(rows)} candidates -> {len(single)} single-panel "
          f"(drops: {dict(drop.most_common(4))})")
    return single


def draw(single: list[dict], seed_rows: list[dict], deny: set[str]) -> dict[str, list[dict]]:
    rng = random.Random(SEED)
    taken_pm = {r["pmcid"] for r in seed_rows}
    pool = [r for r in single if r["pmcid"] not in taken_pm and r["image_id"] not in deny]

    by_case: dict[str, list[dict]] = collections.defaultdict(list)
    for r in pool:
        by_case[r["pmcid"]].append(r)
    # one image per case; the representative is the SCARCEST modality, so a rare
    # class is not deduped out of existence by alphabetical order
    scarce = collections.Counter(r["gt_modality"] for r in pool)
    pool = [sorted(v, key=lambda r: (scarce[r["gt_modality"]], r["image_id"]))[0]
            for _, v in sorted(by_case.items())]
    rng.shuffle(pool)

    def stratum_of(r):
        return "body_context" if B.body_ctx(r) else "other_modality"

    picked = {s: [r for r in seed_rows if r["stratum"] == s]
              for s in ("body_context", "other_modality", "synthetic_modanat")}
    for r in seed_rows:                      # retired `chiral` -> real context
        if r["stratum"] == "chiral":
            r["stratum"] = stratum_of(r)
            picked[r["stratum"]].append(r)
    assert sum(len(v) for v in picked.values()) == len(seed_rows), "seed row lost"

    taken = {r["image_id"] for r in seed_rows}
    fam_seen = collections.Counter((r["gt_modality"], r["gt_site_family"])
                                   for v in picked.values() for r in v)
    cap = max(4, TARGET["body_context"] // 40) * 3

    def take(r):
        s = stratum_of(r)
        picked[s].append({**r, "stratum": s, "status": "candidate"})
        taken.add(r["image_id"])
        fam_seen[(r["gt_modality"], r["gt_site_family"])] += 1

    for field, floors in (("gt_modality", MODALITY_FLOOR), ("gt_site_family", FAMILY_FLOOR)):
        have = collections.Counter(r[field] for v in picked.values() for r in v)
        for key, need in floors.items():
            for r in pool:
                if have[key] >= need:
                    break
                if r["image_id"] in taken or r[field] != key:
                    continue
                take(r)
                have[key] += 1
            if have[key] < need:
                print(f"[floor] {field}={key}: supply capped at {have[key]} (wanted {need})")

    for r in pool:                                        # body_context, round-robin
        if len(picked["body_context"]) >= TARGET["body_context"]:
            break
        if r["image_id"] in taken or not B.body_ctx(r):
            continue
        if fam_seen[(r["gt_modality"], r["gt_site_family"])] >= cap:
            continue
        take(r)
    for r in pool:                                        # other_modality
        if len(picked["other_modality"]) >= TARGET["other_modality"]:
            break
        if r["image_id"] in taken or B.body_ctx(r):
            continue
        take(r)
    return picked


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True, help="work dir for the v2 bank")
    ap.add_argument("--v1", type=Path, default=V1, help="the v1 work dir (seed + veto)")
    ap.add_argument("--deny", type=Path, default=None,
                    help="sweep_deny.json; composites the sweep rejected")
    ap.add_argument("--supply-only", action="store_true")
    a = ap.parse_args(argv)

    single = supply(a.v1)
    if a.supply_only:
        for field in ("gt_modality", "gt_site_family"):
            c = collections.Counter(r[field] for r in single)
            print(f"\n{field}:")
            for k, v in sorted(c.items(), key=lambda kv: -kv[1]):
                print(f"  {k:24} {v}")
        return 0

    v1_bank = json.loads((a.v1 / "training_bank.json").read_text(encoding="utf-8"))["images"]
    surfaces = train_surfaces()
    contaminated = set()
    for name, pm in surfaces.items():
        contaminated |= {r["pmcid"] for r in v1_bank} & pm
    seed_rows = [dict(r) for r in v1_bank if r["pmcid"] not in contaminated]
    print(f"[seed] {len(seed_rows)} of {len(v1_bank)} v1 donors survive the rule "
          f"(they keep their v1 approval)")

    deny = set()
    if a.deny and a.deny.exists():
        deny = set(json.loads(a.deny.read_text(encoding="utf-8"))["denied_image_ids"])
        print(f"[deny] {len(deny)} composites rejected by the sweep")

    picked = draw(single, seed_rows, deny)
    bank = [r for v in picked.values() for r in v]
    n_new = sum(1 for r in bank if r.get("status") == "candidate")
    print(f"\n[bank] {len(bank)} donors = {len(bank) - n_new} carried over + {n_new} new")
    print(f"[bank] strata { {k: len(v) for k, v in picked.items()} }")

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "training_bank_candidates.json").write_text(
        json.dumps({"seed": SEED, "target": TARGET, "modality_floor": MODALITY_FLOOR,
                    "family_floor": FAMILY_FLOOR, "n": len(bank),
                    "n_carried_over": len(bank) - n_new, "n_new": n_new, "images": bank},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[bank] wrote {a.out / 'training_bank_candidates.json'} "
          "-- sweep it, then re-run; freeze only after review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
