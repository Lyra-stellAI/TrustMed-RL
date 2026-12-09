"""Build the stratified RL task pool + the PMCID-disjoint validation pool (v2).

    python tools/build_rl_pool.py \\
        --tiered D:/TrustMed-RL/Dataset/rarearena_osce_terra_n15k/split/tiered_cases_v2.parquet \\
        --profiles data/profiles.parquet \\
        --serving-manifest D:/TrustMed-RL/ICLR_Submission/Image/panel_assets.parquet \\
        --panel-dir D:/TrustMed-RL/ICLR_Submission/Image \\
        --images-dir D:/TrustMed-RL/Dataset/RareArena_images \\
        --train-cases 320 --val-rows 96 --seed 20260828 --out-dir data

Package copy of Long-Horizon/build_rl_pool.py (2026-08-25) extended for the rerun-v2 plan
(docs/2026-08-28-gigpo-8b-rerun-v2.plan.md WI-1.4 / WI-3):

- candidates = tiered `split == train_val`, never `bucket == sft_used` (the kept
  SFT set), never `label == pending_evidence`; every case must exist in the
  package profiles;
- strata = the tiered `label` column, targets = the TEST split's label mix
  (so the pool looks like what the policy is evaluated on);
- `ook` cases (`defer_to_human` == difficulty unsolvable == truthrl_ook) are
  ook-ONLY rows; other cases get an `answer` row;
- TWO PREDICATES (plan section 9, 2026-08-30): every row carries
  `records_expected` = image-bearing records under the run's SERVING manifest
  (crops + SINGLE plates + composite plates, `pack_lib.serving_rows` -- exactly
  what sp_consult writes at done, the coverage denominator) AND
  `victims_expected` = image-bearing records under the VICTIM manifest
  (`pack_lib.single_panel_rows`: crops + SINGLE plates only). A `corrupt` row
  exists only where `victims_expected > 0` -- the same predicate value as the
  v3 single-panel rule, so every draw reproduces v3's case sets. An ook case
  stores 0 for BOTH without parsing (legacy-zero, v3 contract).
  `mismatch_eligible` alone is a whole-figure judgement and over-admits (14/24
  corrupt-kind smoke cases had 0 image records);
- forbidden image bytes (registry src_sha1 of test / kept-SFT figures) are asserted absent;
- the validation pool is drawn FIRST (rows, not cases: the validator needs
  exactly `val_batch_size` rows), PMCID-disjoint from the train draw, rows keep
  their true task_kind and corrupt rows carry a fixed corrupt_seed;
- every draw is seeded and every candidate list is sorted, so the same inputs
  give byte-identical pools.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pack_lib as pl  # noqa: E402

IR_MIN, IR_MAX = 2, 16
OOK_LABEL = "defer_to_human"


def ir_workup_of(n_items) -> int:
    n = int(n_items or 0)
    return int(min(IR_MAX, max(IR_MIN, math.ceil(n / 2))))


def largest_remainder(targets: dict[str, float], total: int) -> dict[str, int]:
    """Integer allocation of `total` over strata proportional to `targets`."""
    s = sum(targets.values()) or 1.0
    raw = {k: total * v / s for k, v in targets.items()}
    base = {k: int(math.floor(v)) for k, v in raw.items()}
    rem = total - sum(base.values())
    for k in sorted(raw, key=lambda k: (raw[k] - base[k], k), reverse=True)[:rem]:
        base[k] += 1
    return base


def case_rows(pmcid: str, info: dict, corrupt_seed: str | None = None) -> list[dict]:
    base = {"pmcid": pmcid, "spectrum_rank": int(info["spectrum_rank"]),
            "curriculum_score": float(info["curriculum_score"]),
            "ir_workup": ir_workup_of(info["profile_n_test_items"]), "ir_searches": 0,
            "difficulty": str(info["difficulty"]), "label": str(info["label"]),
            "records_expected": int(info["records_expected"]),
            "victims_expected": int(info["victims_expected"])}
    if info["is_ook"]:
        return [{**base, "task_kind": "ook"}]
    rows = [{**base, "task_kind": "answer"}]
    if info["corrupt_ok"]:
        row = {**base, "task_kind": "corrupt"}
        if corrupt_seed is not None:
            row["corrupt_seed"] = corrupt_seed
        rows.append(row)
    return rows


def n_rows_of(info: dict) -> int:
    return 1 if info["is_ook"] or not info["corrupt_ok"] else 2


def draw_train(by_label: dict[str, list[str]], val_set: set[str], targets: dict[str, int],
               seed: int) -> list[str]:
    """Per stratum: one seeded shuffle of the (sorted) candidates minus the val
    cases, then the first k. PREFIX property: the same seed with a larger k
    returns a superset, so a 640-step pool contains the 20-step canary pool
    (random.sample does not guarantee that -- its algorithm switches with k)."""
    out: list[str] = []
    for label in sorted(targets):
        order = list(by_label.get(label, []))          # the FULL sorted stratum: the
        random.Random(f"train::{seed}::{label}").shuffle(order)   # permutation is build-independent
        order = [p for p in order if p not in val_set]   # then drop the val cases
        out.extend(sorted(order[:targets[label]]))
    return out


def draw_val(by_label: dict[str, list[str]], infos: dict, targets: dict[str, int],
             seed, exclude: set[str] | None = None, include: list[str] | None = None) -> list[str]:
    """Fill each stratum's ROW quota with whole cases (a 2-row case counts 2);
    when a stratum cannot land exactly, the deficit is filled from the largest
    stratum with 1-row cases. Deterministic."""
    picked: list[str] = []
    used: set[str] = set(exclude or ())
    deficit = 0
    forced: dict[str, list[str]] = {}
    for p in (include or []):
        if p in infos and p not in used:
            forced.setdefault(infos[p]["label"], []).append(p)
    for label in sorted(targets):
        want = targets[label]
        cands = list(by_label.get(label, []))
        random.Random(f"val::{seed}::{label}").shuffle(cands)
        got = 0
        for p in sorted(forced.get(label, [])):      # nested smaller val first, in a fixed order
            picked.append(p); used.add(p); got += n_rows_of(infos[p])
        cands = [p for p in cands if p not in used]  # after the forced picks: never draw one twice
        for p in cands:
            if got >= want:
                break
            n = n_rows_of(infos[p])
            if got + n > want:
                continue                      # look for a 1-row case instead
            picked.append(p); used.add(p); got += n
        deficit += want - got
    if deficit:
        pool = [p for label in sorted(by_label, key=lambda l: -len(by_label[l]))
                for p in by_label[label] if p not in used and n_rows_of(infos[p]) == 1]
        random.Random(f"val::{seed}::fill").shuffle(pool)
        for p in pool[:deficit]:
            picked.append(p); used.add(p)
    return picked


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiered", type=Path, required=True)
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--serving-manifest", type=Path, required=True)
    ap.add_argument("--panel-dir", type=Path, required=True)
    ap.add_argument("--images-dir", type=Path, required=True)
    ap.add_argument("--train-cases", type=int, default=320)
    ap.add_argument("--val-rows", type=int, default=96)
    ap.add_argument("--seed", type=int, default=20260828)
    ap.add_argument("--frozen-test", type=Path, default=pl.FROZEN_TEST_DEFAULT,
                    help="the FROZEN test pmcid list (never served, never changed)")
    ap.add_argument("--registry", type=Path, default=pl.REGISTRY_DEFAULT,
                    help="panel registry parquet: whole-plate rows are kept only for status SINGLE (single-panel rule)")
    ap.add_argument("--victim-deny", type=Path, default=Path("data/victim_deny.jsonl"),
                    help="jsonl of {panel_asset_id, reason}: visual-audit composites inside registry-SINGLE; "
                         "retagged composite_plate (served, never victim/donor); missing file = no deny")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", type=str, default="v3", help="output names: tasks_train_<tag>.jsonl etc.")
    ap.add_argument("--superset-of", type=Path, nargs="*", default=[],
                    help="pool files this build must contain (pmcid+task_kind rows), e.g. the canary pools")
    ap.add_argument("--exclude-pools", type=Path, nargs="*", default=[],
                    help="pool files whose cases are removed from EVERY draw (e.g. a second validation pool)")
    ap.add_argument("--val-exclude-pools", type=Path, nargs="*", default=[],
                    help="pool files whose cases must not become VAL cases here (a smaller build's train pool)")
    ap.add_argument("--include-pools", type=Path, nargs="*", default=[],
                    help="val pools whose cases are forced into THIS val draw first (nesting a smaller val)")
    ap.add_argument("--val-seed-suffix", type=str, default="",
                    help="independent val draw (e.g. B) -- val-B disjoint from val-A when val-A is in --exclude-pools")
    ap.add_argument("--tmp", type=Path, default=None, help="scratch dir (eligibility cache + temp manifest)")
    ap.add_argument("--mix", type=str, default=None,
                    help='JSON label mix override, e.g. {"solvable_8b_search":0.39,...}')
    a = ap.parse_args()
    import pandas as pd
    import sp_consult as m

    t0 = time.time()
    tmp = a.tmp or (a.out_dir / "_build_tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    tiered = pl.load_tiered(a.tiered)
    forbidden = pl.forbidden_pmcids(tiered, a.frozen_test)
    cand = pl.rl_candidates(tiered)
    prof_rows = {r["pmcid"]: r for r in m.load_profiles(a.profiles)}
    missing = [p for p in cand["pmcid"] if p not in prof_rows]
    cand = cand[cand["pmcid"].isin(prof_rows.keys())].reset_index(drop=True)
    # cases removed from every draw -- applied AFTER the per-stratum shuffle inside draw_val /
    # draw_train (the candidate list the shuffle runs on must be identical across a nesting
    # chain, or the prefix property that makes a bigger pool contain a smaller one breaks)
    excluded: set[str] = set()
    for ep in a.exclude_pools:
        excluded |= {r["pmcid"] for r in pl.read_jsonl(ep)}
    if excluded:
        print(f"excluding {len(excluded)} cases from every draw ({[p.name for p in a.exclude_pools]})")
    print(f"candidates: {len(cand)} (train_val minus kept-SFT minus pending; {len(missing)} not in profiles)")

    # two manifests over the candidates (plan section 9): SERVING = every row a
    # run hands over (crops + SINGLE plates + composite plates), VICTIM = the
    # corruption-eligible subset (crops + SINGLE plates). Both: no group
    # columns, no forbidden case, no forbidden image bytes.
    serving = pd.read_parquet(a.serving_manifest)
    registry = pl.load_registry(a.registry)
    nogroup = pl.strip_group_columns(serving)
    forbidden_sha1s = pl.forbidden_image_sha1s(registry, nogroup, forbidden)
    serve_all, kinds_all = pl.serving_rows(nogroup, registry)
    victim_base, dropped_by_status = pl.single_panel_rows(nogroup, registry)
    denied = pl.load_victim_deny(a.victim_deny)
    if denied:
        serve_all, n_hit = pl.retag_denied(serve_all, denied)     # still served, tagged composite
        before = len(victim_base)
        victim_base = victim_base[~victim_base["panel_asset_id"].astype(str).isin(denied)].reset_index(drop=True)
        print(f"victim deny {a.victim_deny}: {len(denied)} assets; retagged {n_hit} serving rows, "
              f"dropped {before - len(victim_base)} victim rows")
    cand_ids = set(cand["pmcid"])
    cand_any_row = len(cand_ids & set(nogroup["image_id"].map(pl.pmcid_of_image_id)))
    tmp_serving = tmp / "panel_assets_candidates_serving.parquet"
    tmp_victim = tmp / "panel_assets_candidates_victim.parquet"
    pl.filter_manifest(serve_all, cand_ids, forbidden, forbidden_sha1s).to_parquet(tmp_serving, index=False)
    pl.filter_manifest(victim_base, cand_ids, forbidden, forbidden_sha1s).to_parquet(tmp_victim, index=False)
    print(f"serving manifest: {len(serve_all)} rows ({kinds_all}); "
          f"victim manifest: {len(victim_base)} rows (composites dropped: {dropped_by_status})")
    cfg_s = pl.eligibility_config(a.profiles, tmp / "cfg_out_serving", tmp_serving, a.panel_dir, a.images_dir)
    cfg_v = pl.eligibility_config(a.profiles, tmp / "cfg_out_victim", tmp_victim, a.panel_dir, a.images_dir)

    # eligibility: records_expected under the SERVING manifest, victims_expected
    # under the VICTIM manifest (both cached per manifest bytes). ook cases
    # store 0/0 without parsing (legacy-zero, the v3 contract -- parsing them
    # would change no draw and would break the cross-version invariant).
    cache_s_p = tmp / f"records_expected_{pl.sha1_file(tmp_serving)[:12]}.json"
    cache_v_p = tmp / f"victims_expected_{pl.sha1_file(tmp_victim)[:12]}.json"
    cache_s = json.loads(cache_s_p.read_text()) if cache_s_p.exists() else {}
    cache_v = json.loads(cache_v_p.read_text()) if cache_v_p.exists() else {}
    infos: dict[str, dict] = {}
    n_new = 0
    for r in cand.itertuples(index=False):
        p = r.pmcid
        is_ook = bool(r.truthrl_ook) or r.difficulty == "unsolvable" or r.label == OOK_LABEL
        if p not in cache_s or p not in cache_v:
            cache_s[p] = pl.records_expected(prof_rows[p], cfg_s) if not is_ook else 0
            cache_v[p] = pl.records_expected(prof_rows[p], cfg_v) if not is_ook else 0
            n_new += 1
            if n_new % 500 == 0:
                cache_s_p.write_text(json.dumps(cache_s))
                cache_v_p.write_text(json.dumps(cache_v))
                print(f"  eligibility {n_new} parsed ... {time.time() - t0:.0f}s")
        infos[p] = {"spectrum_rank": r.spectrum_rank, "curriculum_score": r.curriculum_score,
                    "profile_n_test_items": r.profile_n_test_items, "difficulty": r.difficulty,
                    "label": r.label, "is_ook": is_ook, "mismatch_eligible": bool(r.mismatch_eligible),
                    "records_expected": int(cache_s[p]),
                    "victims_expected": int(cache_v[p]),
                    "corrupt_ok": (not is_ook) and int(cache_v[p]) > 0}
    cache_s_p.write_text(json.dumps(cache_s))
    cache_v_p.write_text(json.dumps(cache_v))

    mix = json.loads(a.mix) if a.mix else pl.test_label_mix(tiered)
    labels_present = sorted({i["label"] for i in infos.values()})
    mix = {k: v for k, v in mix.items() if k in labels_present}
    by_label: dict[str, list[str]] = {}
    for p in sorted(infos):
        by_label.setdefault(infos[p]["label"], []).append(p)

    # validation first (rows), then train (cases), disjoint
    # a smaller build's TRAIN cases must not become val cases here, or the bigger pool could not
    # contain the smaller one; passed EXPLICITLY (the same set for every build in a nesting chain,
    # so the val draw is identical across the chain and the smaller val is a prefix of the larger)
    val_exclude: set[str] = set()
    for sub in a.val_exclude_pools:
        val_exclude |= {r["pmcid"] for r in pl.read_jsonl(sub)}
    val_targets = largest_remainder(mix, a.val_rows)
    include_cases: list[str] = []
    for ip in a.include_pools:
        include_cases += sorted({r["pmcid"] for r in pl.read_jsonl(ip)})
    val_cases = draw_val(by_label, infos, val_targets, f"{a.seed}{a.val_seed_suffix}", exclude=val_exclude | excluded,
                         include=include_cases)
    val_set = set(val_cases)
    val_rows = [row for p in val_cases for row in case_rows(p, infos[p], corrupt_seed=f"val-{p}")]
    assert len(val_rows) == a.val_rows, (len(val_rows), a.val_rows)

    train_targets = largest_remainder(mix, a.train_cases) if a.train_cases > 0 else {}
    train_cases = draw_train(by_label, val_set | excluded, train_targets, a.seed) if a.train_cases > 0 else []
    assert not (set(train_cases) & val_set)
    train_rows = [row for p in train_cases for row in case_rows(p, infos[p])]

    # the val cases of a SMALLER build with the same seed are a prefix of this val draw
    # (same shuffles, larger quotas); assert whatever the caller names
    have = {(r["pmcid"], r["task_kind"]) for r in train_rows} | {(r["pmcid"], r["task_kind"]) for r in val_rows}
    have_val = {(r["pmcid"], r["task_kind"]) for r in val_rows}
    for sub in a.superset_of:
        rows = pl.read_jsonl(sub)
        key = {(r["pmcid"], r["task_kind"]) for r in rows}
        target = have_val if "val" in sub.name else have
        missing = sorted(key - target)
        if missing:
            raise SystemExit(f"{sub} is not contained in this build: {len(missing)} rows missing, e.g. {missing[:3]}")
        # a val case of the sub-pool must not become a TRAIN case here
        if "val" in sub.name:
            leak = sorted({r["pmcid"] for r in rows} & set(train_cases))
            if leak:
                raise SystemExit(f"{sub} val cases would be trained on: {leak[:3]}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    train_name, val_name = f"tasks_train_{a.tag}.jsonl", f"tasks_val_{a.tag}.jsonl"
    if train_rows:
        pl.write_jsonl(a.out_dir / train_name, train_rows)
    pl.write_jsonl(a.out_dir / val_name, val_rows)

    def tab(rows):
        out: dict[str, dict[str, int]] = {}
        for r in rows:
            out.setdefault(r["label"], {}).setdefault(r["task_kind"], 0)
            out[r["label"]][r["task_kind"]] += 1
        return out
    dropped = sorted(p for p, i in infos.items() if i["mismatch_eligible"] and not i["is_ook"] and not i["corrupt_ok"])
    report = {
        "built_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seed": a.seed,
        "inputs": {"tiered": str(a.tiered), "profiles": str(a.profiles),
                   "frozen_test": str(a.frozen_test), "frozen_test_sha256": pl.sha256_file(a.frozen_test),
                   "serving_manifest": str(a.serving_manifest),
                   "serving_manifest_sha1": pl.sha1_file(a.serving_manifest),
                   "registry": str(a.registry), "registry_sha1": pl.sha1_file(a.registry),
                   "panel_dir": str(a.panel_dir), "images_dir": str(a.images_dir)},
        "serving_rule": {"composite_serving": True, "kinds": list(pl.SERVING_KINDS),
                         "victim_kinds": list(pl.VICTIM_KINDS),
                         "serving_rows_by_kind": kinds_all,
                         "victim_manifest_rows": int(len(victim_base)),
                         "victim_rows_dropped_by_status": dropped_by_status,
                         "serving_manifest_sha1": pl.sha1_file(tmp_serving),
                         "victim_manifest_sha1": pl.sha1_file(tmp_victim),
                         "victim_deny": ({"path": str(a.victim_deny), "sha256": pl.sha256_file(a.victim_deny),
                                          "assets": len(denied)} if denied else None)},
        "candidates": len(infos), "label_mix_target": mix,
        "candidates_with_any_manifest_row": int(cand_any_row),
        "candidates_with_image_record": sum(1 for i in infos.values() if i["records_expected"] > 0),
        "candidates_with_victim_record": sum(1 for i in infos.values() if i["victims_expected"] > 0),
        "val": {"rows": len(val_rows), "cases": len(val_cases), "row_targets": val_targets,
                "by_label_kind": tab(val_rows)},
        "train": {"rows": len(train_rows), "cases": len(train_cases), "case_targets": train_targets,
                  "by_label_kind": tab(train_rows)},
        "corrupt_eligibility": {"mismatch_eligible_but_no_victim_record": len(dropped),
                                "candidates_with_victim_record": sum(1 for i in infos.values() if i["victims_expected"] > 0)},
        "overlap_train_val": 0,
        "superset_of": [str(s) for s in a.superset_of],
        "exclude_pools": [str(s) for s in a.exclude_pools],
        "include_pools": [str(s) for s in a.include_pools],
        "val_exclude_pools": [str(s) for s in a.val_exclude_pools],
        "val_seed_suffix": a.val_seed_suffix,
        "train_rung_hist": {str(k): v for k, v in sorted(__import__("collections").Counter(r["spectrum_rank"] for r in train_rows).items())},
        "train_ir_workup_hist": {str(k): v for k, v in sorted(__import__("collections").Counter(r["ir_workup"] for r in train_rows).items())},
        "visits_per_row_at_640x8": round(640 * 8 / max(1, len(train_rows)), 2),
        "forbidden_in_pools": sorted((set(train_cases) | val_set) & forbidden),
    }
    assert not report["forbidden_in_pools"]
    (a.out_dir / f"pool_report_{a.tag}.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("val", "train", "corrupt_eligibility")}, indent=1))
    print(f"wrote {a.out_dir / train_name} ({len(train_rows)} rows / {len(train_cases)} cases), "
          f"{a.out_dir / val_name} ({len(val_rows)} rows / {len(val_cases)} cases) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
