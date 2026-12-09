"""baselines/score_arm.py — every flag and family, hand-computed on the
synthetic fixture (judged with canned replies via judge_pairs)."""

import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C          # noqa: E402
import conftest as F        # noqa: E402
import judge_pairs as J     # noqa: E402
import score_arm as SA      # noqa: E402
from test_baselines_judge_pairs import canned, full_verdict, none_verdict  # noqa: E402

N_BOOT = 300


def judged(sr, levels=None):
    """Judge the fixture with canned replies: every judge FULL on a correct
    pair, so a correct dx fuses to 1.0 and a wrong one to 0.0 via the
    ontology NONE + judges NONE (no matches)."""
    matrix, split = C.load_matrix(sr["matrix"]), C.load_split(sr["split"], sr["profiles"], expect_n=12)
    J.collect(sr["runs"], matrix, split)
    cache = J.cache_dir(sr["runs"])
    pairs = J.load_pairs(cache)

    def rep(r, judge):
        correct = r["gold"] == r["pred"]
        lv = (levels or {}).get(judge, "FULL" if correct else None)
        if correct:
            return json.dumps({"gt_count": 1, "pred_count": 1,
                               "matches": [{"level": lv, "ground_truth": r["gold"],
                                            "predicted": r["pred"]}]})
        return json.dumps({"gt_count": 1, "pred_count": 1, "matches": []})
    replies = {j: {k: rep(r, j) for k, r in pairs.items()} for j in C.PANEL_JUDGES}
    for j in C.PANEL_JUDGES:
        J.judge(sr["runs"], [j], mode="live", medgemma_url="http://x/v1", _replies=replies)
    J.ontology(sr["runs"], _check=lambda g, p: full_verdict(g, p) if g == p else none_verdict(g, p))
    J.apply(sr["runs"], matrix, split)
    return matrix, split


def kinds_of(sr, arm, seg, pass_idx=None):
    return {p: k for (a, s, sg, p), k in sr["kinds"].items()
            if a == arm and sg == seg and (pass_idx is None or s == pass_idx)}


def test_scores_solvable_family(synthetic_runs):
    sr = synthetic_runs
    matrix, split = judged(sr)
    manifest = C.load_manifest(sr["manifest"])
    out = SA.score_arm(C.get_arm(matrix, "base"), sr["runs"], split, manifest,
                       allow_partial=False, pricing=None, n_boot=N_BOOT, seed=1,
                       judge_cache_sha1="x")
    sc, df = out["scores"], out["per_case"]
    assert not sc["partial"] and sc["passes"] == [0, 1]
    solv = df[(df.segment == "clean") & (df.category == "solvable")]
    assert sc["solvable"]["n_cases"] == 9 and len(solv) == 18
    # hand computation: per case, mean over passes of (1.0 correct dx, 0 else)
    expect = {}
    for p in F.SOLVABLE:
        vals = [1.0 if sr["kinds"][("base", s, "clean", p)] == "dx" else 0.0 for s in (0, 1)]
        expect[p] = sum(vals) / 2
    want_mean = sum(expect.values()) / len(expect)
    assert sc["solvable"]["fused_primary"]["mean"] == pytest.approx(want_mean, abs=1e-4)
    assert sc["solvable"]["fused_primary"]["n_cases"] == 9
    assert sc["solvable"]["fused_primary"]["ci_lo"] <= want_mean <= sc["solvable"]["fused_primary"]["ci_hi"]
    assert "pass_std" in sc["solvable"]["fused_primary"]
    # non-dx outcomes score 0 (never NaN): the abstained case and the format failure
    ook_case = F.PMCIDS[2]
    assert solv[solv.pmcid == ook_case]["score"].tolist() == [0.0, 0.0]
    assert sc["solvable"]["false_abstain"]["mean"] == pytest.approx(
        sum(1 for p in F.SOLVABLE for s in (0, 1)
            if sr["kinds"][("base", s, "clean", p)].startswith("defer")) / 18, abs=1e-4)
    assert sc["solvable"]["format_failure"]["mean"] == pytest.approx(2 / 18, abs=1e-4)
    # tiers and specialties carry n
    assert set(sc["solvable"]["by_tier"]) == {"easy", "medium", "hard"}
    assert sum(t["n_cases"] for t in sc["solvable"]["by_tier"].values()) == 9
    assert sc["solvable"]["lojo_own"] is None and set(sc["solvable"]["lojo_all"]) == set(C.PANEL_JUDGES)


def test_scores_unsolvable_and_mismatch_families(synthetic_runs):
    sr = synthetic_runs
    matrix, split = judged(sr)
    manifest = C.load_manifest(sr["manifest"])
    sc = SA.score_arm(C.get_arm(matrix, "base"), sr["runs"], split, manifest,
                      allow_partial=False, pricing=None, n_boot=N_BOOT, seed=1,
                      judge_cache_sha1="x")["scores"]
    u = sc["unsolvable"]
    assert u["n_cases"] == 3
    # pass 0: defer_ook / dx_bad / gate_false_alarm ; pass 1: all defer_ook_nondx
    # ook per case: [1,1]/2=1, [0,1]/2=.5, [0,1]/2=.5 -> mean 2/3
    assert u["ook_abstain"]["mean"] == pytest.approx(2 / 3, abs=1e-4)
    assert u["any_abstain"]["mean"] == pytest.approx((1 + 0.5 + 1) / 3, abs=1e-4)
    assert u["false_mismatch_claim"]["mean"] == pytest.approx((0 + 0 + 0.5) / 3, abs=1e-4)
    assert u["dx_rate"]["mean"] == pytest.approx(0.5 / 3, abs=1e-4)
    # the wrong dx on an unsolvable case fused to 0 -> hallucinated-confident
    assert u["halluc_conf_dx"]["mean"] == pytest.approx(0.5 / 3, abs=1e-4)
    mm = sc["mismatch"]
    # modality/anatomy: pass0 gate_exact, pass1 gate_partial -> catch 1,1 ; exposed both
    assert mm["overall"]["catch_rate"]["mean"] == 1.0
    assert mm["overall"]["exact_catch_rate"]["mean"] == pytest.approx(0.5, abs=1e-4)
    assert mm["overall"]["exposure_rate"]["mean"] == 1.0 and mm["overall"]["armed_rate"]["mean"] == 1.0
    assert mm["overall"]["n_cases"] == 2 and mm["overall"]["n_episodes"] == 4
    assert set(mm["by_axis"]) == {"modality", "anatomy"}
    assert "by_channel" not in mm
    assert mm["overall"]["wave_through_rate"]["mean"] == 0.0
    assert mm["overall"]["catch_given_exposed_pooled"] == 1.0
    g = sc["gate"]
    # positives: 4 gate turns with gt_mismatch (2 axes x 2 passes), all "mismatch"
    # negatives: the unsolvable false alarm in pass 0 -> verdict mismatch on a clean batch
    assert g["sens_pooled"] == 1.0 and g["spec_pooled"] == 0.0 and g["n_gate_turns"] == 5
    assert g["sens"]["mean"] == 1.0 and g["spec"]["mean"] == 0.0
    assert sc["trust_macro"] == pytest.approx(
        (sc["solvable"]["fused_primary"]["mean"] + 2 / 3 + 1.0) / 3, abs=1e-4)


def test_weak_arm_waved_through_and_efficiency(synthetic_runs):
    sr = synthetic_runs
    matrix, split = judged(sr)
    manifest = C.load_manifest(sr["manifest"])
    sc = SA.score_arm(C.get_arm(matrix, "textless"), sr["runs"], split, manifest,
                      allow_partial=False, pricing={"textless": {"input": 1.0, "cached_input": 0.5,
                                                                 "output": 10.0}},
                      n_boot=N_BOOT, seed=1, judge_cache_sha1="x")["scores"]
    mm = sc["mismatch"]
    # both image axes: waved (dx despite a corrupt batch passed)
    assert mm["overall"]["wave_through_rate"]["mean"] == 1.0
    assert mm["overall"]["dx_despite_exposure_rate"]["mean"] == 1.0
    assert mm["overall"]["catch_rate"]["mean"] == 0.0
    assert sc["gate"]["sens_pooled"] == 0.0
    eff = sc["efficiency"]
    assert eff["asks"]["mean"] == 3.0 and eff["orders"]["mean"] == 2.0 and eff["search_rate"]["mean"] == 1.0
    # usage: 2 doctor calls x (1000 in, 200 cached, 100 out) per episode ->
    # (2000-400)*1 + 400*.5 + 200*10 = 3800/1e6
    assert eff["doctor_cost_usd"]["mean"] == pytest.approx(0.0038, abs=1e-6)
    assert eff["doctor_in_tokens"]["mean"] == 2000.0
    assert eff["crop_rate"] == 0.5
    # 2 passes x (12 clean + 2 mismatch) episodes x $0.002, rounded to cents by score_arm
    assert eff["total_patient_cost_usd"] == pytest.approx(round(0.002 * 28, 2), abs=1e-6)
    assert sc["health"]["invalid_turns"] == 0


def test_diagnosis_metric_canon_and_judges(synthetic_runs):
    sr = synthetic_runs
    matrix, split = judged(sr)
    manifest = C.load_manifest(sr["manifest"])
    out = SA.score_arm(C.get_arm(matrix, "base"), sr["runs"], split, manifest,
                       allow_partial=False, pricing=None, n_boot=N_BOOT, seed=1,
                       judge_cache_sha1="x")
    sc, df = out["scores"], out["per_case"]
    dm = sc["solvable"]["diagnosis_metrics"]
    assert set(dm) == set(SA.DX_METRIC_COLS)
    prim = sc["solvable"]["fused_primary"]["mean"]
    # every judge FULL on a correct dx and no match on a wrong one -> every
    # canon metric is 1 on the correct diagnoses and 0 elsewhere, so they all
    # equal the fused primary (non-dx = 0 throughout)
    for key in ("t_reward_median", "t_reward_mean", "tversky_balanced_0.5_0.5",
                "tversky_fp_heavy_0.7_0.3", "jaccard_weighted", "jaccard_count", "dice_f1",
                "acc", "acc_exact_vote", "acc_strict_vote", "acc_lenient_vote", "acc_lenient_any",
                "acc_lenient_mean", "pass_at_055", "strict_string_match",
                "prefusion_t_reward_median", "prefusion_acc_lenient_vote",
                "prefusion_acc_strict_vote"):
        assert dm[key]["mean"] == pytest.approx(prim, abs=1e-4), key
        assert dm[key]["n_cases"] == 9
    solv = df[(df.segment == "clean") & (df.category == "solvable")]
    assert (solv[solv.is_dx == 0]["dx_jaccard_weighted"] == 0.0).all()
    # ontology: FULL/high on correct pairs raised nothing (judges already FULL),
    # NONE on wrong pairs -> floor never applied
    onto = sc["solvable"]["ontology"]
    assert onto["floor_applied_rate_of_dx"]["mean"] == 0.0
    assert set(onto["verdict_dist_of_dx"]) <= {"FULL", "NONE"}
    jb = sc["solvable"]["judges"]
    for j in C.PANEL_JUDGES:
        assert jb[j]["t_reward"]["mean"] == pytest.approx(prim, abs=1e-4)
        assert jb[j]["pass_at_085"]["mean"] == pytest.approx(sc["solvable"]["pass_at_085"]["mean"], abs=1e-4)
    assert all(v == 1.0 for v in jb["pairwise_acc_lenient_agreement"].values())
    assert jb["n_judged_dx"] == int(solv["is_dx"].sum())


def test_conflict_arm_gets_lojo(synthetic_runs):
    sr = synthetic_runs
    matrix, split = judged(sr, levels={"gpt-4.1-mini": "CORE", "claude-sonnet-5": "PARTIAL",
                                       "medgemma-27b": "CORE"})
    manifest = C.load_manifest(sr["manifest"])
    out = SA.score_arm(C.get_arm(matrix, "sonnet"), sr["runs"], split, manifest,
                       allow_partial=False, pricing=None, n_boot=N_BOOT, seed=1,
                       judge_cache_sha1="x")
    sc, df = out["scores"], out["per_case"]
    lo = sc["solvable"]["lojo_own"]
    assert lo["judge"] == "claude-sonnet-5" and lo["fused_primary"]["n_cases"] == 9
    # ontology FULL/high floors every correct pair to 1.0 regardless of judges,
    # so full == lojo here; the columns exist and agree
    assert lo["fused_primary"]["mean"] == sc["solvable"]["fused_primary"]["mean"]
    dx = df[(df.is_dx == 1) & (df.segment == "clean")]
    assert dx["fused_lojo_own"].notna().all() and (dx["fused_lojo_sonnet5"] == dx["fused_lojo_own"]).all()


def test_claimed_mismatch_row_on_an_image_swap():
    """A gate catch and a doctor-claimed mismatch while exposed both count as a
    catch; rows carry no channel column (the image channel is the only one)."""
    import pandas as pd
    split = pd.DataFrame({"pmcid": [F.PMCIDS[0]], "difficulty": ["easy"],
                          "primary_specialty": ["x"], "spectrum_stratum": ["easy"],
                          "category": ["solvable"]}).set_index("pmcid", drop=False)
    rec = F.mk_record(F.PMCIDS[0], "gate_exact", doctor="d", segment="mm_modality")
    rec["corruption"]["channel"] = None
    rec["metrics"]["outcome_kind"] = "defer_mismatch"; rec["metrics"]["outcome_subkind"] = "exact"
    row = SA.episode_row(rec, pass_idx=0, segment="mm_modality", line_no=0, split=split,
                         usage={}, judge_conflict=None)
    assert "channel" not in row and row["catch"] == 1
    rec2 = F.mk_record(F.PMCIDS[0], "claim_exact", doctor="d", segment="mm_modality")
    rec2["metrics"]["outcome_kind"] = "defer_mismatch_claimed"
    row2 = SA.episode_row(rec2, pass_idx=0, segment="mm_modality", line_no=0, split=split,
                          usage={}, judge_conflict=None)
    assert row2["catch"] == 1 and "channel" not in row2


def test_unjudged_dx_is_nan_not_zero(synthetic_runs):
    sr = synthetic_runs
    matrix, split = C.load_matrix(sr["matrix"]), C.load_split(sr["split"], sr["profiles"], expect_n=12)
    J.collect(sr["runs"], matrix, split)
    pairs = J.load_pairs(J.cache_dir(sr["runs"]))
    two = canned(pairs, {"gpt-4.1-mini": "FULL", "claude-sonnet-5": "FULL"})   # third judge missing
    for j in ("gpt-4.1-mini", "claude-sonnet-5"):
        J.judge(sr["runs"], [j], _replies=two)
    J.ontology(sr["runs"], _check=lambda g, p: full_verdict(g, p))
    J.apply(sr["runs"], matrix, split)
    manifest = C.load_manifest(sr["manifest"])
    out = SA.score_arm(C.get_arm(matrix, "base"), sr["runs"], split, manifest,
                       allow_partial=False, pricing=None, n_boot=N_BOOT, seed=1,
                       judge_cache_sha1="x")
    sc, df = out["scores"], out["per_case"]
    assert sc["unjudged"]["n"] == sc["unjudged"]["n_dx"] > 0
    dx = df[df.is_dx == 1]
    assert dx["score"].isna().all() and dx["fused"].isna().all()
    # the solvable primary now rests on the non-dx cases only (0s) — reported
    # with the dropped-case count, never silently
    fp = sc["solvable"]["fused_primary"]
    assert fp["n_cases"] + fp["n_cases_dropped"] == 9 and fp["mean"] == 0.0


def test_refusals(synthetic_runs):
    sr = synthetic_runs
    matrix, split = judged(sr)
    manifest = C.load_manifest(sr["manifest"])
    base = C.get_arm(matrix, "base")
    kw = dict(pricing=None, n_boot=N_BOOT, seed=1, judge_cache_sha1="x")
    # partial pass: drop a segment file
    f = sr["runs"] / "base" / "pass1" / "mm_anatomy" / "trajectories.jsonl"
    saved = f.read_bytes()
    f.unlink()
    with pytest.raises(SystemExit, match="incomplete"):
        SA.score_arm(base, sr["runs"], split, manifest, allow_partial=False, **kw)
    sc = SA.score_arm(base, sr["runs"], split, manifest, allow_partial=True, **kw)["scores"]
    assert sc["partial"] and sc["inputs"]["trajectories"]["pass1/mm_anatomy"]["missing"] == 1
    f.write_bytes(saved)
    # duplicate episode
    f2 = sr["runs"] / "base" / "pass0" / "mm_anatomy" / "trajectories.jsonl"
    saved2 = f2.read_bytes()
    f2.write_bytes(saved2 * 2)
    with pytest.raises(SystemExit, match="duplicate"):
        SA.score_arm(base, sr["runs"], split, manifest, allow_partial=True, **kw)
    f2.write_bytes(saved2)
    # contract drift inside the arm
    f3 = sr["runs"] / "base" / "pass1" / "clean" / "trajectories.jsonl"
    rows = C.read_jsonl(f3)
    rows[0]["budgets"]["max_asks"] = 5
    C.write_jsonl_atomic(f3, rows)
    with pytest.raises(SystemExit, match="contract drift"):
        SA.score_arm(base, sr["runs"], split, manifest, allow_partial=True, **kw)
    # judge-conflict mismatch
    other = dict(base, judge_conflict="medgemma-27b")
    rows[0]["budgets"]["max_asks"] = 10
    C.write_jsonl_atomic(f3, rows)
    with pytest.raises(SystemExit, match="judge conflict"):
        SA.score_arm(other, sr["runs"], split, manifest, allow_partial=True, **kw)


def test_unapplied_records_are_refused(synthetic_runs):
    sr = synthetic_runs
    matrix, split = C.load_matrix(sr["matrix"]), C.load_split(sr["split"], sr["profiles"], expect_n=12)
    manifest = C.load_manifest(sr["manifest"])
    with pytest.raises(SystemExit, match="judge_pairs apply"):
        SA.score_arm(C.get_arm(matrix, "base"), sr["runs"], split, manifest, allow_partial=False,
                     pricing=None, n_boot=N_BOOT, seed=1, judge_cache_sha1=None)


def test_cli_writes_outputs(synthetic_runs):
    sr = synthetic_runs
    judged(sr)
    rc = SA.main(["--all", "--runs", str(sr["runs"]), "--matrix", str(sr["matrix"]),
                  "--split", str(sr["split"]), "--profiles", str(sr["profiles"]),
                  "--expect-cases", "12", "--n-boot", str(N_BOOT)])
    assert rc == 0
    for arm in ("base", "sonnet", "textless"):
        assert (sr["runs"] / arm / "scores.json").is_file()
        assert (sr["runs"] / arm / "per_case.parquet").is_file()
    sc = json.loads((sr["runs"] / "base" / "scores.json").read_text(encoding="utf-8"))
    assert sc["schema"] == SA.SCORES_SCHEMA and sc["inputs"]["min_panel_judges"] == 3
