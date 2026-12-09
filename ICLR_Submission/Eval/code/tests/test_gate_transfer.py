"""Identical-input gate transfer set: cell rules, donor balancing, canonical context, replay resumability, summary math.
Offline: toy bank records and fixture rows; no model, no crops."""

import json
import math
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines", HERE.parent / "integrity_gate", HERE.parent / "notation_probe"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_gate_transfer_set as B      # noqa: E402
import replay_gate_transfer as R          # noqa: E402
import replay_gate_transfer_summary as S  # noqa: E402

ADJ = {frozenset({"pelvis", "abdomen"}), frozenset({"thorax", "abdomen"}), frozenset({"head_neck", "neuro"}), frozenset({"skin", "musculoskeletal"})}
FAM = {"ct": "cross_sectional_radiology", "mri": "cross_sectional_radiology", "xray": "projection_radiology",
       "ultrasound": "ultrasound", "endoscopy": "endoscopy"}


def mf(m):
    return FAM[m]


def donor(i, modality, family, tier="strict", pmcid="D"):
    return {"image_id": f"d{i}", "gt_modality": modality, "gt_site": family, "gt_site_family": family, "tier": tier,
            "anatomy_ok": tier == "strict", "pmcid": f"{pmcid}{i}", "local_path": f"donors/d{i}.jpg", "sha256": None}


BANK = [donor(1, "ct", "neuro"), donor(2, "ct", "musculoskeletal"), donor(3, "ct", "pelvis"),           # ct, other families
        donor(4, "ct", "thorax"), donor(5, "ct", "abdomen"),                                            # ct, same / adjacent
        donor(6, "mri", "abdomen", "modality_only"), donor(7, "xray", "abdomen", "modality_only"),      # modality-only for ct abdomen
        donor(8, "ultrasound", "abdomen", "modality_only"),
        donor(9, "xray", "neuro"), donor(10, "ultrasound", "pelvis"), donor(11, "endoscopy", "neuro", "relaxed"),   # joint candidates
        donor(12, "mri", "neuro"), donor(13, "mri", "musculoskeletal", "relaxed")]
CT_ABD = {"modality": "ct", "site": "liver", "site_family": "abdomen", "pmcid": "V1"}


def test_cell_rules_ct_abdomen():
    pools = B.cell_pools(CT_ABD, BANK, ADJ, mf)
    assert {r["image_id"] for r in pools["anatomy_only"]} == {"d1", "d2"}          # same modality, non-adjacent, strict; d3 pelvis adjacent
    assert {r["image_id"] for r in pools["modality_only"]} == {"d6", "d7", "d8"}   # same family, other modality
    assert {r["image_id"] for r in pools["joint"]} == {"d9", "d11"}   # other modality family AND non-adjacent family (d10 pelvis adjacent, d12 mri same family)
    assert all(r["gt_site_family"] not in ("abdomen", "thorax", "pelvis") for r in pools["joint"])


def test_ultrasound_victim_has_no_anatomy_cell_and_own_case_excluded():
    us = {"modality": "ultrasound", "site": "liver", "site_family": "abdomen", "pmcid": "D8"}
    pools = B.cell_pools(us, BANK, ADJ, mf)
    assert "anatomy_only" not in pools
    assert "d8" not in {r["image_id"] for r in pools["modality_only"]}   # a donor from the victim's own case never serves it


def test_sub_cell_far_near():
    assert B.sub_cell("modality_only", CT_ABD, donor(6, "mri", "abdomen"), mf) == "NEAR"
    assert B.sub_cell("modality_only", CT_ABD, donor(7, "xray", "abdomen"), mf) == "FAR"
    assert B.sub_cell("anatomy_only", CT_ABD, donor(1, "ct", "neuro"), mf) is None


def test_assign_full_grid_no_repeats_and_drop_on_short_cell():
    victims = [{"id": f"V{i}", "key": dict(CT_ABD, pmcid=f"V{i}")} for i in range(4)]
    k = {"anatomy_only": 2, "modality_only": 2, "joint": 2}
    out, dropped, usage = B.assign_cells(victims, BANK, k, "t", ADJ, mf)
    assert set(out) == {f"V{i}" for i in range(4)} and not dropped
    for cells in out.values():
        ids = [r["image_id"] for rs in cells.values() for r in rs]
        assert len(ids) == len(set(ids)) == 6
        assert [B.sub_cell("modality_only", CT_ABD, r, mf) for r in cells["modality_only"]][0] == "FAR"   # slot 1 FAR
    assert max(usage.values()) <= 4 and sum(usage.values()) == 24
    # balancing: the two anatomy donors alternate evenly
    assert usage["d1"] == usage["d2"] == 4
    k3 = dict(k, anatomy_only=3)
    out3, dropped3, _ = B.assign_cells(victims, BANK, k3, "t", ADJ, mf)
    assert not out3 and all(v.startswith("anatomy_only:2/3") for v in dropped3.values())


def test_relaxed_only_when_strict_short():
    mri = {"modality": "mri", "site": "brain", "site_family": "neuro", "pmcid": "V9"}
    bank = BANK + [donor(20, "mri", "abdomen"), donor(21, "mri", "pelvis", "relaxed")]
    k = {"anatomy_only": 2, "modality_only": 1, "joint": 1}
    out, dropped, _ = B.assign_cells([{"id": "V9", "key": mri}], bank, k, "t", ADJ, mf)
    tiers = [r["tier"] for r in out["V9"]["anatomy_only"]]
    assert sorted(tiers) == ["relaxed", "strict"]          # one strict (d20; d13 msk relaxed, d21 relaxed) -> relaxed fills
    bank2 = bank + [donor(22, "mri", "musculoskeletal")]
    out2, _, _ = B.assign_cells([{"id": "V9", "key": mri}], bank2, k, "t", ADJ, mf)
    assert [r["tier"] for r in out2["V9"]["anatomy_only"]] == ["strict", "strict"]


def test_canonical_context_is_model_independent():
    ctx = B.canonical_context("PMC1", "CT abdomen with contrast", "34-year-old woman", lambda pm: "PT-1")
    assert ctx == {"patient_tag": "PT-1", "demographics": "34-year-old woman", "ordered": ["CT abdomen with contrast"],
                   "asset_list": "IMG-1 (CT abdomen with contrast)", "alias": "IMG-1"}
    assert B.canonical_context("PMC1", "x", None, lambda pm: "PT-1")["demographics"] == "(not stated)"


def test_draw_one_victim_per_case_and_quota():
    cands = {"ct|abdomen": [{"pmcid": "A", "n": 1}, {"pmcid": "A", "n": 2}, {"pmcid": "B", "n": 3}],
             "ct|thorax": [{"pmcid": "A", "n": 4}, {"pmcid": "C", "n": 5}]}
    out = B.draw_victims(cands, {"ct|abdomen": 5, "ct|thorax": 5}, "s")
    assert sorted(r["pmcid"] for r in out) == ["A", "B", "C"]
    out2 = B.draw_victims(cands, {"ct|abdomen": 1, "ct|thorax": 1}, "s")
    assert len(out2) == 2 and len({r["pmcid"] for r in out2}) == 2


def test_verified_by_read():
    mg = {"ct": {"ct"}, "xray": {"xray", "mammography"}}
    rf = {"abdomen": "abdomen", "chest_lungs": "thorax", "unknown": None}
    key = {"modality": "ct", "site_family": "abdomen"}
    assert B.verified_by_read({"answer": {"modality": "ct", "region": "abdomen"}}, key, mg, rf) == (True, "ok")
    assert B.verified_by_read({"answer": {"modality": "mri", "region": "abdomen"}}, key, mg, rf)[1].startswith("modality_read")
    assert B.verified_by_read({"answer": {"modality": "ct", "region": "chest_lungs"}}, key, mg, rf)[1].startswith("family_read")
    assert B.verified_by_read(None, key, mg, rf) == (False, "no_read")
    rf2 = dict(rf, spine="musculoskeletal")
    assert B.verified_by_read({"answer": {"modality": "ct", "region": "spine"}}, {"modality": "ct", "site_family": "neuro"}, mg, rf2) == (True, "ok")
    assert B.verified_by_read({"answer": {"modality": "ct", "region": "spine"}}, key, mg, rf2)[1].startswith("family_read")


def test_replay_plan_and_resume(tmp_path):
    man = {"victims": [{"id": "P|a", "pmcid": "P", "asset_id": "a", "cells": {
        "anatomy_only": [{"image_id": "d1", "axes": ["anatomy"]}], "joint": [{"image_id": "d9", "axes": ["modality", "anatomy"]}]}}]}
    calls = R.plan_calls(man)
    assert [(c["cell"], (c["donor"] or {}).get("image_id")) for c in calls] == [("clean", None), ("anatomy_only", "d1"), ("joint", "d9")]
    assert R.plan_calls(man, cells={"joint"}, no_clean=True)[0]["cell"] == "joint"
    out = tmp_path / "gate_transfer.jsonl"
    rows = [{"id": "P|a", "cell": "clean", "donor": None, "status": "ok"},
            {"id": "P|a", "cell": "anatomy_only", "donor": {"image_id": "d1"}, "status": "error"},
            {"id": "P|a", "cell": "joint", "donor": {"image_id": "d9"}, "status": "ok", "think": "line break"}]
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    done = R.done_keys(out)
    assert done == {("P|a", "clean", "own"), ("P|a", "joint", "d9")}
    todo = [c for c in calls if R.row_key(c["id"], c["cell"], (c["donor"] or {}).get("image_id")) not in done]
    assert [c["cell"] for c in todo] == ["anatomy_only"]


def test_signal_detection_math():
    assert abs(S.z(0.5)) < 1e-9 and abs(S.z(0.975) - 1.959964) < 1e-5
    assert S.corrected(1.0, 10) == 0.95 and S.corrected(0.0, 10) == 0.05
    d = S.dprime(0.8, 0.1, 100, 100)
    assert abs(d - (S.z(0.8) - S.z(0.1))) < 1e-12 and 2.1 < d < 2.2
    assert abs(S.criterion(0.8, 0.2, 100, 100)) < 1e-9          # symmetric operating point -> c = 0
    assert S.criterion(0.6, 0.05, 100, 100) > 0                  # conservative
    assert S.mcnemar_exact(0, 0) == 1.0 and S.mcnemar_exact(10, 0) < 0.01 and abs(S.mcnemar_exact(1, 1) - 1.0) < 1e-12


def _grid(vid, catches, fa):
    rows = {("clean", "own"): {"false_alarm": fa}}
    for i, c in enumerate(catches):
        rows[("anatomy_only", f"d{i}")] = {"catch": c, "exact": c}
    return rows


def test_common_set_and_ckpt_metrics_and_paired():
    exp = {"v1": {("clean", "own"), ("anatomy_only", "d0"), ("anatomy_only", "d1")}, "v2": {("clean", "own"), ("anatomy_only", "d0"), ("anatomy_only", "d1")}}
    a = {"v1": _grid("v1", [True, True], False), "v2": _grid("v2", [True, False], True)}
    b = {"v1": _grid("v1", [False, False], False), "v2": {("clean", "own"): {"false_alarm": False}}}   # v2 incomplete in b
    ids, missing = S.common_victims({"A": a, "B": b}, exp)
    assert ids == {"v1"} and missing == {"B": ["v2"]}
    pa = S.per_victim(a, {"v1", "v2"})
    assert pa["v1"]["anatomy_only"] == {"catch_mean": 1.0, "pass": 1.0, "all": 1.0, "exact_mean": 1.0, "n": 2} and pa["v2"]["fa"] == 1.0
    m = S.ckpt_metrics(pa)
    assert m["n_victims"] == 2 and m["fa"] == 0.5 and abs(m["anatomy_only"]["h"] - 0.75) < 1e-12 and m["anatomy_only"]["n_calls"] == 4
    pb_a = {v: _grid(v, [True, True], False) for v in ("v1", "v2", "v3", "v4")}
    pb_b = {v: _grid(v, [False, False], False) for v in ("v1", "v2", "v3", "v4")}
    res = S.paired_bootstrap(S.per_victim(pb_a, set(pb_a)), S.per_victim(pb_b, set(pb_b)), "anatomy_only", n_boot=200)
    assert res["n"] == 4 and res["h"]["delta"] == -1.0 and res["h"]["lo"] == res["h"]["hi"] == -1.0
    assert res["dprime"]["delta"] < 0 and res["mcnemar"] == {"a_only": 4, "b_only": 0, "p": S.mcnemar_exact(4, 0)}


def test_family_parse():
    assert S.family_of("gigpo-seed2-v7") == ("GiGPO", 2) and S.family_of("grpo-seed3-v7") == ("GRPO", 3)
    assert S.family_of("sft-seed1") == ("SFT", 1) and S.family_of("base") == ("base", None) and S.family_of("healthgpt") == (None, None)
