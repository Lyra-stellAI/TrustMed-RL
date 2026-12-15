"""Doctor-visible evidence, trainer/replay parity and the two-task curriculum."""
import json
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PACKAGE / "core"), str(PACKAGE / "tools"), str(PACKAGE / "core/verl_integration")]

import curriculum
import export_gigpo as gx
import key_evidence as ke
from build_scoped_evidence import bind_evidence, content_key, stage_inventory
from val_rows import load_val_rows


def test_stage_five_is_inclusive_and_alternative_sources_are_pruned():
    def lab(sid, text):
        return {"event_id": sid, "Test_Name": "Study", "Finding": text}

    early, late = lab("LAB-17", "early result"), lab("LAB-02", "late result")
    raw = {"case_id": "patient", "pmcid": "paper", "historical_reward_case_id": "archive", "profile": {"Case_Profile": {
        "5_Etiology_Dx": [{"Phase_Number": 6, "results": [early]}], "6_Definitive_Plan": {"results": [late]}}}}
    flat = {"case_id": "patient", "source_pmcid": "paper", "OSCE_Examination": {},
            "Physical_Examination_Findings": {}, "Laboratory_Test_Results": [
                dict(event_id=x["event_id"], test_name="Study", findings=x["Finding"], stage=stage)
                for x, stage in ((early, "etiology_6"), (late, "definitive_plan"))]}
    e = ("old-early", content_key(early), [])
    l = ("old-late", content_key(late), [])
    findings = [("mixed", "defining", [e, l]), ("late", "defining", [l]),
                ("only-in-historical-stage-six", "defining", [("old-late", content_key(early), [])])]
    r = bind_evidence(raw, flat, findings, historical={"old-early"})
    assert list(r["evidence"]) == ["mixed"]
    assert r["evidence"]["mixed"]["source_ids"] == ["LAB-17"]
    for shown, expected in ((["LAB-02"], 0), (["LAB-17"], 1)):
        score = ke.measure_sources(r, "patient", ["LAB-02", "LAB-17"], shown)
        assert (score["defining_observed"], score["defining_available"]) == (expected, 1)
    raw["profile"]["Case_Profile"]["6_Definitive_Plan"]["duplicate"] = early
    assert "LAB-17" not in stage_inventory(raw["profile"])
    del r["inventory_scope"]
    with pytest.raises(ValueError, match="stage 5"):
        ke.measure_sources(r, "patient", ["LAB-17"], ["LAB-17"], version=7)


@pytest.mark.parametrize("counts,metrics,source,expected", [
    ((1, 0, 4, 1, 2, 2), {"records_expected": 1, "reports_released": 1}, "defining_major", .125),
    ((0, 0, 4, 1, 2, 2), {"records_expected": 1, "reports_released": 1}, "defining_major", .5),
    ((0, 0, 4, 4, 0, 0), {}, "defining_major", 1),
    ((0, 0, 4, 0, 2, 2), {"records_expected": 1, "reports_released": 1}, "defining_major", 0),
    ((1, 1, 0, 0, 0, 0), {}, "defining_major", 1),
    ((0, 0, 0, 0, 4, 1), {"records_expected": 1, "reports_released": 1}, "supportive", .25),
    ((0, 0, 0, 0, 4, 0), {"records_expected": 1, "reports_released": 1}, "supportive", 0),
    ((0, 0, 0, 0, 0, 0), {"records_expected": 4, "reports_released": 1, "image_findings_inline": 1}, "image_reports", .5),
    ((0, 0, 0, 0, 0, 0), {"records_expected": 2, "reports_released": 0}, "image_reports", 0),
    ((0, 0, 0, 0, 0, 0), {"records_expected": 0}, "none", None),
])
def test_live_and_replayed_diagnosis_use_first_available_tier(counts, metrics, source, expected):
    evidence, inventory, seen = {}, [], []
    for i, tier in enumerate(ke.ALL_TIERS):
        total, observed = counts[2*i:2*i+2]
        ids = [tier + str(j) for j in range(total)]
        inventory.extend(ids)
        seen.extend(ids[:observed])
        evidence.update({sid: {"importance": tier, "source_ids": [sid]} for sid in ids})
    rubric = {"case_id": "p", "inventory_scope": ke.INVENTORY_SCOPE, "evidence": evidence} if evidence else None
    m = ke.complete_measurement(ke.measure_sources(rubric, "p", inventory, seen), metrics)
    assert (m["coverage_source"], m["coverage"]) == (source, expected)
    board = gx.validate_rewards(dict(coverage_mode="key_evidence", key_evidence_version=7, integrity_check=False))
    for grade in (0, .5, 1):
        rec = {"meta": {"task_kind": "answer"}, "metrics": dict(metrics, key_evidence=m, reward_matrix=board,
                                                                outcome_kind="dx", outcome_reward=grade)}
        assert gx.evidence_coverage(rec) == expected
        assert gx.replay_terminal(rec, board) == pytest.approx(grade * (1 if expected is None else .90 + .10*expected))


@pytest.mark.parametrize("suffix", ["", "_C1_sampler_off"])
def test_new_curricula_sample_only_answer_and_abstention(suffix, tmp_path, monkeypatch):
    monkeypatch.delenv("INTEGRITY_CHECK", raising=False)
    sched = curriculum.load_schedule(PACKAGE / f"data/schedule_full256_v7{suffix}.json")
    pool = [dict(pmcid=f"P{i}", task_kind="ook" if i % 5 == 0 else "answer", horizon_class=1,
                 curriculum_score=.4) for i in range(96)]
    state = curriculum.init_state(pool, sched, 20260815, 256)
    for chunk in (0, 12, 32, 63):
        plan = curriculum.emit_chunk(state, chunk)
        assert plan["header"]["quotas"] == {"answer": .85, "ook": .15}
        assert len(plan["plan"]) == 64
        assert {row["task_kind"] for row in plan["plan"]} == {"answer", "ook"}
        assert all("corrupt_rate" not in row["env_kwargs"] and "corrupt_seed" not in row["env_kwargs"]
                   for row in plan["plan"])
    val = tmp_path / "val.jsonl"
    val.write_text("\n".join(map(json.dumps, pool)), encoding="utf-8")
    assert all("corrupt_rate" not in r["env_kwargs"] for r in load_val_rows(val, sched, 32))
    with pytest.raises(ValueError, match="corrupt"):
        curriculum.init_state(pool + [dict(pool[0], task_kind="corrupt")], sched, 20260815, 256)
