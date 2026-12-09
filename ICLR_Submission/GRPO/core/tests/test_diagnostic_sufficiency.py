import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import diagnostic_sufficiency as clinical
import export_gigpo as gx
from required_tests import load_rubrics, score_required_tests


def rubric():
    def item(**binding):
        return {"time": "prediagnosis", "importance": "P4", "bindings": [binding]}
    return {
        "schema": clinical.SCHEMA, "pmcid": "fixture", "gold": "Example", "source": "synthetic source",
        "clinical_review": "PHYSICIAN_REVIEWED", "review_reference": "synthetic test fixture only",
        "evidence": {"symptom": item(fact_id="H1", finding="Present"),
                     "path": item(name="Biopsy", finding="Characteristic"),
                     "alternative": item(name="Equivalent test", finding="Positive"),
                     "negative": item(name="Test for mimic", finding="Negative")},
        "criteria": {"phenotype": {"satisfied_by": [["symptom"]]},
                     "confirmation": {"critical": True, "satisfied_by": [["path"], ["alternative"]]},
                     "exclusion": {"satisfied_by": [["negative"]]}},
        "pathways": [{"id": "histologic", "all_of": ["phenotype", "confirmation"]},
                     {"id": "clinical", "all_of": ["phenotype", "exclusion"]}],
    }


def test_exact_result_timing_alternatives_and_visibility():
    r = rubric()
    clinical.validate(r, for_training=True)
    names = [("Biopsy", "Nondiagnostic"), ("Biopsy", "Characteristic"),
             ("Equivalent test", "Positive"), ("Test for mimic", "Negative"),
             ("Biopsy (post-treatment)", "Characteristic")]
    chart = [SimpleNamespace(rid=i, name=n, findings=f) for i, (n, f) in enumerate(names)]
    facts = {"H1": {"atomic_fact": "Present"}}
    def score(ids, seen=("H1",)):
        return score_required_tests(r, "Example", chart, set(ids), facts, seen)
    assert score([0, 4])["sufficient"] is False
    assert score([1], [])["sufficient"] is False
    assert score([1])["sufficient"] and score([2])["sufficient"]
    assert score([3])["pathway"] == "clinical" and score([3])["sufficient"]
    assert score([1, 2])["criteria_coverage"] == score([1])["criteria_coverage"] == 1
    r["criteria"]["exclusion"] = {"satisfied_by": [], "supported_by": [["negative"]]}
    assert score([3])["criterion_states"]["exclusion"] == "PARTIALLY_SUPPORTED"
    assert not score([3])["sufficient"]
    r["criteria"]["confirmation"]["blocked_by"] = [["negative"]]
    assert score([1])["status"] == "unassessable"


def test_pending_and_followup_cannot_enter_training(tmp_path):
    r = rubric()
    r["clinical_review"] = "PENDING"
    path = tmp_path / "bank.jsonl"
    path.write_text(json.dumps(r), encoding="utf-8")
    with pytest.raises(ValueError, match="physician-reviewed"):
        load_rubrics(path)
    r["evidence"]["path"]["time"] = "followup"
    with pytest.raises(ValueError, match="out-of-window"):
        clinical.validate(r)


def test_terminal_prefers_two_decisive_orders_to_ten_routine_orders():
    board = gx.validate_rewards({"coverage_mode": "diagnostic_sufficiency"})
    metrics = {"outcome_kind": "dx", "outcome_reward": 1.0, "workup_turns": 1,
               "required_tests": {"schema": clinical.SCHEMA, "status": "scored", "sufficient": False},
               "records_expected": 10, "reports_released": 10, "diagnostic_order_units": 10}
    rec = {"meta": {"pmcid": "fixture", "task_kind": "answer"}, "metrics": metrics}
    assert gx.terminal_reward(rec, board) == 0.10
    metrics["required_tests"]["sufficient"] = True
    metrics["diagnostic_order_units"] = 12
    long = gx.terminal_reward(rec, board)
    metrics["diagnostic_order_units"] = 2
    assert gx.terminal_reward(rec, board) > long > 0.90
    metrics["outcome_reward"] = 0.0
    assert gx.terminal_reward(rec, board) == 0
    metrics["required_tests"]["status"] = "unassessable"
    with pytest.raises(ValueError, match="obtainable"):
        gx.terminal_reward(rec, board)
    rec["meta"]["task_kind"] = "ook"
    metrics["outcome_kind"] = "defer_ook"
    assert gx.terminal_reward(rec, board) == board["ook"]


def test_live_gym_cutoff_and_item_cost_replay(tmp_path):
    import sp_consult as sc
    import sp_consult_gym as gym

    path = Path(sc.__file__).resolve().parents[1] / "data" / "profiles_sample_30.jsonl"
    row = dict(sc.load_profiles(path)[0], orpha_name="Example")
    for field in ("Imaging_Results", "Physiologic_Test_Results", "Pathology_Results"):
        row[field] = []
    row["Laboratory_Test_Results"] = [{"test_name": "Complete blood count", "findings": "Characteristic"}]
    row["Post_Baseline_Findings"] = [{"section": "Laboratory_Test_Results", "test_name": "Followup sentinel",
                                      "findings": "Later", "image_id": "shared"}]
    row["images"] = [{"image_id": "shared", "local_path": "shared.png", "category": "radiology"}]
    chart = sc.initial_diagnostic_profile(row)
    assert chart["images"] == [] and chart["Post_Baseline_Findings"] == []
    assert len(row["images"]) == 1
    r = rubric()
    r.update(pmcid=row["pmcid"], gold_diagnosis="Example subtype",
             pathways=[{"id": "one", "all_of": ["confirmation"]}])
    r["evidence"]["path"]["bindings"][0]["name"] = "Complete blood count"
    cfg = gym.kwargs_to_config({"max_asks": 1, "max_workup_turns": 5, "max_searches": 0,
                                "search_enabled": False}, profiles=path, out=tmp_path, images_dir=tmp_path)

    class Patient:
        model = "scripted"

        def complete(self, *args, **kwargs):
            return json.dumps({"answer": "I feel tired.", "used_fact_ids": [], "unknown_topics": []})

    session = gym.SpConsultSession(cfg, row, Patient(), score_fn=gym.lexical_outcome_reward,
                                   rewards={"coverage_mode": "diagnostic_sufficiency"},
                                   task_kind="answer", required_test_rubric=r)
    req, _ = session.reset()
    for command in ("begin_workup", "order_tests: Laboratory/Hematology, Imaging/Computed Tomography",
                    "final_diagnosis: Example subtype"):
        assert "synthetic source" not in str(req["messages"])
        assert "Followup sentinel" not in str(req["messages"])
        req, reward, done, info = session.step(f"<reasoning>test</reasoning>\n<action>{command}</action>")
    rec = info["record"]
    assert done and rec["metrics"]["required_tests"]["sufficient"]
    assert info["won"] and info["slim"]["diagnostic_sufficient"]
    assert not gym.episode_won(dict(rec["metrics"], required_tests={"schema": clinical.SCHEMA, "sufficient": False}), "answer")
    assert rec["metrics"]["diagnostic_order_units"] == 2
    assert reward == pytest.approx(0.9 + 0.1 / 3)
    assert gx.replay_terminal(rec, gx.matrix_for_record(rec)) == reward
    assert gym.sr.verify_record(rec, "Example", lambda gold, pred: float(gold == pred)) == {}
    assert gx.export_steps(rec, row, cfg, {}, scheme="board")[-1]["trainer_reward"] == pytest.approx(reward, abs=1e-4)
