"""Regression tests for the disease-specific diagnostic workup reward."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from required_tests import load_rubrics, score_required_tests


def case_rubric():
    return {"pmcid": "case", "gold": "example", "source": "test fixture",
            "pathways": [[["A", "equivalent A"], ["B"]], [["C"]]]}


def records():
    return [SimpleNamespace(rid=i, name=name, findings="Recorded result")
            for i, name in enumerate(["A", "equivalent A", "B", "C", "incidental"])]


def test_required_groups_and_alternative_pathways():
    def score(ids):
        return score_required_tests(case_rubric(), "Example", records(), set(ids))
    assert score([4])["missing_fraction"] == 1.0
    assert score([1])["missing_fraction"] == 0.5
    assert score([0, 1, 4])["missing"] == 1
    assert score([1, 2])["missing"] == 0
    assert score([3])["missing"] == 0


def test_availability_and_annotation_scope():
    r = case_rubric()
    chart = records()
    chart[2].findings = "Not available in record."
    # The first route cannot be assessed. The alternative is still obtainable.
    assert score_required_tests(r, "example", chart, {0, 1})["required"] == 1
    assert score_required_tests(r, "example", chart[:3], {0})["status"] == "unassessable"
    assert score_required_tests(None, "example", chart, set())["status"] == "unlabeled"
    assert score_required_tests(dict(r, pathways=[]), "example", chart, set())["status"] == "no_required_tests"
    with pytest.raises(ValueError, match="differs"):
        score_required_tests(r, "wrong patient label", chart, set())


def test_bank_identity_and_no_double_counting(tmp_path):
    r = case_rubric()
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(r), encoding="utf-8")
    bank, digest = load_rubrics(path)
    assert bank["case"] == r and len(digest) == 64
    path.write_text(json.dumps(dict(r, pathways=[[["A"], ["a"]]])), encoding="utf-8")
    with pytest.raises(ValueError, match="repeated test"):
        load_rubrics(path)


def test_terminal_reward_uses_omissions_and_preserves_task_outcomes():
    import export_gigpo as gx

    board = dict(gx.REWARDS, coverage_mode="required_tests", missing_test_penalty=0.25)
    m = {"outcome_kind": "dx", "outcome_reward": 1.0, "workup_turns": 1,
         "records_expected": 12, "reports_released": 0,
         "required_tests": {"status": "scored", "missing_fraction": 0.5}}
    rec = {"meta": {"pmcid": "fixture", "task_kind": "answer"}, "metrics": m}
    assert gx.terminal_reward(rec, board) == 0.875
    m["reports_released"] = 12
    assert gx.terminal_reward(rec, board) == 0.875
    m["outcome_reward"] = 0
    assert gx.terminal_reward(rec, board) == -0.125
    m["outcome_kind"] = "defer_ook"
    assert gx.terminal_reward(rec, board) == board["false_ook"] - 0.125
    rec["meta"]["task_kind"] = "ook"
    assert gx.terminal_reward(rec, board) == board["ook"]
    rec["meta"]["task_kind"] = "answer"
    m.update(outcome_kind="dx", outcome_reward=1, corruption_armed=True)
    assert gx.terminal_reward(rec, board) == gx.terminal_reward(rec, gx.REWARDS)
    m["corruption_armed"] = False
    m["required_tests"] = {"status": "unassessable"}
    assert gx.terminal_reward(rec, board) == 1
    del m["required_tests"]
    with pytest.raises(ValueError, match="measurement"):
        gx.terminal_reward(rec, board)


def test_live_orders_and_export_use_the_same_action_local_signal(tmp_path):
    import sp_consult as sc
    import sp_consult_gym as gym

    profiles = Path(sc.__file__).resolve().parents[1] / "data" / "profiles_sample_30.jsonl"
    row = dict(next(iter(sc.load_profiles(profiles))), orpha_name="Example condition")
    for field in ("Imaging_Results", "Physiologic_Test_Results", "Pathology_Results"):
        row[field] = []
    row["Laboratory_Test_Results"] = [{"test_name": "Complete blood count", "findings": "Anemia."}]
    cfg = gym.kwargs_to_config(
        {"max_asks": 1, "max_workup_turns": 6, "max_searches": 0, "search_enabled": False},
        profiles=profiles, out=tmp_path, images_dir=tmp_path, rule_violation="noop",
        local_penalty=True, invalid_penalty=-0.01,
    )
    rubric = {"pmcid": row["pmcid"], "gold": "Example condition", "source": "private-test-source",
              "pathways": [[["Complete blood count"]]], "stop_after_confirmation": True}
    board = dict(gym.gx.REWARDS, coverage_mode="required_tests", missing_test_penalty=0.25,
                 local_redundant_orders=True)

    class Patient:
        model = "scripted"

        def complete(self, *args, **kwargs):
            return json.dumps({"answer": "I feel tired.", "used_fact_ids": [], "unknown_topics": []})

    def play(actions):
        session = gym.SpConsultSession(cfg, row, Patient(), score_fn=lambda rec, gold: 1.0,
                                       rewards=board, task_kind="answer", required_test_rubric=rubric)
        req, _ = session.reset()
        assert rubric["source"] not in str(req["messages"])
        steps = [session.step(f"<reasoning>scripted</reasoning>\n<action>{act}</action>")
                 for act in actions]
        assert steps[-1][2]
        return steps, steps[-1][3]["record"]

    ct = "order_tests: Imaging/Computed Tomography"
    cbc = "order_tests: Laboratory/Hematology"
    final = "final_diagnosis: Example condition"
    _, missed = play(["begin_workup", ct, final])
    assert missed["metrics"]["terminal_reward"] == 0.75
    live, rec = play(["begin_workup", ct, ct, cbc, "order_tests: Imaging/Ultrasound", final])
    assert [r[3]["redundant_order"] for r in live] == [None, None, "repeat", None, "after_confirmation", None]
    assert rec["metrics"]["required_tests"]["missing"] == 0
    assert rec["metrics"]["terminal_reward"] == 1
    assert rec["metrics"]["format_forfeits"] == 0
    assert [s[1] for s in live] == [0, 0, 0, 0, 0, 1]
    exported = gym.gx.export_steps(rec, row, cfg, {}, scheme="board")
    assert [s["valid"] for s in exported] == [True, True, False, True, False, True]
    assert [s["trainer_reward"] for s in exported] == [s[1] for s in live]
    board["local_redundant_orders"] = False
    neutral, rec = play(["begin_workup", ct, ct, cbc, final])
    assert rec["metrics"]["repeat_only_test_orders"] == 1
    assert all(s[3]["redundant_order"] is None for s in neutral)
    assert all(s["valid"] for s in gym.gx.export_steps(rec, row, cfg, {}, scheme="board"))
