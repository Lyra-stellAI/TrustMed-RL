import csv
import gzip
import json

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

import mimic_iv_intake as intake
from context_inputs import ClinicalText
from export_openjev_decisions import export, patient_split
from semantic_states import STATE_FIELDS, packet
from mimic_pretrain_corpus import DAYS, FLAGGED, ORDERED, PERFORMED, POSTED, key
from mimic_pretrain_states import build_days, rl_subject
from mimic_decision_model import DecisionModel, MimicEncoder, loss_per_view


def test_census_includes_patients_without_admissions(tmp_path):
    rows = {"hosp/patients": [{"subject_id": "1"}, {"subject_id": "2"}],
            "hosp/admissions": [{"subject_id": "1", "hadm_id": "12", "admittime": "2100-02-01"}],
            "icu/icustays": [{"subject_id": "1", "hadm_id": "12", "stay_id": "3"}]}
    for name, columns in intake.HEADERS.items():
        path = tmp_path / (name + ".csv.gz")
        path.parent.mkdir(exist_ok=True)
        with gzip.open(path, "wt", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows.get(name, []))
    counts = intake.census(tmp_path)
    assert (counts["patients"], counts["patients_with_admissions"], counts["icu_stays"]) == (2, 1, 1)
    assert tuple(counts.values())[:3] != intake.CENSUS["3.1"]


def test_documented_dates_reveal_only_earlier_results_and_explicit_orders():
    entries = [key(-2,10,63,ORDERED),key(-2,10,67,PERFORMED),key(-2,11,67,POSTED),
               key(-2,11,67,FLAGGED),key(-2,12,72,ORDERED),key(-2,12,72,POSTED),
               key(-2,13,25,PERFORMED),key(-2,14,0,ORDERED),key(-2,15,2,PERFORMED),
               key(31,15,80,PERFORMED)]
    days, rows = build_days(np.array(entries, np.int64))
    assert list(days % DAYS) == [10,12,13,14,15,15]
    assert rows["turn"].tolist() == [1,2,3,4,5,1]
    assert not rows["posted"][0].any()
    assert rows["flags"][1].tolist() == [0, 8]
    assert rows["posted"][2].tolist() == [0, 256] and not rows["flags"][2].any()
    assert rows["ledger"][1].tolist() == [1<<63,0]
    assert rows["ledger"][4].tolist() == [(1<<63)+1,256]
    assert not rows["ledger"][-1].any() and not rows["posted"][-1].any()
    assert rl_subject(np.array([5,8,5]))[0] == rl_subject(np.array([5,8,5]))[-1]


def test_missing_categories_and_missing_reasoning_have_no_supervision_or_policy_mass():
    names = [f"Laboratory/test {i}" for i in range(103)]
    enc = MimicEncoder(names, [[False]*103]*3, "cpu")
    packed = np.array([[1<<63,1<<38]], dtype=np.uint64).view(np.int64)
    a = {k:torch.from_numpy(packed.copy()) for k in ("target","ledger","posted","flags")}
    a.update(demo=torch.tensor([3]),scope=torch.tensor([0]),turn=torch.tensor([2]))
    b,y,known = enc.batch(a,torch.tensor([0]))
    assert y[0].nonzero().flatten().tolist() == [63,102] and torch.equal(known,y.bool())
    model = DecisionModel(103)
    z,lp = model(b,torch.zeros(103,2048))
    assert torch.all(lp.exp()[:,1:4] == 0)
    z.retain_grad()
    loss_per_view(z,y,known).sum().backward()
    assert torch.all(z.grad[:,:,~known[0]] == 0)


def test_known_only_targets_and_temporal_visibility(tmp_path):
    selected, deferred = "Physical examination/respiratory", "Imaging/Radiography"
    clean = ClinicalText([selected, deferred])
    subjects = {}
    for subject in range(100):
        subjects.setdefault(patient_split(subject, 0.3), subject)
        if len(subjects) == 2:
            break
    rows = []
    for subject in subjects.values():
        for admission in range(2):
            row = {"subject_id": subject, "pmcid": f"admission-{subject}-{admission}", "row_id": f"{subject}/{admission}/t2",
                   "turn": 2, "reasoning": "I will examine the lungs now.", "prior_history": [], "prior_orders": [],
                   "prior_workup": [{"turn": 3, "result": "FUTURE_RESULT"}], "intent_target": [selected]}
            row["annotation"] = {"state_sha256": packet(row, clean)["state_sha256"], "annotator": "fixture",
                                 "intent": {deferred: {"teacher": 0.2}}}
            rows.append(row)
    source, out = tmp_path / "states.jsonl", tmp_path / "export"
    source.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    report = export(source, out, rl_fraction=0.3, target="intent")
    for part in subjects:
        assert report["counts"][f"{part}_patients"] == 1
        records = pq.read_table(out / "data" / f"{part}.parquet").to_pylist()
        assert len(records) == 4
        for r in records:
            assert set(json.loads(r["state"])) == set(STATE_FIELDS)
            assert "FUTURE_RESULT" not in r["state"]
            assert r["task"] == "noul"
            if selected in r["question"]:
                assert r["answer"] == {"kind": "hard", "probabilities": [0., 1.]}
            else:
                assert deferred in r["question"] and r["answer"]["kind"] == "soft"
                assert r["answer"]["probabilities"] == pytest.approx([.8, .2])


def test_documented_events_do_not_create_intent_labels(tmp_path):
    source, out = tmp_path / "states.jsonl", tmp_path / "export"
    row = {"subject_id": 1, "pmcid": "case", "row_id": "row", "turn": 1, "reasoning": "Assess the available evidence.",
           "recorded_actions": {"Laboratory/Hematology": 1}}
    source.write_text(json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="No known decisions"):
        export(source, out, rl_fraction=.3, target="intent")
    assert not out.exists()


def test_mimic_doctor_action_uses_only_the_requested_family_and_falls_back_to_parent():
    from doctor_action_model import VERBS
    from mimic_decision_model import ChartDecisionPolicy

    actions = ["Imaging/Radiography", "Imaging/Ultrasonography", "Physical examination/skin"]
    tools = [{"action": a, "function": "order_tests" if i < 2 else "physical_examination",
              "argument": a.split("/", 1)[-1], "aliases": [], "examples": []} for i, a in enumerate(actions)]
    model = DecisionModel(len(actions))
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    cfg = {"tools": tools, "actions": actions, "legacy_arguments": [], "threshold": .6, "test_threshold": .6}
    ck = {"config": cfg, "state_dict": model.state_dict(), "tool_vectors": torch.zeros(3, 2048)}
    parent = ChartDecisionPolicy(ck)
    w = np.zeros((3, 2 + len(VERBS) + 5), dtype=np.float32)
    w[:, 2 + len(VERBS)] = 5.  # Exact, unique item proposed by the doctor.
    affine = {"slope": 1., "intercept": 0.}
    head = {"mode": "full", "coefs": w.tolist(), "legacy_crosswalk": {"imaging/broad": actions[:2]},
            "test_affine": affine, "exam_affine": affine, "test_cut": .6, "exam_cut": .6}
    fitted = ChartDecisionPolicy({**ck, "config": {**cfg, "doctor_action_head": head}})
    state = {"reasoning": "Investigate the cause.", "turn": 1, "prior_orders": []}
    rows = [state, {**state, "doctor_action": "search: treatment"},
            {**state, "doctor_action": "order_tests: Imaging/Radiography"},
            {**state, "doctor_action": "physical_examination: skin"},
            {**state, "doctor_action_menu": "legacy", "doctor_action": "order_tests: Imaging/Broad"},
            {**state, "doctor_action": "order_tests: Imaging/Ultrasonography", "staged": {actions[0]: {"stage": 1}},
             "target": [actions[0]]}]
    original = parent.predict(rows)[0]
    actual, selected = fitted.predict(rows)
    torch.testing.assert_close(actual[:2], original[:2], rtol=0, atol=0)
    torch.testing.assert_close(actual[2, 2], original[2, 2], rtol=0, atol=0)
    torch.testing.assert_close(actual[3, :2], original[3, :2], rtol=0, atol=0)
    assert selected == [[], [], [actions[0]], [actions[2]], [], [actions[1]]]
    assert fitted.choose(rows[2])["test_categories"] == [actions[0]]
