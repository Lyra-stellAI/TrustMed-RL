import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

GRPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GRPO / "core"))
sys.path.insert(0, str(GRPO / "tools"))
import build_key_evidence as build
import export_gigpo as gx
import key_evidence as ke
import sp_consult as sc
import sp_consult_gym as gym
from required_tests import load_rubrics


def case(cid="PMC1"):
    packet = {
        "target_patient": {"case_id": cid, "pmcid": "PMC1"},
        "patient_fact_inventory": [{"fact_id": "H1", "atomic_fact": "Persistent pain"}],
        "clinical_event_inventory": [
            {"event_id": "P1", "Test_Name": "Biopsy", "Finding": "Characteristic pattern"},
            {"event_id": "P2", "Test_Name": "Alternate biopsy", "Finding": "Characteristic pattern"},
            {"event_id": "L1", "Test_Name": "Complete blood count", "Finding": "Abnormal count"},
            {"event_id": "I1", "Test_Name": "MRI", "Finding": "Focal lesion"},
        ],
    }
    def finding(eid, tier, sources):
        return {"evidence_id": eid, "importance": tier, "acquisition_sources": sources}

    items = [
        finding("E1", "defining", [{"event_id": "P1"}, {"event_id": "P2"}]),
        finding("E2", "major", [{"fact_id": "H1"}]),
        finding("E3", "major", [{"event_id": "L1"}]),
        finding("E4", "major", [{"event_id": "I1"}]),
        finding("E5", "supportive", [{"event_id": "I1"}]),
        finding("E6", "defining", [{"fact_id": None}]),
    ]
    annotation = {"case_id": cid, "pmcid": "PMC1", "annotation": {"key_evidence": items}}
    return build.compile_case(annotation, packet, {i["evidence_id"] for i in items}, {})


@pytest.mark.parametrize("version,none,miss_d,miss_m,c_miss_d,c_miss_m", [
    (1, .95, .98535534, .99564355, .5, 5/6),
    (2, .9625, .975, .9958333333, .5, 5/6),
    (3, .90, .9707106781, .9912870929, .5, 5/6),
    (4, .90, .95, .9957427108, .25, 11/12),
    (5, .90, .925, .9996828634, 1/16, .9936673246),
    (6, .90, .925, .9 + .1 * (.75 + .25 * (2/3)**.5), .25, .75 + .25 * (2/3)**.5),
])
def test_weights_and_omissions(version, none, miss_d, miss_m, c_miss_d, c_miss_m):
    r = case()
    assert "E5" not in r["evidence"]
    available = ["P1", "P2", "H1", "L1", "I1"]
    def score(observed):
        return ke.measure_sources(r, "PMC1", available, observed, version=version)
    full = score(available + available)
    assert (full["defining_available"], full["major_available"]) == (1, 3)
    assert ke.multiplier(full, version=version) == 1
    assert ke.multiplier(score([]), version=version) == pytest.approx(none)
    omit_defining = score(["H1", "L1", "I1"])
    omit_major = score(["P2", "L1", "I1"])
    assert omit_defining["coverage"] == c_miss_d
    assert omit_major["coverage"] == pytest.approx(c_miss_m)
    assert ke.multiplier(omit_defining, version=version) == pytest.approx(miss_d)
    assert ke.multiplier(omit_major, version=version) == pytest.approx(miss_m)


@pytest.mark.parametrize("available,weight,empty_score", [(["P1"], "defining", .975), (["L1"], "major", .99375)])
def test_only_one_tier(available, weight, empty_score):
    z = ke.measure_sources(case(), "PMC1", available, available)
    assert z[weight + "_available"] == 1
    assert z["coverage"] == 1
    assert ke.multiplier(z) == 1
    missed = ke.measure_sources(case(), "PMC1", available, [])
    assert ke.multiplier(missed, version=2) == pytest.approx(empty_score)
    assert ke.multiplier(missed) == .90


@pytest.mark.parametrize("d,m", [(1, 1), (1, 12), (2, 1), (5, 1), (5, 50)])
def test_v2_priority_bound_and_monotonicity(d, m):
    def score(observed_d, observed_m):
        return ke.multiplier({"schema": ke.SCHEMA, "status": "scored",
                              "defining_available": d, "major_available": m,
                              "defining_observed": observed_d, "major_observed": observed_m}, version=2)
    assert .95 <= score(0, 0) < score(d, m) == 1
    assert score(0, m) == pytest.approx(.975)
    for observed_d in range(d):
        for observed_m in range(m):
            start = score(observed_d, observed_m)
            gain_d = score(observed_d + 1, observed_m) - start
            gain_m = score(observed_d, observed_m + 1) - start
            assert gain_d > 3 * gain_m > 0


@pytest.mark.parametrize("d,m", [(0, 4), (4, 0), (1, 3), (2, 7)])
@pytest.mark.parametrize("version", [3, 4, 5])
def test_floor_only_when_all_obtainable_findings_are_missed(d, m, version):
    for seen_d in range(d + 1):
        for seen_m in range(m + 1):
            measurement = {"schema": ke.SCHEMA, "status": "scored", "defining_available": d,
                           "major_available": m, "defining_observed": seen_d, "major_observed": seen_m}
            factor = ke.multiplier(measurement, version=version)
            if version == 5 and m:
                major_credit = (1 - 16 ** (-seen_m / m)) / (1 - 1/16)
                c = (15 * seen_d + major_credit) / (15 * d + 1)
            elif version == 4 and m:
                c = (3 * seen_d + seen_m / m) / (3 * d + 1)
            else:
                c = (3 * seen_d + seen_m) / (3 * d + m)
            assert factor == pytest.approx(.90 + .10 * c**.5)
            assert (factor == .90) == (seen_d == seen_m == 0)
            assert (factor == 1.0) == (seen_d == d and seen_m == m)


@pytest.mark.parametrize("defining,major", [(1, 3), (1, 13), (2, 7), (5, 1), (5, 50)])
def test_v5_each_defining_finding_outranks_all_obtainable_majors(defining, major):
    def reward(seen_d, seen_m):
        return ke.multiplier({"schema": ke.SCHEMA, "status": "scored",
                              "defining_available": defining, "major_available": major,
                              "defining_observed": seen_d, "major_observed": seen_m}, version=5)
    for seen_d in range(defining):
        assert reward(seen_d + 1, 0) > reward(seen_d, major)
        assert reward(seen_d, major) > reward(seen_d, major - 1)
    assert reward(0, major) <= .925
    assert reward(defining, major) - reward(0, major) >= .075 - 1e-12


@pytest.mark.parametrize("major", [10, 20, 100])
def test_v5_major_credit_depends_on_percentage_and_tapers(major):
    base = {"schema": ke.SCHEMA, "status": "scored", "major_available": major}
    for seen_d in (0, 1):
        rewards = {}
        for percent, credit in [(0, 0), (20, .4540275440), (30, .602373), (50, .8),
                                (80, .9505932582), (90, .9786994726), (100, 1)]:
            observed = dict(base, major_observed=percent * major // 100)
            major_only = dict(observed, defining_available=0, defining_observed=0)
            assert ke.coverage(major_only, version=5) == pytest.approx(credit, abs=1e-6)
            mixed = dict(observed, defining_available=1, defining_observed=seen_d)
            rewards[percent] = ke.multiplier(mixed, version=5)
        late_gain = rewards[90] - rewards[80]
        assert late_gain > 0
        assert rewards[30] - rewards[20] > 4 * late_gain
        assert rewards[50] - rewards[20] > 10 * late_gain


def test_unknown_reward_version_is_rejected():
    with pytest.raises(ValueError, match="reward version"):
        gx.validate_rewards({"coverage_mode": "key_evidence", "key_evidence_version": 7})


@pytest.mark.parametrize("version", [3, 4, 5, 6])
def test_no_check_versions_exclude_mismatch_from_every_visit_and_replay(version):
    rule = {"coverage_mode": "key_evidence", "key_evidence_version": version}
    board = gym.rewards_for_visit(rule, {"r_ook": .15})
    assert board["integrity_check"] is False and board["key_evidence_version"] == version
    assert (board["coverage_floor"], board["coverage_power"]) == (.90, 1.0 if version == 6 else .5)
    assert not set(gx.CHECK_ONLY_KEYS).intersection(board)
    with pytest.raises(ValueError, match="INTEGRITY_CHECK=0"):
        gx.validate_rewards(dict(rule, integrity_check=True))
    for key in gx.CHECK_ONLY_KEYS:
        with pytest.raises(ValueError, match=key):
            gx.validate_rewards(dict(rule, **{key: 0}))
    for outcome in ("defer_mismatch", "defer_mismatch_claimed"):
        rec = {"meta": {"task_kind": "answer"}, "metrics": {"outcome_kind": outcome, "terminal_reward": .9}}
        with pytest.raises(ValueError, match="no price"):
            gx.replay_terminal(rec, board)


def test_only_delivered_native_findings_from_this_patient_count(tmp_path):
    r = case("PMC1_P1")
    bank_file = tmp_path / "bank.jsonl"
    bank_file.write_text("\n".join(map(json.dumps, [r, case("PMC1_P2")])), encoding="utf-8")
    bank, _ = load_rubrics(bank_file)
    assert set(bank) == {"PMC1_P1", "PMC1_P2"}
    events = [{"kind": "reply", "text": "Pain", "fact_ids": ["H1"]},
              {"kind": "ordered", "event_id": "P1"}, {"kind": "image", "event_id": "P1", "text": "Attached"},
              {"kind": "result", "event_id": "P2", "text": "Later finding", "within_cutoff": False},
              {"kind": "result", "event_id": "L1", "text": ""},
              {"kind": "result", "event_id": "L1", "text": "Not available in record."},
              {"kind": "unavailable", "event_id": "I1", "text": "Unavailable"}]
    available = {"P1", "P2", "L1", "H1", "I1"}
    observed = ke.measure_public_events(r, "PMC1_P1", available, events)
    assert observed["coverage"] == pytest.approx(.25 * (1/3)**.5)
    events += [{"kind": "result", "event_id": id_, "text": "Reported"} for id_ in ("P1", "P1", "P2")]
    assert ke.measure_public_events(r, "PMC1_P1", available, events)["coverage"] == pytest.approx(.75 + .25 * (1/3)**.5)
    with pytest.raises(ValueError, match="different patient"):
        ke.measure_public_events(r, "PMC1_P2", available, events)
    missing = ke.measure_chart(None, "PMC1", [], set(), {}, set())
    assert missing["coverage"] is None and ke.multiplier(missing) == 1
    with pytest.raises(ValueError, match="different patient"):
        ke.measure_chart(r, "PMC1_P2", [], set(), {}, set())
    z = ke.measure_sources(r, "PMC1_P1", [], available)
    assert z["status"] == "no_obtainable_evidence" and ke.multiplier(z) == 1.0


def test_unavailable_or_ambiguous_chart_results():
    r = case()
    def rec(name, finding, rid):
        return SimpleNamespace(name=name, findings=finding, rid=rid)
    chart = [rec("Biopsy", "Nondiagnostic", 1), rec("Biopsy (post-treatment)", "Characteristic pattern", 2),
             rec("MRI", "Focal lesion", 3), rec("MRI", "Focal lesion", 4),
             rec("Complete blood count", "Abnormal count", 5)]
    z = ke.measure_chart(r, "PMC1", chart, {1, 2, 3}, {"H1": {"atomic_fact": "Different history"}}, {"H1"})
    assert (z["defining_available"], z["major_available"], z["coverage"]) == (0, 1, 0.0)


@pytest.mark.parametrize("version,zero_evidence", [(1, .95), (2, .975), (3, .90), (4, .90), (5, .90), (6, .90)])
def test_pricing_only_changes_positive_clean_diagnoses(version, zero_evidence):
    r = gx.validate_rewards({"coverage_mode": "key_evidence", "key_evidence_version": version, "rubric_sha256": "a"})
    z = ke.measure_sources(case(), "PMC1", ["P1"], [])
    def record(dx, turns):
        return {"meta": {"task_kind": "answer"}, "metrics": {
            "outcome_kind": "dx", "outcome_reward": dx, "workup_turns": turns, "key_evidence": z,
            "records_expected": 3, "reports_released": 0, "reward_matrix": dict(r)}}
    rec = record(.8, 1)
    assert gx.terminal_reward(rec, r) == pytest.approx(.8 * zero_evidence)
    assert gx.terminal_reward(record(1, 0), r) == pytest.approx(zero_evidence)
    assert gx.terminal_reward(record(0, 1), r) == 0
    assert gx.terminal_reward(record(0, 0), r) == r["zero_workup_wrong"]
    rec["metrics"].update(outcome_kind="defer_ook")
    assert gx.terminal_reward(rec, r) == r["false_ook"]
    rec = record(1, 1)
    with pytest.raises(ValueError, match="different rubric"):
        gx.replay_terminal(rec, dict(r, rubric_sha256="b"))
    del rec["metrics"]["key_evidence"]
    with pytest.raises(ValueError, match="measurement"):
        gx.replay_terminal(rec, r)
    rec["metrics"]["corruption_armed"] = True
    if version >= 3:
        with pytest.raises(ValueError, match="corruption"):
            gx.terminal_reward(rec, r)
    else:
        assert gx.terminal_reward(rec, r) == gx.terminal_reward(rec, gx.REWARDS)


@pytest.mark.parametrize("version,task", [(2, "answer"), (3, "answer"), (3, "ook"), (4, "answer"), (4, "ook"),
                                          (5, "answer"), (5, "ook"), (6, "answer"), (6, "ook")])
def test_live_gym_and_board_replay(tmp_path, version, task):
    path = Path(__file__).resolve().parent / "data/scripted_profile.jsonl"
    row = dict(sc.load_profiles(path)[0], pmcid="PMC1", orpha_name="Example", images=[])
    for key in ("Physical_Examination_Findings", "Imaging_Results", "Pathology_Results", "Physiologic_Test_Results"):
        row[key] = {} if key == "Physical_Examination_Findings" else []
    row["Laboratory_Test_Results"] = [
        {"test_name": "Complete blood count", "findings": "Abnormal count"},
        {"test_name": "Biopsy", "findings": "Characteristic pattern"}]
    row["Imaging_Results"] = [{"test_name": "MRI", "findings": "Focal lesion"}]
    rule = {"coverage_mode": "key_evidence"}
    config = {}
    if version >= 3:
        config.update(integrity_check=False, anchor_mode=sc.ANCHOR_V8)
    if version != ke.CURRENT_REWARD_VERSION:
        rule["key_evidence_version"] = version
    cfg = gym.kwargs_to_config({"max_asks": 1, "max_workup_turns": 3, "max_searches": 0, "search_enabled": False},
                               profiles=path, out=tmp_path, images_dir=tmp_path, **config)
    class Patient:
        model = "scripted"
        def complete(self, *args, **kwargs):
            return json.dumps({"answer": "I feel tired.", "used_fact_ids": [], "unknown_topics": []})

    sess = gym.SpConsultSession(cfg, row, Patient(), rewards=rule, task_kind=task, required_test_rubric=case())
    req, _ = sess.reset()
    for cmd in ("begin_workup", "order_tests: Laboratory/Hematology", "final_diagnosis: Example"):
        assert "key_evidence" not in str(req["messages"])
        req, reward, done, info = sess.step(f"<reasoning>test</reasoning>\n<action>{cmd}</action>")
    rec = info["record"]
    z = rec["metrics"]["key_evidence"]
    assert done and info["won"]
    assert (z["defining_available"], z["defining_observed"], z["major_observed"]) == (1, 0, 1)
    expected_coverage = {2: .2, 3: .2, 4: .125, 5: .05, 6: .25 * .5**.5}[version]
    assert gx.evidence_coverage(rec) == z["coverage"] == pytest.approx(expected_coverage)
    assert info["slim"]["coverage"] == round(expected_coverage, 4)
    assert gx.image_report_coverage(rec) == 1
    expected_reward = .90 + .10 * (expected_coverage if version == 6 else expected_coverage**.5)
    assert reward == pytest.approx(.97 if version == 2 else expected_reward)
    assert rec["metrics"]["reward_contract"].endswith(f"_key_evidence_v{version}")
    assert rec["metrics"]["reward_matrix"]["key_evidence_version"] == version
    assert gx.replay_terminal(rec, gx.matrix_for_record(rec)) == reward
    assert gx.export_steps(rec, row, cfg, {}, scheme="board")[-1]["trainer_reward"] == pytest.approx(reward)
    if version >= 3:
        assert gx.export_steps(rec, row, cfg, {})[-1]["trainer_reward"] == pytest.approx(reward)
    if version >= 3 and task == "answer":
        previous = gx.matrix_for_record(rec, {"key_evidence_version": 2})
        assert gx.replay_terminal(rec, previous) == pytest.approx(.97)
        for target, target_coverage in ((3, .2), (4, .125), (5, .05)):
            matrix = gx.matrix_for_record(rec, {"key_evidence_version": target})
            assert gx.replay_terminal(rec, matrix) == pytest.approx(.90 + .10 * target_coverage**.5)
    if version == 2:
        # The first version stamped only coverage_mode. Historical replays must select it.
        del rec["metrics"]["reward_matrix"]["key_evidence_version"]
        legacy = gx.matrix_for_record(rec)
        assert gx.contract_name(legacy).endswith("_key_evidence_v1")
        assert gx.evidence_coverage(rec) == .2
        assert gx.replay_terminal(rec, legacy) == pytest.approx(.95 + .05 * .2**.5)
        assert gx.replay_terminal(rec, gx.matrix_for_record(rec, {"key_evidence_version": 2})) == reward


@pytest.mark.parametrize("D,d,M,m,c", [(3, 1, 0, 0, 1/3), (0, 0, 9, 4, 2/3),
                                       (2, 1, 4, 1, .5), (6, 2, 9, 1, 1/3),
                                       (2, 0, 4, 0, 0), (2, 2, 4, 4, 1), (0, 0, 0, 0, None)])
@pytest.mark.parametrize("rho", [0, .1, .4, 1])
def test_distributional_terminal(D, d, M, m, c, rho):
    measurement = dict(schema=ke.SCHEMA, defining_available=D, defining_observed=d, major_available=M,
                       major_observed=m, status="no_obtainable_evidence" if c is None else "scored")
    if c is None:
        assert ke.coverage(measurement) is None
    else:
        assert ke.coverage(measurement) == pytest.approx(c)
    board = gx.validate_rewards(dict(coverage_mode="key_evidence", key_evidence_rho=rho))
    assert (board["coverage_floor"], board["coverage_power"], board["key_evidence_rho"]) == (1-rho, 1, rho)
    for grade in (0, .6, 1):
        rec = {"meta": {"task_kind": "answer"}, "metrics": {"outcome_kind": "dx", "outcome_reward": grade,
               "workup_turns": 0, "key_evidence": measurement, "reward_matrix": board}}
        expected = grade if c is None else grade * ((1-rho) + rho*c)
        assert gx.terminal_reward(rec, board) == pytest.approx(expected)
        assert gx.replay_terminal(rec, gx.matrix_for_record(rec)) == pytest.approx(expected)


@pytest.mark.parametrize("rho", [-.01, 1.01, float("nan"), float("inf"), None, True])
def test_distributional_rho_is_bounded(rho):
    with pytest.raises(ValueError, match="rho"):
        gx.validate_rewards(dict(coverage_mode="key_evidence", key_evidence_rho=rho))


def test_archived_flat_chart_resolves_to_one_verified_patient(tmp_path):
    first, second = case("PMC1_P1"), case("PMC1_P2")
    bank = {r["case_id"]: r for r in (first, second)}
    article = {"report_sha256": ke.report_digest("Patient two.\nFever."),
               "archived_patient": "PMC1_P2", "patients": {"PMC1_P1": "PMC1_P1", "PMC1_P2": "PMC1_P2",
                                                         "PMC1_P3": None}}
    index = {"PMC1": article}
    row = {"pmcid": "PMC1", "case_report": "Patient two.  Fever."}
    selected = ke.rubric_for_chart(bank, row, index)
    assert selected["case_id"] == "PMC1" and selected["evidence"] is second["evidence"]
    assert ke.measure_chart(selected, "PMC1", [], set(), {}, set())["patient_case_id"] == "PMC1_P2"
    assert ke.rubric_for_chart(bank, dict(row, case_report="Different chart."), index) is None
    assert ke.rubric_for_chart(bank, dict(row, case_id="PMC1_P1"), index)["evidence"] is first["evidence"]
    assert ke.rubric_for_chart(bank, dict(row, case_id="PMC1_P3"), index) is None
    assert second["case_id"] == "PMC1_P2"
    (tmp_path / "key_evidence_patient_map.json").write_text(json.dumps({"articles": index, "rubric_sha256": "a"}))
    assert ke.load_patient_map(tmp_path / "bank.jsonl", "a")[0] == index
    assert ke.load_patient_map(tmp_path / "bank.jsonl", "different") == ({}, None)
