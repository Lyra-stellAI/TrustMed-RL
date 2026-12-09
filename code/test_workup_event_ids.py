from copy import deepcopy

import pytest

from profile_test_ids import tag_patient
from workup_event_ids import assign_workup_ids, workup_events


def test_case_scoped_numbering_across_stages_preserves_issued_ids():
    initial = {"Test_Name": "Serum sodium", "Results": [{"Analyte": "Sodium", "Value": "120"}]}
    repeat = {"Test_Name": "Serum sodium", "Finding": "Corrected"}
    response = {"Clinical_Response": "Symptoms resolved.", "Lab_Response": [repeat]}
    profile = {"Case_Profile": {"4_Tx_Response": response, "2_Initial_Dx": {"Lab_Initial": [initial]}}}
    untagged = deepcopy(profile)
    assert assign_workup_ids(profile)
    assert (initial["event_id"], repeat["event_id"], response["event_id"]) == ("LAB-01", "LAB-02", "RESP-01")
    assert "event_id" not in initial["Results"][0]
    assert [t["test_id"] for _, t in tag_patient("A", profile)] == [t["test_id"] for _, t in tag_patient("A", untagged)]
    inserted = {"Test_Name": "Another test"}
    profile["Case_Profile"]["2_Initial_Dx"]["Lab_Initial"].insert(0, inserted)
    assert assign_workup_ids(profile)
    assert inserted["event_id"] == "LAB-03" and initial["event_id"] == "LAB-01"
    assert not assign_workup_ids(profile)
    for bad in ("LAB-01", "IMG-03", "LAB-1", "LAB-00"):
        inserted["event_id"] = bad
        with pytest.raises(ValueError, match="Invalid or duplicate"):
            assign_workup_ids(profile)


def test_workup_tags_populated_observations_and_skips_interview_and_placeholders():
    general = {"General_Appearance": "Alert", "Vital_Signs": {"Heart_Rate": {"Value": None, "Unit": "bpm"},
               "Blood_Pressure": {"Systolic": 80, "Diastolic": None, "Unit": "mmHg"}},
               "Organ_System_Findings": [{"Finding": "Localized tenderness"}]}
    profile = {"Case_Profile": {"OSCE_Examination": {"Patient_Actor": {"CC": [{"fact_id": "CC-01"}]}},
        "2_Initial_Dx": {"Clinical_Assessment": {"Clinical_Assessment": ""}, "Physical_Exam_Initial": general},
        "3_Intervention": {"Procedure": [{"Name": "Biopsy"}]}, "5_Etiology_Dx": [{"Final_Diagnosis": {"Diagnosis": "Reported"}}],
        "6_Definitive_Plan": {"Tx_Response_Followup": [{"Clinical_Outcome": "Recovered", "Imaging_Outcome": [{"Test_Name": "CT"}]}]}}}
    assign_workup_ids(profile)
    events = {e.record["event_id"]: e for e in workup_events(profile)}
    assert set(events) == {"PE-01", "PE-02", "VS-01", "PROC-01", "DX-01", "FU-01", "IMG-01"}
    assert events["PE-01"].details() == {"General_Appearance": "Alert"}
    assert events["FU-01"].details() == {"Clinical_Outcome": "Recovered"}
    assert "event_id" not in general["Vital_Signs"]["Heart_Rate"]
    assert profile["Case_Profile"]["OSCE_Examination"]["Patient_Actor"]["CC"] == [{"fact_id": "CC-01"}]
