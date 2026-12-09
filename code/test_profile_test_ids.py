from copy import deepcopy

import pytest

from profile_test_ids import tag_article, tag_patient


def test_repeat_orders_survive_reordering_and_edits():
    initial = {"Test_Name": "CT", "Timeline": "T0", "Finding": "A"}
    repeat = {"Test_Name": "CT", "Timeline": "T1", "Finding": "B"}
    profile = {"Case_Profile": {"Imaging_Initial": [initial, repeat]}}
    fresh = deepcopy(profile)
    ids = [item["test_id"] for _, item in tag_patient("PMC1_P1", profile)]
    fresh["Case_Profile"]["Imaging_Initial"].reverse()
    assert [t["test_id"] for _, t in tag_patient("PMC1_P1", fresh)] == ids[::-1]
    initial["Finding"] = "Corrected reading"
    profile["Case_Profile"]["Imaging_Initial"].append({"Test_Name": "CT", "Timeline": "T1", "Finding": "B"})
    current = [t["test_id"] for _, t in tag_patient("PMC1_P1", profile)]
    assert current[:2] == ids and len(set(current)) == 3
    with pytest.raises(ValueError, match="Invalid or duplicate"):
        tag_patient("PMC1_P2", profile)


def test_article_records_include_unnamed_and_post_baseline_orders():
    row = {"pmcid": "PMC1", "Imaging_Results": [{"findings": "unnamed"}, {"findings": "unnamed"}],
           "Post_Baseline_Findings": [{"section": "Physical_Examination_Findings", "test_name": "Exam"},
                                      {"section": "Imaging_Results", "test_name": "CT"}]}
    tests = tag_article(row)
    assert [path for path, _ in tests] == [("Imaging_Results", 0), ("Imaging_Results", 1), ("Post_Baseline_Findings", 1)]
    assert len({t["test_id"] for _, t in tests}) == 3
    assert "test_id" not in row["Post_Baseline_Findings"][0]
    row["Imaging_Results"][1]["test_id"] = tests[0][1]["test_id"]
    with pytest.raises(ValueError, match="Invalid or duplicate"):
        tag_article(row)
