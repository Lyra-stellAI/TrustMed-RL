from convert_legacy_opd import ARTICLE_SECTIONS, FACT_FIELDS, Conversion, measurements, timeline
from workup_event_ids import assign_workup_ids, workup_events


def test_native_physical_exam_and_identity_round_trip():
    quote = "She felt tired at rest."
    actor = {field: [] for field in FACT_FIELDS}
    actor["Demographics"] = {"fact_id": "DEM-01", "atomic_fact": "Adult woman."}
    actor["History_of_Present_Illness"] = [{"fact_id": "HPI-07", "atomic_fact": quote}]
    row = {
        "pmcid": "PMC1", "diagnosis": "Example", "specialty": [], "case_report": quote,
        "OSCE_Examination": {"Objective_for_Doctor": "", "Patient_Actor": actor},
        "Physical_Examination_Findings": {
            "General_Examination": [
                {"location": "General appearance", "findings": "Appeared tired."},
                {"location": "Height and weight", "findings": "Height was 165 cm and weight was 66 kg."}],
            "Vital_Signs": [
                {"location": "Blood pressure", "findings": "Blood pressure was 90/60 mmHg."},
                {"location": "Temperature", "findings": "98.6°F."},
                {"location": "Heart rate", "findings": "80/min."},
                {"location": "Heart rate", "findings": "86/min."},
                {"location": "Oxygen saturation", "findings": "80% to 85% on oxygen."}],
            "Dermatologic_Examination": [{"location": "Left arm", "findings": "Petechiae.",
                                          "image_id": "PMC1_img_1", "panel_id": "FIG1"}]},
        "Post_Baseline_Findings": [], **{section: [] for section in ARTICLE_SECTIONS},
    }
    row["Laboratory_Test_Results"] = [{"test_name": "Example test", "findings": "Negative.",
                                       "test_id": "article:PMC1:T123"}]
    conv = Conversion(row, {}, quote, "1-1")
    mapping = conv.finish("PMC1")
    pe = conv.profile["Case_Profile"]["2_Initial_Dx"]["Physical_Exam_Initial"]
    assert set(pe) == {"Vital_Signs", "General_Appearance", "Organ_System_Findings", "event_id"}
    assert pe["General_Appearance"] == "Appeared tired." and pe["event_id"] == "PE-01"
    vitals = pe["Vital_Signs"]
    assert vitals["Blood_Pressure"]["Systolic"] == 90 and vitals["Blood_Pressure"]["Diastolic"] == 60
    assert vitals["Temperature"]["Value"] == 98.6 and vitals["Temperature"]["Unit"] == "°F"
    assert vitals["Heart_Rate"]["Value"] is None and "event_id" not in vitals["Heart_Rate"]
    assert vitals["Anthropometrics"]["Height"]["Value"] == 165
    assert vitals["Anthropometrics"]["Weight"]["Value"] == 66
    assert len({e["event_id"] for e in mapping if e["source_pointer"].endswith("/General_Examination/1")}) == 2
    findings = pe["Organ_System_Findings"]
    assert [i["Finding"] for i in findings] == ["80/min.", "86/min.", "80% to 85% on oxygen.", "Petechiae."]
    assert findings[-1]["media_evidence"][0]["panel_id"] == "FIG1"
    assert findings[-1]["source_text"] == ""
    assert any(e.get("fact_id") == "HPI-07" for e in mapping)
    assert mapping[-1]["legacy_test_id"] == "article:PMC1:T123"
    assert mapping[-1]["test_id"].startswith("patient:PMC1:T")
    assert not assign_workup_ids(conv.profile)
    assert len(list(workup_events(conv.profile))) == 10


def test_position_subject_range_and_time_are_not_collapsed_into_single_vitals():
    for site, text in [
        ("Standing blood pressure", "90/60 mmHg."),
        ("Temperature", "Between 37°C and 39°C."),
        ("Maternal vital signs", "Heart rate was 80/min."),
        ("Neonatal vital signs", "Heart rate was 160/min."),
        ("Weight", "Previous weight was 85 kg."),
        ("General", "Heart rate was 80/min and rose to 130/min."),
    ]:
        assert measurements("Vital_Signs", {"location": site, "findings": text}) == []
    assert timeline("Six hours post-admission") == "T0+PT6H (Six hours post-admission)"
    assert timeline("On day 7") == ""
