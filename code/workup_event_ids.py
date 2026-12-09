"""Case-local event IDs for the staged, per-patient case profile."""

from collections import Counter
from dataclasses import dataclass


STAGES = ("2_Initial_Dx", "3_Intervention", "4_Tx_Response", "5_Etiology_Dx", "6_Definitive_Plan")
TEST_PREFIXES = {"lab": "LAB", "physiologic_test": "PHY", "imaging": "IMG", "pathology": "PATH"}
RECORDS = {
    "Organ_System_Findings": ("PE", ("Finding",)),
    "Clinical_Assessment": ("ASMT", ("Assessment", "Clinical_Assessment")),
    "Procedure": ("PROC", ("Name", "Details", "Sample_Obtained")),
    "Final_Diagnosis": ("DX", ("Diagnosis",)),
    "Medication_Definitive": ("RX", ("Drug_Name", "Initial_Dose", "Dose_Schedule", "Stop_Instruction")),
    "Disposition": ("DISP", ("Status", "Follow_Up")),
}
# The native template stores these three observations as text on their containing record.
TEXT_EVENTS = {"General_Appearance": "PE", "Clinical_Response": "RESP", "Clinical_Outcome": "FU"}


@dataclass
class WorkupEvent:
    prefix: str
    path: tuple
    record: dict
    text_field: str | None = None

    def details(self):
        if self.text_field:
            return {self.text_field: self.record[self.text_field]}
        return {k: v for k, v in self.record.items() if k not in {"event_id", "test_id"}}


def _events(node, path, section):
    if isinstance(node, list):
        for index, item in enumerate(node):
            yield from _events(item, (*path, index), section)
        return
    if not isinstance(node, dict):
        return
    category, _, stage = section.lower().rpartition("_")
    if category in TEST_PREFIXES and stage in {"initial", "response", "etiology", "outcome"}:
        if any(node.get(k) for k in ("Test_Name", "Test_type", "Finding", "Results", "source_text", "media_evidence")):
            yield WorkupEvent(TEST_PREFIXES[category], path, node)
        return
    if section in RECORDS:
        prefix, fields = RECORDS[section]
        if any(node.get(k) for k in (*fields, "source_text", "media_evidence")):
            yield WorkupEvent(prefix, path, node)
        return
    if "Vital_Signs" in path and any(k in node for k in ("Value", "Systolic", "Diastolic")):
        if any(node.get(k) is not None and node[k] != "" for k in ("Value", "Systolic", "Diastolic")):
            yield WorkupEvent("VS", path, node)
        return
    for field, prefix in TEXT_EVENTS.items():
        if node.get(field):
            yield WorkupEvent(prefix, path, node, field)
    for key in sorted(node):
        if key != "media_evidence" and isinstance(node[key], (dict, list)):
            yield from _events(node[key], (*path, key), key)


def workup_events(profile):
    case = profile["Case_Profile"]
    for stage in STAGES:
        if stage in case:
            yield from _events(case[stage], ("Case_Profile", stage), stage)


def assign_workup_ids(profile):
    """Keep issued IDs and append above the largest issued number in each category."""
    events = list(workup_events(profile))
    seen = set()
    largest = Counter()
    for event in events:
        if "event_id" not in event.record:
            continue
        value = event.record["event_id"]
        prefix, _, suffix = value.partition("-") if isinstance(value, str) else ("", "", "")
        number = int(suffix) if suffix.isascii() and suffix.isdigit() else 0
        if prefix != event.prefix or not number or value != f"{prefix}-{number:02d}" or value in seen:
            raise ValueError(f"Invalid or duplicate workup event_id {value!r} at {event.path}")
        seen.add(value)
        largest[prefix] = max(largest[prefix], number)
    for event in events:
        if "event_id" not in event.record:
            largest[event.prefix] += 1
            event.record["event_id"] = f"{event.prefix}-{largest[event.prefix]:02d}"
    return len(events) != len(seen)
