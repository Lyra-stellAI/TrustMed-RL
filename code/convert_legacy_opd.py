"""Build the per-patient OPD inventory from the frozen flat and phase-tree profiles."""

import argparse
import hashlib
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from profile_test_ids import ARTICLE_SECTIONS, json_pointer, tag_patient
from workup_event_ids import assign_workup_ids, workup_events


ROOT = Path(__file__).resolve().parents[1]
OPD = ROOT / "ICLR_Submission/opd"
FLAT = OPD / "old_format/profiles.parquet"
NATIVE = OPD / "new_format/profiles_per_patient.jsonl"
PACKETS = ROOT / "Dataset/RareArena_parquet/cases.parquet"
ARTICLES = PACKETS.with_name("case_reports.parquet")
PANELS = ROOT / "ICLR_Submission/Image/panel_assets.parquet"
CONTEXT = ("0_Patient_Context",)
PRESENTATION = ("1_Presentation",)
FACT_FIELDS = {
    "Demographics": (CONTEXT, "DEM"),
    "Past_Medical_History": (CONTEXT + ("PMH",), "PMH"),
    "Surgical_or_Procedural_History": (CONTEXT + ("PMH",), "PSH"),
    "Medication_History": (CONTEXT + ("PMH",), "MED"),
    "Family_History": (CONTEXT, "FH"), "Social_History": (CONTEXT, "SH"),
    "Chief_Complaint": (PRESENTATION, "CC"), "History_of_Present_Illness": (PRESENTATION, "HPI"),
    "Denied_Symptoms": (PRESENTATION, "NEG"), "Review_of_Systems": (PRESENTATION, "ROS"),
}
TEST_FIELDS = dict(zip(ARTICLE_SECTIONS, ("Lab_Initial", "Physiologic_Test_Initial", "Imaging_Initial", "Pathology_Initial")))
MEDIA_FIELDS = ("image_id", "panel_id", "modality", "view", "stain", "magnification", "source_order")
PE_PATH = ("Case_Profile", "2_Initial_Dx", "Physical_Exam_Initial")
ACTOR_PATH = ("Case_Profile", "OSCE_Examination", "Patient_Actor")


def lookup(node, path):
    for key in path:
        node = node[key]
    return node


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def line(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def decode(row):
    return {**row, **{k: json.loads(row[k]) for k in (
        "OSCE_Examination", "Physical_Examination_Findings", *ARTICLE_SECTIONS,
        "Post_Baseline_Findings", "images", "tables")}}


def passage_index(report):
    """Index complete sentences in the target vignette. Paraphrases never become quotations."""
    found = {}
    for part in re.split(r"(?<=[.!?])\s+|\n+", report):
        key = " ".join(part.lower().split()).strip(" .")
        if len(key.split()) >= 4:
            found[key] = part.strip() if key not in found else ""
    return found


CASE_HEADING = re.compile(r"^[ \t]*(?:\d+(?:\.\d+)*\.?[ \t]+)?(?:case (?:presentation|report|history|description)"
                          r"|presentation of (?:the |a )?case|report of a case)[ \t.:]*$", re.I | re.M)
END_HEADING = re.compile(r"^[ \t]*(?:\d+(?:\.\d+)*\.?[ \t]+)?(?:discussion|conclusions?|references"
                         r"|acknowledg(?:e)?ments|discussion and conclusions?)[ \t.:]*$", re.I | re.M)
MULTI_CASE = re.compile(r"\b(?:case|patient)\s+(?:[2-9]\d*|ii|iii|two)\b|\b(?:two|three|four|five|six)"
                        r"\s+(?:patients|cases)\b", re.I)


def article_passages(vignette, article, record_id, *, allow_single_section=True):
    target = passage_index(vignette)
    matches = {k: text for k, text in passage_index(article).items() if target.get(k) and text}
    headings = list(CASE_HEADING.finditer(article))
    if allow_single_section and record_id.endswith("-1") and len(headings) == 1:
        body = END_HEADING.split(article[headings[0].end():], maxsplit=1)[0]
        if not MULTI_CASE.search(body):
            matches.update((k, text) for k, text in passage_index(body).items() if text)
    return matches


def timeline(value):
    value = value.strip()
    if re.fullmatch(r"T0(?:[+-]P[\dA-Z.]+)?(?: \([^()]+\))?", value):
        return value
    if value.lower() in {"on admission", "upon admission", "at presentation", "on presentation"}:
        return "T0"
    words = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")
    duration = re.fullmatch(r"(\d+|" + "|".join(words) + r")\s+(minutes?|hours?|days?|weeks?|months?|years?)\s+"
                            r"(before |prior to |after |post[- ])(?:admission|presentation|the encounter)", value, re.I)
    if duration:
        num, unit, when = (part.lower() for part in duration.groups())
        n = int(num) if num.isdecimal() else words.index(num)
        code = {"minute": "TM", "hour": "TH", "day": "D", "week": "W", "month": "M", "year": "Y"}[unit.rstrip("s")]
        interval = "P" + ("T" if code.startswith("T") else "") + str(n) + code[-1]
        return f"T0{'-' if when.startswith(('before', 'prior')) else '+'}{interval} ({value})"
    return ""


def empty_profile(row):
    exam = row["OSCE_Examination"]
    context = exam.get("Encounter_Context") or {}
    actor = {"0_Patient_Context": {"PMH": {}, "Allergy_History": []}, "1_Presentation": {}}
    for field, (path, _) in FACT_FIELDS.items():
        lookup(actor, path)[field] = []
    physical = {"Vital_Signs": {}, "General_Appearance": None, "Organ_System_Findings": []}
    initial = {"Clinical_Assessment": {"Clinical_Assessment": "", "Timeline": "", "source_text": ""},
               "Physical_Exam_Initial": physical, **{key: [] for key in TEST_FIELDS.values()}}
    sections = {
        "OSCE_Examination": {"Objective_for_Doctor": exam["Objective_for_Doctor"],
                             "Encounter_Context": {"Setting": context.get("atomic_fact", ""),
                                                   "Specialty": ", ".join(row["specialty"] or [])},
                             "Patient_Actor": actor},
        "2_Initial_Dx": initial, "3_Intervention": {"Procedure": []},
        "4_Tx_Response": {"Clinical_Response": "", "Lab_Response": [], "Physiologic_Test_Response": [],
                          "Pathology_Response": []},
        "5_Etiology_Dx": [],
        "6_Definitive_Plan": {"Medication_Definitive": [], "Disposition": {"Status": "", "Follow_Up": "",
                              "Timeline": "", "source_text": ""}, "Tx_Response_Followup": []},
    }
    return {"Case_Profile": sections, "Gold_Answer": row["diagnosis"]}


def entries(value, path):
    if isinstance(value, dict):
        if value:
            yield path, value
    else:
        for i, obj in enumerate(value):
            yield (*path, i), obj


def media(raw, image_by_panel):
    if not (raw.get("panel_id") or raw.get("image_id")):
        return {}
    m = {k: raw[k] for k in MEDIA_FIELDS if raw.get(k) is not None}
    candidates = image_by_panel.get(m.get("panel_id"), set())
    if "image_id" not in m and len(candidates) == 1:
        m["image_id"] = next(iter(candidates))
    return {"media_evidence": [m]}


# A scalar slot can hold a single point measurement. Require the entire finding
# to be a measurement so ranges, serial values, conditions and other subjects
# remain intact as separately addressable narrative examination findings.
NUMBER = r"\d+(?:\.\d+)?"
LABELS = {
    "Blood_Pressure": r"(?:(?:arterial |systemic )?blood pressure|bp)",
    "Heart_Rate": r"(?:heart rate|pulse(?: rate)?)",
    "Respiratory_Rate": r"(?:respiratory rate|respiration rate|respirations)",
    "Temperature": r"(?:(?:body |oral |axillary |tympanic )?temperature)",
    "Oxygen_Saturation": r"(?:oxygen saturation|peripheral oxygen saturation|spo2|sao2)",
    "Height": r"(?:body height|height)", "Weight": r"(?:body weight|weight)",
    "BMI": r"(?:body mass index|bmi)",
}
MEASURES = {
    "Blood_Pressure": (r"(\d+)\s*/\s*(\d+)", r"(mm\s*/?\s*hg)"),
    "Heart_Rate": (rf"({NUMBER})", r"(bpm|(?:beats?\s*)?(?:/\s*|per\s+)min(?:ute)?s?)"),
    "Respiratory_Rate": (rf"({NUMBER})", r"((?:breaths?\s*)?(?:/\s*|per\s+)min(?:ute)?s?)"),
    "Temperature": (rf"({NUMBER})", r"(°?\s*[cf]|℃|℉|degrees?\s+(?:celsius|fahrenheit))"),
    "Oxygen_Saturation": (rf"({NUMBER})", r"(%)"),
    "Height": (rf"({NUMBER})", r"(cm|m|mm|inches|in)"),
    "Weight": (rf"({NUMBER})", r"(kg|g|lb|lbs)"),
    "BMI": (rf"({NUMBER})", r"(kg\s*/\s*m(?:\^?2|²))"),
}
VITAL_PATTERNS = {key: re.compile(
    rf"(?:(?:the |her |his )?{LABELS[key]}\s*(?:(?:was|is|of|measured at|was measured at|was recorded as)\s+|[:=]\s*)?)?"
    rf"{number}\s*{unit}?", re.I) for key, (number, unit) in MEASURES.items()}
APPEARANCE = re.compile(r"^(?:(?:the patient|the child|he|she)\s+)?(?:appeared\b|looked\b|"
                        r"(?:well|ill|healthy)[- ]appearing\b|awake and alert\b|alert and oriented\b)", re.I)


def number(value):
    return float(value) if "." in value else int(value)


def measurement(section, record):
    location = (record.get("location") or "").strip().lower()
    finding = record["findings"].strip().rstrip(".").strip()
    # A site- or time-specific value cannot be represented by a single scalar.
    if section not in {"Vital_Signs", "General_Examination"} or record.get("panel_id") or record.get("duration"):
        return None
    for key, label in LABELS.items():
        site_label = re.fullmatch(label, location, re.I)
        if not site_label and location not in {"", "general", "vital signs", "general examination", "general appearance",
                                              "body measurements", "body habitus", "growth parameters",
                                              "cardiovascular", "respiratory"}:
            continue
        if not site_label and not re.search(rf"\b{label}\b", finding, re.I):
            continue
        match = VITAL_PATTERNS[key].fullmatch(finding)
        if not match:
            continue
        *values, unit = match.groups()
        if key == "Blood_Pressure":
            return key, {"Systolic": number(values[0]), "Diastolic": number(values[1]), "Unit": "mmHg" if unit else None}
        if unit:
            if key == "Temperature":
                unit = "°F" if re.search(r"f|℉", unit, re.I) else "°C"
            elif key in {"Heart_Rate", "Respiratory_Rate", "BMI"}:
                unit = {"Heart_Rate": "bpm", "Respiratory_Rate": "breaths/min", "BMI": "kg/m²"}[key]
        return key, {"Value": number(values[0]), "Unit": unit}
    return None


def measurements(section, record):
    reading = measurement(section, record)
    if reading:
        return [reading]
    site = (record.get("location") or "").strip().lower()
    if site not in {"", "general", "general examination", "growth parameters", "body measurements",
                    "anthropometric measurements", "body habitus", "height and weight", "vital signs"}:
        return []
    clauses = re.split(r"\s*(?:;|,\s*(?:and\s+)?|\s+and\s+)\s*", record["findings"], flags=re.I)
    if len(clauses) < 2:
        return []
    readings = [measurement(section, {**record, "location": "", "findings": clause}) for clause in clauses]
    if all(readings) and len({v[0] for v in readings}) == len(readings):
        return readings
    return []


def empty_vitals():
    def slot(unit):
        return {"Value": None, "Unit": unit}
    return {"Temperature": slot("°C"), "Heart_Rate": slot("bpm"), "Respiratory_Rate": slot("breaths/min"),
            "Blood_Pressure": {"Systolic": None, "Diastolic": None, "Unit": "mmHg"},
            "Oxygen_Saturation": slot("%"), "Anthropometrics": {
                "Height": slot("cm"), "Weight": slot("kg"), "BMI": slot("kg/m²")}}


class Conversion:
    def __init__(self, row, image_by_panel, article_text, record_id, *, multi_patient=False):
        self.row = row
        self.profile = empty_profile(row)
        self.sentences = article_passages(row["case_report"], article_text, record_id, allow_single_section=not multi_patient)
        self.image_by_panel = image_by_panel
        self.links = []

    def quote(self, text):
        return self.sentences.get(" ".join(text.lower().split()).strip(" ."), "")

    def history(self):
        source = self.row["OSCE_Examination"]["Patient_Actor"]
        if set(source) != set(FACT_FIELDS):
            raise ValueError(f"Unexpected actor sections: {set(source) ^ set(FACT_FIELDS)}")
        for field, (branch, prefix) in FACT_FIELDS.items():
            target = (*ACTOR_PATH, *branch, field)
            dest = lookup(self.profile, target)
            for path, raw in entries(source[field], ("OSCE_Examination", "Patient_Actor", field)):
                issued = raw["fact_id"]
                if not re.fullmatch(rf"{prefix}-\d{{2,}}", issued):
                    raise ValueError(f"Invalid source fact ID {issued}")
                text = raw["atomic_fact"]
                item = {"fact_id": issued, "atomic_fact": text, "Timeline": timeline(raw.get("onset", "")),
                        "source_text": self.quote(text)}
                if field == "Chief_Complaint":
                    item["Duration"] = raw.get("duration", "")
                # Keep modifiers that have no dedicated native field visible to the actor.
                modifiers = [f"{k.capitalize()}: {raw[k]}" for k in ("duration", "onset", "severity", "frequency")
                             if raw.get(k) and not (k == "duration" and field == "Chief_Complaint")
                             and raw[k].casefold() not in text.casefold()]
                if modifiers:
                    item["atomic_fact"] = text + " (" + ", ".join(modifiers) + ")"
                self.links.append((path, (*target, len(dest)), None))
                dest.append(item)

    def physical_exam(self):
        pe = lookup(self.profile, PE_PATH)
        rows = [(section, i, raw, measurements(section, raw))
                for section, items in self.row["Physical_Examination_Findings"].items()
                for i, raw in enumerate(items)]
        counts = Counter(key for _, _, _, values in rows for key, _ in values)
        for section, i, raw, values in rows:
            path = ("Physical_Examination_Findings", section, i)
            text, site = raw["findings"], raw.get("location") or ""
            if values and all(counts[key] == 1 for key, _ in values):
                if not pe["Vital_Signs"]:
                    pe["Vital_Signs"] = empty_vitals()
                for key, reading in values:
                    sub = ("Anthropometrics", key) if key in {"Weight", "Height", "BMI"} else (key,)
                    lookup(pe["Vital_Signs"], sub[:-1])[key] = reading
                    self.links.append((path, (*PE_PATH, "Vital_Signs", *sub), None))
            elif (section == "General_Examination" and pe["General_Appearance"] is None
                  and (site.lower() in {"general appearance", "overall appearance", "general condition"}
                       or (site.lower() in {"", "general", "general examination"} and APPEARANCE.match(text)))
                  and not media(raw, self.image_by_panel) and not raw.get("duration")):
                pe["General_Appearance"] = text
                self.links.append((path, (*PE_PATH, "General_Appearance"), None))
            else:
                findings = pe["Organ_System_Findings"]
                item = {"System": section.replace("_", " ").removesuffix(" Examination") or section,
                        "Location": site, "Finding": text, "Timeline": "", "source_text": self.quote(text),
                        **media(raw, self.image_by_panel)}
                self.links.append((path, (*PE_PATH, "Organ_System_Findings", len(findings)), None))
                findings.append(item)

    def add_test(self, src, target, section, raw):
        dest = lookup(self.profile, target)
        text = raw.get("findings") or ""
        item = {"Test_Name": raw.get("test_name") or "", "Test_type": raw.get("modality") or "",
                "Finding": text, "Timeline": timeline(raw.get("timepoint", "")),
                "source_text": self.quote(text), **media(raw, self.image_by_panel)}
        if section == "Laboratory_Test_Results":
            item.update(Sample_Source="", Results=[])
        elif section == "Imaging_Results":
            item["Body_Part"] = ""
        elif section == "Pathology_Results":
            item.update(Sample_Source="", Technique="", Stain=raw.get("stain") or "")
        self.links.append((src, (*target, len(dest)), raw["test_id"]))
        dest.append(item)

    def tests(self):
        for section, field in TEST_FIELDS.items():
            target = ("Case_Profile", "2_Initial_Dx", field)
            for i, raw in enumerate(self.row[section]):
                self.add_test((section, i), target, section, raw)
        for i, raw in enumerate(self.row["Post_Baseline_Findings"]):
            phase, section = raw["phase"], raw["section"]
            if phase == "post_treatment":
                base = ("Case_Profile", "4_Tx_Response")
                suffix = "Response"
            elif phase == "follow_up":
                base = ("Case_Profile", "6_Definitive_Plan", "Tx_Response_Followup")
                followup = lookup(self.profile, base)
                base = (*base, len(followup))
                followup.append({"Clinical_Outcome": "", "Imaging_Outcome": [], "pathology_outcome": [],
                                 "Lab_Outcome": [], "physiologic_test_outcome": []})
                suffix = "Outcome"
            else:
                raise ValueError(f"Unrecognized later phase: {phase}")
            parent = lookup(self.profile, base)
            src = ("Post_Baseline_Findings", i)
            if section == "Physical_Examination_Findings":
                field = "Physical_Exam_" + suffix
                exam = parent.setdefault(field, {"Vital_Signs": {}, "General_Appearance": None, "Organ_System_Findings": []})
                findings = exam["Organ_System_Findings"]
                text = raw["findings"]
                self.links.append((src, (*base, field, "Organ_System_Findings", len(findings)), None))
                findings.append({"System": raw.get("test_name") or "Physical examination", "Location": raw.get("location", ""),
                                 "Finding": text, "Timeline": timeline(raw.get("timepoint", "")),
                                 "source_text": self.quote(text), **media(raw, self.image_by_panel)})
            else:
                field = TEST_FIELDS[section].removesuffix("_Initial") + "_" + suffix
                if suffix == "Outcome" and section in {"Pathology_Results", "Physiologic_Test_Results"}:
                    field = field.lower()
                parent.setdefault(field, [])
                self.add_test(src, (*base, field), section, raw)

    def finish(self, cid):
        self.history()
        self.physical_exam()
        self.tests()
        tag_patient(cid, self.profile)
        assign_workup_ids(self.profile)
        events = {(*e.path, e.text_field) if e.text_field else e.path: e.record for e in workup_events(self.profile)}
        result = []
        for src, target, legacy_test in self.links:
            raw = lookup(self.row, src)
            entry = {"source_pointer": json_pointer(src), "profile_pointer": json_pointer(target)}
            if src[0] == "OSCE_Examination":
                entry["fact_id"] = lookup(self.profile, target)["fact_id"]
            else:
                entry["event_id"] = events[target]["event_id"]
            if legacy_test:
                entry.update(legacy_test_id=legacy_test, test_id=events[target]["test_id"])
            if src[0] == "Physical_Examination_Findings" and "Organ_System_Findings" not in target:
                entry["legacy_finding"] = raw["findings"]
                entry["location"] = raw.get("location") or ""
            if src[0] == "Physical_Examination_Findings":
                site = (raw.get("location") or "").casefold()
                if site in {"maternal vital signs", "neonatal vital signs"}:
                    entry["observed_subject"] = site.split()[0]
            for k in ("duration", "frequency", "severity", "onset", "timepoint", "phase"):
                if k in raw:
                    entry[k] = raw[k]
            result.append(entry)
        ids = [e.get("fact_id") or e["event_id"] for e in result]
        sources = {e["source_pointer"] for e in result}
        expected = sum(len(v) if isinstance(v, list) else bool(v)
                       for v in self.row["OSCE_Examination"]["Patient_Actor"].values())
        expected += sum(map(len, self.row["Physical_Examination_Findings"].values()))
        expected += sum(len(self.row[k]) for k in ARTICLE_SECTIONS)
        expected += len(self.row["Post_Baseline_Findings"])
        if len(set(ids)) != len(ids) or len(sources) != expected:
            raise ValueError(f"Incomplete or duplicate mapping for {cid}")
        return result


def assets(row, panels):
    figures = []
    by_panel = defaultdict(set)
    for fig in row["images"]:
        image_id = fig["image_id"]
        rel = fig["local_path"].replace("\\", "/")
        bound = sorted(panels[image_id], key=lambda p: (p["source_order"], p["panel_id"]))
        units = [{"panel_id": p["panel_id"], "path": p["crop_path"].replace("\\", "/")} for p in bound]
        paths = {p["path"] for p in units}
        segmented = bool(bound) and rel not in paths and len(paths) == len(units)
        for p in bound:
            by_panel[p["panel_id"]].add(image_id)
        if not segmented:
            units = [{"panel_id": None, "path": rel}]
        figures.append({"image_id": image_id, "segmented": segmented, "units": units})
    tables = [{"table_id": t["table_id"], "path": t["local_path"].replace("\\", "/")} for t in row["tables"]]
    return figures, tables, by_panel


def indexed_rows(path, columns, pmcids):
    rows = pq.read_table(path, columns=["pmcid", *columns], filters=[("pmcid", "in", sorted(pmcids))]).to_pylist()
    index = {r["pmcid"]: r for r in rows}
    if len(index) != len(rows) or set(index) != pmcids:
        raise ValueError(f"Expected exactly one source record per legacy OPD target in {path}")
    return index


def write_release(dest):
    originals = {p.relative_to(ROOT).as_posix(): sha(p) for p in (FLAT, NATIVE)}
    selected = set(json.loads((OPD / "opd_set_3k_v3.json").read_text(encoding="utf-8"))["cases"])
    rows = pq.read_table(FLAT).to_pylist()
    legacy_ids = {r["pmcid"] for r in rows}
    if len(legacy_ids) != len(rows) or not legacy_ids <= selected:
        raise ValueError("Legacy OPD selection has duplicate or unexpected articles")
    targets = indexed_rows(PACKETS, ["case_id", "case_report", "diagnosis", "Orpha_name"], legacy_ids)
    articles = indexed_rows(ARTICLES, ["full_text"], legacy_ids)
    panels = defaultdict(list)
    for obj in pq.read_table(PANELS, columns=["image_id", "panel_id", "crop_path", "source_order"]).to_pylist():
        panels[obj["image_id"]].append(obj)
    counts, by_prefix, pe_types = Counter(), Counter(), Counter()
    all_cases, native_articles = set(), set()
    profiles = dest / "profiles_per_patient.jsonl"
    mapping = dest / "legacy_source_map.jsonl"
    with profiles.open("wb") as out, mapping.open("wb") as maps:
        for r in rows:
            row = decode(r)
            pmcid = row["pmcid"]
            target = targets[pmcid]
            if (" ".join(row["case_report"].split()) != " ".join(target["case_report"].split())
                    or row["diagnosis"] != target["diagnosis"] or row["orpha_name"] != target["Orpha_name"]):
                raise ValueError(f"Legacy vignette or diagnosis disagrees with the selected patient in {pmcid}")
            figs, tables, by_panel = assets(row, panels)
            conversion = Conversion(row, by_panel, articles[pmcid]["full_text"] or "", target["case_id"])
            links = conversion.finish(pmcid)
            # The flat OPD file contains one indexed vignette per PMCID. The
            # publication can describe additional patients outside that vignette.
            wrapper = {
                "case_id": pmcid, "pmcid": pmcid, "model": None,
                "gold_diagnosis_article": row["diagnosis"], "orpha_name": row["orpha_name"],
                "figure_assets": figs, "table_assets": tables, "split": False, "patient_index": None,
                "patient_label": None, "patients_in_article": None, "complete": None, "missing": [],
                "other_patients_not_extracted": None, "rarearena_case_id": target["case_id"],
                "rarearena_diagnosis": target["diagnosis"], "profile": conversion.profile,
            }
            context = row["OSCE_Examination"].get("Encounter_Context") or {}
            case_map = {"case_id": pmcid, "rarearena_case_id": target["case_id"], "links": links,
                        "encounter_context": context}
            subjects = sorted({e["observed_subject"] for e in links if "observed_subject" in e})
            if len(subjects) > 1:
                case_map["documented_exam_subjects"] = subjects
                counts["cases_with_explicit_maternal_and_neonatal_vitals"] += 1
            maps.write(line(case_map))
            out.write(line(wrapper))
            all_cases.add(pmcid)
            counts["mapped_source_records"] += len({obj["source_pointer"] for obj in links})
            counts["legacy_physical_exam_observations"] += sum(map(len, row["Physical_Examination_Findings"].values()))
            for obj, (src, to, _) in zip(links, conversion.links, strict=True):
                by_prefix[(obj.get("fact_id") or obj["event_id"]).split("-")[0]] += 1
                counts["history_facts" if "fact_id" in obj else "workup_events"] += 1
                if "legacy_test_id" in obj:
                    counts["tests"] += 1
                if src[0] == "Physical_Examination_Findings":
                    pe_types[to[len(PE_PATH)]] += 1
                item = lookup(conversion.profile, to)
                if isinstance(item, dict) and "source_text" in item:
                    counts["records_with_source_text_field"] += 1
                    if item["source_text"]:
                        counts["verbatim_source_text"] += 1
        counts["legacy_patients"] = len(all_cases)
        with NATIVE.open("rb") as native:
            for raw_line in native:
                if not raw_line.strip():
                    continue
                record = json.loads(raw_line)
                if record["case_id"] in all_cases or record["pmcid"] in legacy_ids:
                    raise ValueError(f"Overlapping native and converted patients: {record['case_id']}")
                all_cases.add(record["case_id"])
                native_articles.add(record["pmcid"])
                out.write(raw_line)
                counts["native_patients"] += 1
    if native_articles | legacy_ids != selected:
        raise ValueError("Standardized collection differs from the OPD selection")
    if any(sha(ROOT / p) != digest for p, digest in originals.items()):
        raise ValueError("An input profile changed during the conversion")
    counts.update(articles=len(selected), patient_rows=len(all_cases), physical_exam_events=sum(pe_types.values()))
    summary = {
        "counts": dict(counts), "converted_ids_by_prefix": dict(sorted(by_prefix.items())),
        "converted_physical_exam": dict(pe_types),
        "physical_exam_reference": "ICLR_Submission/profiles_per_patient.jsonl and opd/new_format/profiles_per_patient.jsonl. "
                                   "General_Appearance is a scalar with its PE ID on the containing examination. "
                                   "Measured vitals use VS IDs. Unmeasured, serial or qualified findings retain their "
                                   "clinical wording in Organ_System_Findings.",
        "layout": "Converted legacy targets first, then the existing native per-patient JSONL records byte for byte.",
        "identity": "case_id preserves the OPD key. rarearena_case_id identifies the specific supplied patient vignette. "
                    "A single indexed vignette does not establish the total number of patients in the publication.",
        "source_map": "Resolve source_pointer against the decoded legacy Parquet row by pmcid and profile_pointer "
                      "against profile in the new row. The map preserves any original test ID and history modifiers.",
        "source_text": "A nonempty quotation matches the legacy observation and occurs verbatim in the original article. "
                       "It is taken from a single-case narrative section or corroborated by the indexed patient vignette. "
                       "Other observations are traceable to the legacy profile via source_pointer.",
        "timing": "Flat workup sections map to the initial workup as recorded. Time relative to the gold diagnostic "
                  "cutoff has not been established by this format conversion. Original timing labels are in the source map.",
        "input_sha256": originals,
        "output_sha256": {p.name: sha(p) for p in (profiles, mapping)},
    }
    (dest / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def build(out, writer=write_release):
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".opd-conversion-", dir=out.parent) as tmp:
        staged = Path(tmp) / "release"
        staged.mkdir()
        summary = writer(staged)
        if not out.exists():
            try:
                staged.rename(out)
                return summary
            except FileExistsError:
                pass
        for file in staged.iterdir():
            if not (out / file.name).is_file() or sha(file) != sha(out / file.name):
                raise ValueError(f"Different output already exists at {out}. Choose a new --out directory.")
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OPD / "standardized")
    print(json.dumps(build(parser.parse_args().out)["counts"], indent=2))
