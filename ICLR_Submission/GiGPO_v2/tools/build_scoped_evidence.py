"""Bind verified evidence to each doctor's inventory through the etiology stage."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from evidence_annotations import chart_bindings, passage_ids
from prepare_a4_training import content_key, native_items, rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
import key_evidence as ke


DOCTOR_STAGES = ("OSCE_Examination", "2_Initial_Dx", "3_Intervention", "4_Tx_Response", "5_Etiology_Dx")
RESULTS = ("Laboratory_Test_Results", "Physiologic_Test_Results", "Imaging_Results", "Pathology_Results")


def source_id(item):
    return item.get("fact_id") or item["event_id"]


def stage_inventory(profile):
    """Never infer a stage from an ID. Ambiguous IDs cannot authorize acquisition."""
    allowed, withheld = {}, set()
    for stage, section in profile["Case_Profile"].items():
        for item in native_items(section):
            sid = source_id(item)
            if stage in DOCTOR_STAGES:
                if sid in allowed and content_key(allowed[sid]) != content_key(item):
                    withheld.add(sid)
                allowed[sid] = item
            else:
                withheld.add(sid)
    return {sid: item for sid, item in allowed.items() if sid not in withheld}


def binding_key(binding):
    return tuple((k, " ".join(v.casefold().split())) for k, v in sorted(binding.items()))


def doctor_bindings(flat, allowed):
    by_id = defaultdict(list)

    def add(sid, binding):
        if sid in allowed and all(binding.values()) and binding not in by_id[sid]:
            by_id[sid].append(binding)

    for item in native_items(flat["OSCE_Examination"]):
        if item.get("fact_id"):
            add(item["fact_id"], dict(fact_id=item["fact_id"], finding=item.get("atomic_fact")))
    for section in RESULTS:
        for item in flat.get(section, []):
            if ke.doctor_result_stage(item.get("stage")):
                add(item.get("event_id"), dict(name=item.get("test_name"), finding=item.get("findings")))
    for section, exams in flat["Physical_Examination_Findings"].items():
        for item in exams:
            if ke.doctor_result_stage(item.get("stage"), physical_exam=True):
                add(item.get("event_id"), dict(name=item.get("location") or section.replace("_", " "),
                                               finding=item.get("findings")))
    return by_id


def bind_evidence(raw, flat, findings, historical=None):
    patient = raw["case_id"]
    if flat["case_id"] != patient or flat["source_pmcid"] != raw["pmcid"]:
        raise ValueError(f"Chart identity differs for {patient}")
    current = stage_inventory(raw["profile"])
    by_id = doctor_bindings(flat, current)
    by_content, by_binding = defaultdict(set), defaultdict(set)
    for sid, bindings in by_id.items():
        key = content_key(current[sid])
        if key is not None:
            by_content[key].add(sid)
        for b in bindings:
            by_binding[binding_key(b)].add(sid)
    evidence = {}
    for eid, tier, sources in findings:
        ids = set()
        for sid, key, bindings in sources:
            if historical is None:
                # Validation references were annotated directly on this exact patient chart.
                ids.update(sid for b in bindings if sid in by_binding[binding_key(b)])
                continue
            if sid not in historical:
                continue
            if key is not None and len(by_content[key]) == 1:
                ids.update(by_content[key])
            for b in bindings:
                matches = by_binding[binding_key(b)]
                if len(matches) == 1:
                    ids.update(matches)
        if not ids:
            continue
        resolved = []
        for sid in sorted(ids):
            for binding in by_id[sid]:
                if binding not in resolved:
                    resolved.append(binding)
        evidence[eid] = dict(importance=tier, time="prediagnosis", source_ids=sorted(ids), bindings=resolved)
    rubric = dict(schema=ke.SCHEMA, case_id=patient, pmcid=patient, source_pmcid=raw["pmcid"],
                  inventory_scope=ke.INVENTORY_SCOPE, evidence=evidence)
    if historical is not None:
        rubric.update(patient_case_id=patient, historical_reward_case_id=raw["historical_reward_case_id"])
    ke.validate(rubric)
    return rubric


def training_findings(annotation, packet, validation, legacy):
    patient = packet["target_patient"]
    for row in (annotation, validation):
        if (row["case_id"], row["pmcid"]) != (patient["case_id"], patient["pmcid"]):
            raise ValueError("Annotation and inventory belong to different patients")
    verified = passage_ids(validation)
    inventory = {source_id(s): s for s in packet["patient_fact_inventory"] + packet["clinical_event_inventory"]}
    seen = set()
    for item in annotation["annotation"]["key_evidence"]:
        eid, tier = item["evidence_id"], item["importance"]
        if eid in seen or eid not in verified or tier not in ke.ALL_TIERS:
            raise ValueError(f"Invalid verified evidence {patient['case_id']}/{eid}")
        seen.add(eid)
        sources = []
        for link in item["acquisition_sources"]:
            sid = link.get("fact_id") or link.get("event_id")
            if not sid:
                continue
            old = legacy.get(sid, {})
            if old.get("source_pointer", "").startswith("/Post_Baseline_Findings/"):
                continue
            source = inventory[sid]
            sources.append((sid, content_key(source), chart_bindings(source, old)))
        yield eid, tier, sources


def build(source, archive, standardized, output):
    def index(path):
        return {r["case_id"]: r for r in rows(path)}

    annotations, validations = (index(archive / name) for name in ("annotations.jsonl", "validation.jsonl"))
    legacy = {r["case_id"]: {source_id(s): s for s in r["links"]} for r in
              rows(standardized / "legacy_source_map.jsonl") if r["case_id"] in annotations}
    history = {r["case_id"]: set(stage_inventory(r["profile"])) for r in
               rows(standardized / "profiles_per_patient.jsonl") if r["case_id"] in annotations}
    findings = {}
    for packet in rows(archive / "patient_packets.jsonl"):
        cid = packet["target_patient"]["case_id"]
        findings[cid] = list(training_findings(annotations[cid], packet, validations[cid], legacy.get(cid, {})))
    flat = index(source / "a4_training/profiles.jsonl")
    validation = index(source / "validation/reward_references_terra_20261209/key_evidence_validation.jsonl")
    compiled = {}
    for path in ("rl_train_cases.jsonl", "validation/rl_val_cases.jsonl", "validation/rl_val_extended_cases.jsonl"):
        for raw in rows(source / path):
            cid = raw["case_id"]
            if path == "rl_train_cases.jsonl":
                old = raw.get("historical_reward_case_id")
                if old is None:
                    continue
                if annotations[old]["pmcid"] != raw["pmcid"]:
                    raise ValueError(f"Wrong historical patient for {cid}")
                compiled[cid] = bind_evidence(raw, flat[cid], findings[old], history[old])
            else:
                ref = validation[cid]
                if ref["source_pmcid"] != raw["pmcid"]:
                    raise ValueError(f"Wrong validation patient for {cid}")
                items = ((eid, e["importance"], [(sid, None, e["bindings"]) for sid in e["source_ids"]])
                         for eid, e in ref["evidence"].items())
                compiled[cid] = bind_evidence(raw, flat[cid], items)
    with TemporaryDirectory(dir=output.parent) as temp:
        path = Path(temp) / "bank.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as out:
            for row in rows(source / "a4_training/key_evidence.jsonl"):
                json.dump(compiled.pop(row["case_id"]), out, ensure_ascii=False, separators=(",", ":"))
                out.write("\n")
        if compiled:
            raise ValueError("Reference patient sets differ between bank versions")
        path.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "archive", "standardized", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.archive, args.standardized, args.output)
