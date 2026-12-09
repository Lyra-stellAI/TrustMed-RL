"""Compile the private GRPO reward bank from the validated RL diagnostic references."""
import argparse
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

GRPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GRPO / "core"))
import key_evidence as ke


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def passage_ids(validation):
    cutoff = validation["cutoff"]
    passages = validation["evidence_passages"]
    if validation["model_selected_cutoff_status"] == "undetermined":
        if cutoff or passages:
            raise ValueError(f"{validation['case_id']}: evidence without a diagnostic cutoff")
    for eid, quotes in passages.items():
        if not quotes or not all(0 < q["sentence"] <= cutoff["sentence"] for q in quotes):
            raise ValueError(f"{validation['case_id']}: {eid} outside the diagnostic window")
    return set(passages)


def chart_bindings(source, legacy):
    """Exact bindings for the older GRPO chart. Keep native IDs for standardized charts."""
    pointer = legacy.get("source_pointer", "")
    if pointer.startswith("/Post_Baseline_Findings/"):
        return []
    if "fact_id" in source:
        fid = legacy.get("legacy_fact_id") or source["fact_id"]
        text = source["atomic_fact"]
        bindings = [{"fact_id": fid, "finding": text}]
        # The legacy converter may have appended original onset/duration fields to the fact.
        if legacy and text.endswith(")"):
            base, sep, tail = text.rpartition(" (")
            modifiers = {f"{k.capitalize()}: {legacy[k]}" for k in ("duration", "onset", "severity", "frequency")
                         if legacy.get(k)}
            if sep and base and set(tail[:-1].split(", ")).issubset(modifiers):
                bindings.append({"fact_id": fid, "finding": base})
        return bindings
    if legacy.get("legacy_finding"):
        name = legacy.get("location") or pointer.split("/")[2].replace("_", " ")
        return [{"name": name, "finding": legacy["legacy_finding"]}]
    name = source.get("Test_Name") or source.get("Location") or source.get("System")
    finding = source.get("Finding")
    return [{"name": name, "finding": finding}] if name and finding else []


def compile_case(row, packet, validated_ids, links):
    patient = packet["target_patient"]
    if (row["case_id"], row["pmcid"]) != (patient["case_id"], patient["pmcid"]):
        raise ValueError("Annotation and inventory belong to different patients")
    inventory = {s["fact_id"]: s for s in packet["patient_fact_inventory"]}
    inventory.update((s["event_id"], s) for s in packet["clinical_event_inventory"])
    evidence = {}
    for item in row["annotation"]["key_evidence"]:
        tier, eid = item["importance"], item["evidence_id"]
        if tier == "supportive":
            continue
        if tier not in ke.TIERS or eid in evidence or eid not in validated_ids:
            raise ValueError(f"{row['case_id']}: unverified or repeated evidence {eid}")
        ids = []
        bindings = []
        for link in item["acquisition_sources"]:
            sid = link.get("fact_id") or link.get("event_id")
            if sid is None or sid in ids:
                continue
            if sid not in inventory:
                raise ValueError(f"{row['case_id']}/{eid}: unknown source {sid}")
            ids.append(sid)
            for binding in chart_bindings(inventory[sid], links.get(sid, {})):
                if binding not in bindings:
                    bindings.append(binding)
        evidence[eid] = {"importance": tier, "time": "prediagnosis", "source_ids": ids, "bindings": bindings}
    rubric = {"schema": ke.SCHEMA, "case_id": row["case_id"], "pmcid": row["pmcid"], "evidence": evidence}
    ke.validate(rubric)
    return rubric


def build(extraction, legacy_map, output):
    annotations = {r["case_id"]: r for r in rows(extraction / "annotations.jsonl")}
    verified = {r["case_id"]: passage_ids(r) for r in rows(extraction / "validation.jsonl")}
    if annotations.keys() != verified.keys():
        raise ValueError("Annotation and verification patient sets differ")
    maps = {}
    for r in rows(legacy_map):
        if r["case_id"] in annotations:
            maps[r["case_id"]] = {s.get("fact_id") or s["event_id"]: s for s in r["links"]}
    bank = []
    for packet in rows(extraction / "patient_packets.jsonl"):
        patient = packet["target_patient"]
        case_id = patient["case_id"]
        links = maps[case_id] if patient["profile_source"] == "converted legacy" else {}
        bank.append(compile_case(annotations.pop(case_id), packet, verified[case_id], links))
    if annotations:
        raise ValueError("Missing patient inventories")
    stream = NamedTemporaryFile(dir=output.parent, delete=False, mode="w", encoding="utf-8", newline="\n")
    temp = Path(stream.name)
    try:
        with stream:
            for rubric in sorted(bank, key=lambda r: r["case_id"]):
                stream.write(json.dumps(rubric, ensure_ascii=False, separators=(",", ":")) + "\n")
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return len(bank)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extraction", type=Path, default=GRPO / "data/diagnostic_references/20261206_rl_train")
    parser.add_argument("--legacy-map", type=Path, default=GRPO.parent / "standardized/legacy_source_map.jsonl")
    parser.add_argument("--output", type=Path, default=GRPO / "data/key_evidence_rl_train.jsonl")
    args = parser.parse_args()
    print(f"Wrote {build(args.extraction, args.legacy_map, args.output)} patient rubrics to {args.output}")
