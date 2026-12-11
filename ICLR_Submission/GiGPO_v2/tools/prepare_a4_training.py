"""Verify the exact clinical inputs selected by the GiGPO v2 launcher."""
import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def native_items(node):
    if isinstance(node, dict):
        if node.get("fact_id") or node.get("event_id"):
            yield node
        for child in node.values():
            yield from native_items(child)
    elif isinstance(node, list):
        for child in node:
            yield from native_items(child)


def content_key(item):
    """Match a patient's evidence across chart revisions using the recorded content."""
    norm = lambda value: " ".join(str(value or "").casefold().split())
    if item.get("fact_id") and item.get("atomic_fact"):
        return ("fact", item["fact_id"].split("-")[0], norm(item["atomic_fact"]))
    name = item.get("Test_Name") or item.get("Location") or item.get("System")
    if item.get("event_id") and name and item.get("Finding"):
        return ("result", item["event_id"].split("-")[0], norm(name), norm(item["Finding"]))
    return None


def bind_patient(old, patient, raw, flat, archive):
    # One source can become several panel views. Only one unique current
    # source ID with the same clinical content can authorize a new binding.
    current = defaultdict(set)
    for item in native_items(raw["profile"]["Case_Profile"]):
        if (key := content_key(item)) is not None:
            current[key].add(item.get("fact_id") or item["event_id"])
    bindings = defaultdict(list)
    for fact in native_items(flat["OSCE_Examination"]):
        if fact.get("atomic_fact"):
            bindings[fact["fact_id"]].append(dict(fact_id=fact["fact_id"], finding=fact["atomic_fact"]))
    for section in ("Laboratory_Test_Results", "Physiologic_Test_Results", "Imaging_Results", "Pathology_Results"):
        for item in flat.get(section, []):
            if item.get("event_id") and item.get("test_name") and item.get("findings"):
                bindings[item["event_id"]].append(dict(name=item["test_name"], finding=item["findings"]))
    for section, exams in flat["Physical_Examination_Findings"].items():
        for exam in exams:
            if exam.get("event_id") and exam.get("findings"):
                bindings[exam["event_id"]].append(dict(name=exam.get("location") or section.replace("_", " "),
                                                       finding=exam["findings"]))
    evidence = {}
    for eid, original in old["evidence"].items():
        resolved = list(original["bindings"])
        for sid in original["source_ids"]:
            ids = current.get(archive.get(sid), ())
            if len(ids) == 1:
                for binding in bindings[next(iter(ids))]:
                    if binding not in resolved:
                        resolved.append(binding)
        evidence[eid] = dict(original, bindings=resolved)
    return dict(old, pmcid=patient, case_id=patient, patient_case_id=patient,
                historical_reward_case_id=old["case_id"], evidence=evidence)


def verify_launch(settings):
    source = Path(settings["A4_SOURCE"])
    manifest = json.loads(Path(settings["PACK_MANIFEST"]).read_text(encoding="utf-8"))
    if manifest.get("format") != "a4-training/1" or manifest["menu_categories"] != 82:
        raise ValueError("A4 launch needs the 82-category patient training pack")
    runtime = Path(settings["A4_HOME"])
    for name, sha in manifest["sha256"].items():
        if name.startswith("runtime/") and digest(runtime / name.removeprefix("runtime/")) != sha:
            raise ValueError(f"A4 runtime differs from the patient training pack: {name}")
    reward_version = int(settings.get("KEY_EVIDENCE_VERSION") or 6)
    evidence_file = "key_evidence_v7.jsonl" if reward_version == 7 else "key_evidence.jsonl"
    if reward_version == 7:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
        import curriculum
        schedule = curriculum.load_schedule(Path(settings["SCHEDULE"]), integrity_check=False)
        if schedule.get("integrity_check") is not False:
            raise ValueError("Reward v7 requires the diagnosis/abstention curriculum")
    for var, name in (("PROFILES", "profiles.jsonl"), ("A4_CATALOG", "catalog.json"),
                      ("REQUIRED_TEST_RUBRICS", evidence_file)):
        if digest(Path(settings[var])) != manifest["sha256"][name]:
            raise ValueError(f"{var} differs from the prepared patient pack")
    data = Path(settings["A4_DATA"])
    for var, splits in (("POOL", ("train",)), ("VAL_POOL", ("val", "val_extended")),
                        ("VAL_POOL_B", ("val_extended",))):
        selected = settings.get(var)
        if not selected:
            continue
        split_rows = {}
        for split in splits:
            standard = data / f"{split}.jsonl"
            if digest(standard) != manifest["sha256"][standard.name]:
                raise ValueError(f"{standard} differs from the patient pack")
            split_rows.update((r["pmcid"], r) for r in rows(standard))
        seen = set()
        for row in rows(Path(selected)):
            case = row["pmcid"]
            if case in seen or split_rows.get(case) != row:
                raise ValueError(f"{var}: duplicate or out-of-split patient or changed task at {case}")
            seen.add(case)
    files = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["files"]
    media_index = source / "sources/media_index.jsonl"
    for path, name in ((Path(settings["PANEL_ASSETS"]), "sources/panel_assets.parquet"),
                       (media_index, "sources/media_index.jsonl")):
        if digest(path) != files[name]["sha256"]:
            raise ValueError(f"{path} differs from the re-extracted patient pack")
    originals, crops = Path(settings["IMAGES_DIR"]), Path(settings["PANEL_ASSETS_DIR"])
    for item in rows(media_index):
        roles = set(item["roles"])
        roots = set()
        if "original_figure" in roles:
            roots.add(originals)
        if roles & {"panel_registry_crop", "panel_registry_group"}:
            roots.add(crops)
        for root in roots:
            path = root / item["path"]
            if not path.is_file() or path.stat().st_size != item["bytes"]:
                raise ValueError(f"Missing or incomplete case image: {path}")
    print("Verified A4 profiles, reward references, order catalog, selected patient pools and image assets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-launch", required=True, action="store_true")
    parser.parse_args()
    verify_launch(os.environ)
