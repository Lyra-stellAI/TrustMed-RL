"""Prepare patient-level RL inputs for the frozen six-stage A4 case reader."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

GRPO = Path(__file__).resolve().parents[1]
SUBMISSION = GRPO.parent
DEFAULT_SOURCE = GRPO / "data" / "rl_reextracted_20261208"
DEFAULT_HOME = SUBMISSION / "Eval/runs/Trustmed-RL-v2"


def rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def dump(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            print(json.dumps(record, ensure_ascii=False, separators=(",", ":")), file=stream)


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


def bundle_runtime(home, dest):
    """Ship the frozen evaluator code, its actual A4 weights and the two templates."""
    snapshot = home / "code_a4"
    files = json.loads((snapshot / "MANIFEST.json").read_text(encoding="utf-8"))["files"]
    for entry in files:
        rel = Path(entry["path"])
        src, target = snapshot / rel, dest / "code_a4" / rel
        if digest(src) != entry["sha256"]:
            raise ValueError(f"Frozen A4 code differs from its manifest: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
    for rel in ("code_a4/MANIFEST.json", "models/A4_seed41_bce_brier.pt",
                "runs/testset_1519_sol_a4/prompts/first_turn.txt",
                "runs/testset_1519_sol_a4/prompts/turn2_onward.txt"):
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(home / rel, target)
    reader = SUBMISSION / "Eval/runs/staged_hospital_1023/nogate_cov_20261204/list_reading.py"
    shutil.copyfile(reader, dest / "list_reading.py")


def prepare(source, out, home, menu, rules):
    code = home / "code_a4/ICLR_Submission/Eval/code"
    sys.path.insert(0, str(code))
    import hospital_catalog as hospital
    import staged_consult as staged

    image_index = staged.load_image_index(source / "sources/image_index.jsonl")
    bank = {r["case_id"]: r for r in rows(source / "reward_references_20261206/key_evidence_rl_train.jsonl")}
    archived = {}
    for packet in rows(source / "reward_references_20261206/patient_packets.jsonl"):
        archived[packet["target_patient"]["case_id"]] = {
            item.get("fact_id") or item["event_id"]: content_key(item)
            for item in packet["patient_fact_inventory"] + packet["clinical_event_inventory"]}
    tasks = {r["case_id"]: r["article_task"] for r in rows(source / "tasks/train_patients.jsonl")}
    splits = {
        "train": source / "rl_train_cases.jsonl",
        "val": source / "validation/rl_val_cases.jsonl",
        "val_extended": source / "validation/rl_val_extended_cases.jsonl",
    }
    test_ids = set((SUBMISSION / "split/test_pmcids.FROZEN.txt").read_text().split())
    assigned, patient_ids = {}, set()
    profiles, rubrics, counts = [], [], {}
    for split, path in splits.items():
        pool = []
        if split != "train":
            tasks = {r["pmcid"]: r for r in rows(GRPO / "data" / f"rl_{split}.jsonl") if r["task_kind"] != "corrupt"}
        for raw in rows(path):
            article, patient = raw["pmcid"], raw["case_id"]
            if article in test_ids or assigned.setdefault(article, split) != split or patient in patient_ids:
                raise ValueError(f"Duplicate patient or overlapping article split: {patient}, {article}, {split}")
            patient_ids.add(patient)
            task = tasks[patient if split == "train" else article]
            pool.append(dict(task, pmcid=patient, source_pmcid=article))
            profile = staged.adapt_row(raw, image_index, lines=True)
            profile["case_id"] = patient
            profiles.append(profile)
            reference = raw.get("historical_reward_case_id")
            if reference is None:
                continue
            old = bank[reference]
            if old["pmcid"] != article:
                raise ValueError(f"Rubric {reference} belongs to another article")
            # The live reward matches name AND delivered finding, or fact ID AND
            # patient statement. Re-extraction can reuse an event ID for new text.
            rubrics.append(bind_patient(old, patient, raw, profile, archived[reference]))
        dump(out / f"{split}.jsonl", pool)
        counts[split] = len(pool)
    dump(out / "profiles.jsonl", profiles)
    dump(out / "key_evidence.jsonl", rubrics)
    # Fit the order dictionary on training patients. Validation names absent
    # from this dictionary cannot affect a training patient's order mappings.
    catalog, audit = hospital.build(menu / "coarse_list.csv", profiles[:counts["train"]],
                                    rules=hospital.V4Rules(rules), check=True, readings=menu / "coarse_readings.csv")
    (out / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
    bundle_runtime(home, out / "runtime")
    manifest = {"format": "a4-training/1", "patients": counts, "references": len(rubrics),
                "menu_categories": audit["list"]["categories"], "sha256": {}}
    manifest["sha256"] = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_launch(settings):
    source = Path(settings["A4_SOURCE"])
    manifest = json.loads(Path(settings["PACK_MANIFEST"]).read_text(encoding="utf-8"))
    if manifest.get("format") != "a4-training/1" or manifest["menu_categories"] != 82:
        raise ValueError("A4 launch needs the 82-category patient training pack")
    runtime = Path(settings["A4_HOME"])
    for name, sha in manifest["sha256"].items():
        if name.startswith("runtime/") and digest(runtime / name.removeprefix("runtime/")) != sha:
            raise ValueError(f"A4 runtime differs from the patient training pack: {name}")
    for var, name in (("PROFILES", "profiles.jsonl"), ("A4_CATALOG", "catalog.json"),
                      ("REQUIRED_TEST_RUBRICS", "key_evidence.jsonl")):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--out", type=Path, default=DEFAULT_SOURCE / "a4_training")
    parser.add_argument("--home", type=Path, default=DEFAULT_HOME)
    parser.add_argument("--menu", type=Path, default=SUBMISSION / "Eval/runs/staged_hospital_1023/data")
    parser.add_argument("--rules", type=Path, default=SUBMISSION.parent / "artifacts/hospital_order_catalog_v4_20261123")
    parser.add_argument("--verify-launch", action="store_true", help="verify the inputs selected by run_rl.sh")
    args = parser.parse_args()
    if args.verify_launch:
        verify_launch(os.environ)
        return
    out = args.out.resolve()
    if (out / "manifest.json").is_file():
        manifest = json.loads((out / "manifest.json").read_text())
        if any(digest(out / name) != sha for name, sha in manifest["sha256"].items()):
            parser.error(f"Prepared files differ from {out / 'manifest.json'}")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as tmp:
            stage = Path(tmp) / "prepared"
            stage.mkdir()
            manifest = prepare(args.source, stage, args.home, args.menu, args.rules)
            try:
                stage.rename(out)
            except OSError:
                if not (out / "manifest.json").is_file() or json.loads((out / "manifest.json").read_text()) != manifest:
                    raise
    print(json.dumps({"directory": str(out), "patients": manifest["patients"], "references": manifest["references"],
                      "test_categories": manifest["menu_categories"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
