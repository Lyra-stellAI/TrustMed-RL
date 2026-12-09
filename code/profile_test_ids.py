"""Persistent IDs for individual tests in the patient and article OSCE datasets."""

import hashlib
import json


ARTICLE_SECTIONS = (
    "Laboratory_Test_Results", "Physiologic_Test_Results", "Imaging_Results", "Pathology_Results",
)
POST_BASELINE = "Post_Baseline_Findings"


def patient_tests(node, path=("Case_Profile",)):
    """Yield the source path and original test object, including unnamed tests and follow-up."""
    if isinstance(node, list):
        for i, value in enumerate(node):
            yield from patient_tests(value, (*path, i))
    elif isinstance(node, dict):
        if "Test_Name" in node or "Test_type" in node:
            yield path, node
        else:
            for key, value in node.items():
                yield from patient_tests(value, (*path, key))


def article_tests(row):
    """The four test sections at baseline and the same sections in the post-baseline list."""
    for section in (*ARTICLE_SECTIONS, POST_BASELINE):
        for index, item in enumerate(row.get(section) or []):
            if not isinstance(item, dict):
                raise ValueError(f"Expected a test object in {section}/{index}")
            if section != POST_BASELINE or item.get("section") in ARTICLE_SECTIONS:
                yield (section, index), item


def json_pointer(path):
    return "/" + "/".join(str(key).replace("~", "~0").replace("/", "~1") for key in path)


def assign_test_ids(dataset, case_id, entries):
    """Keep issued IDs. Seed new ones from the record, independent of its array position.

    Re-extracting identical inputs reproduces their IDs. Indistinguishable duplicate
    records in the same section still get separate IDs. Edits to a tagged record keep
    its existing ID.
    """
    if dataset not in {"patient", "article"} or not isinstance(case_id, str) or not case_id:
        raise ValueError(f"Invalid dataset or case identifier: {dataset!r}, {case_id!r}")
    prefix = f"{dataset}:{case_id}:T"
    entries = list(entries)
    used = set()
    for path, test in entries:
        if "test_id" not in test:
            continue
        issued = test["test_id"]
        if not isinstance(issued, str) or not issued.startswith(prefix) or issued in used:
            raise ValueError(f"Invalid or duplicate test_id {issued!r} at {case_id}{json_pointer(path)}")
        used.add(issued)

    for path, test in entries:
        if "test_id" in test:
            continue
        section = [key for key in path if isinstance(key, str)]
        content = {k: v for k, v in test.items() if k != "event_id"}
        anchor = json.dumps([section, content], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        base = prefix + hashlib.blake2b(anchor.encode("utf-8"), digest_size=8).hexdigest()
        issued = base
        occurrence = 1
        while issued in used:
            occurrence += 1
            issued = f"{base}.{occurrence}"
        test["test_id"] = issued
        used.add(issued)
    return entries


def tag_patient(case_id, profile):
    return assign_test_ids("patient", case_id, patient_tests(profile["Case_Profile"]))


def tag_article(row):
    return assign_test_ids("article", row["pmcid"], article_tests(row))
