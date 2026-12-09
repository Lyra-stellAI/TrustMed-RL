"""Case-linked diagnostic criteria for reward calculation. Never added to prompts."""
import hashlib
import json
from pathlib import Path

import diagnostic_sufficiency as clinical
import key_evidence


def _key(value):
    return " ".join(value.casefold().split())


def load_rubrics(path):
    """Read a versionable JSONL bank and return its case index and content digest."""
    data = Path(path).read_bytes()
    rubrics = {}
    for line_no, line in enumerate(data.decode("utf-8-sig").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        schema = row.get("schema")
        fields = ("pmcid", "case_id") if schema == key_evidence.SCHEMA else ("pmcid", "gold", "source")
        for field in fields:
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"{path}:{line_no}: missing {field}")
        if schema not in (None, clinical.SCHEMA, key_evidence.SCHEMA):
            raise ValueError(f"{path}:{line_no}: unknown rubric schema {schema!r}")
        key = row["pmcid"]
        if schema == key_evidence.SCHEMA:
            key = row["case_id"]
        elif schema == clinical.SCHEMA:
            key = row.get("runtime_case_id", key)
        if key in rubrics:
            raise ValueError(f"{path}:{line_no}: duplicate {key}")
        if schema == key_evidence.SCHEMA:
            key_evidence.validate(row)
            rubrics[key] = row
            continue
        if schema == clinical.SCHEMA:
            clinical.validate(row, for_training=True)
            rubrics[key] = row
            continue
        if not isinstance(row.get("pathways"), list):
            raise ValueError(f"{path}:{line_no}: expected a list of diagnostic pathways")
        if not isinstance(row.get("stop_after_confirmation", False), bool):
            raise ValueError(f"{key}: stop_after_confirmation must be boolean")
        if row.get("stop_after_confirmation") and not row["pathways"]:
            raise ValueError(f"{key}: stopping requires a confirmatory test pathway")
        for route in row["pathways"]:
            if not isinstance(route, list) or not route:
                raise ValueError(f"{key}: empty diagnostic pathway")
            used = set()
            for group in route:
                if not isinstance(group, list) or not group:
                    raise ValueError(f"{key}: empty required-test group")
                for name in group:
                    if not isinstance(name, str) or not name.strip() or _key(name) in used:
                        raise ValueError(f"{key}: blank or repeated test in one pathway: {name!r}")
                    used.add(_key(name))
        rubrics[key] = row
    if not rubrics:
        raise ValueError(f"{path}: empty required-test rubric bank")
    if len({row.get("schema") for row in rubrics.values()}) != 1:
        raise ValueError("Use a single reward schema in each rubric bank")
    return rubrics, hashlib.sha256(data).hexdigest()


def score_required_tests(rubric, gold, records, observed_ids, fact_index=None, known_fact_ids=()):
    """Minimum omitted fraction across complete, observable gold diagnostic pathways.

    A group contains exact alternative record names. Require a unique chart record
    for each usable name so that an ambiguous match cannot give accidental credit.
    """
    if rubric is None:
        return {"status": "unlabeled"}
    if _key(rubric["gold"]) != _key(gold):
        raise ValueError(f"{rubric['pmcid']}: rubric gold {rubric['gold']!r} differs from {gold!r}")
    if rubric.get("schema") == clinical.SCHEMA:
        available, seen = clinical.bound_evidence(rubric, records, observed_ids, fact_index, known_fact_ids)
        return clinical.assess(rubric, available, seen)
    if not rubric["pathways"]:
        return {"status": "no_required_tests"}
    by_name = {}
    for record in records:
        name = _key(record.name)
        by_name.setdefault(name, []).append(record)

    best = None
    for idx, route in enumerate(rubric["pathways"]):
        missing = 0
        for group in route:
            eligible = set()
            for name in group:
                matches = by_name.get(_key(name), ())
                if len(matches) == 1 and has_result_text(matches[0].findings):
                    eligible.add(matches[0].rid)
            if not eligible:
                break
            missing += eligible.isdisjoint(observed_ids)
        else:
            candidate = (missing / len(route), missing, len(route), idx)
            if best is None or candidate < best:
                best = candidate
    if best is None:
        return {"status": "unassessable"}
    fraction, missing, total, idx = best
    return {"status": "scored", "missing": missing, "required": total,
            "missing_fraction": fraction, "pathway": idx}


def has_result_text(findings):
    text = _key(findings or "").strip("(). ")
    return text not in {"", "no findings text", "not available in record", "not available"}
