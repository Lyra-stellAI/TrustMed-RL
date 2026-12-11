"""Patient-specific coverage of defining and major findings for a diagnostic episode."""
import hashlib
import json
from math import expm1, isfinite, log, sqrt
from pathlib import Path

from diagnostic_sufficiency import bound_evidence, has_finding


SCHEMA = "key_evidence/v1"
CURRENT_REWARD_VERSION = 6
NO_CHECK_VERSIONS = (3, 4, 5, 6)
DEFAULT_RHO = 0.10
DEFINING_WEIGHT = 3
# With one obtainable defining finding, majors alone earn sqrt(1/16) of the bonus.
V5_DEFINING_WEIGHT = 15
# Half of the obtainable majors earns 80% of the major tier's coverage credit.
V5_MAJOR_DECAY = log(16)
# Versions 3 through 5 apply a second curve to their aggregate coverage.
V3_COVERAGE_FLOOR = 0.90
V3_COVERAGE_POWER = 0.5
LEGACY_MAX_DISCOUNT = 0.05
TIERS = ("defining", "major")


def report_digest(report):
    return hashlib.sha256(" ".join(report.split()).encode("utf-8")).hexdigest()


def load_patient_map(rubric_path, rubric_sha):
    """Read the verified chart identities for this exact bank, if one was distributed."""
    name = "key_evidence_patient_map.json"
    for path in (Path(rubric_path).with_name(name), Path(__file__).resolve().parents[1] / "data" / name):
        if path.is_file():
            content = path.read_bytes()
            index = json.loads(content)
            if index["rubric_sha256"] == rubric_sha:
                return index["articles"], hashlib.sha256(content).hexdigest()
    return {}, None


def rubric_for_chart(bank, row, patient_map):
    pmcid = row["pmcid"]
    runtime_id = row.get("case_id") or pmcid
    article = patient_map.get(pmcid)
    if article is None:
        return bank.get(runtime_id)
    if row.get("case_id"):
        patient = runtime_id
    else:
        if report_digest(row.get("case_report") or "") != article["report_sha256"]:
            return None
        patient = article["archived_patient"]
    reference = article["patients"].get(patient)
    if reference is None:
        return None
    rubric = bank[reference]
    if rubric["pmcid"] != pmcid:
        raise ValueError("Key evidence patient map points to a different paper")
    return dict(rubric, case_id=runtime_id, patient_case_id=patient, historical_reward_case_id=reference)


def validate(rubric):
    if rubric.get("schema") != SCHEMA or not rubric.get("case_id") or not rubric.get("pmcid"):
        raise ValueError("Key evidence needs a version and a patient identity")
    for eid, item in rubric["evidence"].items():
        if not eid or item["importance"] not in TIERS or item["time"] != "prediagnosis":
            raise ValueError(f"Invalid key evidence {eid!r}")
        sources = item["source_ids"]
        if (not isinstance(sources, list) or any(not isinstance(s, str) or not s for s in sources)
                or len(sources) != len(set(sources))):
            raise ValueError(f"{eid}: invalid source IDs")
        for binding in item["bindings"]:
            if (set(binding) not in ({"fact_id", "finding"}, {"name", "finding"})
                    or not all(isinstance(v, str) and v.strip() for v in binding.values())):
                raise ValueError(f"{eid}: invalid chart binding")


def _counts(measurement, tier):
    seen, total = measurement[tier + "_observed"], measurement[tier + "_available"]
    if type(seen) is not int or type(total) is not int or not 0 <= seen <= total:
        raise ValueError(f"Invalid {tier} evidence counts {seen}/{total}")
    return seen, total


def coverage(measurement, *, version=CURRENT_REWARD_VERSION):
    """Recompute the selected contract's coverage from the saved counts."""
    version = validate_reward_version(version)
    seen_defining, available_defining = _counts(measurement, "defining")
    seen_major, available_major = _counts(measurement, "major")
    if version == 6:
        if not available_major:
            return seen_defining / available_defining if available_defining else None
        major_utility = sqrt(seen_major / available_major)
        if not available_defining:
            return major_utility
        return 0.75 * (seen_defining / available_defining) + 0.25 * major_utility
    if version == 5:
        if not available_major:
            return seen_defining / available_defining if available_defining else None
        major_fraction = seen_major / available_major
        major_credit = expm1(-V5_MAJOR_DECAY * major_fraction) / expm1(-V5_MAJOR_DECAY)
        return (V5_DEFINING_WEIGHT * seen_defining + major_credit) / (V5_DEFINING_WEIGHT * available_defining + 1)

    defining_weight = DEFINING_WEIGHT
    if version == 4:
        # Each defining finding is worth three times the entire obtainable major tier.
        defining_weight *= max(1, available_major)
    earned = defining_weight * seen_defining + seen_major
    possible = defining_weight * available_defining + available_major
    return earned / possible if possible else None


def _measure(rubric, case_id, available, observed, version):
    result = {"schema": SCHEMA, "case_id": case_id}
    if rubric and "patient_case_id" in rubric:
        result.update(patient_case_id=rubric["patient_case_id"], historical_reward_case_id=rubric["historical_reward_case_id"])
    evidence = rubric["evidence"] if rubric else {}
    for tier in TIERS:
        ids = {eid for eid in available if evidence[eid]["importance"] == tier}
        result[tier + "_available"] = len(ids)
        result[tier + "_observed"] = len(ids & observed)
    result["coverage"] = coverage(result, version=version)
    result["status"] = "scored"
    if result["coverage"] is None:
        result["status"] = "no_case_reference" if rubric is None else "no_obtainable_evidence"
    return result


def measure_sources(rubric, case_id, available_source_ids, observed_source_ids, *, version=CURRENT_REWARD_VERSION):
    """Use the standardized patient's obtainable and actually delivered source IDs."""
    if rubric is None:
        return _measure(None, case_id, set(), set(), version)
    if rubric["case_id"] != case_id:
        raise ValueError("Evidence sources belong to a different patient")
    available_ids = set(available_source_ids)
    observed_ids = available_ids.intersection(observed_source_ids)
    available, observed = set(), set()
    for eid, item in rubric["evidence"].items():
        if not available_ids.isdisjoint(item["source_ids"]):
            available.add(eid)
        if not observed_ids.isdisjoint(item["source_ids"]):
            observed.add(eid)
    return _measure(rubric, case_id, available, observed, version)


def measure_public_events(rubric, case_id, available_source_ids, public_events, *, version=CURRENT_REWARD_VERSION):
    """Score standardized OPD deliveries through the terminal diagnostic decision."""
    observed = set()
    for event in public_events:
        if event.get("case_id", case_id) != case_id:
            raise ValueError("A delivered observation belongs to a different patient")
        if event.get("within_cutoff") is False or not (event.get("text") or "").strip():
            continue
        if event["kind"] == "reply":
            observed.update(event["fact_ids"])
        elif event["kind"] == "result" and has_finding(event["text"]):
            observed.add(event["event_id"])
    return measure_sources(rubric, case_id, available_source_ids, observed, version=version)


def measure_chart(rubric, case_id, records, delivered_ids, fact_index, known_fact_ids, *, version=CURRENT_REWARD_VERSION):
    """Use the GRPO chart's exact result bindings and patient statements already shown."""
    if rubric is None:
        return _measure(None, case_id, set(), set(), version)
    if rubric["case_id"] != case_id:
        raise ValueError("The GRPO chart belongs to a different patient")
    available, observed = bound_evidence(rubric, records, delivered_ids, fact_index, known_fact_ids)
    return _measure(rubric, case_id, available, observed, version)


def validate_reward_version(version, *, integrity_check=False):
    if str(version) not in ("1", "2", "3", "4", "5", "6"):
        raise ValueError(f"Unknown key evidence reward version {version!r}")
    version = int(version)
    if version in NO_CHECK_VERSIONS and integrity_check:
        raise ValueError(f"Key evidence reward v{version} requires INTEGRITY_CHECK=0")
    return version


def validate_rho(value):
    try:
        rho = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError("key_evidence_rho must be a finite number in [0, 1]") from exc
    if isinstance(value, bool) or not isfinite(rho) or not 0 <= rho <= 1:
        raise ValueError("key_evidence_rho must be a finite number in [0, 1]")
    return rho


def multiplier(measurement, *, version=CURRENT_REWARD_VERSION, rho=DEFAULT_RHO):
    """Scale positive diagnosis credit from the patient-specific counts."""
    version = validate_reward_version(version)
    if version == 6:
        rho = validate_rho(rho)
    if measurement.get("schema") != SCHEMA:
        raise ValueError("Expected a key_evidence/v1 measurement")
    c = coverage(measurement, version=version)
    if c is None and measurement["status"] in ("no_case_reference", "no_obtainable_evidence"):
        return 1.0
    if c is None or measurement["status"] != "scored":
        raise ValueError("Key evidence status is inconsistent with the source counts")
    if version == 6:
        return (1.0 - rho) + rho * c
    if version in NO_CHECK_VERSIONS:
        return V3_COVERAGE_FLOOR + (1.0 - V3_COVERAGE_FLOOR) * sqrt(c)
    if version == 1:
        return 1.0 - LEGACY_MAX_DISCOUNT * (1.0 - sqrt(c))

    defining = measurement["defining_available"]
    major = measurement["major_available"]
    defining_scale = max(defining, 1)
    missing_defining = (defining - measurement["defining_observed"]) / defining_scale
    missing_major = (major - measurement["major_observed"]) / (major + DEFINING_WEIGHT * defining_scale)
    return 1.0 - (LEGACY_MAX_DISCOUNT / 2) * (missing_defining + missing_major)
