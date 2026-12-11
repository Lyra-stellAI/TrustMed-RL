"""Private, case-specific evidence for the diagnostic sufficiency reward."""

from collections import defaultdict


SCHEMA = "diagnostic_sufficiency/v1"


def _key(text):
    return " ".join(text.casefold().split())


def has_finding(text):
    return _key(text or "").strip("(). ") not in {"", "no findings text", "not available in record", "not available"}


def validate(rubric, *, for_training=False):
    if rubric.get("schema") != SCHEMA:
        raise ValueError("Unsupported diagnostic sufficiency schema")
    if for_training and (rubric.get("clinical_review") != "PHYSICIAN_REVIEWED"
                         or not rubric.get("review_reference")):
        raise ValueError("Diagnostic sufficiency training requires a physician-reviewed case")
    evidence, criteria = rubric["evidence"], rubric["criteria"]
    routes = rubric["pathways"]
    if not routes or not isinstance(routes, list) or not criteria:
        raise ValueError("A clinical rubric needs at least one applicable pathway and criterion")
    route_ids = set()
    for route in routes:
        required = route["all_of"]
        if (not route["id"] or route["id"] in route_ids or not isinstance(required, list)
                or not required or len(required) != len(set(required)) or set(required) - criteria.keys()):
            raise ValueError(f"Invalid diagnostic pathway {route}")
        route_ids.add(route["id"])
    for eid, item in evidence.items():
        if item["time"] not in {"prediagnosis", "followup", "unknown"}:
            raise ValueError(f"Invalid evidence timing for {eid}")
        if item["importance"] not in {"P0", "P1", "P2", "P3", "P4"}:
            raise ValueError(f"Invalid importance for {eid}")
        for binding in item.get("bindings", []):
            fields = set(binding)
            if fields not in ({"name", "finding"}, {"fact_id", "finding"}):
                raise ValueError(f"Invalid result binding for {eid}")
            if not all(isinstance(v, str) and v.strip() for v in binding.values()):
                raise ValueError(f"Empty result binding for {eid}")
    for cid, rule in criteria.items():
        for relation in ("satisfied_by", "supported_by", "blocked_by"):
            for group in rule.get(relation, []):
                if (not isinstance(group, list) or not group or len(set(group)) != len(group)
                        or any(k not in evidence or evidence[k]["time"] != "prediagnosis" for k in group)):
                    raise ValueError(f"{cid}: invalid or out-of-window evidence group {group}")


def bound_evidence(rubric, records, observed_ids, fact_index=None, known_fact_ids=()):
    """Resolve chart bindings against an actual result and its visibility in this episode."""
    chart = defaultdict(list)
    for record in records:
        if " (post-treatment" in record.name.casefold():
            continue
        name = getattr(record, "original_name", None) or record.name
        finding = record.findings or ""
        if not has_finding(finding):
            continue
        chart[(_key(name), _key(finding))].append(record.rid)
    facts = fact_index or {}
    available, seen = set(), set()
    for eid, item in rubric["evidence"].items():
        if item["time"] != "prediagnosis":
            continue
        for binding in item.get("bindings", []):
            if "fact_id" in binding:
                fid = binding["fact_id"]
                if fid not in facts or _key(facts[fid]["atomic_fact"]) != _key(binding["finding"]):
                    continue
                visible = fid in known_fact_ids
            else:
                matches = chart.get((_key(binding["name"]), _key(binding["finding"])), [])
                if len(matches) != 1:
                    continue
                visible = matches[0] in observed_ids
            available.add(eid)
            if visible:
                seen.add(eid)
    return available, seen


def _criterion_states(criteria, obtained):
    def matches(groups):
        return any(obtained.issuperset(group) for group in groups)

    states = {}
    for cid, rule in criteria.items():
        if matches(rule.get("blocked_by", [])):
            states[cid] = "CONTRADICTED"
        elif matches(rule.get("satisfied_by", [])):
            states[cid] = "SATISFIED"
        elif matches(rule.get("supported_by", [])):
            states[cid] = "PARTIALLY_SUPPORTED"
        else:
            states[cid] = "UNKNOWN"
    return states


def assess(rubric, available, seen):
    """Compare obtained evidence with each applicable route. Unknowns remain in its denominator."""
    criteria = rubric["criteria"]
    eligible = {k for k, item in rubric["evidence"].items() if item["time"] == "prediagnosis"}
    available = set(available) & eligible
    full = _criterion_states(criteria, available)
    states = _criterion_states(criteria, set(seen) & available)
    routes = rubric["pathways"]
    reachable = [p for p in routes if all(full[k] == "SATISFIED" for k in p["all_of"])]

    def coverage(route):
        keys = route["all_of"]
        return sum(states[k] == "SATISFIED" for k in keys) / len(keys)

    best = max(reachable or routes, key=coverage)
    keys = best["all_of"]
    missing = sum(states[k] != "SATISFIED" for k in keys)
    critical = [k for k in keys if criteria[k].get("critical")]
    reviewed = rubric.get("clinical_review") == "PHYSICIAN_REVIEWED" and bool(rubric.get("review_reference"))
    status = "pending_review" if not reviewed else "scored" if reachable else "unassessable"
    return {
        "schema": SCHEMA, "status": status, "pathway": best["id"], "criterion_states": states,
        "reachable_pathways": [p["id"] for p in reachable],
        "required": len(keys), "missing": missing, "missing_fraction": missing / len(keys),
        "criteria_coverage": coverage(best),
        "critical_recall": (sum(states[k] == "SATISFIED" for k in critical) / len(critical)
                            if critical else None),
        "sufficient": missing == 0 if status == "scored" else None,
    }
