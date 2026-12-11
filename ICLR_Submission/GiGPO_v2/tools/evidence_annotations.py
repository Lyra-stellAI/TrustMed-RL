"""Validate diagnostic cutoffs and resolve annotated findings in archived patient charts."""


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
