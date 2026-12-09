"""The case-independent 82-category hospital menu used by the decision selector."""
import csv
import hashlib
import json
from collections import defaultdict

from tool_catalog import HERE, ROOT, PE, build_catalog, tool_text


COARSE_LIST = ROOT / "ICLR_Submission/Eval/runs/staged_hospital_1023/data/coarse_list.csv"
CLINICAL_NOTES = HERE / "clinical_test_categories.json"


def build_clinical_catalog(base, *, descriptions_only=False, few_examples=False):
    if descriptions_only and few_examples:
        raise ValueError("Choose one clinical catalog profile.")
    notes = json.loads(CLINICAL_NOTES.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    triples = set()
    with COARSE_LIST.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            level1, level2, name = (row[key].strip() for key in ("L1", "L2", "L3"))
            triple = (level1, level2, name)
            if not all(triple) or triple in triples:
                raise ValueError(f"Empty or repeated catalog entry: {triple}")
            triples.add(triple)
            groups[f"{level1}/{level2}"].append(name)
    tests = {t["action"] for t in base if t["function"] == "order_tests"}
    if len(triples) != 1036 or len(tests) != 82 or tests != groups.keys() or tests != notes["categories"].keys():
        raise ValueError("The checkpoint, coarse_list.csv and clinical references must cover the same 82 categories and 1,036 L3 entries")
    short_menu = {t["action"]: t for t in build_catalog([t["action"] for t in base])} if few_examples else {}
    catalog = []
    for tool in base:
        action = tool["action"]
        if action not in tests:
            catalog.append(tool)
            continue
        note = notes["categories"][action]
        references = []
        for citation in note["references"]:
            source = notes["sources"][citation["source"]]
            references.append({**source, **({"chapters": citation["chapters"]} if "chapters" in citation else {})})
        if not (note["description"] and references):
            raise ValueError(f"Missing clinical scope or source for {action}")
        aliases, examples = note["aliases"], groups[action]
        if few_examples:
            aliases, examples = short_menu[action]["aliases"], short_menu[action]["examples"]
        elif descriptions_only:
            aliases, examples = [], []
        catalog.append({**tool, "description": note["description"], "aliases": aliases,
                        "examples": examples, "references": references})
    return catalog


def catalog_digest(catalog):
    content = json.dumps(catalog, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def use_clinical_catalog(checkpoint, *, descriptions_only=False, few_examples=False):
    """Refresh the menu and numeric inputs together in the loaded 82-category hash model."""
    import torch
    from torch.nn.functional import normalize
    from tool_selector import encode

    layers = [checkpoint]
    while "original" in layers[-1] or "parent" in layers[-1]:
        layer = layers[-1]
        layers.append(layer["original"] if "original" in layer else layer["parent"])
    leaf = layers[-1]
    cfg = leaf["config"]
    base = cfg.get("tools", [])
    if cfg.get("encoder", cfg.get("arm")) != "decision" or len(base) != 103 or "tool_vectors" not in leaf:
        return None
    catalog = build_clinical_catalog(base, descriptions_only=descriptions_only, few_examples=few_examples)
    actions = [t["action"] for t in catalog]
    for layer in layers:
        config = layer["config"]
        if "tools" in config:
            if config["actions"] != actions or [t["action"] for t in config["tools"]] != actions:
                raise ValueError("The decision head and the candidate encoder have different action orders")
            config["tools"] = catalog

    indices = [i for i, action in enumerate(actions) if not action.startswith(PE)]
    candidates = [catalog[i] for i in indices]
    scopes = encode([tool_text(t) for t in candidates], "decision", "cpu")
    if not descriptions_only:
        # Encode each L3 separately so the encoder's text limit never truncates a category.
        lengths = [len(t["examples"]) for t in candidates]
        members = encode([name for t in candidates for name in t["examples"]], "decision", "cpu")
        groups = torch.stack([part.mean(dim=0) for part in members.split(lengths)])
        scopes = normalize(scopes + groups, dim=1)
    vectors = leaf["tool_vectors"].clone()
    vectors[indices] = scopes
    leaf["tool_vectors"] = vectors
    if "clinical_catalog" in checkpoint:
        checkpoint["clinical_catalog"] = catalog
        checkpoint["config"]["clinical_catalog_sha256"] = catalog_digest(catalog)
    return catalog
