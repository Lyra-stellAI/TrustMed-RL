"""Reconstruct all observable category outcomes before joining any selector's predictions."""
import json
import sys
from collections import defaultdict
from itertools import islice

from legacy42_ledger import acknowledged_lines
from selected_result_yield import (Case, MEDICAL, SOURCE, clean_text, digest, has_finding,
                                   original_outcomes, update_history)
from skip_order_data import ROOT, SKIP, read, records
from skip_result_evidence import PROFILES, norm
from tool_catalog import PE


OUT = ROOT / "analysis/order_tools_all_models_20261207"
ANALYSIS = ROOT / "analysis"
PRIOR = ANALYSIS / "order_tools_result_yield_20261207"
LEGACY = ANALYSIS / "order_tools_legacy42_medium_rsi_20261205"
GROUPS = ("rl_validation", "rl_validation_extended")


def physical_baselines(patients):
    import pyarrow.parquet as pq
    sys.path.insert(0, str(ROOT / "ICLR_Submission/GRPO/core"))
    from sp_consult import PE_SYNONYM, classify_pe
    lookup = defaultdict(set)
    for batch in pq.ParquetFile(PROFILES).iter_batches(columns=["pmcid", "Physical_Examination_Findings"]):
        for row in batch.to_pylist():
            case = row["pmcid"]
            if case not in patients:
                continue
            for section, items in json.loads(row["Physical_Examination_Findings"] or "{}").items():
                for item in items if isinstance(items, list) else [items]:
                    if item and has_finding(item.get("findings") or ""):
                        cat = PE + PE_SYNONYM[classify_pe(section, item.get("location"))]
                        lookup[case].add((cat, clean_text(item["findings"])))
    return lookup


def acknowledged_and_exams(turn, legacy, exam_baseline):
    accepted, exams = set(), defaultdict(list)
    verb = turn.get("verb")
    for low, delim, info in acknowledged_lines(turn):
        if verb == "physical_examination":
            category = PE + low.rsplit("/", 1)[-1]
        else:
            category = legacy.get(low)
        if category:
            accepted.add(category)
        if verb == "physical_examination" and delim == " — " and category:
            name, sep, finding = info.partition(": ")
            if sep and has_finding(finding):
                value = clean_text(finding)
                exams[category].append((("text", norm(name), value), True, (category, value) in exam_baseline))
    return accepted, exams


def flags(proofs, known):
    patient, new = set(), set()
    for cat, events in proofs.items():
        for key, genuine, baseline in events:
            if genuine:
                patient.add(cat)
                if baseline and key not in known:
                    new.add(cat)
    return sorted(patient), sorted(new)


def build():
    source = SOURCE / "validation_predictions.jsonl"
    prior = read(PRIOR / "summary.json")["source_sha256"]
    assert digest(source) == prior["predictions"]
    assert digest(PROFILES) == prior["profiles"] and digest(PRIOR/"case_evidence.json") == prior["chart"]
    cases = {p:Case(entries) for p,entries in read(PRIOR/"case_evidence.json").items()}
    exam_baseline = physical_baselines(set(cases))
    legacy = {t["action"].casefold():t["action"] for t in read(LEGACY/"data/tool_catalog.json")}
    reference = {r["row_id"]:r for r in records(source) if r["doctor_action"] in MEDICAL}
    assert len(reference) == 4822
    labels42 = {r["row_id"]:r for g in GROUPS for r in records(LEGACY/"data"/(g+".jsonl"))
                if r["row_id"] in reference and r["complete"]}
    wanted = defaultdict(lambda:defaultdict(dict))
    for r in reference.values():
        o = r["origin"]
        wanted[o["episode_file"]][o["episode_line"]][r["turn"]] = r
    found = {}
    for filename, byline in wanted.items():
        path = ROOT / filename
        assert digest(path) == prior["trajectories"][filename]
        with path.open(encoding="utf-8") as f:
            for line_no, raw in enumerate(islice(f, max(byline)), 1):
                if line_no not in byline:
                    continue
                ep = json.loads(raw)
                p = ep["meta"]["pmcid"]
                case = cases[p]
                aliases = {alias:key for key,alias in ep["budgets"]["asset_aliases"].items()}
                corrupt = (ep.get("corruption") or {}).get("asset_id")
                checks = {}
                for t in ep["turns"]:
                    g = t.get("gate") or {}
                    batch = g.get("batch") or {}
                    if batch.get("k") == 1:
                        checks[batch["order_turn"]] = (set(g["assets"]), corrupt if g["gt_mismatch"] else None)
                seen, known_ids, known = set(), set(), set()
                for t in ep["turns"]:
                    old = defaultdict(list)
                    matched, ids, keys, _, _ = original_outcomes(t, case, aliases, checks.get(t["turn"]), legacy_matches=old)
                    accepted, exams = acknowledged_and_exams(t, legacy, exam_baseline[p])
                    if t["turn"] in byline[line_no]:
                        r = byline[line_no][t["turn"]]
                        rid = r["row_id"]
                        assert r["pmcid"] == p and rid not in found
                        fine = {c:[(k, not v["swapped_image"], v["baseline"]) for k,v in items]
                                for c, items in matched.items()}
                        coarse = {legacy[c]:items for c,items in old.items() if c in legacy}
                        patient, new = flags({**fine, **exams}, known)
                        patient42, new42 = flags({**coarse, **exams}, known)
                        y42 = None
                        if rid in labels42:
                            l = labels42[rid]
                            assert l["pmcid"] == p and l["turn"] == t["turn"] and l["origin"] == r["origin"]
                            y42 = sorted(set(l["target"]) - seen - {SKIP})
                        found[rid] = {"row_id":rid, "pmcid":p, "turn":t["turn"], "split":r["split"],
                            "origin":r["origin"], "doctor_action":r["doctor_action"],
                            "Y82":sorted(set(r["Y"])-{SKIP}), "Y42":y42, "patient82":patient, "new82":new,
                            "patient42":patient42, "new42":new42}
                    seen.update(accepted)
                    for items in exams.values():
                        known.update(k for k, _, _ in items)
                    update_history(t, case, aliases, corrupt, known_ids, known, ids, keys)
        print("Audited", filename, flush=True)
    assert found.keys() == reference.keys() and sum(r["Y42"] is not None for r in found.values()) == len(labels42)
    assert sum(sum(not s.startswith(PE) for s in r["Y82"]) for r in found.values()) == 3443
    OUT.mkdir(exist_ok=True)
    path = OUT / "turn_evidence.jsonl"
    tmp = path.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for rid in reference:
            f.write(json.dumps(found[rid], ensure_ascii=False, separators=(",",":"))+"\n")
    tmp.replace(path)


if __name__ == "__main__":
    build()
