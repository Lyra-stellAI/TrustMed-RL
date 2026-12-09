"""Ground held-out order targets in the original chart and archived same-turn observations."""
import argparse
import json
import os
import re
import sys
from collections import defaultdict
from itertools import islice
from pathlib import Path

from decision_context import digest
from skip_comparison_control import OUT
from skip_order_data import ROOT, SOURCE, SKIP, read, records, write
from skip_order_evaluate import GROUPS
from tool_catalog import PE
from train_precision_rsi import OUT as PRIOR


INDEX = OUT / "baseline_evidence_index.json"
EVIDENCE = OUT / "validation_result_evidence.jsonl"
PROFILES = ROOT / "ICLR_Submission/GRPO/data/profiles.parquet"
GENERIC = {"ultrasound", "ultrasonography", "ct", "computed tomography", "ct scan", "mri", "mri scan",
           "magnetic resonance imaging", "radiography", "plain radiography", "x ray", "radiograph",
           "biopsy", "histopathology", "immunohistochemistry", "special stains", "lab tests", "blood tests",
           "routine tests", "histology", "cytology", "pathology", "imaging", "laboratory", "photograph"}


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", s.casefold()))


def materialized(text):
    value = text.strip()
    if not value or value.lower() in {"(no findings text)", "not assessed.", "not performed."}:
        return False
    if value.startswith("["):
        return bool(re.match(r"\[image IMG-\d+ attached\b", value, re.I))
    return not re.match(r"(?:not available in (?:the )?record|not performed because|not (?:performed|assessed)[.!]?$)",
                        value, re.I)


def exact_request(name, text, spans):
    key = norm(name)
    if not key or key in GENERIC:
        return False
    pattern = r"(?<![a-z0-9])" + r"[^a-z0-9]+".join(map(re.escape, key.split())) + r"(?![a-z0-9])"
    return any(m.start() <= q["start"] and m.end() >= q["end"] and text[q["start"]:q["end"]] == q["quote"]
               for m in re.finditer(pattern, text, re.I) for q in spans)


def build_index(chart):
    import pyarrow.parquet as pq
    sys.path.insert(0, str(ROOT/"ICLR_Submission/GRPO/core"))
    from sp_consult import PE_SYNONYM, classify_pe
    prior = read(PRIOR/"result_supported_misses.json")
    if digest(chart) != prior["chart_index_sha256"] or digest(PROFILES) != prior["profiles_sha256"]:
        raise ValueError("Chart inventory does not match the previous source audit.")
    patients = {}
    for case, entries in read(chart).items():
        tests = [{"name": s["raw_name"], "served": s["served"], "categories": s["named"]} for s in entries
                 if not s["post"] and (materialized(s["findings"]) or s["image"])
                 and s["findings"] not in ("Not assessed.", "Not performed because severe pain prevented patient cooperation.")]
        patients[case] = {"tests": tests}
    for batch in pq.ParquetFile(PROFILES).iter_batches(columns=["pmcid", "Physical_Examination_Findings"]):
        for r in batch.to_pylist():
            case = r["pmcid"]
            if case not in patients:
                continue
            exams = set()
            for section, items in json.loads(r["Physical_Examination_Findings"] or "{}").items():
                for item in items if isinstance(items, list) else [items]:
                    if item and materialized(item.get("findings") or ""):
                        exams.add(PE + PE_SYNONYM[classify_pe(section, item.get("location"))])
            patients[case]["exams"] = sorted(exams)
    assert len(patients) == 431 and all("exams" in v for v in patients.values())
    write(INDEX, {"source_index_sha256": digest(chart), "profile_sha256": digest(PROFILES), "patients": patients})


def observed(step):
    findings = []
    if step.get("verb") not in ("order_tests", "physical_examination") or step.get("noop") or step.get("error"):
        return findings
    payload = {str(p).strip().casefold() for p in step.get("payload") or []}
    for line in (step.get("observation") or "").splitlines():
        category, prefix, item = line.partition(" — ")
        name, sep, finding = item.partition(": ")
        if not prefix or not sep or category.strip().casefold() not in payload or not materialized(finding):
            continue
        if re.search(r"\(post[- ](?:treatment|baseline|operative)\b", name, re.I):
            continue
        findings.append((category, name.strip(), finding.strip()))
    return findings


def support(row, ref, episode, case):
    y = set(row["target"]) - {SKIP}
    results = observed(episode)
    case_tests = case["tests"]
    chart_y = (set(case["exams"]) | {a for s in case_tests for a in s["categories"]}) & y
    literal_chart = {a for a in y if not a.startswith(PE) for s in case_tests if a in s["categories"]
                     and exact_request(s["name"], ref["reasoning"], [q for q in ref["evidence"] if q["action"] == a])}
    direct, strict, proof = set(), set(), []
    for cat, name, finding in results:
        if episode["verb"] == "physical_examination" or cat.replace("_", " ").casefold().startswith("physical examination/"):
            a = PE + cat.rsplit("/", 1)[-1].strip().lower()
            if a in y:
                direct.add(a)
                strict.add(a)
                proof.append({"category": a, "record_name": name, "observation": finding})
            continue
        matches = [s for s in case_tests if norm(s["served"]) == norm(name)]
        if not matches:
            continue
        cats = set.intersection(*(set(s["categories"]) for s in matches)) & y
        for a in cats:
            direct.add(a)
            spans = [q for q in ref["evidence"] if q["action"] == a]
            matched_name = any(exact_request(s["name"], ref["reasoning"], spans) for s in matches)
            if matched_name:
                strict.add(a)
            proof.append({"category": a, "record_name": name, "literal_request": matched_name, "observation": finding})
    return {"chart_category": sorted(chart_y), "chart_literal_tests": sorted(literal_chart),
            "returned_category": sorted(direct), "returned_strict": sorted(strict), "proof": proof}


def build(chart):
    OUT.mkdir(exist_ok=True)
    if not INDEX.exists():
        build_index(chart)
    bank = read(INDEX)
    ref_audit = read(PRIOR/"result_supported_misses.json")
    if bank["source_index_sha256"] != ref_audit["chart_index_sha256"] or bank["profile_sha256"] != digest(PROFILES):
        raise ValueError("Incompatible chart evidence index.")
    gold = {r["row_id"]: r for r in records(PRIOR/"rl_validation_predictions.jsonl")}
    subjects = {r["pmcid"] for r in gold.values()}
    if set(bank["patients"]) != subjects:
        raise ValueError("Grounding and validation patients differ.")
    wanted = defaultdict(lambda: defaultdict(list))
    for group in GROUPS:
        for row in records(SOURCE/(group+".jsonl")):
            if row["row_id"] in gold:
                origin = row["origin"]
                wanted[origin["episode_file"]][origin["episode_line"]].append(row)
    found = {}
    for path, wanted_lines in wanted.items():
        with (ROOT/path).open(encoding="utf-8") as source:
            for line_number, line in enumerate(islice(source, max(wanted_lines)), 1):
                if line_number not in wanted_lines:
                    continue
                ep = json.loads(line)
                turns = {s["turn"]: s for s in ep["turns"]}
                for ref in wanted_lines[line_number]:
                    rid, case = ref["row_id"], ref["pmcid"]
                    row = gold[rid]
                    assert rid not in found and (row["pmcid"], row["turn"]) == (case, ref["turn"])
                    assert (ep.get("pmcid") or ep.get("meta", {}).get("pmcid")) in (None, case)
                    found[rid] = {"row_id": rid, "pmcid": case, "turn": ref["turn"], "episode_file": path,
                                  "episode_line": line_number, **support(row, ref, turns[ref["turn"]], bank["patients"][case])}
    if found.keys() != gold.keys():
        raise ValueError("Missing outcome evidence rows.")
    tmp = EVIDENCE.with_suffix(".part")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for rid in gold:
            stream.write(json.dumps(found[rid], ensure_ascii=False) + "\n")
    tmp.replace(EVIDENCE)
    print("Grounded", len(found), "turns", EVIDENCE, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chart-index", type=Path,
                     default=Path(os.environ.get("TEMP", "."))/"trustmed_order_result_compare_20261206/case_evidence.json")
    build(cli.parse_args().chart_index)
