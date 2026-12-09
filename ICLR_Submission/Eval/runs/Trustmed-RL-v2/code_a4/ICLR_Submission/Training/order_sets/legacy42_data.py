"""Restore simulator menu v2 and label pre-action reasoning in its native 42+21 vocabulary."""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from context_inputs import ClinicalText, snapshots
from experiment import read_json, write_json
from reasoning_labels import PlanLabels, normalized_words
from rsi_feedback import ROOT, run_lock
from tool_catalog import PE, schemas, tool_calls


HERE = Path(__file__).resolve().parent
SIM = ROOT / "ICLR_Submission/Eval/code"
RAW = ROOT / "analysis/order_tools_reasoning_20261203/reasonings"
CONTEXT = ROOT / "analysis/order_tools_history_gru_20261204"
OUT = ROOT / "analysis/order_tools_legacy42_medium_rsi_20261205"
DATA = OUT / "data"
ORDER = ("rl_validation", "rl_validation_extended", "calibration", "train")
CAPS = {"order_tests": 4, "physical_examination": 4}
# The simulator also accepts bare specimen/section words as repairs to malformed action arguments.
# In clinical prose these are not explicit requests for a particular test.
GENERIC = set("""other imaging laboratory labs blood urine serum infectious molecular genetic inflammation general
clinical physiologic cardiovascular cardiac cardiology cardiopulmonary hemodynamic neurologic neurology
neurophysiological electrophysiologic pulmonary respiratory ophthalmic ophthalmologic ophthalmology ocular
psychological neuropsychological psychometric psychiatric nuclear metabolic endoscopic endocrine hormonal thyroid
autoimmune allergy surgical resection excision gross macroscopic marrow flow hematologic hematological immunologic
immunological microbiologic microbiological histopathologic histopathological histologic cytologic cytological
immunohistochemical ultrastructural""".split()) | {
    "baseline labs", "basic labs", "routine labs", "general labs", "routine laboratory", "general laboratory",
    "other laboratory", "laboratory medicine", "laboratory studies", "baseline laboratory studies",
}


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def key(text):
    return " ".join(normalized_words(text))


def build_menu():
    sys.path.insert(0, str(SIM))
    import sp_consult as sim
    from osce_taxonomy.lexicons import apply_rules, normalise
    actions = list(sim.test_pairs(2))
    named = read_json(SIM / "order_catalog.json")["pairs"]
    if set(actions) != set(named) or len(actions) != 42 or len(sim.PE_ORDER_NAMES) != 21:
        raise ValueError("Menu v2 and the native catalog do not agree on 42 tests and 21 examinations.")
    exams = [PE + s for s in sim.PE_ORDER_NAMES]
    terms = defaultdict(set)
    evidence = {}
    def put(phrase, targets, source):
        k = key(phrase)
        if not k or k in GENERIC or k in evidence or not targets:
            return
        evidence[k] = {"actions": sorted(targets), "source": source}
        for a in targets:
            terms[a].add(phrase.strip())

    short = defaultdict(set)
    for original in sim.TEST_PAIRS_V1:
        l1, l2 = original.split("/",1)
        short[key(l2)].add("/".join(sim.served_pair(l1,l2,2)))
    for alias, cats in short.items():
        put(alias, cats, "menu name")
    for alias, name in sim.L2_SYNONYMS.items():
        put(alias, short[key(name)], "simulator alias")
    for phrase in ("ophthalmic testing", "ophthalmic physiologic testing", "ophthalmic physiologic diagnostic testing",
                   "ophthalmologic testing", "ophthalmologic examination and testing"):
        put(phrase, {"Physiologic/Ophthalmic Examination and Testing"}, "qualified native service name")

    # Use catalog mention counts to resolve names legitimately served as guests in several buckets.
    homes = defaultdict(Counter)
    for a, group in named.items():
        for item in group["tests"]:
            if not item["n"] or not item["concept"]:
                continue
            for term in {key(item[k]) for k in ("test","concept","standard_name") if item[k]}:
                homes[term][a] += item["n"]
    for term, freq in sorted(homes.items()):
        best, n = freq.most_common(1)[0]
        if n >= .8 * freq.total():
            put(term, {best}, "native named-test catalog")
        else:
            put(term, set(freq), "ambiguous native catalog name")

    # Classify additional surface names with the legacy record-to-menu bridge, never a one-to-one
    # lookup from the newer category label. For procedures without one legacy section use consensus.
    lookup = {l1:(rx,bridge) for l1,rx,bridge in sim.TEST_SECTIONS.values()}
    modern = read_json(CONTEXT/"tool_catalog.json")
    with (HERE/"tool_descriptions.tsv").open(encoding="utf-8",newline="") as stream:
        descriptions = {r["action"]:r["description"] for r in csv.DictReader(stream,delimiter="\t")}
    v6_named = read_json(SIM/"hospital_catalog.json")["pairs"]
    proposals = defaultdict(set)
    for t in modern:
        a = t["action"]
        if a.startswith(PE):
            continue
        section, label = a.split("/",1)
        for alias in [label,*t["aliases"],*v6_named[a]]:
            term = key(alias)
            if term in evidence or "other test in this category" in term:
                continue
            for l1 in ([section] if section in lookup else list(lookup)):
                rx, bridge = lookup[l1]
                category = apply_rules(rx, normalise(alias))
                if category and category != "Unmapped" and category in bridge:
                    proposals[term].add("/".join(sim.served_pair(l1,bridge[category],2)))
    for term, cats in sorted(proposals.items()):
        put(term, cats, "legacy taxonomy on named request")

    menu = []
    for a in actions:
        samples = list(dict.fromkeys(i["concept"] for i in named[a]["tests"] if i["concept"] and i["n"]))[:7]
        unique = sorted(t for t in terms[a] if evidence[key(t)]["actions"] == [a])
        description = f"Request {a.split('/',1)[1]} in the legacy {a.split('/',1)[0]} service."
        if samples:
            description += " Its named studies include " + ", ".join(samples) + "."
        menu.append({"action":a,"argument":a,"function":"order_tests","description":description,
                     "aliases":unique,"examples":samples[:3]})
    by_action = {t["action"]:t for t in modern}
    for a in exams:
        menu.append(dict(by_action[a], description=descriptions[a]))
    return menu, {a:sorted(v) for a,v in terms.items()}, evidence, sorted(set(sim.TEST_PAIRS_V1) | set(by_action))


def joined_context(rows, group, clinical):
    need = {r["row_id"]:r for r in rows}
    for src in lines(CONTEXT/f"{group}.jsonl"):
        r = need.get(src["row_id"])
        if r is not None and (src["pmcid"],src["turn"],src["reasoning"]) == (r["pmcid"],r["turn"],r["reasoning"]):
            r.update(prior_history=src["prior_history"],prior_workup=src["prior_workup"])
            del need[r["row_id"]]
    sources = defaultdict(lambda: defaultdict(dict))
    for r in need.values():
        o = r["origin"]
        sources[o["episode_file"]][o["episode_line"]][r["turn"]] = r
    for f, requests in sorted(sources.items()):
        with (ROOT/f).open("rb") as stream:
            stop = max(requests)
            for n, raw in enumerate(stream,1):
                if n in requests:
                    ep = json.loads(raw)
                    requested = requests[n]
                    for turn, reasoning, history, workup in snapshots(ep,requested,clinical):
                        r = requested[turn]
                        if ep["meta"]["pmcid"] != r["pmcid"] or reasoning != r["reasoning"]:
                            raise ValueError(f"Source and pre-action state differ for {r['row_id']}")
                        r.update(prior_history=history,prior_workup=workup)
                if n == stop:
                    break
    if any("prior_history" not in r or any(e["turn"]>=r["turn"] for e in r["prior_history"]+r["prior_workup"]) for r in rows):
        raise ValueError("Missing or noncausal pre-action context.")
    for r in rows:
        r["prior_history"] = [{k: (v if k == "turn" else clinical.clean(v)) for k,v in e.items()}
                              for e in r["prior_history"]]
        r["prior_workup"] = [{"turn": e["turn"], "result": clinical.result(e["result"])} for e in r["prior_workup"]]


def prepare(evaluation=False):
    DATA.mkdir(parents=True,exist_ok=True)
    menu_path = DATA/"tool_catalog.json"
    if not evaluation:
        menu, phrases, origins, legacy = build_menu()
        write_json(menu_path,menu)
        write_json(DATA/"label_terms.json",phrases)
        write_json(DATA/"term_provenance.json",origins)
        write_json(DATA/"legacy_arguments.json",legacy)
        tools = schemas(menu,CAPS)
        tools[0]["function"]["description"] = "Request one to four diagnostic L1/L2 categories from simulator menu v2."
        write_json(DATA/"function_tools.json",tools)
    menu = read_json(menu_path)
    actions = [t["action"] for t in menu]
    clinical = ClinicalText(actions,read_json(DATA/"legacy_arguments.json"))
    label = PlanLabels(menu,read_json(DATA/"label_terms.json"))
    label.text = clinical.reasoning
    groups = ORDER[:2] if evaluation else ORDER[2:]
    receipt = DATA/("validation_manifest.json" if evaluation else "development_manifest.json")
    inputs = {"raw":{g:hash_file(RAW/f"{g}.jsonl") for g in (ORDER[:2] if evaluation else ORDER)},
              "context":{g:hash_file(CONTEXT/f"{g}.jsonl") for g in groups},
              "menu":hash_file(menu_path),"terms":hash_file(DATA/"label_terms.json"),
              "sanitizer":hash_file(DATA/"legacy_arguments.json"),"builder":hash_file(Path(__file__)),
              "parser":hash_file(HERE/"reasoning_labels.py")}
    if receipt.exists():
        rec = read_json(receipt)
        if rec["inputs"]!=inputs and (OUT / "selection.json").exists():
            raise ValueError("Legacy dataset sources changed after freezing the model.")
        if rec["inputs"]==inputs and all((DATA / f).is_file() and hash_file(DATA / f)==h for f,h in rec["files"].items()):
            return rec
    seen, cases, stats, hashes = set(), {}, {}, {}
    for group in (ORDER[:2] if evaluation else ORDER):
        rows, counter, patients = [], Counter(), set()
        for r in lines(RAW/f"{group}.jsonl"):
            patients.add(r["pmcid"])
            r["reasoning"] = clinical.reasoning(r["reasoning"])
            token = hashlib.sha256(r["reasoning"].encode()).digest()
            counter["raw"] += 1
            if token in seen:
                counter["duplicate"] += 1
                continue
            seen.add(token)
            if group not in groups:
                continue  # Reserve validation text identities only; never use validation labels in fitting.
            ref = label(r["reasoning"])
            if ref is None:
                counter["unresolved"] += 1
                continue
            r.update(ref,source=r["origin"]["source"])
            rows.append(r)
        if any(patients & other for other in cases.values()):
            raise ValueError(f"Patient-level overlap in {group}.")
        cases[group] = patients
        if group not in groups:
            continue
        joined_context(rows,group,clinical)
        summary = {"counts":dict(counter),"rows":len(rows),"cases":len({r["pmcid"] for r in rows}),
                   "complete":sum(r["complete"] for r in rows),"complete_cases":len({r["pmcid"] for r in rows if r["complete"]}),
                   "complete_sources":dict(Counter(r["source"] for r in rows if r["complete"])),
                   "multi_complete":sum(r["complete"] and len(r["target"])>1 for r in rows),
                   "empty_complete":sum(r["complete"] and not r["target"] for r in rows),
                   "positive_support":{a:sum(a in r["target"] for r in rows if r["complete"]) for a in actions}}
        stats[group] = summary
        dest = DATA/f"{group}.jsonl"
        tmp = dest.with_suffix(".part")
        with tmp.open("w",encoding="utf-8",newline="\n") as f:
            for r in rows:
                if any(r["reasoning"][e["start"]:e["end"]]!=e["quote"] or e["action"] not in actions for e in r["evidence"]):
                    raise ValueError(f"Untraceable target on {r['row_id']}")
                f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
        tmp.replace(dest)
        hashes[dest.name] = hash_file(dest)
        if group=="train":
            dest = DATA/"training_rows.jsonl"
            tmp = dest.with_suffix(".part")
            previews = {}
            with tmp.open("w",encoding="utf-8",newline="\n") as f:
                for r in rows:
                    if r["complete"]:
                        f.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
                    tag = None
                    if r["complete"] and r["source"]=="RL":
                        if not r["target"]: tag="empty"
                        elif len(r["target"])>=2:
                            tag="multi_exam" if all(a.startswith(PE) for a in r["target"]) else "multi_test"
                    if r["row_id"]=="sft-PMC5177716-11": tag="neonate"
                    if tag and tag not in previews:
                        previews[tag] = {**r,"tool_calls":tool_calls(r["target"],menu,CAPS)}
            tmp.replace(dest)
            hashes[dest.name] = hash_file(dest)
            write_json(DATA/"training_preview.json",previews)
            hashes["training_preview.json"] = hash_file(DATA/"training_preview.json")
        print(group,{k:v for k,v in summary.items() if k!="positive_support"},flush=True)
    result = {"inputs":inputs,"stats":stats,"files":hashes}
    write_json(receipt,result)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation",action="store_true")
    args = parser.parse_args()
    with run_lock(DATA):
        prepare(args.validation)
