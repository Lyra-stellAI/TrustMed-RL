"""Build next-new-order targets from a chronological ledger of accepted orders."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from reasoning_labels import PlanLabels
from tool_catalog import HERE, PE, ROOT, named_tests, schemas


SOURCE = ROOT / "analysis/order_tools_history_gru_20261204"
OUT = ROOT / "analysis/order_tools_skip_20261205"
DATA = OUT / "data"
SKIP = "Skip"
SKIP_SCHEMA = {"type":"function","function":{"name":SKIP,
    "description":"Make no new order in this decision. Use when the current plan requests no new test or examination, including when every intended category is already on the prior order ledger. Exclusive with all medical orders.",
    "parameters":{"type":"object","properties":{},"additionalProperties":False}}}


def read(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    tmp.replace(path)


def records(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def legacy_crosswalk(actions):
    choices = {}
    with (HERE / "skip_legacy_categories.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            candidates = set()
            for key in filter(None, row["possible_native_categories"].split("|")):
                if key.endswith("/*"):
                    candidates.update(a for a in actions if a.startswith(key[:-1]))
                elif key in actions:
                    candidates.add(key)
                else:
                    raise ValueError(key)
            choices[row["old_category"].casefold()] = candidates
    return choices


class LedgerMapper:
    def __init__(self, menu):
        self.actions = {t["action"] for t in menu}
        # A menu ablation changes current candidates. Decode the same accepted historical orders in either arm.
        clinical_tests = [t for t in menu if t.get("references") and t["function"] == "order_tests"]
        if clinical_tests and sum(len(t["examples"]) for t in clinical_tests) != 1036:
            from clinical_catalog import build_clinical_catalog
            menu = build_clinical_catalog(menu)
        items = ({t["action"]: t["examples"] for t in menu} if any(t.get("references") for t in menu) else named_tests())
        self.label = PlanLabels(menu, items)
        self.cross = legacy_crosswalk(self.actions)
        self.native = {a.casefold():a for a in self.actions}
        self.names = defaultdict(set)
        catalog = read(ROOT/"ICLR_Submission/Eval/code/hospital_catalog.json")
        for key, item in catalog["records"].items():
            name = key.split("|")[1].casefold()
            self.names[name].update(s.split(": ",1)[0] for s in item.get("cover",[]))
        self.stats = Counter()

    def ledger(self, turns, wanted):
        seen, possible, prior, result = set(), set(), [], {}
        for t in sorted(turns,key=lambda x:x["turn"]):
            n = t["turn"]
            if n in wanted:
                result[n] = (prior.copy(), seen.copy(), possible-seen)
            if n >= max(wanted):
                break
            verb = t.get("verb")
            if verb not in ("order_tests","physical_examination") or t.get("noop") or t.get("error"):
                continue
            obs = t.get("observation") or ""
            if not isinstance(obs,str):
                continue
            newly = set()
            past_plan = None
            for raw in t.get("payload") or ():
                if not isinstance(raw,str):
                    continue
                raw = raw.strip()
                lines = [s.strip()[len(raw):].strip() for s in obs.splitlines()
                         if s.strip().casefold().startswith(raw.casefold()) and
                         s.strip()[len(raw):].lstrip().startswith((":", "—","-","–"))]
                if not lines:
                    self.stats["no_category_acknowledgment"] += 1
                    continue
                if all(re.search(r"already (?:ordered|examined|performed)|invalid|unrecognized|unknown category|not a valid",s,re.I) for s in lines):
                    self.stats["duplicate_or_rejected_acknowledgment"] += 1
                    continue
                key = raw.casefold()
                if verb=="physical_examination" or key.startswith(("physical_examination/","physical examination/")):
                    a = self.native.get((PE+raw.rsplit("/",1)[-1]).casefold())
                    candidates = {a} if a else set()
                elif key in self.cross:
                    candidates = self.cross[key]
                else:
                    a = self.native.get(key)
                    candidates = {a} if a else set()
                if not candidates:
                    self.stats["no_native_mapping/"+raw] += 1
                    continue
                if len(candidates)==1:
                    newly.update(candidates)
                    continue
                if past_plan is None:
                    past_plan = self.label(t.get("think") or "") or {}
                confirmed = candidates.intersection(past_plan.get("target",[]))
                for s in lines:
                    if s.startswith(("—","-","–")):
                        name = s[1:].split(": ",1)[0].strip()
                        name = re.sub(r"\s*\((?:pre|post)[- ]treatment\)$","", name,flags=re.I)
                        hits = self.names[name.casefold()] & candidates
                        if len(hits)==1:
                            confirmed.update(hits)
                newly.update(confirmed)
                # A broad legacy call does not prove every modern subcategory was attempted.
                if not confirmed or not past_plan.get("complete"):
                    possible.update(candidates-confirmed)
                self.stats["broad_resolved" if confirmed else "broad_unresolved"] += 1
            if newly-seen:
                prior.append({"turn":n,"actions":sorted(newly-seen)})
                seen.update(newly)
        return result


def revised(row, snapshot):
    prior, seen, possible = snapshot
    intent = set(row["target"])
    repeated = intent & seen
    ambiguous = intent & possible
    remaining = sorted(intent-seen-ambiguous)
    complete = row["complete"] and not ambiguous
    kind = ("uncertain" if not complete else "no_order" if not intent else
            "repeat_only" if not remaining else "mixed" if repeated else "new")
    return {**{k:row[k] for k in ("row_id","pmcid","turn","origin","prior_history","prior_workup","reasoning","decision_quote")},
            "prior_orders":prior,"intent_target":row["target"],"intent_complete":row["complete"],
            "repeat_removed":sorted(repeated),"ambiguous_intent":sorted(ambiguous),
            "target":remaining or ([SKIP] if complete else []),"complete":bool(complete),"kind":kind}


def build(group, mapper):
    raw = list(records(SOURCE/(group+".jsonl")))
    byfile = defaultdict(lambda:defaultdict(list))
    for i,r in enumerate(raw):
        p = r["origin"]
        byfile[p["episode_file"]][p["episode_line"]].append(i)
    mapper.stats.clear()
    for file, line_ids in byfile.items():
        with (ROOT/file).open(encoding="utf-8") as f:
            for line, buf in enumerate(f,1):
                if line not in line_ids:
                    continue
                ep = json.loads(buf)
                ids = line_ids[line]
                wanted = {raw[i]["turn"] for i in ids}
                snapshots = mapper.ledger(ep["turns"],wanted)
                for i in ids:
                    r = raw[i]
                    if r["pmcid"]!=ep["meta"]["pmcid"]:
                        raise ValueError(r["row_id"])
                    raw[i] = revised(r,snapshots[r["turn"]])
                if line==max(line_ids):
                    break
    counts, sources, preview = Counter(), Counter(), {}
    cases = set()
    tmp = DATA/(group+".part")
    with tmp.open("w",encoding="utf-8",newline="\n") as dst:
        for r in raw:
            counts[r["kind"]] += 1
            counts["prior_mapping_excluded"] += bool(r["intent_complete"] and r["ambiguous_intent"])
            if r["complete"]:
                cases.add(r["pmcid"])
                sources[r["origin"]["source"]] += 1
                if r["kind"] not in preview and r["origin"]["source"]=="RL":
                    preview[r["kind"]] = r
            dst.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
    tmp.replace(DATA/(group+".jsonl"))
    if group=="train":
        write(DATA/"training_preview.json",preview)
    info = {"rows":len(raw),"complete":sum(sources.values()),"complete_cases":len(cases),
            "complete_sources":dict(sources),"kinds":dict(counts),"historical_mapping":dict(mapper.stats)}
    write(DATA/(group+"_summary.json"),info)
    print(group,info["complete"],sources,counts,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("groups",nargs="*",default=["train","calibration"])
    args = parser.parse_args()
    menu = read(SOURCE/"tool_catalog.json")
    DATA.mkdir(parents=True,exist_ok=True)
    write(DATA/"decision_tools.json",schemas(menu)+[SKIP_SCHEMA])
    mapper = LedgerMapper(menu)
    for group in args.groups:
        build(group,mapper)
