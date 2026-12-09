"""Build time-causal, set-valued workup decisions from TrustMed transcripts."""
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ICLR = HERE.parents[1]
OUT = ICLR.parent / "analysis/order_sets_20261203"
sys.path.insert(0, str(HERE.parent / "order_agent"))
from train import Menu, PE_ORDER_NAMES, load_catalog
from order_agent import EXAM, TEST, FAMILY_REQUESTS, normalized

PE = "Physical examination/"
ACQUIRE = {"order_tests", "physical_examination"}
TEST_DOCTOR = "qwen3-vl-8b-sft-seed1"
TEST_SIZE = 256
DEV_CASE = "PMC3717428"

# A historical simulator bucket can cover several of today's orderable categories.
# Membership here only permits a category to be checked against the doctor's words.
LEGACY = {
    "Laboratory/Clinical Chemistry": "Cardiac and muscle markers|Electrolytes and minerals|Enzymes and metabolic chemistry|Glucose and metabolic chemistry|Lipids|Liver and protein chemistry|Renal chemistry|Blood gases|Inflammation and infection markers|Nutrition and trace elements|Toxicology and drug monitoring",
    "Laboratory/Hematology": "Hematology|Hemoglobinopathy testing|Transfusion testing",
    "Laboratory/Microbiology": "Bacteriology|Virology|Mycobacteriology|Mycology|Parasitology",
    "Laboratory/Immunology": "Immunology and autoantibodies|Immunoglobulins and protein studies|HLA and transplantation testing",
    "Laboratory/Urinalysis": "Urine studies",
    "Laboratory/Metabolic Screening": "Biochemical genetics|Enzymes and metabolic chemistry|Glucose and metabolic chemistry",
    "Laboratory/Flow Cytometry": "Flow cytometry and immunophenotyping",
    "Pathology/Histopathology": "Surgical pathology|Hematopathology|Special stains",
    "Pathology/Peripheral Blood Smear": "Laboratory/Hematology",
    "Pathology/Bone Marrow Examination": "Hematopathology|Diagnostic procedures/Diagnostic sampling",
    "Pathology/Direct Immunofluorescence": "Immunofluorescence",
    "Pathology/Special Stains and Histochemistry": "Special stains",
    "Pathology/Molecular Genetics": "Laboratory/Molecular genetics",
    "Imaging/Computed Tomography": "Computed tomography|CT angiography and venography",
    "Imaging/Magnetic Resonance Imaging": "Magnetic resonance imaging|MR angiography and venography",
    "Imaging/Computed Radiography": "Radiography",
    "Imaging/Ultrasound": "Ultrasonography|Doppler and vascular ultrasonography|Echocardiography",
    "Imaging/X-Ray Angiography": "Catheter angiography",
    "Imaging/Ophthalmic Photography": "Ophthalmic imaging",
    "Imaging/Endoscopy": "Diagnostic procedures/Airway endoscopy|Diagnostic procedures/Gastrointestinal endoscopy|Diagnostic procedures/Gynecologic endoscopy|Diagnostic procedures/Urologic endoscopy",
    "Physiologic/Echocardiography": "Imaging/Echocardiography",
    "Physiologic/Cardiovascular Physiologic Testing": "Cardiac rhythm testing|Cardiac electrophysiology|Cardiac stress testing|Cardiovascular monitoring|Vascular function|Diagnostic procedures/Invasive hemodynamics",
    "Physiologic/Neurophysiologic Testing": "Neurophysiology",
    "Physiologic/Ophthalmic Examination and Testing": "Ophthalmic function",
    "Physiologic/Pulmonary Function Testing": "Respiratory function",
}
TERMS = {
    "Cardiac rhythm testing": "ecg|ekg|electrocardiogram|electrocardiography|holter",
    "Cardiac and muscle markers": "troponin|troponins|ck mb|cardiac enzymes",
    "Hematology": "cbc|blood count|blood counts|complete blood count|hematology|peripheral smear",
    "Bacteriology": "blood culture|blood cultures|urine culture|urine cultures|bacterial culture|bacterial cultures",
    "Electrolytes and minerals": "electrolytes|serum electrolytes",
    "Renal chemistry": "creatinine|renal function|renal panel",
    "Liver and protein chemistry": "liver function tests|liver panel|liver enzymes",
    "Inflammation and infection markers": "esr|crp|inflammatory markers",
    "Urine studies": "urinalysis|ua",
    "Coagulation": "coags|coagulation profile|coagulation studies|pt inr|aptt",
    "Blood gases": "arterial blood gas|blood gas|abg",
    "Glucose and metabolic chemistry": "glucose|blood sugar",
    "Immunology and autoantibodies": "autoantibodies|ana|anca",
    "Flow cytometry and immunophenotyping": "flow cytometry|immunophenotyping",
    "Surgical pathology": "histopathology|surgical pathology|histologic examination",
    "Immunohistochemistry": "ihc|immunostains",
    "Radiography": "x ray|x rays|xray|chest x ray|cxr|radiograph|radiographs|chest radiograph",
    "Ultrasonography": "ultrasound|ultrasonography|sonography",
    "Doppler and vascular ultrasonography": "doppler|duplex ultrasound",
    "Echocardiography": "echo|tte|tee|echocardiogram|echocardiography",
    "Computed tomography": "ct|ct scan|computed tomography",
    "Magnetic resonance imaging": "mri|magnetic resonance",
    "CT angiography and venography": "cta|ct angiography|ct angiogram",
    "MR angiography and venography": "mra|mr angiography|mr angiogram",
    "Gastrointestinal endoscopy": "egd|upper endoscopy|colonoscopy|gastroscopy",
    "Airway endoscopy": "bronchoscopy|laryngoscopy",
    "Neurophysiology": "eeg|emg|nerve conduction studies",
    "Respiratory function": "spirometry|pulmonary function tests",
}
DIRECT = re.compile(r"\b(?:(?:i|we) (?:will|should|would|need to|plan to|must) (?:therefore |now )?|(?:action chosen|plan|next action)\s*:\s*|(?:next (?:action|step) is to)\s*)(?:order|obtain|request|get|perform|check|repeat|recheck)\s+|^(?:order|obtain|request|perform|repeat|recheck)\s+", re.I)
CONDITIONAL = re.compile(r"\b(?:if|unless|once|later|instead of|rather than|followed by|depending on|only after|subsequently|then)\b", re.I)
RATIONALE = re.compile(r"\s+(?:to (?:evaluate|assess|rule|look|exclude|confirm|characterize|identify|distinguish|determine|establish|guide|check|document)|because|given that|for (?:evidence|evaluation|assessment))\b", re.I)
DISQUALIFY = re.compile(r"\b(?:do not|will not|should not|not repeat|already (?:ordered|obtained|done)|awaiting|pending|would consider|could consider)\b", re.I)


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class Mapper:
    def __init__(self):
        self.old = Menu()
        pairs = list(load_catalog().pairs)
        self.actions = sorted(pairs) + [PE + x for x in PE_ORDER_NAMES]
        assert len(set(self.actions)) == len(self.actions) == 103
        self.pool = {p.casefold(): {p} for p in pairs}
        for old, targets in LEGACY.items():
            family = old.split("/")[0]
            allowed = {v if "/" in v else family + "/" + v for v in targets.split("|")}
            assert allowed <= set(pairs), allowed - set(pairs)
            self.pool[old.casefold()] = allowed
        self.terms = defaultdict(set)
        for pair in pairs:
            name = pair.split("/")[1]
            self.terms[pair].update([normalized(name), *TERMS.get(name, "").split("|"), *FAMILY_REQUESTS.get(pair, ())])
        for name in PE_ORDER_NAMES:
            self.terms[PE + name].update(self.old.aliases[EXAM + name] | {name})
        self.exact = defaultdict(set)
        for a, aliases in self.terms.items():
            for term in aliases - {""}:
                self.exact[term].add(a)
                if a.startswith(PE):
                    self.exact[term + " exam"].add(a)
                    self.exact[term + " examination"].add(a)
        for term, a in self.old.test_by_name.items():
            self.exact[term].add(a[len(TEST):].split(": ", 1)[0])
        self.matchers = {a: re.compile(r"\b(?:" + "|".join(sorted((re.escape(s) for s in v if s), key=len, reverse=True)) + r")\b")
                         for a, v in self.terms.items()}

    def reference(self, t, step):
        reasoning = t["think"]
        parts = [s.strip(" \t-") for s in re.split(r"[.!?;\n]+", reasoning[-1200:]) if s.strip()]
        direct, exact, scope = set(), False, ""
        verb = t["verb"]
        for clause in reversed(parts):
            m = DIRECT.search(clause)
            if not m or DISQUALIFY.search(clause[:m.end()]) or CONDITIONAL.search(clause[:m.start()]):
                continue
            scope = RATIONALE.split(clause[m.end():], maxsplit=1)[0]
            # A conditional tail or alternative does not establish a conjunctive target.
            if CONDITIONAL.search(scope) or re.search(r"\bor\b",scope,re.I):
                scope = ""
                break
            items = re.split(r"\s*(?:,|\band\b|\bplus\b|\+)\s*",scope,flags=re.I)
            exact = True
            for name in filter(None, items):
                name = re.sub(r"^(?:(?:a|an|the|urgent|stat|focused|repeat|baseline|bedside) )+", "", normalized(name))
                name = re.sub(r" (?:now|first|next|today)$", "", name)
                options = self.exact.get(name, set())
                if len(options) == 1:
                    a = next(iter(options))
                    # Bare body sites in a test directive typically describe the test's anatomy.
                    if a.startswith(PE) and verb != "physical_examination" and not any(w in name for w in ("exam","vital signs")):
                        exact = False
                        continue
                    direct.add(a)
                else:
                    exact = False
            break
        if verb not in ACQUIRE:
            if direct:
                return direct, exact, [], "explicit_plan"
            if verb == "consult_specialist" or (verb in {"defer_to_human","final_diagnosis"} and t.get("remaining",0)>0):
                return set(), True, [], "logged_handback"
            return None
        if scope:
            plan = scope
        else:
            # Avoid diagnoses, deferred orders, and alternatives in the explanatory tail.
            usable = [s for s in parts[-4:] if not DISQUALIFY.search(s) and not CONDITIONAL.search(s)]
            plan = " ".join(RATIONALE.split(s, maxsplit=1)[0] for s in usable if not re.search(r"\bor\b",s,re.I))
        # Resolve an explicitly enumerated panel earlier in the same reasoning when the
        # closing directive refers back to that panel (e.g. "labs including troponin").
        if re.search(r"\b(?:labs|laboratory|panels)\b", plan, re.I):
            for m in re.finditer(r"\b(?:obtain|order|request)\s+(?:baseline |routine )?(?:labs?|laboratory (?:tests|studies))\s+including\s+([^.;\n]{1,180})", reasoning, re.I):
                fragment = RATIONALE.split(m[1], maxsplit=1)[0]
                if not CONDITIONAL.search(fragment) and not re.search(r"\bor\b",fragment,re.I):
                    plan += " " + fragment
        plan = " " + normalized(plan) + " "
        named = defaultdict(set)
        if verb == "order_tests":
            for line in step["result"].splitlines():
                legacy, dash, details = line.partition(" — ")
                a = self.old.reported_test(details) if dash and legacy in t["payload"] else None
                if a and any(" "+w+" " in plan for w in self.old.aliases[a]):
                    named[legacy].add(a[len(TEST):].split(": ",1)[0])
        positive, unresolved = set(direct), []
        for legacy in t["payload"]:
            pool = ({PE + legacy} if verb == "physical_examination" else self.pool.get(legacy.casefold(), set()))
            mapped = {a for a in pool if a in self.matchers and self.matchers[a].search(plan)} | named[legacy]
            for broad, specific in (("Imaging/Computed tomography","Imaging/CT angiography and venography"),
                                    ("Imaging/Magnetic resonance imaging","Imaging/MR angiography and venography"),
                                    ("Imaging/Ultrasonography","Imaging/Doppler and vascular ultrasonography")):
                if specific in mapped and broad not in direct:
                    mapped.discard(broad)
            positive.update(mapped)
            if not (mapped or pool & direct):
                unresolved.append(legacy)
        if not positive:
            return None
        # A split legacy bucket with some mentioned components can still hide unspecified labs.
        vague = bool(re.search(r"\b(?:baseline lab(?:s|oratory)|routine labs|lab panels|clinical chemistry|basic labs|additional tests|other (?:labs|studies))\b", plan))
        ungrounded_procedure = ("biopsy" in plan and any(x.startswith("Pathology/") for x in positive)
                                and not any(x.startswith("Diagnostic procedures/") for x in positive))
        complete = (exact or (not unresolved and not vague)) and not ungrounded_procedure
        source = "explicit_plan" if exact else "plan_and_logged_order"
        return positive, complete, unresolved, source


def collect_episode(e, mapper):
    history = [e["opening"].get("answer","")]
    workup = []
    for t in e["turns"]:
        verb = t["verb"]
        if verb == "ask":
            history.extend([str(t.get("payload","")), (t.get("patient") or {}).get("answer","")])
            continue
        step = mapper.old.release(t) if verb in ACQUIRE else None
        if t["phase"] == "workup" and (t.get("think") or "").strip() and not t.get("fallback"):
            ref = mapper.reference(t, step)
            row = {"pmcid": e["meta"]["pmcid"], "turn": t["turn"], "reasoning": t["think"],
                   "history": "\n".join(history), "prior_workup": workup.copy()}
            if ref is not None:
                pos, complete, unresolved, source = ref
                row.update(target=sorted(pos), complete=complete, unresolved=unresolved, source=source)
            yield row, (verb, t.get("payload"))
        if step:
            workup.append({"turn": t["turn"], "orders": step["requested"], "result": step["result"]})
        elif t.get("observation") and verb in {"consult_specialist","search","deliver","continue_results"}:
            workup.append({"turn": t["turn"], "orders": [], "result": t["observation"]})


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    mapper = Mapper()
    write_json(OUT/"actions.json",mapper.actions)
    split = ICLR/"split"
    manifest = json.loads((split/"sft_v1/split_manifest.json").read_bytes())
    val = set(manifest["val_pmcids"])
    frozen = set((split/"test_pmcids.FROZEN.txt").read_text(encoding="utf-8-sig").split())
    test_keys = sorted(frozen - {DEV_CASE}, key=lambda p: digest("order-sets-frozen-v1|"+p))[:TEST_SIZE]
    test_path = ICLR/f"Eval/runs/baselines_v2bank/{TEST_DOCTOR}/pass0/clean/trajectories.jsonl"
    paths = [*sorted((split/"sft_v1/records").glob("kept_*.jsonl")), test_path]
    counters, supports, included, seen, preview = defaultdict(Counter), defaultdict(Counter), defaultdict(set), set(), []
    files = {g:(OUT/(g+".jsonl")).open("w", encoding="utf-8",newline="\n") for g in ("train","calibration","validation","test")}
    audit = []
    try:
        for path in paths:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    e = json.loads(line)
                    pmc = e["meta"]["pmcid"]
                    if path == test_path:
                        if pmc not in test_keys:
                            continue
                        group = "test"
                    else:
                        assert pmc not in frozen
                        group = "validation" if pmc in val else ("calibration" if int(digest(pmc)[:8],16)%10==0 else "train")
                    assert pmc not in seen
                    seen.add(pmc)
                    counters[group]["scanned_articles"] += 1
                    if e.get("corruption"):
                        continue
                    for row, (verb,payload) in collect_episode(e,mapper):
                        if group=="test" and (verb in ACQUIRE or verb=="consult_specialist" or
                                              (verb in {"defer_to_human","final_diagnosis"} and row.get("source")=="logged_handback")):
                            audit.append((digest("intent-audit-v1|"+pmc+"|"+str(row["turn"])),verb,row,payload))
                        if "target" not in row:
                            counters[group]["unresolved_or_ineligible_turns"] += 1
                            continue
                        files[group].write(json.dumps(row,ensure_ascii=False)+"\n")
                        included[group].add(pmc)
                        n = len(row["target"])
                        counters[group].update({"rows":1,"complete":int(row["complete"]),"partial":int(not row["complete"]),
                                                "empty":int(n==0),"multiple":int(n>1)})
                        supports[group].update(row["target"])
                        if group=="train" and (pmc,row["turn"]) in {("PMC5869801",11),("PMC5752819",10),("PMC5752819",15),("PMC5177716",11)}:
                            preview.append(row)
                        if group=="train" and not n and not any(not r["target"] for r in preview):
                            preview.append(row)
    finally:
        for v in files.values():
            v.close()
    assert set(test_keys) <= seen and all(not a & b for i,a in enumerate(included.values()) for b in list(included.values())[i+1:])
    for g, ids in included.items():
        counters[g].update(articles=len(ids),supported_actions=len(supports[g]))
    write_json(OUT/"splits.json",{"eligible_frozen":len(frozen),"development_exclusion":DEV_CASE,"test_doctor":TEST_DOCTOR,
        "sampled_test_articles":test_keys,"included_articles":{g:sorted(v) for g,v in included.items()}})
    write_json(OUT/"summary.json",{"by_split":dict(counters),"positive_support_by_action":dict(supports),
        "sha256":{g:hashlib.file_digest((OUT/(g+".jsonl")).open("rb"),"sha256").hexdigest() for g in files}})
    write_json(OUT/"preview.json",preview)
    example=next(r for r in preview if (r["pmcid"],r["turn"])==("PMC5177716",11))
    write_json(OUT/"example_state.json",{k:example[k] for k in ("history","prior_workup","reasoning")})
    # Blind to action, outcome, and training labels. Fixed strata ensure both tests and exams are read.
    count, audit_ids, examples, logged = Counter(), set(), [], []
    limits = {"order_tests":16, "physical_examination":8, "handback":4}
    for _, verb, row, payload in sorted(audit,key=lambda x:x[0]):
        kind = verb if verb in ACQUIRE else "handback"
        if row["pmcid"] in audit_ids or count[kind]>=limits[kind]:
            continue
        count[kind] += 1
        audit_ids.add(row["pmcid"])
        examples.append({k:row[k] for k in ("pmcid","turn","reasoning","history","prior_workup")})
        logged.append({"pmcid":row["pmcid"],"turn":row["turn"],"verb":verb,"payload":payload})
    write_json(OUT/"blind_cases.json",examples)
    write_json(OUT/"audit_logged_actions.json",logged)
    print(json.dumps(dict(counters)))


if __name__ == "__main__":
    build()
