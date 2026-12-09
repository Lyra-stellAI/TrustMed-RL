"""Create set-valued order targets after projecting each trajectory to reasoning only."""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

from reasoning_labels import PlanLabels
from tool_catalog import PE, ROOT, build_catalog, named_tests, schemas, tool_calls

OUT=ROOT/"analysis/order_tools_reasoning_20261203"
PRIORITY=("rl_validation","rl_validation_extended","calibration","train")


def dump(path, data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def make():
    sys.path.insert(0,str(ROOT/"ICLR_Submission/Eval/code"))
    from sp_consult import PE_ORDER_NAMES
    actions=[*sorted(named_tests()),*(PE+system for system in PE_ORDER_NAMES)]
    catalog=build_catalog(actions)
    dump(OUT/"actions.json",actions)
    dump(OUT/"tool_catalog.json",catalog)
    dump(OUT/"function_tools.json",schemas(catalog))
    label=PlanLabels(catalog,named_tests())
    seen={}
    summary={}
    preview={}
    for split in PRIORITY:
        counts=Counter()
        support=Counter()
        cases=set()
        with (OUT/"reasonings"/(split+".jsonl")).open(encoding="utf-8") as src, (OUT/(split+".jsonl")).open("w",encoding="utf-8") as dst:
            for line in src:
                row=json.loads(line)
                raw=row["reasoning"]
                txt=label.text(raw)
                counts["reasonings_with_machine_syntax_removed"]+=txt!=raw
                row["reasoning"]=txt
                counts["raw"]+=1
                key=digest(txt)
                if key in seen:
                    counts["duplicate_with_"+seen[key]]+=1
                    continue
                seen[key]=split
                ref=label(txt)
                if ref is None:
                    counts["unresolved"]+=1
                    continue
                row.update(ref)
                row["tool_calls"]=tool_calls(ref["target"],catalog)
                dst.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
                counts["rows"]+=1
                counts["retained_after_removing_machine_syntax"]+=txt!=raw
                counts[row["origin"]["source"]]+=1
                counts["complete" if ref["complete"] else "partial"]+=1
                counts["multi"]+=len(ref["target"])>1
                counts["empty"]+=not ref["target"]
                support.update(ref["target"])
                cases.add(row["pmcid"])
                if split=="train":
                    if row["row_id"]=="sft-PMC5177716-11": preview["neonate"]=row
                    if row["origin"]["source"]=="RL":
                        key=("empty" if not ref["target"] else "mixed" if len({c["name"] for c in row["tool_calls"]})==2 else "multi_test" if len(ref["target"])>=2 and all(not a.startswith("Physical examination/") for a in ref["target"]) else "exam" if ref["target"][0].startswith("Physical examination/") else None)
                        clear=not re.search(r"\b(?:if|possibly|unspecified|indicated|alternatively|or)\b|exam(?:ination)?/",ref["decision_quote"],re.I)
                        if key and key not in preview and ref["complete"] and clear: preview[key]=row
        summary[split]={"counts":dict(counts),"matched_patients":len(cases),"per_category_positive_rows":dict(support)}
        print(split,dict(counts),"cases",len(cases),flush=True)
    dump(OUT/"training_preview.json",preview)
    dump(OUT/"dataset_summary.json",summary)
    files={s:s+".jsonl" for s in reversed(PRIORITY)}
    if (OUT/"reasoning_review.jsonl").is_file(): files["reasoning_review"]="reasoning_review.jsonl"
    dump(OUT/"experiment_splits.json",{"files":files,"case_input":["reasoning"],"catalog":"tool_catalog.json"})


if __name__=="__main__":
    make()
