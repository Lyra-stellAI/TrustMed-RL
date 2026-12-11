"""The simulator has two callable functions and 103 described argument choices."""
import csv
import json
from collections import defaultdict
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent.parent
PE = "Physical examination/"
REVIEWED = ROOT/"artifacts/hospital_order_catalog_v6_20261124/targeted_review_02_20261125/L1_L2_L3_names_only.csv"
PARAMS = {"order_tests":"categories", "physical_examination":"systems"}
DEFAULT_CAPS = {"order_tests":3,"physical_examination":4}
FUNCTION_TEXT = {
    "order_tests":"Request the diagnostic categories explicitly needed in the current plan. Each argument is an exact L1/L2 pair. Multiple complementary categories may be selected. In the hospital's staged interface this opens the named-test lists for the selected categories.",
    "physical_examination":"Request the bedside examination systems called for by the current plan. Include each distinct system once. Use this for physical findings such as chest auscultation or skin inspection."
}


def named_tests():
    groups=defaultdict(list)
    with REVIEWED.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            groups[r["L1"]+"/"+r["L2"]].append(r["L3"])
    return groups


def build_catalog(actions):
    tests=named_tests()
    with (HERE/"tool_descriptions.tsv").open(encoding="utf-8",newline="") as f:
        descriptions={r["action"]:r for r in csv.DictReader(f,delimiter="\t")}
    assert len(actions)==len(set(actions))==103 and set(actions)==set(descriptions)
    assert set(tests)=={a for a in actions if not a.startswith(PE)}
    result=[]
    for action in actions:
        pe=action.startswith(PE)
        row=descriptions[action]
        examples=[] if pe else list(dict.fromkeys(tests[action]))[:3]
        aliases=row["request_aliases"].split("|")
        description=row["description"]
        if examples:
            description+=" Catalog examples include "+", ".join(examples)+"."
        result.append({"action":action,"function":"physical_examination" if pe else "order_tests",
                       "argument":action[len(PE):] if pe else action,"description":description,
                       "examples":examples,"aliases":aliases})
    return result


def call_caps(max_items):
    caps=DEFAULT_CAPS if max_items is None else ({name:max_items for name in PARAMS} if isinstance(max_items,int) else max_items)
    if set(caps)!=set(PARAMS) or any(type(v) is not int or v<1 for v in caps.values()):
        raise ValueError("Each tool must have a positive integer capacity")
    return caps


def category_description(tool):
    if tool.get("references") and tool["function"] == "order_tests" and tool["examples"]:
        return tool["description"] + "\n    L3 tests: " + " | ".join(tool["examples"])
    return tool["description"]


def schemas(catalog,max_items=None):
    caps=call_caps(max_items)
    functions=[]
    for name,param in PARAMS.items():
        options=[{"const":t["argument"],"description":category_description(t)} for t in catalog if t["function"]==name]
        functions.append({"type":"function","function":{"name":name,"description":FUNCTION_TEXT[name],
            "parameters":{"type":"object","properties":{param:{"type":"array","minItems":1,"maxItems":caps[name],
                        "uniqueItems":True,"items":{"type":"string","oneOf":options}}},
                          "required":[param],"additionalProperties":False}}})
    return functions


def tool_calls(actions,catalog,max_items=None):
    """Create category-stage calls in selection order, respecting each call's capacity."""
    caps=call_caps(max_items)
    index={t["action"]:t for t in catalog}
    selected=defaultdict(list)
    for action in dict.fromkeys(actions):
        row=index[action]
        selected[row["function"]].append(row["argument"])
    return [{"name":name,"arguments":{PARAMS[name]:values[i:i+caps[name]]}}
            for name,values in selected.items() for i in range(0,len(values),caps[name])]


def simulator_action(call):
    name=call["name"]
    return "<action>"+name+": "+", ".join(call["arguments"][PARAMS[name]])+"</action>"


def simulator_response(reasoning,call):
    if not isinstance(reasoning,str) or not reasoning.strip():
        raise ValueError("The simulator requires a nonempty reasoning block")
    return "<reasoning>"+escape(reasoning,quote=False)+"</reasoning>\n"+simulator_action(call)


def tool_text(t,described=True):
    if not described:
        return t["action"]
    text = t["action"]+". "+t["description"]
    if t["aliases"]:
        text += " Common request terms include "+", ".join(t["aliases"])+"."
    return text
