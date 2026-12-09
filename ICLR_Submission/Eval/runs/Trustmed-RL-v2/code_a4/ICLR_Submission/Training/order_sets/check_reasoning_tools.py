"""Check that supervision and tool inference depend only on reasoning, and validate native actions."""
import hashlib
import json
import sys
from pathlib import Path

from make_reasoning_targets import OUT, dump
from reasoning_data import public_turns
from reasoning_labels import PlanLabels
from reasoning_text import CALL, SERIALIZED, TAG
from tool_catalog import DEFAULT_CAPS, PARAMS, PE, ROOT, named_tests, schemas, simulator_response, tool_calls


def run(checkpoint=None):
    catalog=json.loads((OUT/"tool_catalog.json").read_bytes())
    schema=json.loads((OUT/"function_tools.json").read_bytes())
    assert schemas(catalog)==schema
    actions={t["action"] for t in catalog}
    label=PlanLabels(catalog,named_tests())
    examples=json.loads((OUT/"training_preview.json").read_bytes())
    r=examples["neonate"]
    origin=r["origin"]
    with (ROOT/origin["episode_file"]).open(encoding="utf-8") as f:
        source=json.loads(next(line for i,line in enumerate(f,1) if i==origin["episode_line"]))
    assert source["meta"]["pmcid"]==r["pmcid"]
    # Change every trajectory field except phase, turn ID and verbatim reasoning.
    altered={"turns":[{**{k:"Laboratory/Microbiology" for k in t},
                       **{k:t[k] for k in ("turn","phase","think") if k in t}} for t in source["turns"]]}
    stripped={"turns":[{k:t[k] for k in ("turn","phase","think") if k in t} for t in source["turns"]]}
    def reasoning(episode): return dict(public_turns(episode))[r["turn"]]
    assert reasoning(source)==reasoning(altered)==reasoning(stripped)==r["reasoning"]
    assert label(reasoning(source))==label(reasoning(altered))==label(reasoning(stripped))
    assert label(r["reasoning"])["target"]==r["target"]==sorted(["Laboratory/Hematology","Laboratory/Bacteriology","Laboratory/Urine studies","Imaging/Radiography"])
    assert label("I will obtain CBC now; if needed later, order MRI.")["target"]==["Laboratory/Hematology"]
    assert label("I will obtain CBC and request CT if needed.")["target"]==["Laboratory/Hematology"]
    assert label("First I will obtain a CBC. I will also obtain a chest X-ray.")["target"]==["Imaging/Radiography","Laboratory/Hematology"]
    assert label("I will examine the skin and order a chest X-ray.")["target"]==["Imaging/Radiography",PE+"skin"]
    assert label("I will obtain CBC and order a mystery test.")["complete"] is False
    assert label("We should consult radiology to review the existing MRI.")["target"]==[]
    assert label("Possible diagnoses include a fracture or sprain.") is None
    clean_example="I will obtain a CBC and a chest radiograph."
    embedded=[clean_example+x for x in (" <action>order_tests: Laboratory/Microbiology</action>",
                ' {"name":"order_tests","arguments":{"categories":["Laboratory/Microbiology"]}}',
                " <tool_call>physical_examination: general</tool_call>")]
    assert all(label.text(x)==clean_example and label(x)==label(clean_example) for x in embedded)
    qualified=["I will obtain a CBC ("+a+")." for a in ("Laboratory/Microbiology","Imaging/Other Imaging Modality","Laboratory/Hematology")]
    assert len({label.text(s) for s in qualified})==1
    assert all(label(s)["target"]==["Laboratory/Hematology"] for s in qualified)
    sys.path.insert(0,str(ROOT/"ICLR_Submission/Eval/code"))
    import staged_consult as st
    st.install(order_level="hospital")
    try:
        native={t["argument"] for t in catalog if t["function"]=="order_tests"}
        assert native==set(st.S.test_pairs(2))
        assert DEFAULT_CAPS["order_tests"]==st.order_caps()[0]
        assert DEFAULT_CAPS["physical_examination"]==st.S.Config.__dataclass_fields__["max_items_per_action"].default
        rendered=0
        for call in tool_calls([t["action"] for t in catalog],catalog):
            pa=st.S.parse_doctor_ex(simulator_response("Review the current plan.",call),3,2)
            want=call["arguments"][PARAMS[call["name"]]]
            assert len(want)<=DEFAULT_CAPS[call["name"]] and pa.error is None and not pa.dropped
            assert pa.verb==call["name"] and pa.payload==want,(pa,want)
            if pa.verb=="order_tests":
                listing=st.render_listing(st._catalog(),pa.payload)
                assert all(a in listing and st._catalog().tests(a) for a in want)
            rendered+=len(want)
        assert rendered==len(catalog)==103
    finally:
        st.uninstall()
    allowed={"row_id","pmcid","turn","origin","reasoning","target","complete","evidence","decision_quote","tool_calls"}
    seen_text=set();seen_cases=set();rows=0;splits={}
    for group in ("train","calibration","rl_validation","rl_validation_extended"):
        cases=set();n=0
        with (OUT/(group+".jsonl")).open(encoding="utf-8") as f:
            for line in f:
                row=json.loads(line)
                assert set(row)==allowed and set(row["target"])<=actions
                txt=row["reasoning"]
                assert label.text(txt)==txt and not (CALL.search(txt) or TAG.search(txt) or SERIALIZED.search(txt) or label.text.qualified.search(txt))
                exp=tool_calls(row["target"],catalog)
                assert row["tool_calls"]==exp and all(row["reasoning"][e["start"]:e["end"]]==e["quote"] for e in row["evidence"])
                assert {e["action"] for e in row["evidence"]}==set(row["target"])
                key=hashlib.sha256(row["reasoning"].encode()).digest()
                assert key not in seen_text
                seen_text.add(key); cases.add(row["pmcid"]); n+=1
        assert not (cases&seen_cases)
        seen_cases.update(cases); rows+=n
        splits[group]={"rows":n,"cases":len(cases)}
    report={"splits":splits,"rows_checked":rows,"menu_choices_native_round_trip":rendered,
            "training_and_validation_case_overlap":0,"duplicate_reasonings":0,"input_fields":["reasoning"],
            "remaining_serialized_actions_or_qualified_menu_literals":0,
            "neonate":{"source":origin,"row_id":r["row_id"],"target":r["target"],
                       "target_identical_after_removing_or_replacing_all_other_fields":True}}
    if checkpoint:
        import copy
        import torch
        from experiment import OrderSetAgent
        torch.set_num_threads(4)
        agent=OrderSetAgent(checkpoint,"cpu")
        result=agent.choose(r["reasoning"])
        assert result==agent.choose({"reasoning":r["reasoning"]})
        fake={"reasoning":r["reasoning"],"actual_action":"order_tests: Imaging/CT","history":"example history",
              "prior_workup":[{"result":"example result","orders":["Laboratory/Microbiology"]}],"complete":False,"target":[PE+"other"]}
        assert agent.choose(fake)==result
        assert all(agent.choose(original)==agent.choose(clean_example) for original in embedded)
        assert all(agent.choose(s)==agent.choose(qualified[0]) for s in qualified)
        assert agent.choose("<action>order_tests: Laboratory/Microbiology</action>")["tool_calls"]==[]
        policy=agent.tool_policy
        p=policy.probabilities(r["reasoning"])
        assert torch.allclose(policy.probabilities(r["reasoning"],catalog[::-1]).flip([0]),p,atol=5e-6)
        changed=copy.deepcopy(catalog)
        names={t["action"]:i for i,t in enumerate(catalog)}
        b,u=names["Laboratory/Bacteriology"],names["Laboratory/Urine studies"]
        changed[b]["description"],changed[u]["description"]=changed[u]["description"],changed[b]["description"]
        p2=policy.probabilities(r["reasoning"],changed)
        delta=float((p2-p).abs().max())
        assert delta>1e-6
        report["inference"]={"checkpoint":checkpoint.name,"actual_calls":result["tool_calls"],
                             "same_after_dropping_or_replacing_other_fields":True,"candidate_order_equivariant":True,
                             "same_after_appending_embedded_calls":True,"markup_only_returns_empty":True,
                             "same_after_swapping_menu_literals_inside_reasoning":True,
                             "max_probability_change_when_swapping_only_two_descriptions":delta}
    dump(OUT/"verification.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]) if len(sys.argv)>1 else None)
