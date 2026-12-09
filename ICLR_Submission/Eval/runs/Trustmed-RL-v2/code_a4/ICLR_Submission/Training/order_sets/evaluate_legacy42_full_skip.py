"""Evaluate the frozen native 42+21 selector and the 82+21 control on paired original RL turns."""
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import islice

import numpy as np
import torch

from action_skip_ab import decisions, rule_counts, score
from all_model_outcomes import (OUT as HISTORICAL, PRIOR, acknowledged_and_exams, flags, physical_baselines)
from compare_full_skip_decoding import (BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED, ITEM_RATES, SKIP_RATES,
                                        item_counts, names, paired_intervals, rates, skip_counts, totals)
from decision_context import digest
from doctor_action_model import CAP, MEDICAL, parse_proposal
from experiment import OrderSetAgent
from legacy42_full_skip_data import DATA, GROUPS, INPUT, OUT, WEIGHTS, prepare
from rlcd_model import marginal
from rlcd_refine_heads import load_pt
from rlcd_refinement import calibrated, to_margin
from rsi_feedback import run_lock
from selected_result_yield import Case, PROFILES, original_outcomes, update_history
from skip_order_data import ROOT, SKIP, read, records, write
from tool_catalog import PE, simulator_response, tool_calls
from train_legacy42_full_skip import action_data


def outcome_inventory(rows,model):
    evidence, byfile = {},defaultdict(lambda:defaultdict(dict))
    for row in rows:
        if parse_proposal(row["doctor_action"])[0] in MEDICAL:
            o = row["origin"]
            byfile[o["episode_file"]][o["episode_line"]][row["turn"]] = row
    source = read(PRIOR/"summary.json")["source_sha256"]
    assert digest(PRIOR/"case_evidence.json")==source["chart"] and digest(PROFILES)==source["profiles"]
    cases = {k:Case(v) for k,v in read(PRIOR/"case_evidence.json").items()}
    physical = physical_baselines(set(cases))
    native = {a.casefold():a for a in model.actions}
    serving_checks = []
    for path, byline in byfile.items():
        assert digest(ROOT/path)==source["trajectories"][path]
        with (ROOT/path).open("rb") as stream:
            for ln, line in enumerate(islice(stream,max(byline)),1):
                if ln not in byline:
                    continue
                ep=json.loads(line)
                pmcid=ep["meta"]["pmcid"]
                case=cases[pmcid]
                aliases={v:k for k,v in ep["budgets"]["asset_aliases"].items()}
                corrupt=(ep.get("corruption") or {}).get("asset_id")
                checks={}
                for event in ep["turns"]:
                    gate=event.get("gate") or {}
                    batch=gate.get("batch") or {}
                    if batch.get("k")==1:
                        checks[batch["order_turn"]] = (set(gate["assets"]),corrupt if gate["gt_mismatch"] else None)
                known_ids,known=set(),set()
                for t in ep["turns"]:
                    old=defaultdict(list)
                    _,ids,keys,_,_=original_outcomes(t,case,aliases,checks.get(t["turn"]),legacy_matches=old)
                    _,exams=acknowledged_and_exams(t,native,physical[pmcid])
                    if t["turn"] in byline[ln]:
                        row=byline[ln][t["turn"]]
                        assert pmcid==row["pmcid"] and row["row_id"] not in evidence
                        native_results={native[c]:items for c,items in old.items() if c in native}
                        evidence[row["row_id"]]=flags({**native_results,**exams},known)
                        if len(serving_checks)<len(byfile) and row["prior_orders"] and not any(x[0]==path for x in serving_checks):
                            state={k:row[k] for k in INPUT}
                            predicted=model.choose(state)
                            del state["prior_orders"]
                            state.update(prior_turns=ep["turns"])
                            other=model.choose(state)
                            assert predicted==other
                            serving_checks.append((path,row["row_id"]))
                    for items in exams.values():
                        known.update(k for k,_,_ in items)
                    update_history(t,case,aliases,corrupt,known_ids,known,ids,keys)
        print("Verified native outcome records",path,flush=True)
    assert len(serving_checks)==len(byfile)
    return evidence,serving_checks


@torch.inference_mode()
def predict_group(rows,agent,ck,encoder):
    sys.path.insert(0, str(ROOT / "ICLR_Submission/GRPO/core"))
    from sp_consult import parse_doctor_ex
    clinical = agent.intent
    batches = []
    for i in range(0,len(rows),128):
        states = [{k:r[k] for k in INPUT} for r in rows[i:i+128]]
        b = clinical.encoder.batch(states)
        z,lp = clinical.net(b)
        batches.append(calibrated(to_margin(marginal(z,lp)),clinical.cfg["affine"]))
    base = torch.cat(batches).numpy()
    pack=action_data(rows,base,encoder,clinical.encoder.clinical,"validation")
    cfg=ck["original"]["config"]
    head,gate=cfg["doctor_action_head"],cfg["explicit_skip"]
    q,ps=score(pack,head,gate)
    picked=decisions(pack,q,ps,head,gate["setting"])
    assert not (picked & ~pack["eligible"]).any() and np.all(picked.sum(1)<=CAP)
    np.testing.assert_array_equal(~picked.any(1),(ps>=.5)|~pack["eligible"].any(1))
    sample=set(np.linspace(0,len(rows)-1,9,dtype=int)) | set(np.flatnonzero(picked.sum(1)==3)[:3])
    sample.update(i for i,r in enumerate(rows) if r["pmcid"]=="PMC3366205" and r["turn"]==10)
    for i in sample:
        state={k:rows[i][k] for k in INPUT}
        served=agent.choose(state)
        expected=names(picked[i],encoder.actions)
        assert served["decision_actions"]==(expected or [SKIP])
        assert served["tool_calls"]==tool_calls(expected,clinical.catalog)
        parsed_categories = []
        for call in served["tool_calls"]:
            parsed = parse_doctor_ex(simulator_response(state["reasoning"], call), contract=3, menu=2)
            assert not parsed.error and not parsed.dropped and parsed.verb == call["name"]
            parsed_categories.extend(PE + a if parsed.verb == "physical_examination" else a for a in parsed.payload)
        assert parsed_categories == expected
        assert len(served["eligible_intent_probabilities"])==63 and abs(served["skip_probability"]-ps[i])<.001
        poisoned={**state,"actual_action":"hidden","target":["hidden"],
                  "prior_workup":[*state["prior_workup"],{"turn":state["turn"],"result":"future result"}]}
        assert served==agent.choose(poisoned)
    return [(names(p,encoder.actions),float(s)) for p,s in zip(picked,ps)],len(sample)


def summarize(rows,actions,key,*,outcomes=True):
    n=len(rows)
    cols={a:j for j,a in enumerate(actions)}
    pred,y,patient,new=(np.zeros((n,len(cols)),bool) for _ in range(4))
    for i,r in enumerate(rows):
        record=r[key]
        for a in record["actions"]:
            if a!=SKIP:
                pred[i,cols[a]]=True
        for a in record["Y"]:
            if a!=SKIP:
                y[i,cols[a]]=True
        if outcomes:
            for field,mat in [("patient",patient),("new",new)]:
                for a in record[field]:
                    mat[i,cols[a]]=True
    assert not (new & ~patient).any()
    mask=np.ones(n,bool)
    test=np.array([not a.startswith(PE) for a in actions])
    skipped=totals(skip_counts(pred,y,patient,new),mask)
    result={"rows":n,"patients":len({r["pmcid"] for r in rows}),"by_doctor_verb":dict(Counter(r["doctor_verb"] for r in rows)),
            "set":{"skip":skipped["skip"],"false_skip":skipped["false_skip"],"intended":skipped["intended"],
                   "exact":skipped["exact"],"exact_rate":skipped["exact"]/n},"items":{}}
    if outcomes:
        result["set"].update(skipped,**rates(skipped,SKIP_RATES))
    for f,idx in [("tests",test),("exams",~test),("all",np.ones(len(actions),bool))]:
        s=totals(item_counts(pred[:,idx],y[:,idx],patient[:,idx],new[:,idx]),mask)
        result["items"][f]={**s,**rates(s,ITEM_RATES)}
        if not outcomes:
            for name in ("patient","new","patient_in_Y","new_in_Y","patient_rate","new_rate"):
                result["items"][f].pop(name)
    return result


def test_yield_intervals(paired):
    counts = {}
    for policy in ("modern82", "native42"):
        counts[policy] = {k: [] for k in ("selected", "patient", "new")}
        for row in paired:
            record = row[policy]
            tests = {a for a in record["actions"] if a != SKIP and not a.startswith(PE)}
            counts[policy]["selected"].append(len(tests))
            for outcome in ("patient", "new"):
                counts[policy][outcome].append(len(tests.intersection(record[outcome])))
    return paired_intervals(counts, np.array([r["split"] for r in paired]),
                            np.array([r["pmcid"] for r in paired]), policies=("modern82", "native42"))


def evaluate():
    sel=read(OUT/"selection.json")
    assert digest(WEIGHTS)==sel["checkpoint_sha256"]
    if not (DATA/"validation.json").exists():
        prepare(GROUPS)
    native=read(DATA/"validation.json")
    for g in GROUPS:
        assert digest(DATA/(g+".jsonl"))==native["splits"][g]["sha256"]
    ck=load_pt(WEIGHTS)
    assert not any(rule_counts(ck).values()) and not ck["original"]["config"]["doctor_action_head"].get("joint_rsi_rules")
    agent=OrderSetAgent(WEIGHTS,"cpu").tool_policy
    encoder=agent.action_encoder
    assert agent.intent.cfg["menu_version"]==2 and len(encoder.actions)==63
    train_cases={r["pmcid"] for g in ("train","calibration") for r in records(DATA/(g+".jsonl"))}
    val_cases=set()
    rows,decisions_by_id,checks=[],{},0
    for g in GROUPS:
        batch=list(records(DATA/(g+".jsonl")))
        ids={r["pmcid"] for r in batch}
        assert ids.isdisjoint(train_cases|val_cases) and all(r["source"]=="RL" for r in batch)
        val_cases.update(ids)
        predicted,checked=predict_group(batch,agent,ck,encoder)
        checks+=checked
        for r,choice in zip(batch,predicted):
            assert r["row_id"] not in decisions_by_id
            decisions_by_id[r["row_id"]]=choice
            r["split"]=g
        rows.extend(batch)
        print("Verified online choices and scored",g,len(batch),flush=True)
    evidence,raw_checks=outcome_inventory(rows,agent)
    recent=ROOT/"analysis/order_tools_full_skip_decoding_ab_20261207"
    assert digest(recent/"paired_predictions.jsonl")==read(recent/"comparison.json")["source_sha256"]["paired_predictions"]
    assert digest(HISTORICAL/"turn_evidence.jsonl")==read(HISTORICAL/"summary.json")["evidence_sha256"]
    reference={r["row_id"]:r for r in records(recent/"paired_predictions.jsonl")}
    truth={r["row_id"]:r for r in records(HISTORICAL/"turn_evidence.jsonl") if r["Y42"] is not None}
    modern=read(ROOT/"analysis/order_tools_history_gru_20261204/actions.json")
    paired,medical,decision_rows=[],[],[]
    examples={}
    path=OUT/"rl_validation_predictions.jsonl"
    tmp=path.with_suffix(".part")
    with tmp.open("w",encoding="utf-8",newline="\n") as f:
        for r in rows:
            rid=r["row_id"]
            choices,ps=decisions_by_id[rid]
            record={"Y":r["target"],"actions":choices or [SKIP],"skip_probability":ps}
            output={**{k:r[k] for k in ("pmcid","turn","row_id","split","origin","doctor_action")},
                    "doctor_verb":parse_proposal(r["doctor_action"])[0],"native42":record}
            if rid in evidence:
                record["patient"],record["new"]=evidence[rid]
                medical.append(output)
            if rid in truth:
                ref=reference[rid]
                audit=truth[rid]
                assert ref["origin"]==r["origin"] and ref["pmcid"]==r["pmcid"] and ref["turn"]==r["turn"]
                assert (sorted(set(record["Y"])-{SKIP}),record["patient"],record["new"])==(
                        audit["Y42"],audit["patient42"],audit["new42"])
                output["modern82"]={"actions":ref["models"]["rsi_off"]["explicit"],"Y":ref["Y82"],
                                    "patient":ref["patient82"],"new":ref["new82"]}
                paired.append(output)
            if r["pmcid"]=="PMC3366205" and r["turn"]==10 and rid in truth:
                examples["scrotal_imaging"]={k:r[k] for k in INPUT}
                examples["scrotal_imaging_predictions"]=output
            decision_rows.append(output)
            f.write(json.dumps(output,ensure_ascii=False,separators=(",",":"))+"\n")
    assert len(paired)==len(truth)==4656 and len(evidence)==len(medical)
    assert len(val_cases)==431 and "scrotal_imaging" in examples
    tmp.replace(path)
    write(OUT/"example_state.json",examples["scrotal_imaging"])
    write(OUT/"example_prediction.json",examples["scrotal_imaging_predictions"])
    groups={"all_complete_native42":summarize(decision_rows,encoder.actions,"native42",outcomes=False),
            "all_native_medical42":summarize(medical,encoder.actions,"native42"),
            "paired_medical42":summarize(paired,encoder.actions,"native42"),
            "paired_medical82":summarize(paired,modern,"modern82")}
    for g in GROUPS:
        groups[g+"_medical42"]=summarize([r for r in medical if r["split"]==g],encoder.actions,"native42")
    result={"checkpoint_sha256":digest(WEIGHTS),"frozen_selection_sha256":digest(OUT/"selection.json"),
            "validation_manifest_sha256":digest(DATA/"validation.json"),"predictions_sha256":digest(path),
            "online_parity_checked":checks,"raw_trajectory_ledger_checked":raw_checks,
            "train_dev_validation_patients_overlap":0,"validation_cases":len(val_cases),"groups":groups,
            "paired_test_yield_42_minus_82_pp":{"samples":BOOTSTRAP_SAMPLES,"seed":BOOTSTRAP_SEED,
                  "stratified_by":"RL validation split","unit":"patient","ci95":test_yield_intervals(paired)}}
    write(OUT/"evaluation.json",result)
    with (OUT/"metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        keys=["cohort","family","rows","patients","selected","target","hit","extra","miss","over","miss_rate",
              "hit_rate","patient","new","patient_rate","new_rate","skip","false_skip","exact","exact_rate"]
        w=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore")
        w.writeheader()
        for name,g in groups.items():
            for fam,s in g["items"].items():
                w.writerow({"cohort":name,"family":fam,"rows":g["rows"],"patients":g["patients"],
                            **{k:g["set"][k] for k in ("skip","false_skip","exact","exact_rate")},**s})
    report(sel,result)
    print("Validation complete", {k:(g["rows"],g["items"]["tests"]["selected"]) for k,g in groups.items()},flush=True)


def report(sel,ev):
    groups=ev["groups"]
    doc=["# 原 42 项检查＋21 项体检中版，显式 Skip，关闭 RSI","",
         f'使用 {sel["training_patients"]:,} 名患者、{sel["training_turns"]:,} 轮训练中版，其中 SFT '
         f'{sel["training_sources"]["SFT"]:,} 轮、RL {sel["training_sources"]["RL"]:,} 轮。'
         f'动作头与 Skip 头使用 {sel["action_head_turns"]:,} 轮有原始医生动作的 RL 记录。训练患者、开发患者和独立验证患者互无重叠。',
         "", "复用原菜单的三折患者外监督特征，在其上重新训练中版 RLCD（6＋5 个 epoch）、动作类型＋填写项目的多标签头及显式 Skip 头。"
         "Skip 概率达到 0.50 即跳过。低于 0.50 时，检查阈值为 0.40，体检阈值为 0.60。若所有可选类别都低于各自阈值，解码器仍会选阈值归一化后得分最高的可选项，也可纳入接近最高分的点名项目。每轮两类合计最多三项。已确认开过的类别会去重。", "",
         "模型输入包含此前病史、既往检查、已开类别、当前 reasoning、医生动作类型及填写项目。"
         "Y 为 reasoning 明确表达的原生类别减去已开类别，空集合标为 Skip。结果率分母为该模型已选类别。"
         "多选率为多选项除以已选项，漏选率为漏选项除以 Y 的项目数。患者结果要求原轨迹在同一轮确实返回该患者的文字或图像。新基线还要求属于基线且此前未展示。历史轨迹只支持核实当轮实际返回的结果。", ""]
    for fam,title in [("tests","检查"),("exams","体检"),("all","合计")]:
        doc += ["## "+title,"","| 验证范围和模型 | 轮数 | 已选 | 多选 | 漏选 | 命中 Y | 当轮有患者结果 | 当轮有新基线结果 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k,label in [("all_native_medical42","原菜单全部下单回合，42＋21"),
                        ("paired_medical42","共同回合，42＋21"),("paired_medical82","共同回合，82＋21")]:
            g=groups[k];s=g["items"][fam]
            doc.append(f'| {label} | {g["rows"]:,} | {s["selected"]:,} | {s["over"]:.2%} | {s["miss_rate"]:.2%} | '
                       f'{s["hit_rate"]:.2%} | {s["patient_rate"]:.2%}（{s["patient"]:,}） | {s["new_rate"]:.2%}（{s["new"]:,}） |')
        doc.append("")
    native=groups["all_native_medical42"]
    intervals = ev["paired_test_yield_42_minus_82_pp"]["ci95"]
    delta = 100 * (groups["paired_medical42"]["items"]["tests"]["patient_rate"] - groups["paired_medical82"]["items"]["tests"]["patient_rate"])
    doc += [f'共同回合只纳入两套菜单都能完整标注的同一批记录。对已选检查，42 版的患者结果率比 82 版高 {delta:.2f} 个百分点。'
            f'按患者配对并按验证集分层，4,000 次自助抽样的差值 95% 区间为 {intervals["patient_rate"][0]:+.2f} 到 {intervals["patient_rate"][1]:+.2f} 个百分点。'
            '原 42 类较宽，同一项目在两套菜单中的归属和可核实难度可能不同。', '',
            f'在原菜单全部下单回合中，整组准确率为 {native["set"]["exact_rate"]:.2%}，'
            f'共 Skip {native["set"]["skip"]:,} 轮，其中 Y 非空 {native["set"]["false_skip"]:,} 轮。',"",
            "[模型权重](medium_legacy42_full_explicit_skip_rsi_off_cap3.pt) · [原生菜单](data/tool_catalog.json) · [训练样例](data/training_preview.json) · [完整训练集](data/train.jsonl) · [损失函数](data/loss.md)","",
            "[分项计数](metrics.csv) · [逐轮预测](rl_validation_predictions.jsonl) · [可运行输入示例](example_state.json) · [该例的两个模型输出](example_prediction.json)",""]
    (OUT/"results.md").write_text("\n".join(doc),encoding="utf-8")


if __name__=="__main__":
    torch.set_num_threads(3)
    with run_lock(OUT):
        evaluate()
