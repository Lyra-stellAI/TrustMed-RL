"""Paired implicit vs explicit Skip replay of the two frozen full-proposal medium selectors."""
import csv
import json
from collections import defaultdict

import numpy as np
import torch

from action_skip_ab import SETTING, artifact, decisions, load_split, score
from action_skip_ab_data import OUT as MODEL_DIR
from all_model_outcomes import GROUPS, OUT as YIELD_DIR
from decision_context import digest
from doctor_action_model import CAP, MEDICAL, ActionFeatures, limit_orders
from rlcd_refine_heads import load_pt
from skip_order_data import ROOT, SKIP, read, records, write


OUT = ROOT/"analysis/order_tools_full_skip_decoding_ab_20261207"
MODELS = ("rsi_off", "joint_rsi")
POLICIES = ("implicit", "explicit")
FAMILIES = ("tests", "exams", "all")
BOOTSTRAP_SEED = 71211
BOOTSTRAP_SAMPLES = 4000


def implicit_orders(q, eligible, cuts):
    return limit_orders((q >= cuts) & eligible, q, CAP)


def names(mask, catalog):
    return [catalog[j] for j in np.flatnonzero(mask)]


def item_counts(selected, y, patient, new):
    """All contributions remain per turn until the cohort or patient is chosen."""
    return {"selected": selected.sum(1), "target": y.sum(1), "hit": (selected & y).sum(1),
            "extra": (selected & ~y).sum(1), "miss": (y & ~selected).sum(1),
            "patient": (selected & patient).sum(1), "new": (selected & new).sum(1),
            "patient_in_Y": (selected & patient & y).sum(1), "new_in_Y": (selected & new & y).sum(1)}


def skip_counts(selected, y, patient, new):
    skipped = ~selected.any(1)
    intended = y.any(1)
    return {"turns":np.ones(len(y), dtype=int), "skip":skipped, "intended":intended,
            "true_skip":skipped & ~intended, "false_skip":skipped & intended,
            "exact":(selected == y).all(1),
            **supported_skips(skipped, y, patient, new)}


def supported_skips(skipped, y, patient, new):
    out = {}
    for kind, evidence in (("patient",patient),("new",new)):
        intended_result = y & evidence
        out[kind+"_Y_turns"] = intended_result.any(1)
        out[kind+"_Y_items"] = intended_result.sum(1)
        out["skip_"+kind+"_Y_turns"] = skipped & intended_result.any(1)
        out["skip_"+kind+"_Y_items"] = skipped * intended_result.sum(1)
    return out


def totals(counts, mask):
    return {k:int(v[mask].sum()) for k,v in counts.items()}


ITEM_RATES = {"over":("extra","selected"), "miss_rate":("miss","target"), "hit_rate":("hit","selected"),
              "patient_rate":("patient","selected"), "new_rate":("new","selected")}
SKIP_RATES = {"skip_rate":("skip","turns"), "false_skip_rate":("false_skip","intended"),
              "false_fraction_of_skips":("false_skip","skip"), "exact_rate":("exact","turns"),
              "skip_on_supported_new_rate":("skip_new_Y_turns","new_Y_turns")}


def rates(count, pairs):
    return {k:(count[a]/count[b] if count[b] else None) for k,(a,b) in pairs.items()}


def transitions(a, b, y, patient, new, tests, cohort):
    a_order, b_order = a.any(1), b.any(1)
    both = a_order & b_order & cohort
    np.testing.assert_array_equal(a[both],b[both])
    d = {"both_order_same_set":int(both.sum()), "both_skip":int((~a_order & ~b_order & cohort).sum())}
    for key,mask,p in [("opened_by_explicit",~a_order & b_order,b),("vetoed_by_explicit",a_order & ~b_order,a)]:
        rows = cohort & mask
        x = {"turns":int(rows.sum()), "empty_Y":int((rows & ~y.any(1)).sum()),
             "any_Y_hit":int((rows & (p & y).any(1)).sum())}
        for family,col in (("tests",tests),("exams",~tests),("all",np.ones(len(tests),bool))):
            x[family] = totals(item_counts(p[:,col],y[:,col],patient[:,col],new[:,col]),rows)
        d[key] = x
    assert sum([d["both_order_same_set"],d["both_skip"],d["opened_by_explicit"]["turns"],
                d["vetoed_by_explicit"]["turns"]]) == int(cohort.sum())
    return d


def paired_intervals(values, cohorts, patients, *, policies=POLICIES):
    """Resample patients together across policies and related turns, within the two source splits."""
    keys = tuple(values[policies[0]])
    data = np.stack([np.column_stack([values[p][k] for k in keys]) for p in policies],axis=1)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resampled = np.zeros((BOOTSTRAP_SAMPLES,2,len(keys)),dtype=np.int64)
    for split in GROUPS:
        subset = cohorts == split
        ids,ix = np.unique(patients[subset],return_inverse=True)
        sums = np.zeros((len(ids),2,len(keys)),dtype=np.int64)
        np.add.at(sums,ix,data[subset])
        for offset in range(0,BOOTSTRAP_SAMPLES,200):
            draws = rng.integers(len(ids),size=(min(200,BOOTSTRAP_SAMPLES-offset),len(ids)))
            resampled[offset:offset+len(draws)] += sums[draws].sum(1)
    out = {}
    for label,(numer,denom) in {**ITEM_RATES, **SKIP_RATES}.items():
        if numer not in keys or denom not in keys:
            continue
        denominator = resampled[:,:,keys.index(denom)]
        assert (denominator>0).all()
        proportion = resampled[:,:,keys.index(numer)] / denominator
        out[label] = np.quantile(100*(proportion[:,1]-proportion[:,0]),[.025,.975]).tolist()
    return out


def load_models():
    selection = read(MODEL_DIR/"selection.json")
    joint = read(MODEL_DIR/"joint_selection.json")
    assert digest(MODEL_DIR/"selection.json")==joint["base_selection_sha256"]
    paths = {k:artifact(k,"full") for k in MODELS}
    assert digest(paths["rsi_off"])==selection["arms"]["rsi_off"]["checkpoint_sha256"]==joint["parent_sha256"]
    assert digest(paths["joint_rsi"])==joint["model_sha256"]
    models = {k:load_pt(v) for k,v in paths.items()}
    cross = models["rsi_off"]["original"]["config"]["doctor_action_head"]["legacy_crosswalk"]
    encoder = ActionFeatures(models["rsi_off"]["clinical_catalog"],cross)
    assert encoder.tests.sum()==82 and (~encoder.tests).sum()==21 and CAP==3
    for model in models.values():
        cfg = model["original"]["config"]
        head,gate = cfg["doctor_action_head"],cfg["explicit_skip"]
        assert cfg["size"]=="medium" and cfg["actions"]==encoder.actions
        assert head["mode"]=="full" and (head["test_cut"],head["exam_cut"],head["cap"])==(.4,.6,CAP)
        assert gate["uses_doctor_action"] and gate["setting"]==SETTING
    return models, encoder, {k:digest(v) for k,v in paths.items()}


def replay():
    models, encoder, hashes = load_models()
    predictions = MODEL_DIR/"validation_predictions.jsonl"
    evidence_file = YIELD_DIR/"turn_evidence.jsonl"
    archived = read(MODEL_DIR/"comparison.json")
    assert digest(predictions)==archived["predictions_sha256"]
    assert digest(evidence_file)==read(YIELD_DIR/"summary.json")["evidence_sha256"]
    prior = {r["row_id"]:r for r in records(predictions)}
    evidence = {r["row_id"]:r for r in records(evidence_file)}
    assert len(prior)==8068 and len(evidence)==4822
    actions,tests = encoder.actions, encoder.tests
    columns = {a:j for j,a in enumerate(actions)}
    values, selections, checked_ids = defaultdict(list), defaultdict(list), set()
    OUT.mkdir(parents=True,exist_ok=True)
    dest = OUT/"paired_predictions.jsonl"
    temp = dest.with_suffix(".part")
    with temp.open("w",encoding="utf-8",newline="\n") as stream:
        for group in GROUPS:
            s = load_split(group,"rsi_off",models["rsi_off"],encoder,"full")
            proposals = np.isin(s["verbs"],MEDICAL)
            pos = np.flatnonzero(proposals)
            medical_ids = [s["rows"][i]["row_id"] for i in pos]
            ground = [evidence[rid] for rid in medical_ids]
            assert all(r["doctor_action"]==s["verbs"][i] and r["pmcid"]==s["patients"][i] and r["split"]==group
                       and r["origin"]==s["rows"][i]["origin"] for i,r in zip(pos,ground))
            y = s["y"][pos]
            patient, new = np.zeros_like(y), np.zeros_like(y)
            for n,r in enumerate(ground):
                assert set(names(y[n],actions))==set(r["Y82"])
                patient[n,[columns[a] for a in r["patient82"]]] = True
                new[n,[columns[a] for a in r["new82"]]] = True
            assert not (new & ~patient).any()
            values["patients"].append(s["patients"][pos])
            values["split"].append(np.full(len(pos),group))
            values["verbs"].append(s["verbs"][pos])
            for k,x in (("y",y),("patient",patient),("new",new)):
                values[k].append(x)
            logs = [{**{k:r[k] for k in ("row_id","pmcid","turn","origin","split","Y82","patient82","new82")},
                     "doctor_action":s["rows"][i]["doctor_action"],"models":{}} for i,r in zip(pos,ground)]
            group_ids = [r["row_id"] for r in s["rows"]]
            assert checked_ids.isdisjoint(group_ids)
            checked_ids.update(group_ids)
            for arm, model in models.items():
                cfg = model["original"]["config"]
                head,gate = cfg["doctor_action_head"],cfg["explicit_skip"]
                q,ps = score(s,head,gate)
                cuts = np.where(tests,head["test_cut"],head["exam_cut"]).astype(np.float32)
                a = implicit_orders(q,s["eligible"],cuts)
                b = decisions(s,q,ps,head,gate["setting"])
                assert all(not (p & ~s["eligible"]).any() and p.sum(1).max()<=CAP for p in (a,b))
                ref = [prior[rid]["models"][arm] for rid in group_ids]
                np.testing.assert_array_equal(a.any(1),[r["any_category_above_cut"] for r in ref])
                ref_b = np.zeros_like(b)
                for j,r in enumerate(ref):
                    ref_b[j,[columns[t] for t in r["decision_actions"] if t!=SKIP]] = True
                np.testing.assert_array_equal(b,ref_b)
                np.testing.assert_allclose(ps,[r["skip_probability"] for r in ref],atol=.00001)
                np.testing.assert_array_equal(~b.any(1),(ps>=SETTING["skip_threshold"])|~s["eligible"].any(1))
                selections[arm,"implicit"].append(a[pos])
                selections[arm,"explicit"].append(b[pos])
                for log,i in zip(logs,pos):
                    information = {"implicit":names(a[i],actions) or [SKIP],"explicit":names(b[i],actions) or [SKIP],
                                   "p_skip":float(ps[i])}
                    if not np.array_equal(a[i],b[i]):
                        information["category_scores"] = {actions[j]:float(q[i,j]) for j in np.flatnonzero(a[i]|b[i]|s["y"][i])}
                    log["models"][arm] = information
            for log in logs:
                stream.write(json.dumps(log,ensure_ascii=False,separators=(",",":"))+"\n")
            print("Matched",group,len(pos),"medical proposals",flush=True)
    assert checked_ids==prior.keys() and len(set(log["row_id"] for log in records(temp)))==len(evidence)
    temp.replace(dest)
    provenance = {"checkpoints":hashes,"predictions":digest(predictions),"evidence":digest(evidence_file),
                  "paired_predictions":digest(dest),"frozen_decisions_checked_per_model":len(prior)}
    return ({k:np.concatenate(v) for k,v in values.items()},
            {k:np.concatenate(v) for k,v in selections.items()},tests,provenance)


def evaluate():
    d,pred,tests,src = replay()
    y,patient,new = (d[k] for k in ("y","patient","new"))
    patients, splits = d["patients"],d["split"]
    assert len(y)==4822 and len(set(patients))==431 and not (
        set(patients[splits==GROUPS[0]]) & set(patients[splits==GROUPS[1]]))
    assert y[:,tests].sum()==3443 and y[:,~tests].sum()==4790
    cohorts = {"medical_proposals":np.ones(len(y),bool),**{k:d["verbs"]==k for k in MEDICAL},
               **{k:splits==k for k in GROUPS}}
    result = {"protocol":{"input":"full doctor action type and listed items with prior history, workup and reasoning",
                          "cohort":"original order_tests and physical_examination proposals with complete next-new-category Y",
                          "catalog":{"tests":82,"exams":21},"cap":CAP,"test_cut":.4,"exam_cut":.6,
                          "explicit_setting":SETTING,"bootstrap_draws":BOOTSTRAP_SAMPLES,"bootstrap_seed":BOOTSTRAP_SEED,
                          "bootstrap_unit":"paired patient, stratified by original RL validation split"},
              "source_sha256":src,"groups":{},"paired_95ci_delta_pp":{}}
    csv_rows = []
    for label,mask in cohorts.items():
        group = {"turns":int(mask.sum()),"patients":len(set(patients[mask])),"models":{}}
        for arm in MODELS:
            by_policy = {}
            parts = defaultdict(dict)
            for policy in POLICIES:
                p = pred[arm,policy]
                sc = skip_counts(p,y,patient,new)
                s = totals(sc,mask)
                parts["skip"][policy] = sc
                r = {"skip":{**s,**rates(s,SKIP_RATES)},"items":{}}
                for fam,cols in zip(FAMILIES,[tests,~tests,np.ones(len(tests),bool)]):
                    counts = item_counts(p[:,cols],y[:,cols],patient[:,cols],new[:,cols])
                    parts[fam][policy] = counts
                    n = totals(counts,mask)
                    family_skips = supported_skips(~p.any(1),y[:,cols],patient[:,cols],new[:,cols])
                    r["items"][fam] = {**n,**rates(n,ITEM_RATES),**totals(family_skips,mask)}
                    csv_rows.append({"cohort":label,"model":arm,"skip_policy":policy,"family":fam,"turns":group["turns"],
                                     "patients":group["patients"],**r["items"][fam],"skip_turns":s["skip"],
                                     "false_skip_turns":s["false_skip"],"nonempty_Y_turns":s["intended"],
                                     "exact_sets":s["exact"]})
                by_policy[policy]=r
            ab = transitions(pred[arm,"implicit"],pred[arm,"explicit"],y,patient,new,tests,mask)
            for fam in FAMILIES:
                opening, veto = (ab[k][fam] for k in ("opened_by_explicit","vetoed_by_explicit"))
                for key in ("selected","hit","patient","new"):
                    assert (by_policy["explicit"]["items"][fam][key]-by_policy["implicit"]["items"][fam][key]
                            == opening[key]-veto[key])
            group["models"][arm] = {**by_policy,"transitions":ab}
            if label=="medical_proposals":
                result["paired_95ci_delta_pp"][arm] = {
                    name:paired_intervals(vals,splits,patients) for name,vals in parts.items()}
        result["groups"][label]=group
    reference = read(ROOT/"analysis/order_tools_result_yield_20261207/summary.json")["groups"]["medical_proposal"]
    main = result["groups"]["medical_proposals"]["models"]
    for arm in MODELS:
        frozen = reference["full_"+arm]["counts"]
        actual = main[arm]["explicit"]["items"]["tests"]
        assert [actual[k] for k in ("selected","hit","patient","new")] == [
            frozen[k] for k in ("selected","selected_in_Y","observed_any_stage","observed_new_baseline")]
    write(OUT/"comparison.json",result)
    with (OUT/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    report(result)


def report(result):
    names_cn = {"rsi_off":"关闭 RSI","joint_rsi":"联合 RSI","implicit":"隐式","explicit":"显式"}
    pct = lambda x:f"{100*x:.2f}%"
    main = result["groups"]["medical_proposals"]
    lines = ["# 最新中版的显式与隐式 Skip 配对 A/B", "",
             "两款模型均读取病史、既往检查、当轮 reasoning、医生动作类型和填写的项目。共 431 名患者、4,822 个原始下单回合，其中 3,468 轮提议检查，1,354 轮提议体检。每轮检查和体检合计最多三项。",
             "", "A 采用隐式 Skip。可选检查分数达到 0.40、可选体检分数达到 0.60 即入选。全部低于各自阈值或没有可选类别时返回 Skip。",
             "", "B 沿用冻结模型的显式 Skip。Skip 分数达到 0.50 即整轮跳过。低于 0.50 时，优先选择达到各自阈值的项目。若没有过线项但仍有可选类别，则取分数与本类阈值之比最高的类别，并允许接近最高分的已点名类别一同入选。两组均使用相同的去重范围、类别分数和三项上限。",
             "", "Y 是 reasoning 中本轮明确请求且去除已开类别后的意图标签。患者结果和新基线结果按同一回合的原始回包独立核实，含 Y 外有结果的项目。正常和异常发现均计入。新基线还要求证据属于基线且此前未展示。原轨迹没有执行的选择无法从该轮核实。", ""]
    lines += ["## 如何选择 Skip", ""]
    for arm,m in main["models"].items():
        a,b = (m[k]["items"]["tests"] for k in POLICIES)
        recovered = m["transitions"]["opened_by_explicit"]["tests"]["new"]
        vetoed = m["transitions"]["vetoed_by_explicit"]["tests"]["new"]
        lines += [f'{names_cn[arm]}时，从隐式改为显式少选了 {a["selected"]-b["selected"]} 项检查。'
                  f'每项检查有新基线结果的比例从 {pct(a["new_rate"])} 变为 {pct(b["new_rate"])}，'
                  f'实际核实的数量从 {a["new"]} 变为 {b["new"]}。其中显式重新打开空选回合取回 {recovered} 项，'
                  f'同时因整轮跳过而失去 {vetoed} 项。', ""]
    for family,title in zip(FAMILIES,("检查","体检","检查与体检合计")):
        lines += ["## "+title,"","| 中版 | Skip | 已选 | 多选百分比 | 漏选百分比 | 命中 Y | 当轮有患者结果 | 当轮有新基线结果 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for arm,m in main["models"].items():
            for policy in POLICIES:
                s=m[policy]["items"][family]
                cells = [names_cn[arm],names_cn[policy],f'{s["selected"]:,}',*(pct(s[k]) for k in ("over","miss_rate","hit_rate")),
                         *(f'{pct(s[k+"_rate"])}（{s[k]:,}）' for k in ("patient","new"))]
                lines.append("| "+" | ".join(cells)+" |")
        lines.append("")
    lines += ["## 整轮 Skip 的代价", "",
              "误 Skip 是模型整轮跳过而 Y 非空。“漏有新结果”要求原记录中至少一个 Y 类别当轮返回了此前未见的基线结果。下列轮数覆盖检查和体检两个动作族。","",
              "| 中版 | Skip | 跳过轮数 | 误 Skip / 有意图轮数 | 漏有患者结果的 Y 轮 | 漏有新结果的 Y 轮 | 漏有新结果的 Y 项 | 整组准确率 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm,m in main["models"].items():
        for policy in POLICIES:
            s = m[policy]["skip"]
            lines.append(f'| {names_cn[arm]} | {names_cn[policy]} | {s["skip"]:,} | {s["false_skip"]} / {s["intended"]:,} | '
                         f'{s["skip_patient_Y_turns"]} | {s["skip_new_Y_turns"]} | {s["skip_new_Y_items"]} | {pct(s["exact_rate"])} |')
    lines += ["","## 显式 Skip 改变了哪些决定","",
              "| 中版 | 相对隐式的变化 | 轮数 | Y 为空的轮数 | 至少选中一项 Y 的轮数 | 涉及检查项 | 其中有患者结果 | 其中有新基线结果 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for arm,m in main["models"].items():
        for k,desc in [("opened_by_explicit","从 Skip 改为开单"),("vetoed_by_explicit","从开单改为 Skip")]:
            x=m["transitions"][k]
            lines.append(f'| {names_cn[arm]} | {desc} | {x["turns"]} | {x["empty_Y"]} | {x["any_Y_hit"]} | '
                         f'{x["tests"]["selected"]} | {x["tests"]["patient"]} | {x["tests"]["new"]} |')
    lines += ["","## 配对差值","",
              "下表单位为百分点。差值取显式减隐式，95% 区间在两组 RL 验证患者内分别按患者配对重采样 4,000 次。","",
              "| 中版 | 检查指标 | 差值 | 95% 区间 |","|---|---|---:|---:|"]
    for arm,m in main["models"].items():
        for k,title in [("patient_rate","有患者结果率"),("new_rate","有新基线结果率"),("miss_rate","漏选率")]:
            delta = 100*(m["explicit"]["items"]["tests"][k]-m["implicit"]["items"]["tests"][k])
            lo,hi = result["paired_95ci_delta_pp"][arm]["tests"][k]
            lines.append(f"| {names_cn[arm]} | {title} | {delta:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines += ["","两款显式策略各自的 8,068 轮输出均与原归档一致。上表只计原医生实际提议检查或体检的 4,822 轮。两款隐式策略逐轮复核了是否有已达阈值且可选的类别。", "",
              "[逐项计数与各验证集明细](metrics.csv) · [逐轮配对预测与证据](paired_predictions.jsonl) · [全部统计与来源校验](comparison.json)",""]
    (OUT/"results.md").write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    torch.set_num_threads(3)
    evaluate()
