"""Publish the reasoning-only dataset examples, label coverage and paired validation results."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from make_reasoning_targets import OUT,dump
from tool_catalog import tool_calls


def read(name): return json.loads((OUT/name).read_bytes())


def rows(name):
    with (OUT/(name+".jsonl")).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def record_dataset():
    data=read("dataset_summary.json")
    ex=read("training_preview.json")
    actions=read("actions.json")
    structures={}
    for split in data:
        counts=Counter()
        lengths=Counter()
        with (OUT/(split+".jsonl")).open(encoding="utf-8") as f:
            for line in f:
                r=json.loads(line)
                exams=sum(a.startswith("Physical examination/") for a in r["target"])
                tests=len(r["target"])-exams
                lengths[len(r["target"])]+=1
                counts["mixed_test_and_exam"]+=bool(tests and exams)
                counts["multiple_tests_only"]+=tests>1 and exams==0
                counts["multiple_exams_only"]+=exams>1 and tests==0
                counts["multiple_native_calls"]+=len(r["tool_calls"])>1
        structures[split]={**counts,"cardinalities":dict(sorted(lengths.items()))}
    dump(OUT/"tool_set_counts.json",structures)
    q=["# 只读 reasoning 的检查工具选择训练集","",
       "病例信息只取当轮医生的 reasoning，候选工具目录在所有病例间共享。先去除嵌入 reasoning 的工具调用、JSON 参数及以 L1/L2 格式抄录的新旧菜单项，然后生成 Y 并训练模型。自然语言中的检查名称保留。原始轨迹及 reasonings/ 目录保存源文字，训练行的证据位置指向清理后的文本。预训练编码器最多取 224 个正文 token，超过时取开头 32 和结尾 192 个。决策模型的词袋取最后 220 个词并提高结尾词的权重。所有模型在整段清理后的文字中计算候选词匹配。","",
       "## 回合和病例","",
       "| 数据 | 来源回合 | 可标注回合 | 完整 | 部分 | 多项 | 明确空集 | 病例 |",
       "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for s in ("train","calibration","rl_validation","rl_validation_extended"):
        c=data[s]["counts"]
        q.append(f"| {s} | {c['raw']:,} | {c['rows']:,} | {c['complete']:,} | {c['partial']:,} | {c['multi']:,} | {c['empty']:,} | {data[s]['matched_patients']:,} |")
    mt=structures["train"]
    q+=["","一条样本对应一个 workup 回合。训练使用 SFT 轨迹和实际运行的 RL rollout。按病例划分训练、校准和验证，删除完全相同的 reasoning。无法确认当前动作的回合跳过。","",
        f"多项训练行中，{mt['multiple_tests_only']:,} 行包含多个检查类别，{mt['multiple_exams_only']:,} 行包含多个体检系统，{mt['mixed_test_and_exam']:,} 行同时包含检查和体检。总计 {mt['multiple_native_calls']:,} 行的目标需要多次原生调用。","",
        "## 标签和损失","",
        "规则读取当轮推理中的请求语句，用静态 v6 项目名、同义词和体检系统映射出有原文证据的正项，再去重。明确只要求会诊、阅片或文献查询等其他行为时可以标空集。缺少明确证据时会跳过，含糊的集合可只保留确定正项。这些是对医生文字意图的弱标签。","",
        "对完整非空样本，分别取正项与负项的平均二元交叉熵，再对存在的两组取平均。空集只计算负项。完整样本另外加入 0.10 × SmoothL1((预测概率总和 − 正项数) / max(1, 正项数), 0)。部分样本只计算已确认正项的损失。","",
        "轻量决策模型分别将推理和候选工具文本编码为 2,048 维的词及相邻词对哈希向量。其余模型用固定版本的预训练编码器。训练的两个投影层分别表示推理和工具，使用余弦相似度、每轮的偏置和该工具的词匹配特征，给每个候选计算一个分数。所有候选共用同一套评分参数，每个达到校准阈值的候选都进入输出集合。","",
        "82 个检查类别和 21 个体检系统都是候选。在 hospital 模式中，选择检查类别会打开下一步的 L3 项目列表。默认每次可请求 3 个检查类别或 4 个体检系统。超出单次调用上限的集合保存为多个调用。","",
        "## 真实训练行",""]
    for k,r in ex.items():
        q+=[f"### {r['pmcid']} · 第 {r['turn']} 轮 · {r['origin']['source']}","",
            f"原始轨迹位于 `{r['origin']['episode_file']}` 第 {r['origin']['episode_line']} 行。样本 ID 为 `{r['row_id']}`。","",
            "以下是模型使用的当轮 reasoning。",""]
        q += ["> "+line for line in r["reasoning"].splitlines()]
        q += ["",f"Y = `{json.dumps(r['target'],ensure_ascii=False)}`。集合标注"+("完整。" if r["complete"] else "为部分标注。"),""]
        for e in r["evidence"]:
            q.append(f"- `{e['action']}` 对应原文 “{e['quote']}”。")
        q += ["","实际接口参数如下。","","```json",json.dumps(r["tool_calls"],indent=2,ensure_ascii=False),"```",""]
    missing=[a for a in actions if not data["train"]["per_category_positive_rows"].get(a)]
    q+=["## 标签覆盖","",f"训练集中有正例的候选项为 {len(actions)-len(missing)}/{len(actions)}。",
        "缺少训练正例的候选包括 "+", ".join(missing)+"。" if missing else "所有候选都有训练正例。",""]
    (OUT/"dataset.md").write_text("\n".join(q),encoding="utf-8")


def label_review():
    audited=rows("reasoning_review")
    weak={r["row_id"]:r for r in rows("rl_validation")}
    covered=exact=fp=fn=0
    for r in audited:
        if not r["complete"] or r["row_id"] not in weak: continue
        target=set(r["target"]); guessed=set(weak[r["row_id"]]["target"])
        covered+=1;exact+=(target==guessed);fp+=len(guessed-target);fn+=len(target-guessed)
    return {"sampled":len(read("review_packet.json")),"complete":sum(r["complete"] for r in audited),
            "partial":sum(not r["complete"] for r in audited),"unscorable":len(read("review_packet.json"))-len(audited),
            "complete_with_weak_reference":covered,"weak_exact_on_covered":exact,"weak_extra_items":fp,"weak_missed_items":fn}


def bootstrap(family,thresholds,reference,actions):
    y=np.array([[a in r["target"] for a in actions] for r in reference if r["complete"]])
    complete=np.array([r["complete"] for r in reference],dtype=bool)
    ids=np.array([r["pmcid"] for r in reference if r["complete"]])
    patients=np.unique(ids)
    counts=[]
    with np.load(OUT/"models"/(family+"_scores.npz")) as probs:
        for v in ("descriptions","names"):
            pred=probs[v+"_rl_validation"][complete]>=thresholds[v]
            vcounts=np.stack([(pred&y).sum(1),(pred&~y).sum(1),(~pred&y).sum(1)],axis=1)
            counts.append(np.stack([vcounts[ids==p].sum(0) for p in patients]))
    sampled=np.random.default_rng(41).integers(0,len(patients),size=(2000,len(patients)))
    def f1(c):
        tp,fp,fn=c[sampled].sum(1).T
        return 2*tp/np.maximum(2*tp+fp+fn,1)
    return np.quantile(f1(counts[0])-f1(counts[1]),[.025,.975]).tolist()


def results():
    import torch
    arms=["decision","bert","smollm","qwen","openjev"]
    data=read("dataset_summary.json")
    actions=read("actions.json")
    reference=rows("rl_validation")
    metrics={a:read("models/"+a+"_metrics.json") for a in arms}
    with (OUT/"train.jsonl").open("rb") as f:
        data_hash=hashlib.file_digest(f,"sha256").hexdigest()
    catalog_hash=hashlib.sha256((OUT/"tool_catalog.json").read_bytes()).hexdigest()
    held_prose=read("models/decision_without_prose_metrics.json")
    assert all(m["input_format"]=="prose_only_v1" and m["train_sha256"]==data_hash and m["catalog_sha256"]==catalog_hash
               for m in (*metrics.values(),held_prose))
    audit=label_review()
    all_rows=[]
    for a,M in metrics.items():
        cuts={v:d["threshold"] for v,d in M["variants"].items()}
        ci=bootstrap(a,cuts,reference,actions)
        for variant,d in M["variants"].items():
            for s,e in d["evaluation"].items():
                m=e["complete"]
                all_rows.append({"arm":a,"variant":variant,"split":s,"threshold":d["threshold"],**m,
                    "partial_rows":e["partial_rows"],"partial_positive_recall":e["partial_positive_recall"],
                    "paired_delta_f1_ci_low":ci[0] if s=="rl_validation" and variant=="descriptions" else None,
                    "paired_delta_f1_ci_high":ci[1] if s=="rl_validation" and variant=="descriptions" else None})
    with (OUT/"comparison.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=all_rows[0]);w.writeheader();w.writerows(all_rows)
    def m(a,s,v="descriptions"):
        return metrics[a]["variants"][v]["evaluation"][s]["complete"]
    primary=max(arms,key=lambda a:m(a,"calibration")["micro_f1"])
    catalog=read("tool_catalog.json")
    with np.load(OUT/"models"/(primary+"_scores.npz")) as score_file:
        cut=metrics[primary]["variants"]["descriptions"]["threshold"]
        selected=score_file["descriptions_rl_validation"]>=cut
        complete=np.array([r["complete"] for r in reference],dtype=bool)
        desired=np.array([[a in r["target"] for a in actions] for r in reference])
        predicted,y=selected[complete],desired[complete]
        with (OUT/"validation_by_category.csv").open("w",encoding="utf-8",newline="") as f:
            w=csv.writer(f)
            w.writerow(["action","training_positive_turns","reference_positives","predicted_positives","true_positives","extras","misses"])
            for i,a in enumerate(actions):
                yp,yt=predicted[:,i],y[:,i]
                w.writerow([a,data["train"]["per_category_positive_rows"].get(a,0),int(yt.sum()),int(yp.sum()),
                            int((yp&yt).sum()),int((yp&~yt).sum()),int((~yp&yt).sum())])
        review=rows("reasoning_review")
        pp=score_file["descriptions_reasoning_review"]
        audited=[]
        for i,r in enumerate(review):
            chosen=[a for a,p in zip(actions,pp[i]) if p>=cut]
            audited.append({**r,"model":primary,"predicted":chosen,"predicted_tool_calls":tool_calls(chosen,catalog)})
        dump(OUT/"reviewed_predictions.json",audited)
    report={"selected_by_calibration":primary,"input_format":"prose_only_v1","train_sha256":data_hash,"tool_catalog_sha256":catalog_hash,
            "audit":audit,"standard":m(primary,"rl_validation"),
            "extended":m(primary,"rl_validation_extended"),"review":m(primary,"reasoning_review")}
    report["checkpoints"]={}
    for a in arms:
        ck=torch.load(OUT/"models"/(a+".pt"),map_location="cpu",weights_only=True)
        cfg=ck["config"]
        assert cfg["input_format"]=="prose_only_v1" and cfg["train_sha256"]==data_hash and cfg["tools"]==catalog
        assert cfg["threshold"]==metrics[a]["variants"]["descriptions"]["threshold"]
        if a=="openjev": assert cfg["verified_text_tensors"]>0
        report["checkpoints"][a]={k:cfg[k] for k in ("backbone","trainable_parameters","threshold","verified_text_tensors")}
        served=OUT/"models"/(a+"_serving_check.json")
        if served.exists():
            test=json.loads(served.read_bytes())
            predicted={r["row_id"]:r["tool_calls"] for r in metrics[a]["inference_examples"]}
            assert test["train_sha256"]==data_hash and all(r["unchanged_after_inserting_old_call"] for r in test["checks"])
            report["checkpoints"][a]["served_examples_match_saved_scores"]=all(predicted[r["row_id"]]==r["tool_calls"] for r in test["checks"])
    receipts=[json.loads(p.read_bytes()) for p in OUT.glob("rental*.json")]
    if receipts:
        report["rental"]={"instances":len(receipts),"all_released":all(r.get("release_confirmed") for r in receipts),
                          "estimated_compute_and_disk_usd":round(sum(r.get("estimated_compute_and_disk_usd",0) for r in receipts),4)}
    aliases_only=held_prose["variants"]["examples_and_aliases"]["evaluation"]
    report["decision_standard_description_ablation"]={"name_only":m("decision","rl_validation","names")["micro_f1"],
        "names_examples_aliases":aliases_only["rl_validation"]["complete"]["micro_f1"],
        "names_examples_aliases_and_scope":m("decision","rl_validation")["micro_f1"]}
    sample={}
    for a in arms:
        path=OUT/"models"/(a+"_inference_examples.json")
        probes=metrics[a].get("inference_examples") or json.loads(path.read_bytes())
        dump(path,probes)
        sample[a]=next(r for r in probes if r["row_id"]=="sft-PMC5177716-11")
    report["neonate_training_example"]=sample
    dump(OUT/"results.json",report)
    q=["# 只读 reasoning 的工具选择验证","",
       f"按校准集完整标签上的 micro-F1 选出的模型为 **{primary}**。每个模型都分别训练了详细说明和仅有名称的版本。两者使用相同的文本编码器、模型结构、数据、随机种子和损失，各自在校准集上选阈值。阈值搜索限制校准集每轮平均预测数不得高于参考数。","",
       "## 标准 RL 验证","",
       "| 模型 | 详细说明 F1 | 仅名称 F1 | 差值 95% 区间 | 精确率 | 召回率 | 每轮多选 | 每轮漏选 | 多项完全匹配 |",
       "|---|---:|---:|:---:|---:|---:|---:|---:|---:|"]
    for a in arms:
        m1=m(a,"rl_validation");m0=m(a,"rl_validation","names")
        row=next(r for r in all_rows if r["arm"]==a and r["variant"]=="descriptions" and r["split"]=="rl_validation")
        ci=(row["paired_delta_f1_ci_low"],row["paired_delta_f1_ci_high"])
        q.append(f"| {a} | {m1['micro_f1']:.3f} | {m0['micro_f1']:.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {m1['micro_precision']:.3f} | {m1['micro_recall']:.3f} | {m1['extras_per_turn']:.3f} | {m1['misses_per_turn']:.3f} | {m1['multi_exact_set']:.3f} |")
    q+=["","该表在标准 RL 验证集的完整弱标签行上计算。F1 差值区间按病例成对有放回抽样 2,000 次。额外选择和漏选均相对于当轮意图标签。","",
        f"轻量决策模型额外做了一组对照。保持项目示例、别名和词匹配特征一致，只去掉解释用途的文字时，标准 RL 的 F1 为 {aliases_only['rl_validation']['complete']['micro_f1']:.3f}。完整版为 {m('decision','rl_validation')['micro_f1']:.3f}，仅名称版为 {m('decision','rl_validation','names')['micro_f1']:.3f}。主表中“详细说明”同时包含用途、项目示例和别名。","",
        "## 按校准集选定的模型","",
        "| 评估 | 完整标签回合 | F1 | 每轮预测 / 参考 | 多项全部找回 | 空集预测正确率 |","|---|---:|---:|---:|---:|---:|"]
    for s in ("calibration","rl_validation","rl_validation_extended","reasoning_review"):
        v=m(primary,s)
        q.append(f"| {s} | {v['n']:,} | {v['micro_f1']:.3f} | {v['predicted_per_turn']:.3f} / {v['reference_per_turn']:.3f} | {v['multi_all_required_recall']:.3f} | {v['correct_empty_set']:.3f} |")
    q+=["","## 用户指定的训练样本","",
        "PMC5177716 第 11 轮可定位到原始 SFT 轨迹。其四个确定正项为细菌学、血液学、尿液检查及普通放射摄影。该行参与训练。下表展示实际输出与四个正项的逐项核对。","",
        "| 模型 | 命中 | 漏选 | 额外选择 |","|---|---:|---|---|"]
    for a,r in sample.items():
        target,selected=set(r["target"]),set(r["predicted"])
        q.append(f"| {a} | {len(target&selected)}/4 | {', '.join(sorted(target-selected)) or '无'} | {', '.join(sorted(selected-target)) or '无'} |")
    q+=["","## 标签复核","",
        f"标准验证集中抽了 {audit['sampled']} 个不同病例的回合，只看当轮原文和静态目录，先锁定参考标签再训练模型。由同一位 AI 助手复核，完整 {audit['complete']}、部分 {audit['partial']}、意图无法判定 {audit['unscorable']}。抽样按文本类型分层，不能视为人群患病率加权样本或临床医师裁定。","",
        f"完整复核行中，自动标注器能给出集合的有 {audit['complete_with_weak_reference']} 行，其中 {audit['weak_exact_on_covered']} 行与逐条复核完全相同，共多标 {audit['weak_extra_items']} 项、漏标 {audit['weak_missed_items']} 项。验证集未标注或仅有部分标签的回合并不提供可靠负例。","",
        "所有模型的各项指标、部分标签正例召回和仅名称对照在同目录的 comparison.csv。每个类别的训练支持数和验证多选、漏选计数在 validation_by_category.csv。逐条复核和模型实际选出的调用在 reviewed_predictions.json。权重文件保存了学习到的选择层和候选向量，以及用于重载预训练编码器的固定版本号。",""]
    (OUT/"results.md").write_text("\n".join(q),encoding="utf-8")
    print(primary,json.dumps(report))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("command",choices=["dataset","results"])
    if ap.parse_args().command=="dataset": record_dataset()
    else: results()
