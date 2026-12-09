"""Export the exact training rows and render the matched Skip comparison."""
from collections import Counter
import json

from skip_order_data import DATA, OUT, ROOT, SKIP, SOURCE, read, records, write
from skip_order_features import partition
from tool_catalog import PE


NAMES = {"medium_joint":"中版联合", "medium_split":"中版拆分", "large_joint":"大版联合", "large_split":"大版拆分",
         "old_medium":"原中版", "old_medium_masked":"原中版加去重", "old_large":"原大版",
         "old_large_masked":"原大版加去重", "always_skip":"每轮都 Skip"}
GROUPS = {"rl_validation":"标准 RL 验证","rl_validation_extended":"扩展 RL 验证"}


def export_training(actions):
    dst = DATA/"training_rows.jsonl"
    support = {g:Counter() for g in ("neural","feedback")}
    with dst.with_suffix(".part").open("w",encoding="utf-8",newline="\n") as f:
        for r in records(DATA/"train.jsonl"):
            if r["complete"]:
                phase = partition(r,"train")
                support[phase].update(r["target"])
                f.write(json.dumps({"training_use":phase,**r},ensure_ascii=False,separators=(",",":"))+"\n")
    dst.with_suffix(".part").replace(dst)
    write(DATA/"label_support.json",{a:{k:s[a] for k,s in support.items()} for a in [*actions,SKIP]})
    return support["neural"]+support["feedback"]


def make():
    catalog = read(SOURCE/"tool_catalog.json")
    actions = [t["action"] for t in catalog]
    support = export_training(actions)
    s = read(OUT/"selection.json")
    results = read(OUT/"metrics.json")["groups"]
    guard = read(OUT/"guard_reference.json")
    lines = ["# 带 Skip 的下一步检查决策","",
        "两个 RL 验证集上，中版联合的整组准确率在四种重训方案中最高。原中版保留原阈值并直接过滤已开项目，在两份验证集上都获得更高的整组准确率。",
        "",
        "主指标按回合评分。只有所有应开的新检查和体检都选对、也没有额外项目，整组才记一分。两个独立模型都跳过时，最终输出 Skip，只要有一方选中项目就执行所选项目。",
        "","| 方案 | 标准 RL 整组准确率 | 扩展 RL 整组准确率 | 标准 RL 医疗项目 micro-F1 | 扩展 RL 医疗项目 micro-F1 |",
        "|---|---:|---:|---:|---:|"]
    def result(g,k):
        rr = results[g]
        return rr["models"][k] if k in rr["models"] else rr["baselines"][k]
    for key,name in NAMES.items():
        a,b = [result(g,key) for g in GROUPS]
        lines.append(f"| {name} | {a['correct']:,}/{a['n']:,} · {a['exact']:.2%} | {b['correct']:,}/{b['n']:,} · {b['exact']:.2%} | {a['micro_f1']:.2%} | {b['micro_f1']:.2%} |")
    lines += ["","同一病例的各回合一起重采样 5,000 次。以下差值和 95% 区间单位均为百分点。","","| 整组准确率之差 | 标准 RL | 扩展 RL |","|---|---:|---:|"]
    for k in ("medium_joint - medium_split","medium_joint - large_joint","medium_joint - large_split","medium_joint - old_medium_masked"):
        a,b = k.split(" - ")
        vals = []
        for g in GROUPS:
            st = results[g]["pairs"][k]
            lo,hi = st["paired_case_bootstrap_ci95"]
            vals.append(f"{100*st['delta_exact']:+.2f} [{100*lo:+.2f}, {100*hi:+.2f}]")
        lines.append(f"| {NAMES[a]} 减 {NAMES[b]} | {' | '.join(vals)} |")
    lines += ["","## 标签和训练样本","",
        "先从当前医生 reasoning 提取本轮明确想开的完整类别集合，再减去本轮之前已经受理的类别。差集为空就标 Skip，部分重复只留新项目。记录中显示未出结果或无可用结果，仍算已经开过。当前实际下单、当前回包、后续检查结果、病例最终诊断都不进入模型输入。",
        "","历史输入包括此前的病史问答、检查或会诊结果以及按回合记录的已开类别。82 个检查选项按 L1/L2 去重，21 个体检选项按系统去重。同一类别内的不同具名检查和有意安排的复查也会受到该规则限制。旧轨迹的一对多类别依据当时可见的计划和回包映射到新类别。可能重复且无法判定的目标不计入完整集合评分。",
        "","训练源有 37,040 行，其中 18,144 行的原始意图标注完整。1,519 行因与旧类别的对应关系不确定被移出，剩下 16,625 行，来自 3,825 个病例。包含 13,360 个 RL 回合和 3,265 个 SFT 回合。6,842 行全部是新项目，522 行部分重复，960 行全部重复，8,301 行当轮没有医疗下单意图。标签衡量下一步下单意图与可观察历史的一致性。数据没有独立医生对临床必要性的判定。",
        "",f"训练样本中实际出现正例的检查类别为 {sum(a in support and not a.startswith(PE) for a in actions)}/82，体检系统为 {sum(a in support and a.startswith(PE) for a in actions)}/21。四种方案都保留完整菜单。",
        "","[实际参与训练的逐行数据](data/training_rows.jsonl) · [训练样本预览](data/training_preview.json) · [各类别训练支持度](data/label_support.json) · [工具说明](data/decision_tools.json)","",
        "## 训练和阈值","",
        "四种方案共用冻结的历史和 reasoning 文本编码器、已有检查描述及训练病例折外产生的底层模型分数。中版重新拟合多标签决策头。大版还重新训练 65,536 桶词嵌入、按时间读取病史与 reasoning 的 GRU 以及联合输出层。拆分方案的检查头和体检头各自独立训练，只在最后合并结果。",
        "","每个决策头从头训练三个随机种子 41、73、101。13,370 行、3,063 个病例用于神经网络拟合。另 3,255 行、762 个训练病例用于 RSI 反馈，按病例分开发现错误短语和估计修正幅度。每头最多三轮修正，独立开发病例上的集合损失下降才接受。",
        "","每个证据视角的损失等于所有输出位的二元交叉熵之和，含一个显式 Skip 位。属于 Y 的位贡献 −log(p)，其余位贡献 −log(1−p)。前三轮对抽样视角拟合该损失，接着三轮让路由策略学习选择视角。每次抽四个视角，用负集合损失作奖励。策略项权重 0.3，向均匀可用视角的 KL 项系数 0.04。训练和推理均屏蔽确知已开的类别。",
        "","开发集只使用 RL 回合。372 行拟合概率校准，682 行选择测试、体检、Skip 的阈值，239 行用于 RSI 修正和随机种子选择。三个集合按病例划分。拆分模型的决策阈值按合并后的整组准确率选定。标准及扩展验证与训练、开发及彼此之间的病例交集均为零。这两份验证集也曾用于此前模型报告。",
        "","| 方案 | 可训练决策参数 | 检查阈值 | 体检阈值 | Skip 阈值 |","|---|---:|---:|---:|---|"]
    for key,v in s["models"].items():
        t = v["thresholds"]
        skip = f"{t['joint_skip']:.2f}" if "joint_skip" in t else f"检查 {t['tests_skip']:.2f}，体检 {t['exams_skip']:.2f}"
        lines.append(f"| {NAMES[key]} | {v['parameters']:,} | {t['test_cut']:.2f} | {t['exam_cut']:.2f} | {skip} |")
    lines += ["", "先检查 Skip 概率是否达到本头阈值。若没有达到，就选达到对应项目阈值的所有可开项目。所有项目都未达到阈值时也输出 Skip。拆分模型分别报告两个 Skip 概率。原中版加去重沿用原来的意图概率阈值 "+f"{guard['threshold']:.6f}"+"，屏蔽已开类别后，空集合返回 Skip。该对照没有单独估计 Skip 概率。"]
    for g,description in GROUPS.items():
        group = results[g]
        c = group["coverage"]
        lines += ["",f"## {description}","",f"{group['cases']} 个有可评分回合的病例，共 {group['rows']:,} 个完整回合。源文件有 {c['rows']:,} 行，其中 {c['kinds']['prior_mapping_excluded']} 个原始意图完整的回合因历史映射不确定被排除。","",
            "| 方案 | 全部重复时正确跳过 | 部分重复时整组正确 | 需要新项目时整组正确 | Skip 精确率 / 召回率 | 多开 / 漏开项目 | 重开已知类别 |",
            "|---|---:|---:|---:|---:|---:|---:|"]
        for k in (*s["models"],"old_medium_masked"):
            m = result(g,k)
            entries = [m["kinds"]["repeat_only"],m["kinds"]["mixed"],m["orders_needed"]]
            vals = [f"{q['correct']:,}/{q['n']:,}" for q in entries]
            lines.append(f"| {NAMES[k]} | {' | '.join(vals)} | {m['skip_precision']:.2%} / {m['skip_recall']:.2%} | {m['extra']:,} / {m['missed']:,} | {m['repeat_orders']} |")
        lines += ["","下表只统计该回合确实需要相应类型新项目的病例回合，逐类评分会忽略另一类的对错。","",
                  "| 方案 | 需检查时的检查集合准确率 | 需体检时的体检集合准确率 | 检查 micro-F1 | 体检 micro-F1 |","|---|---:|---:|---:|---:|"]
        for k in (*s["models"],"old_medium_masked"):
            m = result(g,k)
            a,b = m["tests"],m["exams"]
            lines.append(f"| {NAMES[k]} | {a['active_exact']:.2%}（{a['active_rows']:,} 行） | {b['active_exact']:.2%}（{b['active_rows']:,} 行） | {a['micro_f1']:.2%} | {b['micro_f1']:.2%} |")
    ex = results["rl_validation_extended"]["example"]
    lines += ["","## PMC4209264 第 18 回合","",
        "RL seed 1 的第 332 条轨迹中，第 14 回合已经受理免疫组化和特殊染色，两项回包均为 `Not available in record`。第 18 回合再次要求这两类，模拟器把原动作记为无效，并说明两项均已开过。新的 Y 是 `[Skip]`。四种新方案和原中版加去重对照都返回 Skip，实际发出的医疗工具调用为零。",
        "",f"原始轨迹可定位到 [第 332 条]({(ROOT/ex['origin']['episode_file']).as_posix()}:332)。[可直接推理的模型输入](example_state.json)","",
        "## 运行","",
        "在仓库根目录执行。把 checkpoint 改成 medium_split.pt、large_joint.pt、large_split.pt 可运行另外三种方案。独立检查模型和体检模型分别保存在 medium_tests.pt、medium_exams.pt、large_tests.pt、large_exams.pt。","",
        "```powershell","$py = 'D:/Trustmed-GRU-runtime/venv/Scripts/python.exe'",
        "$scripts = 'ICLR_Submission/Training/order_sets'","$run = 'analysis/order_tools_skip_20261205'",
        '& $py -X utf8 "$scripts/experiment.py" predict --checkpoint "$run/models/medium_joint.pt" --state "$run/example_state.json"',
        '& $py -X utf8 "$scripts/experiment.py" predict --checkpoint "$run/models/archived_medium_guard.pt" --state "$run/example_state.json"','```',"",
        "模型输入允许 reasoning、当前 turn、此前病史 prior_history、既往结果 prior_workup、既往受理项目 prior_orders。每条既往订单包含 turn 和规范类别 actions。上游应在受理后登记类别，即使结果缺失也登记。初次问诊可传空数组。模型返回 Skip 时，decision_actions 为 [Skip]，tool_calls 和 simulator_actions 都为空。","",
        "[最终配置和训练日志](selection.json) · [逐项指标和置信区间](metrics.json) · [标准验证逐回合预测](rl_validation_predictions.jsonl) · [扩展验证逐回合预测](rl_validation_extended_predictions.jsonl)"]
    (OUT/"results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    make()
