"""Write the reproducible comparison of calibration, order errors and model capacity."""
from experiment import read_json
from rlcd_data import OUT as PRIOR
from rlcd_refine_heads import OUT, PRIMARY, SEEDS


def write_report(frozen, result):
    original = read_json(PRIOR/"selection.json")["parameters"][str(PRIMARY)]["rlcd"]
    names = {"published":"上一版 RLCD",f"{PRIMARY}_small_base":"小模型，同方案校准",
             f"{PRIMARY}_small_rsi":"小模型 + RSI",f"{PRIMARY}_medium_base":"稍大模型，同方案校准",
             f"{PRIMARY}_medium_rsi":"稍大模型 + RSI 筛选"}
    titles = {"rl_validation":"标准 RL","rl_validation_extended":"扩展 RL","reasoning_review":"文本复核子样本"}
    selected = frozen["chosen"]
    rec = frozen["models"][selected]
    a = rec["affine"]
    parts = frozen["partitions"]
    counts = frozen["head_parameters"]
    lines = ["# 用 RSI 改进 RLCD 下单概率", "",
        f"开发集选择了{names[selected]}。每个工具的下单阈值为 **{rec['threshold']:.8f}**，"
        f"上一版发布阈值为 **{original['threshold']:.8f}**。每项单独使用大于等于判断，可同时选中多项，也可返回空集。",
        "", "## 概率与阈值", "",
        "概率表示该工具属于医生当前行动计划的可能性。Y 来自 reasoning 中明确的当前计划，临床必要性缺少独立标签。"
        "模型先对各个证据视角给出的单项概率求策略加权平均，得到 q。对于某项工具，"
        "把命中的 RSI 词组权重加到 logit(q)，得到修正后的对数几率 z。",
        "", f"当前发布候选使用 p = sigmoid({a['slope']:.8f} × z {a['intercept']:+.8f})。下单判断为 p ≥ {rec['threshold']:.8f}。"
        "所有工具共享这条阈值，每个工具都有自己的 p。",
        "", f"{parts['probability']['rows']} 个完整 RL 回合（{parts['probability']['cases']} 篇病例）用于拟合概率，"
        "按病例做三折交叉验证，以 Brier 比较恒等变换、半量校准和全量正斜率 logit 校准。"
        f"另有 {parts['threshold']['rows']} 个回合（{parts['threshold']['cases']} 篇病例）用于选阈值。"
        f"各模型在总下单数 ≤ {frozen['budget']['orders_cap']}、额外项 ≤ {frozen['budget']['extra_orders_cap']} 的同一约束下最大化 micro-F1。"
        f"RSI 是否晋级用另一组 {parts['promotion']['rows']} 个回合（{parts['promotion']['cases']} 篇病例）决定。"
        "这三组病例互不重叠。",
        "", "| 主种子模型 | 应用到单项概率的阈值 | 校准斜率 | 校准截距 | 保留轮数 | 新增规则 |",
        "|---|---:|---:|---:|---:|---:|"]
    for key, name in names.items():
        v = original if key=="published" else frozen["models"][key]
        lines.append(f"| {name} | {v['threshold']:.8f} | {v['affine']['slope']:.5f} | {v['affine']['intercept']:+.5f} | "
                     f"{v.get('accepted','—')} | {v.get('rule_count','—')} |")
    lines += ["", "## 训练与纠错", "",
              f"两种模型共用冻结的 {result['shared_parent_parameter_count']:,} 个上游权重和同一份工具描述。"
              f"可训练决策头分别有 {counts['small']:,} 和 {counts['medium']:,} 个参数。稍大模型加宽了读出和证据策略层，"
              "并从当前可见的全部工具分数学习工具之间的关联。两者使用相同的 18,144 个完整训练回合、6 轮读出训练、"
              "5 轮 RLCD，以及每回合 4 个采样视角。输入包括当前医生推理、既往病史和已经返回的检查结果。"
              "三个匹配种子为 41、73、101，41 是运行前指定的主种子。",
              "", f"每轮从 {frozen['mining']['discovery_cases']:,} 篇训练病例的多选和漏选中提名词组，每项规则需在至少 4 篇病例中有同方向错误。"
              f"在另外 {frozen['mining']['weight_fit_cases']:,} 篇训练病例上用带正则的伯努利对数损失拟合规则权重。"
              "原始 RLCD 决策头训练时见过这两组病例。"
              "保留规则要求晋级集 Brier 下降至少 0.000001，同时额外项、漏选项均不增加，多项完全正确的回合数不下降。"
              "每种容量独立运行，最多 6 轮，连续 3 次未晋级就停止。跨容量的发布候选也在该开发集上决定。",
              "", "## 两套 RL 验证与文本复核", "",
              "模型、规则、校准和阈值先冻结，再读取本轮验证结果。标准与扩展 RL 病例互不重叠，也与开发病例分开。"
              "两套验证数据曾用于本项目较早的实验。下表在完整回合上评分，部分标签仅用于已知阳性召回。",
              "", "| 数据集（完整 / 全部回合） | 模型 | Brier ↓ | NLL ↓ | Micro-F1 | 多选 | 漏选 | 多项全对 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for g, group in result["groups"].items():
        for key, name in names.items():
            m = group["models"][key]
            c, p = m["complete"], m["all_tools"]
            lines.append(f"| {titles[g]}（{group['complete']:,} / {group['rows']:,}） | {name} | {p['brier']:.6f} | "
                         f"{p['nll']:.5f} | {c['micro_f1']:.4f} | {c['extra_orders']:,} | {c['missed_orders']:,} | "
                         f"{c['multi_exact_set']:.1%} |")
    lines += ["", "## 单项概率是否可信", "",
              "选中项的平均预测和实际命中率可直接比较。Brier 兼顾概率校准与分辨能力。ECE 使用固定的 15 个等宽区间。"
              "前五项由冻结的上游 RSI 分数确定，各模型共用同一候选集合，以减轻大量容易阴性项对微平均的影响。",
              "", "| 验证集 | 模型 | 校准前 Brier | 校准后 Brier | 全部 ECE | 固定前五项 ECE | 已选项平均 p | 实际命中率 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for g in ("rl_validation", "rl_validation_extended"):
        for key, name in names.items():
            m = result["groups"][g]["models"][key]
            s = m["selected"]
            lines.append(f"| {titles[g]} | {name} | {m['raw_all_tools']['brier']:.6f} | {m['all_tools']['brier']:.6f} | "
                         f"{m['all_tools']['ece']:.5f} | {m['fixed_top5']['ece']:.5f} | {s['mean_probability']:.1%} | "
                         f"{s['prevalence']:.1%} |")
    lines += ["", "下面单独列出包含所选模型下单阈值的概率分箱。数量统计该区间内的全部工具预测。",
              "", "| 验证集 | 概率区间 | 工具预测数 | 平均预测概率 | 参考阳性比例 |",
              "|---|---:|---:|---:|---:|"]
    for g in ("rl_validation","rl_validation_extended"):
        m = result["groups"][g]["models"][selected]
        b = next(b for b in m["all_tools"]["bins"] if b["lower"]<=rec["threshold"]<b["upper"])
        if b["n"]:
            lines.append(f"| {titles[g]} | [{b['lower']:.3f}, {b['upper']:.3f}) | {b['n']} | "
                         f"{b['predicted']:.1%} | {b['observed']:.1%} |")
    lines += ["", "## 按病例配对的差异", "",
              "以下为种子 41 的模型差值，区间基于 2,000 次病例级配对 bootstrap。F1 差以百分点表示。",
              "", "| 验证集 | 比较 | Δ Brier（95% 区间） | Δ F1（95% 区间） |", "|---|---|---:|---:|"]
    comparisons = {"small_rsi_vs_base":"小模型加 RSI","medium_rsi_vs_base":"稍大模型加 RSI",
                   "capacity_before_rsi":"加大容量，纠错前","capacity_after_rsi":"加大容量，纠错后",
                   "chosen_vs_published":"开发集所选模型减去上一版"}
    for g in ("rl_validation","rl_validation_extended"):
        for key, name in comparisons.items():
            d = result["groups"][g]["paired"][key]
            b = d["brier"]
            lo, hi = b["ci95"]
            fl, fh = d["micro_f1_ci95"]
            lines.append(f"| {titles[g]} | {name} | {b['difference']:+.7f}（{lo:+.7f}, {hi:+.7f}） | "
                         f"{100*d['micro_f1_delta']:+.3f}（{100*fl:+.3f}, {100*fh:+.3f}） |")
    lines += ["", "## 三个种子的复验", "",
              "| 种子 | 容量 | 通过轮数 | 标准 RL F1，纠错前 → 后 | 扩展 RL F1，纠错前 → 后 | "
              "标准 RL Brier，纠错前 → 后 | 扩展 RL Brier，纠错前 → 后 |","|---:|---|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        for size, name in (("small","小"),("medium","稍大")):
            stem = f"{seed}_{size}_"
            pairs = []
            for field, metric in (("complete","micro_f1"),("all_tools","brier")):
                for g in ("rl_validation","rl_validation_extended"):
                    m = result["groups"][g]["models"]
                    pairs.append(f"{m[stem+'base'][field][metric]:.6f} → {m[stem+'rsi'][field][metric]:.6f}")
            lines.append(f"| {seed} | {name} | {frozen['models'][stem+'rsi']['accepted']} | "+" | ".join(pairs)+" |")
    lines += ["", f"[开发集所选权重]({rec['file']}) · [稍大模型权重]({frozen['models'][f'{PRIMARY}_medium_rsi']['file']}) · "
              "[阈值与冻结记录](selection.json) · [主种子逐轮错误和纠正规则](rounds_41.json) · "
              "[全部指标和可靠性分箱](metrics.json) · [预测样例](example_predictions.json)",""]
    dest = OUT/"results.md"
    temp = dest.with_suffix(".part")
    temp.write_text("\n".join(lines),encoding="utf-8")
    temp.replace(dest)
