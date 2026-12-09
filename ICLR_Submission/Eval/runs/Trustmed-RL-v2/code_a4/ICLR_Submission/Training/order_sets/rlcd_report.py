"""Render the frozen calibration and set-selection comparisons."""


def write_report(out, prep, frozen, records):
    primary = frozen["inputs"]["protocol"]["primary_seed"]
    train = prep["splits"]["train"]
    gate = frozen["threshold_fit"]
    arms = {"rsi_deployed":"原 RSI","rsi_platt":"RSI 加概率校准",f"{primary}_stage1":"第一阶段",
            f"{primary}_readout":"等步数监督学习",f"{primary}_rlcd":"采样 RLCD",f"{primary}_exact":"枚举策略梯度"}
    names = {"rl_validation":"标准 RL","rl_validation_extended":"扩展 RL","reasoning_review":"独立文本复核子样本"}
    src = train["complete_source"]
    lines = ["# 下单工具的 RLCD 实验", "",
        f"主结果使用训练前指定的种子 {primary}。其余种子是重复实验。模型在 {frozen['device']} 上训练。",
        "", "## 数据、Y 与损失", "",
        f"{train['complete']:,} 个完整训练回合来自 {train['complete_cases']:,} 篇病例，包括 "
        f"{src['RL']:,} 个 RL 回合和 {src['SFT']:,} 个 SFT 回合。自动标注器从当前 reasoning 的行动计划中提取工具，"
        f"得到 82 个检查类别和 21 个体检系统上的多热向量。{train['partial']:,} 个部分标注回合缺少可确认的负例，"
        "RLCD 阶段只用完整标签。原 RSI 在自己的训练阶段也用过部分标注。每个证据视角都保留原模型对病史、"
        "已返回结果及当前推理的表示。第二阶段学习是否突出完整推理、结尾、前几句、最近结果或最近病史。",
        "", "对每个采样视角 v，用该视角给出的 103 个伯努利概率计算正负项之和。",
        "", r"$$L_v=-\sum_j [y_j\log p_{vj}+(1-y_j)\log(1-p_{vj})],\qquad R_v=-L_v.$$",
        "", "第一阶段固定均匀策略并训练概率读出 6 轮。第二阶段再训练 5 轮，每例有放回采样 4 个视角。"
        "采样 RLCD 最小化读出损失，另加 0.3 倍的 REINFORCE 损失和 0.012 倍相对第一阶段策略的 KL 散度。"
        "每个样本的基线取同一次抽样中其他三个奖励的均值。监督对照沿用同一初始化、批次和采样次数，固定策略。"
        "枚举对照在所有有效视角上精确求策略梯度。以下部署概率为各视角对每项工具的概率加权平均，再经过统一的概率校准。",
        "", "这里学习从已有文本选择证据视角。OpenJev-RLCD 生成并奖励文本推理轨迹，TypeSafe 公开了 Jev 的概率决策接口。"
        "本实验的概率指向可映射的医生下单意图，临床必要性仍缺独立标注。"
        " [TypeSafe Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev) · "
        "[OpenJev-RLCD](https://arxiv.org/html/2609.38850v1)",
        "", f"全局正斜率 logit 校准使用 {prep['splits']['calibration']['prob_fit']} 个完整回合。另一个按病例分开的分组提供 "
        f"{gate['turns']} 个完整 RL 回合来选阈值。各模型均在最多 {gate['orders_cap']} 项下单、最多 "
        f"{gate['extra_orders_cap']} 项额外下单的约束下最大化 micro-F1。原 RSI 同时报告已发布的默认阈值。"
        "冻结的 RSI 规则曾使用开发数据。训练时原始基础分数使用三折病例外预测，完整的 RSI 校正层是已拟合的起点。"
        "两套 RL 验证病例均与开发集分开，项目此前已使用过这两套验证集。",
        "", "## 验证结果", "",
        "Brier 和 Bernoulli NLL 对完整回合的全部 103 项求平均，越小越好。Top-5 是每回合由冻结的原 RSI 排在前五的工具，"
        "所有模型共用同一子集。额外和漏选按类别计。多项全对率要求参考集合含至少两项且预测集合完全相同。",
        "", "| 验证集 | 模型 | Brier | NLL | Top-5 Brier | ECE（15 箱） | Micro-F1 | 额外项 | 漏选项 | 多项全对率 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group,g in records["groups"].items():
        for key,title in arms.items():
            m = g["models"][key]
            a,c = m["all_tools"],m["complete"]
            lines.append(f"| {names[group]} | {title} | {a['brier']:.6f} | {a['nll']:.5f} | "
                         f"{m['fixed_top5']['brier']:.5f} | {a['ece']:.5f} | {c['micro_f1']:.4f} | "
                         f"{c['extra_orders']:,} | {c['missed_orders']:,} | {c['multi_exact_set']:.1%} |")
    lines += ["", "## 已选工具的置信度", "",
              "已选工具的平均预测概率应与其中命中参考的比例接近。下表同时检查附加的全局 logit 校准对全部工具的影响。",
              "", "| 验证集 | 平均预测概率 | 实际命中率 | 全部工具原始 Brier | 全局校准后 Brier |",
              "|---|---:|---:|---:|---:|"]
    for group in ("rl_validation","rl_validation_extended"):
        m = records["groups"][group]["models"][f"{primary}_rlcd"]
        lines.append(f"| {names[group]} | {m['selected_mean_probability']:.1%} | "
                     f"{m['complete']['micro_precision']:.1%} | {m['raw_all_tools']['brier']:.6f} | "
                     f"{m['all_tools']['brier']:.6f} |")
    lines += ["", "两个 RL 验证集上，已选工具的预测偏低。开发集拟合的附加校准在这两组上提高了 Brier 误差。"
              "上表保留冻结前约定的概率处理方式，并同时报告原始概率的表现。",
              "", "## 强化学习相对等步数监督学习的差值", "",
              "区间通过 2,000 次按病例配对的 bootstrap 得到。Δ 为 RLCD 减去监督模型。",
              "", "| 验证集 | 病例 | 全部回合 | 完整回合 | Δ Brier（95% 区间） | Δ F1 个百分点（95% 区间） |",
              "|---|---:|---:|---:|---:|---:|"]
    for group,g in records["groups"].items():
        pair = g["paired"][f"{primary}_readout"]
        a,s = [g["models"][f"{primary}_{arm}"]["complete"] for arm in ("rlcd","readout")]
        d = pair["brier"]
        lo,hi = d["ci95"]
        fl,fh = pair["f1_ci95"]
        lines.append(f"| {names[group]} | {g['cases']} | {g['rows']:,} | {a['n']:,} | {d['difference']:+.7f} "
                     f"（{lo:+.7f}, {hi:+.7f}） | {100*(a['micro_f1']-s['micro_f1']):+.3f} "
                     f"（{100*fl:+.3f}, {100*fh:+.3f}） |")
    lines += ["", "复核子样本来自标准 RL 集，同一病例可能贡献多个回合。复核者依据可见推理重标下单意图。"
              "完整参考用于概率评分及全套 FP/FN，部分参考只用于已知阳性召回。ECE 是固定分箱的微平均，"
              "稀有工具各自的校准水平仍不确定。",
              "", "| 种子 | 标准 RL 监督 Brier | 标准 RL RLCD Brier | 扩展 RL 监督 Brier | 扩展 RL RLCD Brier |",
              "|---:|---:|---:|---:|---:|"]
    for seed in frozen["inputs"]["protocol"]["seeds"]:
        vals = [records["groups"][g]["models"][f"{seed}_{a}"]["all_tools"]["brier"]
                for g in ("rl_validation","rl_validation_extended") for a in ("readout","rlcd")]
        lines.append(f"| {seed} | "+" | ".join(f"{v:.7f}" for v in vals)+" |")
    lines += ["", "[完整训练集](training_rows.jsonl) · [训练样本与 Y 的原文依据](training_preview.json) · "
              "[冻结权重](models/rlcd.pt) · [校准参数和训练曲线](selection.json) · "
              "[完整指标与可靠性分箱](metrics.json) · [逐回合输出](scores.npz) · [正确与错误示例](example_predictions.json)",""]
    temp = out/"results.part"
    temp.write_text("\n".join(lines),encoding="utf-8")
    temp.replace(out/"results.md")
