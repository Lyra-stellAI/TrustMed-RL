# TrustMed-RL 冻结轨迹上的 anchor key 评估

**建议下一轮以 v8 为主配置，四标记作为在线对照。** 开发集上，workup 和 conclude 都由 v8 通过预先固定的临床约束并取得最高可行 RAC。history 选出的 K1 与 v8 在这批轨迹上产生完全相同的分组。只按可验证的同向训练信号数量排序，四标记在 workup 和 conclude 都超过 v8。决定选型的差异是同组决策在获取 defining evidence 和可行动作方面有多相似。

### 留出病例上的 workup

同一批 425,495 个决策中，两种 key 共用的、方向可评估的 reference 覆盖 **45.39%**。下表的差值为四标记减 v8。百分比差值按百分点计，区间为配对病例 bootstrap 的 95% 区间。

| 指标 | v8 | 四标记 | 差值及 95% 区间 |
| --- | ---: | ---: | ---: |
| 非零局部优势覆盖 | 72.2% | 84.5% | +12.3 个百分点 |
| 临床可比性 purity | 31.99% | 18.74% | −13.25 [−13.89, −12.68] |
| Defining evidence 错配 | 1.03% | 2.67% | +1.64 [+1.20, +2.11] |
| 局部优势方向一致率，候选无信号也计入分母 | 81.66% | 89.71% | +8.04 [+7.23, +8.96] |
| **RAC，占全部决策** | **37.07%** | **40.72%** | **+3.65 [+3.28, +4.08]** |
| Baseline MAE，return 单位 | 0.0969 | 0.0815 | −0.0154 [−0.0180, −0.0132] |
| Combined advantage 方向一致率 | 98.43% | 99.17% | +0.75 [+0.57, +0.93] |
| 两类可标注行为上的 NCC | +1.88% | +4.24% | +2.36 [+1.96, +2.80] |

**收紧临床可比条件会改变结论。** 如果要求两个决策过去开过的检查和体检类别完全相同，有明确方向的 reference 只覆盖 5.91% 的 workup 决策。这时 v8 的 RAC 为 **5.432%**，四标记为 **5.425%**。差值为 −0.0075 个百分点，95% 配对区间为 [−0.0184, +0.0027]。这个更小的可评估子集上，主分析中四标记的覆盖优势几乎消失。另看至少一方已经掌握 defining evidence 的组内比较，v8 的 defining 错配率为 **7.69%**，四标记为 **19.32%**。这是按实际 baseline 成员权重计算的条件比例。[精确检查集合的敏感性分析](../../../analysis/anchor_advantage_replay_20261208/report/exact_order_reference.csv) · [严格 reference 的病例配对区间](../../../analysis/anchor_advantage_replay_20261208/report/exact_order_rac_interval.csv) · [有 defining evidence 时的错配](../../../analysis/anchor_advantage_replay_20261208/report/defining_exposure.csv)

对每个候选单独计算，仅保留该候选和公共 reference 的局部优势都超过幅度阈值的决策，v8 与 reference 同向的比例是 95.33%，四标记是 95.84%。四标记提高 RAC 的主要方式，是让原先局部优势接近零的回合也产生有方向的信号。按六个 run 和早、中、晚三个训练阶段划出的 18 个 workup 切片中，四标记的 RAC 和 defining 错配率都高于 v8。各切片的 RAC 增量为 2.49 至 5.51 个百分点。

| 留出决策或数据源 | v8 RAC | 四标记 RAC |
| --- | ---: | ---: |
| GiGPO 三个 seed 的 workup | 33.46% | 37.01% |
| GRPO 三个 seed 的 workup | 40.74% | 44.49% |
| 六个 run 的 history | 56.92% | 56.96% |
| 六个 run 的 workup | 37.07% | 40.72% |
| 六个 run 的 conclude | 31.63% | 44.88% |

结论阶段放宽分组的收益和代价都较大。四标记方案在这个阶段只看 retry。RAC 提高约 13.25 个百分点，同时 defining 错配从 0.84% 升至 5.11%。问诊阶段的 RAC 几乎相同，v8 的 purity 为 56.03%，四标记方案的问诊 key 为 24.67%。

八个候选还显示了粒度的两个极端。workup 中，仅用阶段和回合的 K1 拿到最高 RAC（41.59%），同时有 5.86% 的 defining 错配。要求累计证据集合完全相同的 K5，其 RAC 为 2.85%。再加入预算和可用动作的 K6 为 0.085%，完整重建 prompt 的 K7 为 0.071%。后两个候选的可比较组 purity 为 100%，大量决策落在单行组。

### 分组大小与真正的翻转

| 留出 workup | v8 | 四标记 |
| --- | ---: | ---: |
| Step group 数 | 59,533 | 19,926 |
| 单行组占所有组 | 27.51% | 4.80% |
| 按组计的中位组大小 | 3 步 | 12 步 |
| 一个决策所在组的中位大小 | 14 步 | 38 步 |
| 一个决策所在组的不同 rollout 数中位数 | 6 | 8 |
| 落入 ≥20 步大组的决策 | 40.50% | 73.63% |

若额外要求候选的实际组也有另一条 rollout，v8 的 workup RAC 为 36.91%，四标记为 40.68%。这个限制只用于检查重复回合对结论的影响。主分析继续使用 trainer 按 step 加权的原始组均值。[跨 rollout 的 RAC](../../../analysis/anchor_advantage_replay_20261208/report/rac_with_cross_rollout.csv)
workup 中有 **8,030** 个决策的 v8 和四标记局部优势一正一负。3,886 个有方向可评估的公共 reference，其中 **2,587 个支持四标记，1,299 个支持 v8**。另有 58,989 个决策从 v8 的接近零变为四标记的明确非零。加入共同 episode advantage 后，严格正负相反的决策只剩 **449 个**。其中 199 个有明确的 combined reference，114 个支持四标记，85 个支持 v8。完整转换表区分正、负和近零，也保留动作类型。[方向转换](../../../analysis/anchor_advantage_replay_20261208/report/v8_four_sign_transitions.csv) · [可追溯的翻转实例](../../../analysis/anchor_advantage_replay_20261208/report/v8_four_flip_examples.csv)

改变时间折扣没有逆转这场 workup 比较。至少两条外部 rollout 时，γ 为 1.00、0.99、0.95、0.90 时，v8 的 RAC 依次为 36.28%、37.07%、35.75%、33.02%，四标记依次为 40.28%、40.72%、39.18%、36.17%。在 γ = 0.99 下将最低支持从一条提高到三条，v8 的 RAC 从 42.24% 降至 31.33%，四标记从 46.68% 降至 34.16%。[完整指标及敏感性分析](../../../analysis/anchor_advantage_replay_20261208/report/metrics.csv)

[八个候选的留出主表](../../../analysis/anchor_advantage_replay_20261208/report/primary_holdout.csv) · [开发集选型及各项约束](../../../analysis/anchor_advantage_replay_20261208/report/development_selection.csv) · [病例配对区间](../../../analysis/anchor_advantage_replay_20261208/report/paired_case_intervals.csv) · [组大小分布](../../../analysis/anchor_advantage_replay_20261208/report/group_sizes_binned.csv) · [两种 key 的各切片](../../../analysis/anchor_advantage_replay_20261208/report/v8_four_slices.csv)

## 数据与比较对象

在同一批医生决策上替换 anchor key，逐步重放局部优势和 combined advantage。病例、决策、可见观察、后续路径、v5 终局奖励和 episode advantage 对所有候选相同。GiGPO 与 GRPO 各自提供三条训练 run。每个 anchor group 只覆盖一个行为策略的同一个原始采样组。

| 轨迹来源 | 训练更新 | 读取 rollout | v5 可用 rollout | 可用采样组 | 医生决策 |
| --- | ---: | ---: | ---: | ---: | ---: |
| GiGPO seeds 1–3 | 800 | 115,200 | 84,510 | 9,893 | 1,715,990 |
| GRPO seeds 1–3 | 768 | 110,592 | 80,479 | 9,426 | 1,666,275 |
| 合计 | 1,568 | 225,792 | 164,989 | 19,319 | 3,382,265 |

沿有效训练 lineage 读取全部更新，包含 GiGPO seed 1 的 32 个初始化更新。原始采样组由 run、update、generation、attempt、病例、任务和采样用的 corrupt seed 定位，并验证组内 opening 相同。保留 answer 和 out-of-knowledge。51,615 个旧 corruption rollout 及 9,188 个旧 mismatch 终止 rollout 没有对应的 v5 轨迹。移除可用轨迹中的 251,204 个旧 gate 回合，保留医生随后实际看见的检查、图像和解释。这些行为来自历史带 gate 的策略。

按文章 PMCID 做固定哈希划分。开发集有 3,407 个病例、2,712,915 个决策。留出集有 849 个病例、669,350 个决策，其中 221,914 个 history、425,495 个 workup、21,941 个 conclude。同一病例的六个 run 和各训练阶段始终归入同一侧。这批留出病例也用于此前的结构评估，其结果属于历史样本的比较。

## 候选 key

所有状态只使用医生动作发生前的信息，phase 与 conclude retry 在各组间隔离。当前动作、当前 reasoning、该动作才返回的结果、终局奖励和金标准证据等级均不进入 key。

| Key | 状态字段 |
| --- | --- |
| K0 | GRPO 对照。局部优势恒为零 |
| K1 | 阶段内的决策序号 |
| K2 | 最近一次公开反馈及当前可见附件。首步取 opening |
| K3 | 现行 v8。history 在同一采样组内只按已用问诊回合数分组。workup 和 conclude 记录已获图像报告数、五类已返回结果数（各自封顶为 3）及是否持有未读图像。conclude 另记是否已用过重试 |
| K4 | 前次搜索选出的方案。history 用非人口学已知事实数 0、1、2+。workup 用 Laboratory、Pathology、Imaging、Physical Examination 是否已有书面结果。conclude 只区分是否用过 retry |
| K5 | 累计证据。已问得的事实、未解答主题、已返回的书面记录和未读图像记录的规范化集合 |
| K6 | K5 加剩余阶段预算、搜索预算、可行动作类别、可会诊科室和已用检查或体检类别 |
| K7 | 项目现有 exporter 重建的完整决策前 prompt 文本及有序图像 ID 的 SHA-256。该对照区分实际可见的历史 gate 反馈。归档只足以确认重建文本和附件标识 |

### 训练使用的 v8 anchor key

`ANCHOR_MODE=v8_nocheck` 在启动时选择分组规则。训练环境在医生动作前构造下表中的 `state`，随后计算 `anchor_obs = hashlib.sha1(json.dumps(state, sort_keys=True).encode()).hexdigest()`。GiGPO 将同一采样组 `uid` 内 `anchor_obs` 完全相同的步骤分到一组。[训练环境实现](../core/sp_consult.py)

| 字段 | 阶段 | 写入哈希的值 |
| --- | --- | --- |
| `phase` | 全部 | `history`、`workup` 或 `conclude` |
| `asks` | history | 已消耗的问诊回合数，取精确正整数 |
| `image_reports` | workup、conclude | 已拿到书面报告的图像检查数，包括随检查返回和经会诊读片拿到的报告 |
| `Laboratory` | workup、conclude | 已返回的不同实验室检查记录数 |
| `Pathology` | workup、conclude | 已返回的不同病理检查记录数 |
| `Imaging` | workup、conclude | 已返回的不同影像检查记录数，包括尚未读片的检查 |
| `Physiologic` | workup、conclude | 已返回的不同生理功能检查记录数 |
| `Physical_Examination` | workup、conclude | 已返回的不同体格检查记录数 |
| `unread_images` | workup、conclude | 至少一项已返回的图像检查仍待读片时写入 `true` |
| `retry_used` | conclude | 上次结论回合被退回并已消耗一次重试机会时写入 `true` |

图像报告数和五类结果数均独立封顶为 3。各阶段都省略零计数、假标记和已用 workup 回合数。首轮问诊的完整输入是 `{"phase": "history"}`，仅拿到一条实验室检查结果的 workup 输入是 `{"Laboratory": 1, "phase": "workup"}`。

用训练器的精确匹配函数重放 GiGPO 和 GRPO 各三个 seed 的冻结轨迹后，3,382,265 个决策在精简哈希输入前后均归入相同的 508,075 个组。

## 优势与临床 reference

在可用轨迹上重算统一 v5 奖励。主分析直接调用本地 trainer 的 discounted return、episode normalization、step grouping 和 step normalization。实际运行使用 γ = 0.99、样本标准差、标准差下限 0.125、数值稳定项 0.000001、局部权重 ω = 1 和 DX_ADV_SCALE = 1。每次违规在当步扣 0.01。历史正确诊断加权系数仅在复现旧账本时按原 run 配置恢复。[v5 奖励](key-evidence-reward-v5.md) · [本地训练参数](../launch/run_rl.sh)

实际组均值给每个匹配 step 一票，包括目标决策自身和同一 rollout 重访该状态的每一步。重复十次的 rollout 在该均值里占十个 step 的权重。单行 step group 的局部优势为零。episode baseline 每个 rollout 取一份代表分数，保留 trainer 对当步违规和单轨迹组的处理。此计算沿用 GiGPO 的两层相对优势。[官方实现](https://github.com/langfengQ/verl-agent/blob/master/gigpo/core_gigpo.py) · [GiGPO 论文](https://proceedings.nips.cc/paper_files/paper/2025/hash/420c9f777c0b4f78d515e53cf74d58b2-Abstract-Conference.html)

公共 reference 在同一原始采样组内排除目标的整条 rollout，再查找临床可比的决策。要求有该病例的证据 rubric、阶段及 retry 相同、已获得的 defining 证据 ID 集合完全一致、加权 Jaccard 至少 0.75、阶段可用动作类别及待会诊科室相同、剩余阶段及搜索预算各相差至多 1。项目既有 Jaccard 权重给普通可见概念 1、每条 defining 注释 15、每条 major 注释为该病例可获得 major 条数的倒数。共同的空证据集相似度为 1。证据按病例注释所绑定的诊断意义匹配。尚未绑定为同一意义的替代路径仍可能被分开。留出集中有 11,310 个决策缺少病例 rubric，这些决策仍进入 RAC 的总分母。

先在每一条匹配的外部 rollout 内平均 return，再对这些 rollout 等权平均得到 reference baseline。用各 rollout 均值的样本标准差及相同的标准差下限，计算 reference 局部优势。主分析至少需要两条外部 rollout，另算最低支持一条和三条。最低一条时若只有一个匹配 rollout，归一化直接用下限。所有候选共用同一 reference。另做一次更严格的检查，要求过去已开过的检查和体检类别集合也完全一致。相同来源和 phase 下的动作、终局奖励或 return 可以相同。

## 指标、分母和选型

| 指标 | 计算口径 |
| --- | --- |
| 组大小及独立 rollout | 同时给出按组计数和按 step 计数的分布。独立 rollout 数按不同轨迹 ID 计数 |
| Training-weighted clinical purity | 对每个有 rubric、组内还有其他行的目标，计算其余行中临床可比的比例，然后对目标求均值。同一 rollout 的其他行参与 |
| Defining mismatch | 与 purity 使用相同目标和伙伴权重，比较两行已获 defining 证据集合是否不同。用于评估分组质量，与已移除的 mismatch 奖励无关 |
| Nonzero coverage | 全部决策中局部优势绝对值超过 0.000001 的比例。另给出超过 0.05 的比例及仅同轨迹重访产生的比例 |
| Reference support / valid | 全部决策中，有至少两条匹配外部 rollout 的比例，以及同时满足 reference 局部优势绝对值大于 0.05 的比例 |
| Sign agreement | 在上述 valid 决策中，候选局部优势也超过 0.05 且同向的比例。候选接近零计作未命中 |
| Reliable advantage coverage（RAC） | 同一个同向且有效的决策数，除以该切片的全部决策数。等于 reference valid coverage × sign agreement |
| Baseline MAE | 在有足够 reference 支持的共同决策上计算真实组均值与 reference 均值的绝对误差。另列排除目标整条 rollout 后的候选组 MAE 及其可计算率 |
| Combined agreement | 在有足够支持且 reference combined advantage 绝对值超过 0.05 的决策中，比较两个 combined advantage 的方向 |
| 临床动作 NCC | 在有正负规则标签的决策中，计算从 episode-only 未对齐变为对齐的数量，减去从对齐变为未对齐的数量，再除以有标签数。另列严格正负翻转 |

规则只使用动作及其之前的公开信息。请求明确列为待解释项目的对应专科记为 +1。仅重复已执行检查或体检类别的请求记为 −1。其他决策保留为未标注。留出集共 57,979 个有标签决策，其中 45,360 个正例、12,619 个负例。NCC 衡量这两类可核实行为与优势的对齐度。提前下诊断、替代诊断路径及其他检查是否必要，仍需盲法临床标注。

选型协议事先固定。开发集上按阶段最大化 RAC，要求 defining mismatch 不高于同阶段 v8、purity 及方向一致率不低于 v8，并在有动作标签的阶段要求 NCC ≥ 0。没有可行候选时报告该结果。各比率先汇总其分子、分母再相除。两种历史策略和各 seed 另行报告。区间用文章作单位做 2,000 次配对 bootstrap，同次重采样保留该文章所有 run 和更新中的决策。[冻结协议](../tools/anchor_evaluation/protocol.json)

## 复现与逐步核查

运行以下命令的工作目录为 `ICLR_Submission`，使用环境中安装了 PyTorch、PyArrow、Numba、SciPy 和 pandas 的 Python。GiGPO 特征可复用已校验的 `analysis/anchor_search_v5_20261207/features`。以下示例从原始档案重建两种来源，所需图片标识来自仓库配套的 `full_images_v4.tar`。

```powershell
$archive = '../runs/hf_telemetry_v7_seed1_seed2'
$dest = '../analysis/anchor_advantage_replay_20261208'
$tool = 'GRPO/tools/anchor_evaluation'
foreach ($arm in 'gigpo','grpo') {
    $models = 1..3 | ForEach-Object { "$arm-$_" }
    python GRPO/tools/anchor_rollouts.py --archive $archive --arm $arm --out "$dest/features"
    python "$tool/prepare.py" --archive $archive --features "$dest/features" --out "$dest/features" --models $models
    python "$tool/validate_history.py" --archive $archive --features "$dest/features" --fork ../verl-agent --out "$dest/verification" --models $models
    python "$tool/replay.py" --features "$dest/features" --states "$dest/features" --out "$dest/results" --fork ../verl-agent --models $models
    python "$tool/verify_decisions.py" --features "$dest/features" --states "$dest/features" --results "$dest/results" --fork ../verl-agent --models $models
}
python "$tool/report.py" --results "$dest/results" --report "$dest/report"
```

每个 run 的 `results/<run>/decisions.parquet` 保存逐决策的 v5 奖励、return、episode advantage、公共 reference、所有候选的 step 和 combined advantage，以及原始轨迹文件序号、字节偏移和 turn。按特征清单中的路径和偏移可读取原始 reasoning、action 和 observation。主表之外的切片包括训练阶段、原始策略、seed、病例难度、任务、动作类型及决策前是否已有 defining evidence。

历史复现独立于 v5 比较。对六个 run 的 31 个更新，使用旧 reward、旧 anchor、旧 gate 和各自的诊断加权重放。真实行剔除 padding 后共 93,206 步，按更新和回报分层与日志中的联合数值逐一匹配，93,206 步全部通过 0.0002 容差。历史日志使用随机轨迹标识且部分优势保留四位小数，因此此处校验的是含重复次数的联合分布。GiGPO seed 1 的前 32 个初始化更新只有分组日志，可校验局部优势与 episode 优势。其他有逐行账本的批次还校验 combined advantage。v5 主分析的全部 3,382,265 个 return 都经过独立核对，最大绝对差低于 0.00000001。用于折扣敏感性分析的实现与生产 trainer 在主折扣下的局部优势最大绝对差为 0.00000157。[运行校验清单](../../../analysis/anchor_advantage_replay_20261208/report/audit.json)

这些量度评估冻结轨迹上的局部信用分配。实际和 reference 优势共享目标行的已实现 return，仍受后续策略影响。历史 actor 使用 token-mean PPO，参数梯度还取决于 token、mask、概率比和 clipping。六个行为 run 的本地 telemetry 保存了标量优势及部分行的 response 长度，缺少逐 token 的旧 log probability、mask 和逐更新权重。本轮没有执行梯度重放或在线更新。诊断准确率、defining evidence 获取率、重复检查率和过早结诊率，需要同初始化、相同奖励和相同预算的在线对照来验证。
