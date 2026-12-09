# GiGPO 2.0 训练

主实验默认使用固定提示。医生每回合都能看到已经取得的病史、检查结果、待解读图像和剩余预算。连续空查不会改变操作指令。这样可以检验策略自己如何处理信息不足，避免把环境额外给出的提醒当成诊断能力。

## 医生实际看到的内容

| 情况 | 医生看到的反馈 |
| --- | --- |
| 本次超声调用无法交付内容 | `Tool unavailable.` |
| 本次皮肤查体调用无法交付内容 | `Tool unavailable.` |
| 一次申请超声和病理，只有病理有结果 | 超声一项显示 `Imaging/Ultrasonography: Tool unavailable.`，病理一项显示实际报告或图像。 |
| 报告明确写了阴性所见 | 显示报告中的阴性所见。 |
| 图像已返回，但本次会诊无法提供书面解读 | 医生可以查看已收到的图像。会诊返回 `Tool unavailable.`。 |
| 检索没有文献或服务报错 | `<information>Tool unavailable.</information>`。错误详情和过滤计数只写入运行记录。 |

`Tool unavailable.` 只描述本次工具调用。整次调用都无法交付内容时，医生只收到这一句。模拟器在病例无法提供相应报告或图像时也会发出该状态，因此工具可用性仍可能与病例的记录模式相关。明确的正常、阴性或阳性所见均按报告原文显示。

新训练使用 `gpt-6-luna` 扮演模拟患者，提供开场陈述并回答病史问题。问诊阶段可以询问病史、结束问诊，或在当时的菜单允许时直接给出诊断。进入 workup 后，每回合可从 A4 的 82 类检查中选最多 3 类，或从 21 类查体中选最多 3 类。图像返回后可直接请求对应专科解读。唯一的弃答选项是 `abstention: out_of_knowledge`。病例没有图像交换和 integrity check 回合，奖励表没有 mismatch 项。

## 固定提示和自适应对照

| `PROMPT_MODE` | Workup 提示 |
| --- | --- |
| `fixed`（默认） | 每回合使用相同的指令模板。 |
| `adaptive` | 当紧邻的前两个 workup 决策都是已执行的检查或查体，且所有项目都只返回空回执，下一次 workup 提示额外显示一句 `Review the information obtained so far before choosing your next action.` 连续空查期间继续显示。任何其他 workup 决策都会中断计数。 |

两组共享菜单、病例、奖励、选定的 anchor 和预算。提醒只读取医生已经看见的订单和回执。A4 选单模型也接收相同的中性回执。验证继承训练模式。运行记录保存实际提示、模型原始动作、工具执行动作、图像和提示版本，供 GiGPO 重放。

## 奖励和训练设置

沿用 `GRPO/core/key_evidence.py` 的 v6 奖励。D 和 M 分别是本病例可取得的 defining 和 major 证据中已经获得的比例。两类都有时，覆盖得分为 **0.75 × D + 0.25 × √M**。正确诊断的基础得分乘以 **0.90 + 0.10 × 覆盖得分**。只有一类可取得时，该类占全部权重。两类都无可取得证据时，使用基础得分。

GiGPO 默认使用 `v8_nocheck`，学习率为 `1e-6`。选择 `WORKUP_ANCHOR=v9` 新建 GiGPO 训练时，history 默认使用 `exact_only`。在同一采样任务内，决策前已知的完整 `fact_id` 集合相同才算精确匹配，开场事实也在集合内。该步骤至少要有一条其他 rollout 作为同伴才有局部优势。一次格式错误的医生回复扣 `0.01`。格式正确但因阶段、重复等规则被拒的回复，以及正常受理的空检查，动作罚分均为零。

## 运行

以下是已安装本项目补丁的 Linux 训练机示例。病例包和图像默认读取 `GRPO/data/rl_reextracted_20261208/`。若数据单独挂载，将 `A4_SOURCE` 设为包含 `a4_training/`、`sources/` 和 `media/` 的目录。将下列路径替换为本机的代码目录、对应 seed 的 SFT checkpoint 和检索服务地址，从训练使用的 verl-agent checkout 启动。

```bash
cd /workspace/verl-agent
PROJECT=/workspace/TrustMed-RL/ICLR_Submission
export SEED_IDX=2 SFT_CKPT=/workspace/ckpts/sft8b_seed2
export SEARCH_URL=http://127.0.0.1:8131

bash "$PROJECT/GiGPO_v2/train.sh" --check
bash "$PROJECT/GiGPO_v2/train.sh"
```

自适应对照使用同一份初始权重和同一 seed，默认写入独立的运行目录。

```bash
PROMPT_MODE=adaptive SEED_IDX=2 bash "$PROJECT/GiGPO_v2/train.sh"
```

`--check` 会校验病例、两套验证池、检查菜单、A4 模型、证据评分文件和图像资源。已有 checkpoint 的评估和续跑会核对运行时记录的环境、提示模式和代码摘要。医生队列及奖励的 CPU 回放测试见 [test_training.py](tests/test_training.py)。

## History 与 workup 的四组消融

四组都训练 GiGPO。两个问诊粒度分别与两个 workup 版本配对。每个 seed 下四组共用初始 SFT checkpoint、患者池、C1 采样日程、固定提示、检查菜单与回合预算。沿用同一结论阶段 anchor、v6 奖励、`ρ=0.10`、`DX_ADV_SCALE=2.0` 和步骤权重 1。

| 组 | `HISTORY_ARM` | `WORKUP_ANCHOR` |
| --- | --- | --- |
| A | `exact_only` | `v8` |
| B | `overlap_2_of_3` | `v8` |
| C | `exact_only` | `v9` |
| D | `overlap_2_of_3` | `v9` |

### 病史 anchor 粒度消融

`exact_only` 要求同一患者任务内另一条 rollout 在行动前已知的完整 `fact_id` 集合相同。`overlap_2_of_3` 先找精确同伴。只有找不到时，才考虑开场已知事实相同、当前事实数相同、剩余问诊预算相同的其他 rollout，且两边开场后新增事实的交集占并集至少 2/3。两种规则下，缺少独立同伴的问诊步骤局部优势为零。[病史粒度回放](../../analysis/history_granularity_ablation_20261209/report.md)

v8 把行动前已收到的材料按五类记录数、图像书面报告数和待解读图像标志分组，计数档位为 0、1、2、3+。v9 在同一患者任务和病例版本内，要求已开单且已返回正式所见的结果 ID 集合和剩余 workup 轮数均相同。两个版本都只使用当前动作之前可见的信息。v8 可以跨剩余预算比较，v8/v9 之间的效果包含结果表示、图像状态和预算匹配的差异。医生在四组中都看到自己实际问到的病史。[Workup 分组实现](../GRPO/core/sp_consult.py) · [患者轨迹实例](../../analysis/v9_workup_entry_history_20261209/report.md)

### 配对训练

四组共用一台配有 4 张 NVIDIA B300 的 Linux 训练机，顺序训练。每组从同一份 seed 2 SFT 权重起步，环境和课程采样的主随机种子均为 `20260815`。每组计划 256 次更新，每次 16 个任务，每个任务 9 条 rollout。先将准备好的病例包挂载到 `A4_SOURCE`，设置检索服务地址、模拟患者与评分服务的访问凭据，以及机器的实际费率 `BOX_USD_PER_H` 和每组预算 `MAX_USD`。[四组训练入口](anchor_ablation.sh)

初始模型为 `andyjoecn/TrustMed-SFT-seed2-Qwen3VL-8B`，固定版本 `80ca62b2e5470baaa7d911710c36989424e5003d`。使用仓库根目录下的合并权重。已挂载这份模型的机器可直接设置 `SFT_CKPT`。新机器可用下方的 `hf download` 获取同一版本。[Seed 2 SFT 模型](https://huggingface.co/andyjoecn/TrustMed-SFT-seed2-Qwen3VL-8B/tree/80ca62b2e5470baaa7d911710c36989424e5003d)

```bash
cd /workspace/verl-agent-a4-v8
export PROJECT=/workspace/TrustMed-RL/ICLR_Submission
export GRPO_HOME="$PROJECT/GRPO"
export SFT_CKPT=/workspace/ckpts/sft8b_seed2
hf download andyjoecn/TrustMed-SFT-seed2-Qwen3VL-8B \
  --revision 80ca62b2e5470baaa7d911710c36989424e5003d \
  --exclude 'lora_adapter/*' --local-dir "$SFT_CKPT"
python3 "$GRPO_HOME/core/verl_integration/patch_fork.py" --fork "$PWD"
python3 "$GRPO_HOME/core/verl_integration/patch_fork_extra.py" --fork "$PWD"
export SEARCH_URL=http://127.0.0.1:8131
SEED_IDX=2 NGPU=4 bash "$PROJECT/GiGPO_v2/anchor_ablation.sh" --check
SEED_IDX=2 NGPU=4 bash "$PROJECT/GiGPO_v2/anchor_ablation.sh"
```

原训练的运行记录为 `SEED_IDX=2`，对应代码版本为 `b1114ebddd6afbaf468f9640daf582ca276e13f8`。该版启动器传入 `env.seed=20260815` 和 `+curriculum.seed=20260815`。本矩阵固定使用相同映射，启动时打印 `MASTER_SEED`，每组在 `launch_knobs.json` 中记录实际数值。[种子映射](../GRPO/launch/seed.sh)

`RUN_DIR` 是输出父目录，默认 `/workspace/runs`。每组按 workup、history 和 seed 写入独立子目录。整套命令从新的运行目录起步。中断后续跑单组时，用 `train.sh` 指定该组的配置和 checkpoint。

对同一 seed、同一批留出患者，B−A 和 D−C 分别给出两种 workup 下放宽 history 的收益。C−A 和 D−B 给出两种 history 下更换 workup 的收益。用 (D−C)−(B−A) 衡量两者的交互。预先固定主要终点为可诊断患者的最终诊断准确率，同时记录开场后新增 defining 证据、进入 workup 的比例与首个行动、每次正确诊断对应的已返回检查数。检查按同一患者已开单且实际返回的不同结果 ID 计。按种子报告配对差，确认时在同一批留出患者上按来源文章聚类计算区间。[四组离线结果](../../analysis/history_workup_factorial_20261209/report.md)
