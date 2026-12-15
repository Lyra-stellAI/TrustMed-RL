# GiGPO 2.0 训练

四组 anchor 消融的训练和验证均使用自适应提示。医生每回合都能看到已经取得的病史、检查结果、待解读图像和剩余预算。连续两轮检查或查体都只返回 `Tool unavailable.` 时，下一轮 workup 会提醒医生回顾已有信息。每次仍可选择最多 3 类。

## 医生实际看到的内容

| 情况 | 医生看到的反馈 |
| --- | --- |
| 本次超声调用无法交付内容 | `Tool unavailable.` |
| 本次皮肤查体调用无法交付内容 | `Tool unavailable.` |
| 一次申请超声和病理，只有病理有结果 | 超声一项显示 `Imaging/Ultrasonography: Tool unavailable.`，病理一项显示实际报告或图像。 |
| 报告明确写了阴性所见 | 显示报告中的阴性所见。 |
| 已开完本病例下一次干预前可申请的检查 | 最后一份检查回执之后，显示病历记载的干预或病情变化。 |
| 同一检查类别在干预前后各有一次独立测量 | 第一次开单先返回当前检查，再告知干预。医生可据此决定要不要复查。复查结果在病历对应时点另行申请。 |
| 图像已返回，但本次会诊无法提供书面解读 | 医生可以查看已收到的图像。会诊返回 `Tool unavailable.`。 |
| 检索没有文献或服务报错 | `<information>Tool unavailable.</information>`。错误详情和过滤计数只写入运行记录。 |

`Tool unavailable.` 只描述本次工具调用。整次调用都无法交付内容时，医生只收到这一句。模拟器在病例无法提供相应报告或图像时也会发出该状态，因此工具可用性仍可能与病例的记录模式相关。明确的正常、阴性或阳性所见均按报告原文显示。

新训练使用 `gpt-6-luna` 扮演模拟患者，提供开场陈述并回答病史问题。问诊阶段可以询问病史、结束问诊，或在当时的菜单允许时直接给出诊断。进入 workup 后，每回合可从 A4 的 82 类检查中选最多 3 类，或从 21 类查体中选最多 3 类。图像返回后可直接请求对应专科解读。唯一的弃答选项是 `abstention: out_of_knowledge`。病例没有图像交换和 integrity check 回合，奖励表没有 mismatch 项。

## 自适应提示和固定提示对照

| `PROMPT_MODE` | Workup 提示 |
| --- | --- |
| `adaptive`（默认） | 连续两轮已执行的检查或查体都只返回 `Tool unavailable.` 且没有图像时，下一轮 workup 额外显示 `Review the information obtained so far before choosing your next action.` 连续空查期间继续显示。收到部分结果、图像、病程更新或执行其他 workup 操作都会中断计数。 |
| `fixed`（单组对照） | 每回合使用相同的指令模板。 |

两组共享菜单、病例、奖励、选定的 anchor 和预算。提醒只读取医生已经看见的订单和回执。A4 选单模型也接收相同的中性回执。验证继承训练模式。运行记录保存实际提示、模型原始动作、工具执行动作、图像和提示版本，供 GiGPO 重放。

## 奖励和训练设置

新训练使用 v7 奖励。对正的诊断基础分 `S`，终局得分为 **S × (0.90 + 0.10 × C)**。每个病例按医生可以取得的证据选择一次覆盖率算法。

| 病例中可取得的证据 | 覆盖率 C |
| --- | --- |
| Defining 和 major 都有 | 0.75 × D + 0.25 × √M |
| 只有 defining | D，权重为 1 |
| 只有 major | √M，权重为 1 |
| 两者都没有，有 supportive | 已获得的 supportive 条数 / 可取得的 supportive 条数 |
| 三类都没有，有图像报告覆盖指标 | 按原 TrustMed 规则，专科已解读或随检查内联给出的书面报告数 / 应解读的图像记录数，上限为 1 |
| 四项均不可衡量 | 保留基础分 S，覆盖率记录为空 |

D 和 M 分别是已获得的 defining、major 证据占该类可取得证据的比例。只漏取证据不会触发下一级。计分范围包括 `5_Etiology_Dx` 内所有子阶段；只在其后出现的 finding 从分子和分母中一起剔除。同一 finding 有多个来源时，取得任一合格来源记一次。证据标注仅供评分使用。

按时间线核对可取得的证据后，训练集 4,529 人中，1,329 人同时有 defining 和 major，69 人只有 defining，637 人只有 major，494 人使用 supportive，1,851 人使用图像报告，149 人保留基础分。两套验证集分别为 115/7 和 280/35 人使用 defining/major 或图像报告。验证标注只包含 defining 和 major。

新课程只采样诊断和知识不足弃答两类任务，目标比例为 85% 和 15%，按每个训练块取整。P1–P4 逐步提高问诊、检查和检索上限。医生从病史进入 workup，需要时进入 conclude；收到图像后可以直接请求专科解读。已有 v6 运行按保存的版本、证据库和课程续跑。

GiGPO 默认使用 `v8_nocheck`，学习率为 `1e-6`。选择 `WORKUP_ANCHOR=v9` 新建 GiGPO 训练时，history 默认使用 `exact_only`。在同一采样任务内，决策前已知的完整 `fact_id` 集合相同才算精确匹配，开场事实也在集合内。该步骤至少要有一条其他 rollout 作为同伴才有局部优势。一次格式错误的医生回复扣 `0.01`。格式正确但因阶段、重复等规则被拒的回复，动作罚分为零。

新训练默认对医生选择、实际执行并返回 `Tool unavailable.` 的每个检查或查体类别扣 `0.0001`。例如，同一回合申请三类检查，两类返回报告、一类不可用，该步扣 `0.0001`。正常、阴性或阳性结果，以及仅由 A4 添加的类别，均收取零费用。费用计入 GiGPO 折扣前的单步奖励。v7 的诊断和证据覆盖决定 episode 奖励。`PENALIZE_UNAVAILABLE_ORDERS=0` 可运行零费用对照。续训沿用原运行的设置，早期运行按零费用处理。

## 代码与病例包

本目录含训练入口、环境、A4 选单模型、奖励、检索服务及 verl-agent 补丁。仓库根目录的 [data/rl](../../data/rl) 提供训练、验证、扩展验证、证据评分和病例图像的 Parquet。数据集的结构、提取模型和病例数见[仓库说明](../../README.md)。

## 运行

以下命令在已安装本项目补丁的 Linux 训练机上运行。先在仓库中执行 git lfs pull。启动器首次运行时会校验 Parquet，并在本地缓存还原训练输入。用 GIGPO_V2_CACHE_DIR 选择缓存目录。已有兼容病例包的机器也可设置 A4_SOURCE。

```bash
cd /workspace/verl-agent
PROJECT=/workspace/TrustMed-RL/ICLR_Submission
export SEED_IDX=2 SFT_CKPT=/workspace/ckpts/sft8b_seed2
export SEARCH_URL=http://127.0.0.1:8130

bash "$PROJECT/GiGPO_v2/train.sh" --check
bash "$PROJECT/GiGPO_v2/train.sh"
```

单独运行固定提示对照时，使用同一份初始权重和同一 seed，默认写入独立的运行目录。

```bash
PROMPT_MODE=fixed SEED_IDX=2 bash "$PROJECT/GiGPO_v2/train.sh"
```

`--check` 会校验病例、两套验证池、检查菜单、A4 模型、证据评分文件和图像资源。已有 checkpoint 的评估和续跑会核对运行时记录的环境、提示模式和代码摘要。医生队列及奖励的 CPU 回放测试见 [test_training.py](tests/test_training.py)。

## History 与 workup 的四组消融

四组都训练 GiGPO。两个问诊粒度分别与两个 workup 版本配对。`anchor_ablation.sh` 为四组统一设置 `PROMPT_MODE=adaptive`。四组共用初始 SFT checkpoint、患者池、C1 采样日程、检查菜单与回合预算。沿用同一结论阶段 anchor 和 v7 奖励，`ρ=0.10`。符合诊断加权条件的正向 episode advantage 在归一化后乘以 `DX_ADV_SCALE=1.2`，步骤优势权重为 `STEP_ADV_W=1.0`。

| 组 | `HISTORY_ARM` | `WORKUP_ANCHOR` |
| --- | --- | --- |
| A | `exact_only` | `v8` |
| B | `overlap_2_of_3` | `v8` |
| C | `exact_only` | `v9` |
| D | `overlap_2_of_3` | `v9` |

### 病史 anchor 粒度消融

`exact_only` 要求同一患者任务内另一条 rollout 在行动前已知的完整 `fact_id` 集合相同。`overlap_2_of_3` 先找精确同伴。只有找不到时，才考虑开场已知事实相同、当前事实数相同、剩余问诊预算相同的其他 rollout，且两边开场后新增事实的交集占并集至少 2/3。两种规则下，缺少独立同伴的问诊步骤局部优势为零。

v8 把行动前已收到的材料按五类记录数、图像书面报告数和待解读图像标志分组，计数档位为 0、1、2、3+。v9 在同一患者任务和病例版本内，要求已开单且已返回正式所见的结果 ID 集合和剩余 workup 轮数均相同。两个版本都只使用当前动作之前可见的信息。v8 可以跨剩余预算比较，v8/v9 之间的效果包含结果表示、图像状态和预算匹配的差异。医生在四组中都看到自己实际问到的病史。[Workup 分组实现](core/sp_consult.py)

### 配对训练

四组共用一台配有 4 张 NVIDIA B300 的 Linux 训练机，顺序训练。每组从同一份 seed 2 SFT 权重起步，环境和课程采样的主随机种子均为 `20260815`。每组计划 256 次更新，每次 16 个任务，每个任务 9 条 rollout。设置检索服务地址、模拟患者与评分服务的访问凭据，以及机器的实际费率 `BOX_USD_PER_H` 和每组预算 `MAX_USD`。[四组训练入口](anchor_ablation.sh)

初始模型为 `andyjoecn/TrustMed-SFT-seed2-Qwen3VL-8B`，固定版本 `80ca62b2e5470baaa7d911710c36989424e5003d`。使用仓库根目录下的合并权重。已挂载这份模型的机器可直接设置 `SFT_CKPT`。新机器可用下方的 `hf download` 获取同一版本。[Seed 2 SFT 模型](https://huggingface.co/andyjoecn/TrustMed-SFT-seed2-Qwen3VL-8B/tree/80ca62b2e5470baaa7d911710c36989424e5003d)

```bash
cd /workspace/verl-agent
export PROJECT=/workspace/TrustMed-RL/ICLR_Submission
export GRPO_HOME="$PROJECT/GiGPO_v2"
export SFT_CKPT=/workspace/ckpts/sft8b_seed2
hf download andyjoecn/TrustMed-SFT-seed2-Qwen3VL-8B \
  --revision 80ca62b2e5470baaa7d911710c36989424e5003d \
  --exclude 'lora_adapter/*' --local-dir "$SFT_CKPT"
python3 "$GRPO_HOME/core/verl_integration/patch_fork.py" --fork "$PWD"
python3 "$GRPO_HOME/core/verl_integration/patch_fork_extra.py" --fork "$PWD"
export SEARCH_URL=http://127.0.0.1:8130
SEED_IDX=2 NGPU=4 bash "$PROJECT/GiGPO_v2/anchor_ablation.sh" --check
SEED_IDX=2 NGPU=4 bash "$PROJECT/GiGPO_v2/anchor_ablation.sh"
```

原训练的运行记录为 `SEED_IDX=2`，对应代码版本为 `b1114ebddd6afbaf468f9640daf582ca276e13f8`。该版启动器传入 `env.seed=20260815` 和 `+curriculum.seed=20260815`。本矩阵固定使用相同映射，启动时打印 `MASTER_SEED`，每组在 `launch_knobs.json` 中记录实际数值。[种子映射](launch/seed.sh)

`--check` 应为四组分别打印 `environment=gigpo_v2_adaptive`、`DX_ADV_SCALE=1.2` 和 `STEP_ADV_W=1.0`。`RUN_DIR` 是输出父目录，默认 `/workspace/runs`。新运行的子目录以 `gigpo_v2_anchor_2x2_adaptive_` 开头，后接 workup、history 和 seed。续跑单组时，用 `train.sh` 指定该组的 checkpoint，沿用保存的提示模式。

对同一 seed、同一批留出患者，B−A 和 D−C 分别给出两种 workup 下放宽 history 的收益。C−A 和 D−B 给出两种 history 下更换 workup 的收益。用 (D−C)−(B−A) 衡量两者的交互。预先固定主要终点为可诊断患者的最终诊断准确率，同时记录开场后新增 defining 证据、进入 workup 的比例与首个行动、每次正确诊断对应的已返回检查数。检查按同一患者已开单且实际返回的不同结果 ID 计。按种子报告配对差，确认时在同一批留出患者上按来源文章聚类计算区间。

## 采集计时与问诊调度

每次采集结束后，训练程序在 `$RUN_DIR/ckpt/rollout_timing.jsonl` 写一行，记录这次采集的时间去向：整理输入（聊天模板、分词、图像处理）、医生产生回复（vLLM）、等待患者或工具回应、环境重置、唤醒和释放引擎。各段相加等于采集总用时。同一行还记录引擎调用次数、提交的行数、每个病例每步的用时，以及完成了多少个完整的九次问诊组、折合每小时多少组。`ready` 下模型和患者同时工作，等待时间因此分成三段：只在等医生回复、只在等患者或工具、两者同时在等（`both_at_once`，`turns` 和 `legacy` 下恒为 0）。比较不同调度时不要比前两段，要比 `worker_utilisation`（GPU 用在生成回复上的时间占采集用时的比例，三种调度口径相同）和每小时完成的组数。

采集期间医生权重不变，vLLM 在采集开头唤醒一次，结束后释放一次。每回合只把仍在问诊的病例发给模型。医生回复相同时，交给训练的数据与原回合循环逐行相同，这一点已在本地用脚本化的引擎核对。

| `ROLLOUT_SCHEDULE` | 调度方式 |
| --- | --- |
| `turns`（默认） | 所有仍在问诊的病例同步进入下一回合。 |
| `ready` | 异步问诊。某个病例的患者或工具一回应，它就可以进入下一回合，不必等同批最慢的病例。每张 GPU 空闲时接走当时已就绪的病例，一次不超过自己的份额（仍在问诊的病例数 ÷ GPU 数）。 |
| `legacy` | 原回合循环，按同样方式计时，用作对照和回退。 |

`ready` 下每张 GPU 一次处理一批：一批发出后，这张 GPU 要等这批里最长的回复写完才空出来。所以空闲的 GPU 在三种情况下发车：没有病例在等患者或工具；已就绪的病例够它的份额；最早就绪的病例已经等了一段时间。这段时间取本次采集里一次回复的中位用时除以 GPU 数，下限是 `ROLLOUT_LINGER_S`（默认 0.25 秒）。只有一条通道时，`ready` 等于给 `turns` 加一个期限：慢病例超过一次回复的用时还没回来，其余病例先走。

`ROLLOUT_ENGINE_SESSION=0` 恢复每次调用各自唤醒引擎；此时 `ready` 不单独调用某一张 GPU，整组 GPU 作为一条通道。`ROLLOUT_LINGER_S` 取 0 到 600 秒。`ROLLOUT_TIMING=<路径>` 更换计时文件，`off` 不写；路径须是绝对路径，只含字母、数字和 `/ . _ - : @ +`，因为它作为配置覆盖项传给训练程序，其他字符会被当成语法。启动器在加载模型前检查这四个开关，把它们同时写进训练配置（`+env.rollout_schedule` 等）和 `launch_knobs.json`，续跑时可以更换，不改变训练数据的含义。已有的 verl-agent 目录需要重新运行一次 `patch_fork.py` 和 `patch_fork_extra.py`，启动器会拒绝没有 Patch 30 的目录。

某个病例用完 `env.max_steps` 个回合仍没有结论时，采集停止并指出是哪个病例。这个上限高于环境自身的回合上限，正常运行不会碰到；原回合循环也在同一处停止，只是报错信息是 `KeyError: 'won'`。连续 300 秒没有任何医生回复或患者回应返回时，采集不停止，日志打印一行 `[rollout] still waiting`，写明有多少次引擎调用和多少个患者或工具步骤还没返回，之后每 300 秒再打印一次，用来区分卡死和单纯的慢。

```bash
python3 "$GRPO_HOME/tools/rollout_timing.py" /workspace/runs/<运行目录> [更多运行目录] --turns
```

报告按运行给出各阶段占采集用时的比例（`both` 一列是模型和患者同时在等的时间，只有 `ready` 不为 0）、GPU 用在生成回复上的时间占比（`GPU busy`）、各回合等待慢于中位病例的时间（`wait>median`）和每小时完成的完整问诊组数（`groups/h`，只计采集用时）。给出多个运行目录时，只比较它们共有的训练步。C1 日程不按结果调整抽样，同一 seed 的同一步使用相同的病例，因此可以在同一批 seed 2 病例上比较 `legacy`、`turns` 和 `ready`。`wait>median` 占比高时，`ready` 才可能更快；GPU 只有一两张时它可能不比 `turns` 快。三种调度尚未在 GPU 训练机上实测。第一次上机先用 `VAL_ONLY=1` 和一个小的 `VAL_POOL` 各跑一次验证采集：`turns`、`ready`、`ready` 加 `ROLLOUT_ENGINE_SESSION=0`，两张 GPU 就能走到每条路径。每次看日志里的 `[rollout]` 一行；如果出现 `[rollout] still waiting` 且同一次引擎调用几分钟不返回，说明单独调用某张 GPU 的那条路径在这台机器上不通，改用 `ROLLOUT_SCHEDULE=turns`。
