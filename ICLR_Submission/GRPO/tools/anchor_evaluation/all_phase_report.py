"""Pool ratio numerators, exact group histograms and episode coverage across archived runs."""

import json

import numpy as np
import pandas as pd

from all_phase_inputs import CACHE, EP, MANIFEST, OUT, ROOT, stem
from all_phase_metrics import GROUP, INDEX, PHASES, RATES, STATS

MAIN = "main_training"
HYBRID = "v9_v8_other"
ALGOS = ("gigpo", "grpo")


def rollup(f, index, fields):
    return f.groupby(index, sort=False, as_index=False)[fields].sum()


def scopes(f):
    cohort = np.where(f.stage == "warm_start", "warm_start", np.where(f.variant == "main", MAIN, f.variant))
    pieces = [f.assign(cohort=cohort)]
    common_keys = f[f.key != "v9_archived_mean_norm"] if "key" in f else f
    pieces.append(common_keys.assign(cohort="all_archive"))
    return pd.concat(pieces, ignore_index=True)


def add_all(f, field, label="all"):
    return pd.concat([f, f.assign(**{field: label})], ignore_index=True)


def rates(f):
    for label, (num, den) in RATES.items():
        f[label] = f[num] / f[den].replace(0, np.nan)
    f["agreement_when_both_material"] = f.aligned / (f.aligned + f.opposed).replace(0, np.nan)
    return f


def group_metadata(hist, index):
    rows = []
    for values, part in hist.groupby(index, sort=False):
        n, total = part.groups.sum(), part.decisions.sum()
        frequency = part.groupby("rows_per_group")["groups"].sum()
        cumulative = frequency.sort_index().cumsum()
        data = dict(
            groups=n,
            grouped_decisions=total,
            mean_rows_per_group=total / n,
            mean_unique_rollouts_per_group=(part.groups * part.rollouts_per_group).sum() / n,
            max_rows_per_group=part.rows_per_group.max(),
            max_unique_rollouts=part.rollouts_per_group.max(),
            repeated_rollout_groups=int(
                part.loc[part.rows_per_group > part.rollouts_per_group, "groups"].sum()
            ),
            unresolved_groups=int(part.loc[part.unresolved_group, "groups"].sum()),
        )
        for suffix, col in (("rows", part.rows_per_group), ("rollouts", part.rollouts_per_group)):
            for label, mask in (
                ("1", col == 1),
                ("2", col == 2),
                ("3_4", col.between(3, 4)),
                ("5_9", col.between(5, 9)),
                ("10_plus", col >= 10),
            ):
                data[f"groups_{suffix}_{label}"] = int(part.loc[mask, "groups"].sum())
        for label, q in (("median", 0.5), ("p90", 0.9)):
            data[label + "_group_size"] = int(cumulative.index[np.searchsorted(cumulative.to_numpy(), q * n)])
        rows.append(dict(zip(index, values), **data))
    return pd.DataFrame(rows)


def md(headers, lines):
    return "\n".join(
        "| " + " | ".join(map(str, line)) + " |" for line in [headers, ["---"] * len(headers), *lines]
    )


def percent(number):
    return f"{number * 100:.2f}%"


def report(data, scope, audit):
    idx = data.set_index(["cohort", "algorithm", "key", "phase", "split"])

    def r(arm, phase="all", key=HYBRID, cohort=MAIN, split="all"):
        return idx.loc[(cohort, arm, key, phase, split)]

    def clinical_table(cohort, phases=("all",), key=HYBRID):
        body = []
        for a in ALGOS:
            for ph in phases:
                row = r(a, ph, key, cohort)
                body.append(
                    [
                        a,
                        ph,
                        f"{int(row.n):,}",
                        percent(row.defining_mismatch),
                        percent(row.training_weighted_purity),
                        percent(row.nonzero_coverage),
                        percent(row.sign_agreement),
                        percent(row.combined_agreement),
                        percent(row.reliable_coverage),
                    ]
                )
        return md(
            [
                "行为轨迹",
                "阶段",
                "决策数",
                "Defining 错配",
                "训练加权纯度",
                "非零步骤优势",
                "步骤同向",
                "合并同向",
                "可靠覆盖",
            ],
            body,
        )

    base = (
        scope.groupby(["algorithm", "variant", "stage"], sort=False)[
            ["total", "scored", "legacy_corruption", "legacy_mismatch_exit"]
        ]
        .sum()
        .reset_index()
    )
    accounting = md(
        ["算法", "运行", "阶段", "归档 episodes", "可计分", "旧版 corruption", "旧版 mismatch 退出"],
        [
            [
                x.algorithm,
                x.variant,
                x.stage,
                *[
                    f"{int(getattr(x, k)):,}"
                    for k in ("total", "scored", "legacy_corruption", "legacy_mismatch_exit")
                ],
            ]
            for x in base.itertuples()
        ],
    )
    groups = []
    for a in ALGOS:
        for ph in ("all", *PHASES):
            row = r(a, ph)
            groups.append(
                [
                    a,
                    ph,
                    f"{int(row.groups):,}",
                    *[
                        percent(row[f"groups_rows_{b}"] / row.groups)
                        for b in ("1", "2", "3_4", "5_9", "10_plus")
                    ],
                    f"{row.mean_unique_rollouts_per_group:.2f}",
                    percent(row.independent_decision_coverage),
                ]
            )
    comparisons = []
    for a in ALGOS:
        for key in ("v8_all", HYBRID):
            row = r(a, "workup", key)
            comparisons.append(
                [
                    a,
                    "v8 持有数量" if key == "v8_all" else "累计结果 ID 与预算",
                    percent(row.defining_mismatch),
                    percent(row.training_weighted_purity),
                    percent(row.nonzero_coverage),
                    percent(row.sign_agreement),
                    percent(row.agreement_when_both_material),
                    f"{int(row.aligned):,} / {int(row.n):,}",
                    percent(row.reliable_coverage),
                ]
            )
    original, extended, ep_rows = [], [], []
    for a in ALGOS:
        for ph in ("history", "conclusion", "all"):
            x, y = r(a, ph), r(a, ph, "v9_logged_other")
            original.append(
                [
                    a,
                    ph,
                    percent(x.reliable_coverage),
                    percent(y.reliable_coverage),
                    percent(x.training_weighted_purity),
                    percent(y.training_weighted_purity),
                ]
            )
        for ph in ("all", "workup", "workup_before_first", "workup_after_result"):
            x = r(a, ph)
            ep_rows.append(
                [
                    a,
                    ph,
                    f"{int(x.episodes_aligned):,} / {int(x.episodes):,}",
                    percent(x.episode_reliable_coverage),
                    percent(x.reliable_coverage),
                ]
            )
    for cohort in ["warm_start", "B-uniform", "C1-sampler-off", "C3-flat", "meannorm"]:
        row = r("gigpo", cohort=cohort)
        extended.append(
            [
                cohort,
                f"{int(row.episodes):,}",
                f"{int(row.n):,}",
                percent(row.training_weighted_purity),
                percent(row.nonzero_coverage),
                percent(row.sign_agreement),
                percent(row.combined_agreement),
                percent(row.reliable_coverage),
            ]
        )
    mean_run = r("gigpo", key="v9_archived_mean_norm", cohort="meannorm")
    archive_groups = []
    for a in ALGOS:
        row = r(a, cohort="all_archive")
        archive_groups.append(
            [
                a,
                f"{int(row.groups):,}",
                *[percent(row[f"groups_rows_{b}"] / row.groups) for b in ("1", "2", "3_4", "5_9")],
                f"{row.mean_unique_rollouts_per_group:.2f}",
                percent(row.independent_decision_coverage),
            ]
        )
    native = r("grpo", key="native_grpo")
    gwork = r("gigpo", "workup")
    gbase = r("gigpo", "workup", "v8_all")
    lines = [
        "# GiGPO 与 GRPO 全阶段 anchor 回放",
        "",
        f"归档去除被后续训练替代的旧记录后有 {int(scope.total.sum()):,} 条 episode，"
        f"其中 {int(scope.scored.sum()):,} 条可使用新提取的病人证据和 v6 奖励。"
        f"六个主训练运行贡献 {int(r('gigpo').episodes + r('grpo').episodes):,} 条。"
        "每个决策属于实际执行时所在阶段，直接在 workup 提交诊断也归入 workup。",
        "",
        f"GiGPO 主运行的 workup 中，精确 key 令临床纯度从 {percent(gbase.training_weighted_purity)} 升至 "
        f"{percent(gwork.training_weighted_purity)}。可靠覆盖从 {percent(gbase.reliable_coverage)} 降至 "
        f"{percent(gwork.reliable_coverage)}，这相当于少了 {int(gbase.aligned - gwork.aligned):,} 个与参考同向的步骤。",
        "",
        "## 六个主运行的全部决策",
        "",
        clinical_table(MAIN, ("all", *PHASES)),
        "",
        "GiGPO 和 GRPO 两列行为数据都按同一 GiGPO 步骤估计器重放。原生 GRPO 仅使用 episode 优势，"
        f"步骤非零和可靠覆盖均为 0%，其训练方向与同一合并参考的符合率为 {percent(native.combined_agreement)}。",
        "",
        "## 分组规模和独立 rollout",
        "",
        md(
            [
                "轨迹",
                "阶段",
                "组数",
                "1 步",
                "2 步",
                "3–4 步",
                "5–9 步",
                "10+ 步",
                "平均独立 rollout / 组",
                "有另一 rollout 的决策",
            ],
            groups,
        ),
        "",
        "规模分布以组数为分母，最后一列以决策数为分母。上表的混合 key 逐组核验了六个主运行中每条 rollout 最多贡献一次，"
        "因此组大小分布同时也是独立 rollout 数分布。无法唯一确认已获全部结果的 workup 行逐行隔离，"
        f"GiGPO 共 {int(r('gigpo', 'workup').unbound):,} 行，GRPO 共 {int(r('grpo', 'workup').unbound):,} 行。",
        "",
        "## 与原 v8 的同轨迹比较",
        "",
        md(
            [
                "轨迹",
                "workup key",
                "Defining 错配",
                "纯度",
                "非零",
                "步骤同向",
                "双方有方向时同向",
                "可靠步数 / 全部 workup 步",
                "可靠覆盖",
            ],
            comparisons,
        ),
        "",
        f"主运行 workup 决策中，GiGPO 仅有 {percent(audit['main_workup_defining_seen']['gigpo'] / gwork.n)}、"
        f"GRPO 仅有 {percent(audit['main_workup_defining_seen']['grpo'] / r('grpo', 'workup').n)} 已经看到至少一项 defining 证据。"
        "两条轨迹的 defining 集合都为空时，错配记为零。训练加权纯度还核对其他已见材料和可选动作。",
        "",
        "## History 和 conclusion 的原始 key",
        "",
        "主表采用当前无 integrity gate 环境继承的 v8。history 使用已消耗的问诊次数。conclusion 使用五类已持有记录的数量、"
        "已获图像报告数、未读图像和结论重试标志，数量封顶为 3。以下另用归档每个动作自带的原始 anchor 字符串复算这两个阶段。"
        "两个口径都只在 workup 换入累计已获正式结果 ID 集合和准确剩余预算。所有分组均限制在同一采样任务与病人。",
        "",
        md(
            ["轨迹", "阶段", "继承 v8 可靠覆盖", "归档原 key 可靠覆盖", "继承 v8 纯度", "归档原 key 纯度"],
            original,
        ),
        "",
        "按日志保存的原始 history 和 conclusion key 计算，完整临床与信号指标如下。",
        "",
        clinical_table(MAIN, ("history", "conclusion", "all"), "v9_logged_other"),
        "",
        "## 获得至少一次可靠步骤信号的 episode",
        "",
        md(["轨迹", "阶段", "至少一次 / 进入该阶段的 episode", "episode 覆盖", "决策覆盖"], ep_rows),
        "",
        "## 全部归档及实验分支",
        "",
        accounting,
        "",
        "corruption 和 mismatch 退出使用旧版 integrity gate，当前无 gate 奖励没有对应结局。"
        "可计分 episode 的全部非 gate 决策均纳入，包括零证据、错误诊断、有效弃答、格式错误和零优势。"
        "相同原始采样组、checkpoint、seed 与运行各自隔离。上游被新 checkpoint 覆盖的日志副本不重复计数。",
        "",
        clinical_table("all_archive", ("all", *PHASES)),
        "",
        md(
            [
                "全归档轨迹",
                "组数",
                "1 步",
                "2 步",
                "3–4 步",
                "5–9 步",
                "平均独立 rollout / 组",
                "有另一 rollout 的决策",
            ],
            archive_groups,
        ),
        "",
        md(["GiGPO 来源", "episode", "决策", "纯度", "非零", "步骤同向", "合并同向", "可靠覆盖"], extended),
        "",
        f"上表各运行统一使用待评估的均值与标准差归一化。按 meannorm 消融本身的仅减均值估计器重放时，"
        f"该分支的可靠覆盖为 {percent(mean_run.reliable_coverage)}，合并同向为 {percent(mean_run.combined_agreement)}。",
        "",
        "## 八项指标的分母",
        "",
        "1. **Group size distribution** 按采样任务与 anchor 计组。每组统计决策行数，直方图按组计权。",
        "2. **Unique rollouts per group** 逐组去重 rollout，再计算平均值和完整分布。有独立同伴的决策覆盖逐决策计权。",
        "3. **Defining evidence mismatch** 对每个有参考且组内还有其他决策的步骤，计算其同组其他行与它已见 defining ID 集合不同的比例，再按决策平均。",
        "4. **Training-weighted purity** 同一分母下，统计同组其他决策符合临床可比条件的比例。每个同伴决策按其在步骤 baseline 中实际出现的次数计权。CSV 另附把自身也计入 baseline 的两个比例。",
        "5. **Nonzero advantage coverage** 分子为局部优势绝对值大于 0.000001 的决策，分母为全部被评估的决策。",
        "6. **Advantage sign agreement** 临床参考至少有两条其他 rollout 支持，并且其优势绝对值大于 0.05 时可判方向。分子为候选也超过 0.05 且同号的决策，分母为参考可判方向的决策。候选沉默计入分母。另列双方均可判方向时的同向率。",
        "7. **Combined advantage agreement** 比较训练的 episode 加步骤优势与换成临床参考步骤优势后的方向。分母要求临床参考至少有两条其他 rollout、参考合并优势绝对值大于 0.05。",
        "8. **Reliable advantage coverage** 分子与步骤同向率相同，分母换为全部决策。另行统计每条 episode 是否至少有一步满足条件。",
        "",
        "临床参照在原始采样任务及阶段内，要求已见 defining 集合相同、已见证据加权 Jaccard ≥ 0.75、可用动作类型、待解读专科与重试状态相同，阶段与搜索预算相差各最多 1。"
        "每条其他 rollout 先在其匹配决策内求均值，再给每条 rollout 相同权重。这是基于病历和回报的离线参照，临床专家没有对每步作出最优动作标注。",
        "",
        "训练回报使用 v6 证据覆盖奖励，defining 证据按线性比例计分，major 证据按覆盖比例的平方根计分。ρ = 0.10，γ = 0.99，保留各步动作惩罚，步骤权重 1，标准差下限 0.125。"
        "合并方向主列使用归档的正向诊断 episode 优势放大系数，主训练与消融为 1.2，warm-start 为 1。"
        f"若使用 2.0，六个主运行整体的合并同向为 GiGPO {percent(r('gigpo').combined_agreement_dx2)}、"
        f"GRPO 行为回放 {percent(r('grpo').combined_agreement_dx2)}。该系数只作用于符合条件的 episode 优势，不改变步骤可靠覆盖。",
        "",
        f"全部 {audit['workup_returns_verified']:,} 个主训练 workup 回报与既有独立回放逐行相等。按各运行抽查训练更新，"
        f"步骤优势与训练器最大绝对误差 {audit['max_step_error']:.2g}。各范围按分子分母汇总。",
        "",
        "逐项分子、分母、分折结果以及两种原始 key 见 [指标明细](metrics.csv)。"
        "每种实际组大小与独立 rollout 数的联合分布见 [分组明细](group_size_distribution.csv)。"
        "每个 seed 的统计见 [分 seed 指标](by_seed.csv)，全部 episode 的归属见 [覆盖核对](coverage_accounting.csv)。",
        "",
        "复算依次运行 [动作前状态重建](../../ICLR_Submission/GRPO/tools/anchor_evaluation/all_phase_inputs.py)、"
        "[优势评估](../../ICLR_Submission/GRPO/tools/anchor_evaluation/all_phase_metrics.py)和"
        "[统计汇总](../../ICLR_Submission/GRPO/tools/anchor_evaluation/all_phase_report.py)。",
        "",
    ]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    sub = OUT / "per_run"
    runs = json.loads(MANIFEST.read_text())["runs"]
    counts = pd.concat([pd.read_csv(sub / f"{stem(r)}-counts.csv") for r in runs], ignore_index=True)
    raw_groups = pd.concat([pd.read_csv(sub / f"{stem(r)}-groups.csv") for r in runs], ignore_index=True)
    counts, raw_groups = add_all(counts, "split"), add_all(add_all(raw_groups, "split"), "phase")
    seeds = rates(rollup(counts, INDEX, STATS))
    seeds.to_csv(OUT / "by_seed.csv", index=False)
    index = ["cohort", "algorithm", "key", "phase", "split"]
    values = rates(rollup(scopes(counts), index, STATS))
    hist = rollup(scopes(raw_groups), index + GROUP, ["groups"])
    hist["decisions"] = hist.rows_per_group * hist.groups
    hist["fraction_of_groups"] = hist.groups / hist.groupby(index)["groups"].transform("sum")
    hist.to_csv(OUT / "group_size_distribution.csv", index=False)
    values = values.merge(group_metadata(hist, index), on=index, how="left", validate="1:1")
    if not (values.aligned + values.silent + values.opposed == values.valid).all():
        raise ValueError("Reference direction accounting")
    populated = values.grouped_decisions.notna()
    if not (values.loc[populated, "grouped_decisions"] == values.loc[populated, "n"]).all():
        raise ValueError("Histogram and decision census differ")
    values.to_csv(OUT / "metrics.csv", index=False)
    ledger = pd.read_parquet(EP, columns=["algorithm", "variant", "stage", "seed", "status"])
    scope = ledger.value_counts(sort=False).unstack("status", fill_value=0).reset_index()
    scope["total"] = scope[["scored", "legacy_corruption", "legacy_mismatch_exit"]].sum(axis=1)
    scope.to_csv(OUT / "coverage_accounting.csv", index=False)
    scored = seeds.query("key==@HYBRID and phase=='all' and split=='all'").merge(
        scope, on=["algorithm", "seed", "variant", "stage"], validate="1:1"
    )
    if not (scored.episodes == scored.scored).all() or scored.episodes.sum() != scope.scored.sum():
        raise ValueError("Full scored-episode ledger failed to reconcile")
    prior = pd.read_csv(ROOT / "analysis/cumulative_evidence_anchor_20261208/metrics.csv")
    prior = prior[(prior.method == "evidence_budget") & (prior.cohort == "all_workup")]
    check = values.query("key==@HYBRID and cohort==@MAIN and phase=='workup' and split!='all'").merge(
        prior[["algorithm", "split", "decisions", "peer", "unknown"]],
        on=["algorithm", "split"],
        validate="1:1",
    )
    if (
        len(check) != 4
        or not (
            (check.n == check.decisions) & (check.cross == check.peer) & (check.unbound == check.unknown)
        ).all()
    ):
        raise ValueError(
            f"Independent archived receipt reconstruction disagrees: {check[['n', 'decisions', 'cross', 'peer', 'unbound', 'unknown']]}"
        )
    base = values.query("cohort==@MAIN and key in [@HYBRID,'v8_all'] and phase in ['history','conclusion']")
    for _, g in base.groupby(["algorithm", "phase", "split"]):
        if len(g) != 2 or not np.allclose(g[STATS].iloc[0], g[STATS].iloc[1], atol=1e-8, rtol=0):
            raise ValueError("History or conclusion changed against v8")
    if (
        values.query(
            "key==@HYBRID and cohort==@MAIN and phase=='all' and split=='all'"
        ).repeated_rollout_groups.sum()
        != 0
    ):
        raise ValueError("Unexpected repeated main rollout in the hybrid histograms")
    checks = [json.loads((sub / f"{stem(run)}-parity.json").read_text()) for run in runs]
    defining_seen = dict.fromkeys(ALGOS, 0)
    for run in runs:
        if run["variant"] == "main":
            name = stem(run)
            steps = pd.read_parquet(
                CACHE / f"{name}.parquet",
                columns=["observation"],
                filters=[("phase", "=", 1), ("checkpoint", ">=", 0)],
            )
            with np.load(CACHE / f"{name}-observations.npz") as bank:
                has_defining = np.any(bank["defining"] != 0, axis=1)
                defining_seen[run["algorithm"]] += int(has_defining[steps.observation.to_numpy()].sum())
    audit = dict(
        effective_episodes=int(scope.total.sum()),
        scored_episodes=int(scope.scored.sum()),
        workup_returns_verified=sum(c.get("prior_workup_returns_verified", 0) for c in checks),
        step_comparisons=sum(c["step_verified_rows"] for c in checks),
        max_step_error=max(c["step_max_error"] for c in checks),
        max_episode_error=max(c["episode_max_error"] for c in checks),
        max_native_grpo_error=max(c.get("native_episode_max_error", 0) for c in checks),
        receipt_group_counts_verified=True,
        history_conclusion_v8_parity=True,
        main_workup_defining_seen=defining_seen,
    )
    (OUT / "validation.json").write_text(json.dumps(audit, indent=2))
    report(values, scope, audit)
    print(audit, flush=True)


if __name__ == "__main__":
    main()
