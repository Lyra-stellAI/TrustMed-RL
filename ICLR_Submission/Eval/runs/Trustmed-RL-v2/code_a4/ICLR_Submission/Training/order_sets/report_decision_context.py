"""Compare the old lightweight model with and without history on paired, locked RL decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from build_context_data import read_rows
from decision_context import digest
from experiment import OrderSetAgent, labelled, read_json, write_json
from report_context_gru import paired_f1
from tool_catalog import tool_calls


def report(data, out, baseline_dir):
    models = out / "models"
    metric = read_json(models / "decision_context_metrics.json")
    info = read_json(data / "dataset_summary.json")
    assert metric["train_sha256"] == info["train"]["sha256"]
    assert all(digest(data / f) == info[g]["sha256"]
               for g, f in read_json(data / "experiment_splits.json")["files"].items())
    model = OrderSetAgent(models / "decision_context.pt", "cpu")
    actions, cut = model.cfg["actions"], model.cfg["threshold"]
    old_metric = read_json(baseline_dir / "models/decision_metrics.json")
    old_model = OrderSetAgent(baseline_dir / "models/decision.pt", "cpu")
    assert metric["catalog_sha256"] == old_metric["catalog_sha256"]
    assert model.cfg["trainable_parameters"] == old_model.cfg["trainable_parameters"]
    reference = old_metric["variants"]["descriptions"]
    diff, examples, verified = {}, {}, []
    with np.load(models / "decision_context_scores.npz") as scores, np.load(baseline_dir / "models/decision_scores.npz") as archive:
        for g in ("rl_validation", "rl_validation_extended", "reasoning_review"):
            rows = read_rows(data / (g+".jsonl"))
            assert list(scores[g+"_ids"]) == [r["row_id"] for r in rows]
            y, c = labelled(rows, actions)
            mask, y = c.numpy(), y[c].bool().numpy()
            cases = np.asarray([r["pmcid"] for r in rows])[mask]
            full_scores = scores["context_"+g]
            context = full_scores[mask] >= cut
            old = scores["archived_reasoning_"+g][mask] >= reference["threshold"]
            assert np.array_equal(old, archive["descriptions_"+g][mask] >= reference["threshold"])
            refit = scores["reasoning_refit_"+g][mask] >= metric["thresholds"]["reasoning_refit"]
            current = metric["evaluation"]["context"][g]["complete"]
            assert current["true_positives"] == int((y & context).sum())
            assert reference["evaluation"][g]["complete"]["extra_orders"] == int((old & ~y).sum())
            record = {"cases": len(set(r["pmcid"] for r in rows)), "complete_rows": int(mask.sum()),
                      "f1_difference_vs_archived_95ci": paired_f1(y, context, old, cases),
                      "f1_difference_vs_matched_refit_95ci": paired_f1(y, context, refit, cases),
                      "archived_and_refit_identical_prediction_rows": int((old == refit).all(1).sum())}
            for key in ("without_history", "without_workup"):
                pred = scores[key+"_"+g][mask] >= cut
                record[key+"_changed_sets"] = int((pred != context).any(1).sum())
            diff[g] = record
            # Check both the scoring and the simulator-facing calls via the ordinary checkpoint loader.
            multi = np.flatnonzero((full_scores >= cut).sum(1) > 1)
            empty = np.flatnonzero((full_scores >= cut).sum(1) == 0)
            idx = np.unique(np.concatenate((np.linspace(0, len(rows)-1, 5).astype(int), multi[:1], empty[:1])))
            for i in idx:
                r = rows[int(i)]
                live = model.tool_policy.probabilities(r)
                np.testing.assert_allclose(live.numpy(), full_scores[i], atol=3e-5, rtol=2e-4)
                expected = [a for a, p in zip(actions, full_scores[i]) if p >= cut]
                assert model.choose(r)["tool_calls"] == tool_calls(expected, model.cfg["tools"])
                assert old_model.choose(r) == old_model.choose({"reasoning":r["reasoning"]})
                poisoned = dict(r, target=[], tool_calls=["wrong"], actual_action="wrong",
                                prior_history=[*r["prior_history"], {"turn":r["turn"], "answer":"Future information."}],
                                prior_workup=[*r["prior_workup"], {"turn":r["turn"], "result":"Current order result."}])
                assert torch.equal(live, model.tool_policy.probabilities(poisoned))
                verified.append(r["row_id"])
            if g == "rl_validation":
                status = (context == y).all(1)
                old_status = (old == y).all(1)
                eligible = np.array([bool(rows[i]["prior_workup"]) for i in np.flatnonzero(mask)])
                for tag, choice in (("gained_exact", status & ~old_status & eligible),
                                    ("lost_exact", old_status & ~status & eligible)):
                    ix = np.flatnonzero(choice)
                    if len(ix):
                        j = ix[0]
                        r = rows[np.flatnonzero(mask)[j]]
                        examples[tag] = {**{k:r[k] for k in ("row_id","turn","reasoning","prior_history","prior_workup","target")},
                                         "archived_prediction":[a for a,b in zip(actions, old[j]) if b],
                                         "context_prediction":[a for a,b in zip(actions, context[j]) if b]}
    write_json(out / "comparison.json", {"paired": diff, "serving_verified_row_ids":verified, "case_examples":examples})
    trial = metric["calibration_trials"][str(metric["context_weight"])]
    lines = ["# 旧版轻量模型加入病史和既往检查", "",
             f"两个输入版本使用同一个 2,048 维带符号哈希编码器、同一个工具打分网络（{metric['parameters']:,} 个可训练参数）、"
             "相同的 103 个候选和相同的集合损失。37,040 个训练回合和 3,702 个校准回合使用按病例分开的 SFT 与 RL 轨迹。", "",
             f"病史、已返回结果和当前 reasoning 各自编码。每段历史事件保留全部词和相邻词对，按来源添加哈希前缀。"
             f"病史和结果分别汇总并归一化，再加到当前 reasoning 向量上。两段历史的系数均为 {metric['context_weight']}，"
             f"当前 reasoning 的系数为 1。校准集在 0.15、0.35、0.65 中选取历史系数，选中第 {trial['selected_epoch']} 轮，"
             f"输出阈值为 {cut}。本轮 reasoning 与工具描述的匹配规则和旧版相同。", "",
             "| 验证集 | 输入 | 完整参考回合 | Micro-F1 | 每轮误加项 | 每轮漏选项 | 多项完全匹配率 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    titles = {"rl_validation":"标准 RL", "rl_validation_extended":"扩展 RL", "reasoning_review":"意图复核抽样"}
    names = {"archived_reasoning":"原权重，仅 reasoning", "reasoning_refit":"同环境重训，仅 reasoning",
             "context":"病史＋既往检查＋reasoning", "without_history":"完整模型推理时移除病史",
             "without_workup":"完整模型推理时移除既往检查"}
    for g in titles:
        for key, name in names.items():
            m = metric["evaluation"][key][g]["complete"]
            lines.append(f"| {titles[g]} | {name} | {m['n']:,} | {m['micro_f1']:.3f} | "
                         f"{m['extras_per_turn']:.3f} | {m['misses_per_turn']:.3f} | {m['multi_exact_set']:.1%} |")
    lines += ["", "标准 RL 共 120 例、4,367 回合。扩展 RL 共 311 例、11,172 回合。表中误加和漏选均按类别计，"
              "多项完全匹配率在参考集合至少含两项的完整标签回合上计算。部分标签行的已知阳性召回率见指标文件。", "",
              "Y 由本轮 reasoning 明确表达的下单意图映射得到。临床必要性尚缺独立标注。", "",
              "病例级配对重抽样 2,000 次。加入上下文后，相对原权重的 F1 差值 95% 区间如下。", ""]
    for g in ("rl_validation", "rl_validation_extended"):
        lo, hi = diff[g]["f1_difference_vs_archived_95ci"]
        lines.append(f"- {titles[g]}为 {lo*100:+.2f} 至 {hi*100:+.2f} 个百分点。")
    lines += ["", "[模型权重](models/decision_context.pt) · [完整指标](models/decision_context_metrics.json) · "
              "[配对结果及样例](comparison.json) · [训练样本](../order_tools_history_gru_20261204/training_preview.json)",
              "", "从仓库根目录运行即可对示例病例生成工具调用。", "", "~~~powershell",
              "python ICLR_Submission/Training/order_sets/experiment.py predict "
              "--checkpoint analysis/order_tools_decision_context_20261204/models/decision_context.pt "
              "--state analysis/order_tools_history_gru_20261204/example_state.json", "~~~"]
    (out / "results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({"context_weight":metric["context_weight"], "threshold":cut, "paired":diff}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out", "baseline_dir"):
        parser.add_argument("--"+key.replace("_","-"), type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    report(args.data, args.out, args.baseline_dir)
