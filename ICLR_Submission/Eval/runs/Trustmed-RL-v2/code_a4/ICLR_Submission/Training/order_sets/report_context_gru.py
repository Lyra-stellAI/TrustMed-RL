"""Verify the locked splits and compare predictions on the same RL turns, clustered by case."""
import argparse
import json
from itertools import zip_longest

import numpy as np
import torch

from build_context_data import OUT, SOURCE, read_rows, save_json
from context_inputs import ClinicalText
from experiment import OrderSetAgent, labelled, read_json


def verify_data():
    actions = read_json(OUT / "actions.json")
    clinical = ClinicalText(actions)
    assert len(actions) == 103
    stats = {}
    seen_results = set()
    for g, f in read_json(OUT / "experiment_splits.json")["files"].items():
        checked = 0
        with (OUT / f).open(encoding="utf-8") as new, (SOURCE / f).open(encoding="utf-8") as original:
            for a, b in zip_longest(new, original):
                row, locked = json.loads(a), json.loads(b)
                workup, history = row.pop("prior_workup"), row.pop("prior_history")
                assert row == locked, row["row_id"]
                assert all(s["turn"] < row["turn"] for s in workup + history)
                assert all(set(s) <= {"turn", "question", "answer"} for s in history)
                for s in workup:
                    assert set(s) == {"turn", "result"}
                    if s["result"] in seen_results:
                        continue
                    v = s["result"]
                    assert clinical.result(v) == v, repr(v[:240])
                    assert not ("/" in v and clinical.reasoning.qualified.search(v))
                    seen_results.add(v)
                checked += 1
        stats[g] = checked
    summary = {"identical_reference_rows": stats, "unique_visible_result_texts_checked": len(seen_results),
               "checked": ["full non-context row equality in source order", "strict earlier turns",
                           "history and result field whitelist", "sanitizer idempotence", "no legacy menu literals in results"]}
    save_json(OUT / "verification.json", summary)
    print(json.dumps(summary), flush=True)


def paired_f1(y, p, q, cases):
    groups, inverse = np.unique(cases, return_inverse=True)
    resample = np.random.default_rng(41).integers(0, len(groups), size=(2000, len(groups)))
    def draws(pred):
        counts = np.stack([(pred & y).sum(1), pred.sum(1) + y.sum(1)], axis=1)
        by_case = np.zeros((len(groups), 2), dtype=np.int64)
        np.add.at(by_case, inverse, counts)
        tp, denom = by_case[resample].sum(1).T
        return 2 * tp / np.maximum(1, denom)
    return np.quantile(draws(p)-draws(q), [.025, .975]).tolist()


def summarize():
    actions = read_json(OUT / "actions.json")
    fitted = read_json(OUT / "models/context_gru_metrics.json")["variants"]
    old = read_json(SOURCE / "models/decision_metrics.json")["variants"]["descriptions"]
    summary, examples = {}, []
    with np.load(OUT / "models/context_gru_scores.npz") as prob, np.load(SOURCE / "models/decision_scores.npz") as base:
        for g in ("rl_validation", "rl_validation_extended", "reasoning_review"):
            rows = read_rows(OUT / (g+".jsonl"))
            assert [r["row_id"] for r in rows] == list(prob[g+"_ids"])
            y, complete = labelled(rows, actions)
            mask, y = complete.numpy(), y[complete].bool().numpy()
            cases = np.asarray([r["pmcid"] for r in rows])[mask]
            predictions, summaries = {}, {}
            for variant, mem, key, ev in (
                ("previous", base, "descriptions", old),
                ("reasoning_only", prob, "reasoning_only", fitted["reasoning_only"]),
                ("context", prob, "context", fitted["context"]),
                ("without_history", prob, "context_without_history", fitted["context"]),
                ("without_workup", prob, "context_without_workup", fitted["context"]),
                ("without_both", prob, "context_reasoning_only", fitted["context"]),
            ):
                p = mem[key+"_"+g][mask] >= ev["threshold"]
                stats = (ev["evaluation"] if variant == "previous" else ev["evaluation"][key])[g]
                m = stats["complete"]
                assert int((p & y).sum()) == m["true_positives"] and int((p & ~y).sum()) == m["extra_orders"]
                predictions[variant] = p
                summaries[variant] = {field: m[field] for field in ("n", "micro_f1", "micro_precision", "micro_recall",
                      "multi_rows", "multi_exact_set", "exact_set", "extras_per_turn", "misses_per_turn", "correct_empty_set")}
                summaries[variant]["partial_positive_recall"] = stats["partial_positive_recall"]
            for variant in ("previous", "reasoning_only", "without_history", "without_workup", "without_both"):
                summaries[variant]["context_minus_variant_95ci"] = paired_f1(y, predictions["context"], predictions[variant], cases)
            summary[g] = summaries
            if g == "rl_validation":
                complete_rows = [r for r in rows if r["complete"]]
                correct = (y == predictions["context"]).all(1)
                masked_correct = (y == predictions["without_both"]).all(1)
                for group in (correct & ~masked_correct, masked_correct & ~correct):
                    indices = [int(i) for i in np.flatnonzero(group) if complete_rows[i]["prior_workup"]]
                    if indices:
                        i = indices[0]
                        r = complete_rows[i]
                        examples.append({**{k: r[k] for k in ("row_id", "prior_history", "prior_workup", "reasoning", "target")},
                                "predicted": list(np.asarray(actions)[predictions["context"][i]]),
                                "predicted_if_context_removed": list(np.asarray(actions)[predictions["without_both"][i]])})
        # Batch evaluation and the deployed request path must agree on actual recorded scores.
        policy = OrderSetAgent(OUT / "models/context_gru.pt", "cpu").tool_policy
        for g in ("rl_validation", "reasoning_review"):
            rows = read_rows(OUT / (g+".jsonl"))
            stored = prob["context_"+g]
            for i in np.linspace(0, len(rows)-1, 5).astype(int):
                r = rows[i]
                live = policy.probabilities(r)
                np.testing.assert_allclose(live.numpy(), stored[i], atol=5e-5, rtol=3e-4)
                expected = {a for a, p in zip(actions, stored[i]) if p >= policy.cfg["threshold"]}
                actual = policy.choose(r)
                assert set(actual["test_categories"]) | {"Physical examination/"+s for s in actual["physical_examinations"]} == expected
                poisoned = dict(r, target=[], actual_action=["Laboratory/Hematology"],
                                prior_workup=[*r["prior_workup"], {"turn": r["turn"], "result": "Current hidden result"}])
                assert torch.equal(live, policy.probabilities(poisoned))
    save_json(OUT / "comparison.json", summary)
    save_json(OUT / "context_examples.json", examples)
    lines = ["# 病史、既往检查与本轮推理的 GRU 工具选择模型", "",
             "每轮可从 82 个 L1/L2 检查类别和 21 个体检系统中多选，也可返回空集。主要指标在完整标签行上计算。"
             "病例在训练、校准和两个 RL 验证集之间互不重叠。阈值和训练轮数由校准集选定。", "",
             "| 验证集 | 模型输入 | 完整标签回合 | Micro-F1 | 每轮多选 | 每轮漏选 | 多项完全匹配 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    labels = {"rl_validation":"标准 RL","rl_validation_extended":"扩展 RL","reasoning_review":"独立意图复核"}
    names = {"previous":"旧决策模型，仅推理","reasoning_only":"同架构 GRU，仅推理，单独训练",
             "context":"GRU，病史＋既往结果＋推理","without_history":"完整模型，推理时移除病史",
             "without_workup":"完整模型，推理时移除既往检查","without_both":"完整模型，推理时只提供推理"}
    for g, data in summary.items():
        for k, m in data.items():
            lines.append(f"| {labels[g]} | {names[k]} | {m['n']:,} | {m['micro_f1']:.3f} | {m['extras_per_turn']:.3f} | "
                         f"{m['misses_per_turn']:.3f} | {m['multi_exact_set']:.1%} |")
    lines += ["", "完整模型与同架构仅推理对照使用相同的 65,536 个哈希桶、64 维 embedding、工具描述、损失和训练数据。"
              "固定权重移除一项输入，衡量已训练模型对该输入的依赖。", "",
              "多选和漏选按每轮额外或遗漏的类别数统计。多项完全匹配要求选中参考集合的每一项且没有额外项。"
              "标签来自当轮 reasoning 中能够定位的下单意图，临床必要性和实际开单结局需要单独评估。"
              "独立意图复核来自标准 RL 的抽样，含 25 个完整参考和 5 个部分参考。", "",
              "comparison.json 保存逐项指标及按病例配对重抽样 2,000 次的 micro-F1 差值 95% 区间。"
              "context_examples.json 各展示一条加入病史和结果后完全匹配、以及失去完全匹配的标准验证回合（若有）。"]
    (OUT / "results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps(summary["rl_validation"], indent=2), flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("stage", choices=("verify", "results"))
    args = arg.parse_args()
    torch.set_num_threads(4)
    (verify_data if args.stage == "verify" else summarize)()
