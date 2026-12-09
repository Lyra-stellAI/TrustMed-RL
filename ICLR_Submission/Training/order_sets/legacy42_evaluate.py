"""Evaluate the frozen native medium model and its matched pre-RSI control on both RL cohorts."""
import argparse
from pathlib import Path

import numpy as np
import torch

from decision_context import digest
from experiment import OrderSetAgent, read_json, write_json
from legacy42_data import CAPS, DATA, OUT, prepare
from legacy42_train import SEEDS, rows_for
from report_context_gru import paired_f1
from rlcd_data import encode_rows
from rlcd_evaluate import paired_brier
from rlcd_model import EvidenceEncoder
from rlcd_refine_heads import load_pt
from rlcd_refinement import MediumSelector, add_rules, calibrated, to_margin
from rlcd_rsi_evaluate import measure
from rlcd_train import predict
from rsi_evaluate import cases_in
from rsi_feedback import run_lock
from rsi_learning import PhraseIndex
from tool_catalog import tool_calls


GROUPS = ("rl_validation", "rl_validation_extended")


def check_serving(rows, prob, agent, actions, menu):
    chosen = prob >= agent.cfg["threshold"]
    ids = np.unique(np.r_[np.linspace(0, len(rows)-1, 3, dtype=int), np.flatnonzero(chosen.sum(1)>1)[:1],
                          np.flatnonzero(~chosen.any(1))[:1]])
    for i in ids:
        row = rows[i]
        output = agent.choose(row)
        actual = [output["order_probabilities"][a] for a in actions]
        np.testing.assert_allclose(actual, prob[i], rtol=4e-4, atol=4e-5)
        selected = [a for a,t in zip(actions, chosen[i]) if t]
        if output["tool_calls"] != tool_calls(selected, menu, CAPS):
            raise ValueError("Batch metrics and deployed calls disagree.")
        hidden = {**row, "actual_action": "hidden", "target": ["hidden"], "tool_calls": ["hidden"],
                  "prior_workup": [*row["prior_workup"], {"turn": row["turn"], "result": "CT biopsy CBC"}],
                  "prior_history": [*row["prior_history"], {"turn": row["turn"]+1, "answer": "future information"}]}
        if output != agent.choose(hidden):
            raise ValueError("Serving changed in response to hidden or future fields.")
    return [rows[i]["row_id"] for i in ids]


def write_report(frozen, result):
    seed = frozen["chosen_seed"]
    dev = read_json(DATA / "development_manifest.json")["stats"]["train"]
    r = frozen["models"][f"{seed}_rsi"]
    lines = ["# 旧版检查菜单的中版 RSI 决策模型", "",
        f"模拟器 menu_version=2 共 42 个检查类别、21 个体检系统。基础模型用 {dev['rows']:,} 个回合训练。"
        f"中版 RLCD 使用其中 {dev['complete']:,} 个完整集合（SFT {dev['complete_sources']['SFT']:,}，RL {dev['complete_sources']['RL']:,}）。",
        "Y 来自当回合医生推理中明确提出的检查意图。每个阳性有原文字符位置。未完全解析的记录仅为基础模型提供已知阳性。"
        "这些标签没有独立医生对临床必要性的裁决。", "",
        f"开发集选中种子 {seed}，接受 {r['accepted']} 轮，共 {r['rule_count']} 条校正。"
        f"部署阈值为 {r['threshold']:.8f}。达到阈值的所有类别都入选，每次工具调用最多容纳四个同类项目。", "",
        "| RL 验证集 | 模型 | 完整回合 | Precision | Recall | Micro-F1 | 多开 | 漏开 | 多项集合全对 | Brier | ECE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group in GROUPS:
        g = result["groups"][group]
        for arm in ("base", "rsi"):
            m = g["models"][f"{seed}_{arm}"]
            c, p = m["complete"], m["all_tools"]
            lines.append(f"| {group} | {arm} | {c['n']:,} | {c['micro_precision']:.2%} | {c['micro_recall']:.2%} | "
                f"{c['micro_f1']:.2%} | {c['extra_orders']:,} | {c['missed_orders']:,} | {c['multi_exact_set']:.2%} | "
                f"{p['brier']:.5f} | {p['ece']:.5f} |")
    lines.extend(["", "多开、漏开按类别计数。多项集合全对要求命中所有目标且没有多余项目，分母仅含至少两个目标的完整回合。"
            "校准按全部 63 项计算，ECE 使用 15 个等宽区间。下表单列实际出单部分的校准。", "",
            "| RL 验证集 | 有标签病例 | 有标签回合 | 完整回合中的多项回合 | 每回合预测 / 标签数 | 出单平均概率 / 实际命中率 | 部分标签已知阳性召回 |",
            "|---|---:|---:|---:|---|---|---:|"])
    for group in GROUPS:
        g = result["groups"][group]
        m = g["models"][f"{seed}_rsi"]
        c, p = m["complete"], m["selected"]
        lines.append(f"| {group} | {g['cases']:,} | {g['rows']:,} | {c['multi_rows']:,} | {c['predicted_per_turn']:.3f} / "
                     f"{c['reference_per_turn']:.3f} | {p['mean_probability']:.2%} / {p['prevalence']:.2%} | {m['partial_positive_recall']:.2%} |")
    lines.extend(["", "| RL 验证集 | 工具 | 有阳性标签的类别 | Precision | Recall | Micro-F1 |",
                  "|---|---|---:|---:|---:|---:|"])
    for group in GROUPS:
        m = result["groups"][group]["models"][f"{seed}_rsi"]
        for label, key, n in (("检查", "complete_test_items", 42), ("体检", "complete_exam_items", 21)):
            c = m[key]
            lines.append(f"| {group} | {label} | {c['supported_actions']}/{n} | {c['micro_precision']:.2%} | "
                         f"{c['micro_recall']:.2%} | {c['micro_f1']:.2%} |")
    rare = [f"{a}（{n}）" for a,n in dev["positive_support"].items() if n < 2]
    if rare:
        lines.extend(["", "在中版训练集中，完整集合的阳性回合数少于两个的项目有 " + "、".join(rare) + "。"])
    for group in GROUPS:
        d = result["groups"][group]["paired"][str(seed)]
        lo, hi = d["f1_delta_ci95"]
        lines.extend(["", f"{group} 的 RSI 相对基线 Micro-F1 变化为 {100*d['rsi_minus_base_f1']:+.2f} 个百分点，"
                      f"按病例重采样的 95% 区间为 [{100*lo:+.2f}, {100*hi:+.2f}] 个百分点。"])
    lines.extend(["", "所有种子的概率、分类指标、按病例重采样的 95% 区间和推理一致性抽查可在 [metrics.json](metrics.json) 中查阅。"
            "各类别阳性支持数记录在 [验证集清单](data/validation_manifest.json)。",
            "", "[训练样本与 Y](data/training_preview.json) · [开发集冻结记录](selection.json) · [部署权重](models/medium_rsi.pt)", ""])
    (OUT / "results.md").write_text("\n".join(lines), encoding="utf-8")


def validate(device):
    selection_file = OUT / "selection.json"
    frozen = read_json(selection_file)
    if digest(DATA / "development_manifest.json") != frozen["inputs"]["data"]:
        raise ValueError("Development provenance does not match frozen selection.")
    for name, sha in frozen["round_ledgers"].items():
        if digest(OUT / name) != sha:
            raise ValueError("Changed development ledger " + name)
    for v in [*frozen["models"].values(), *frozen["published"].values()]:
        if digest(OUT / v["file"]) != v["sha256"]:
            raise ValueError("Changed frozen weights " + v["file"])
    with run_lock(DATA):
        manifest = prepare(evaluation=True)
    sample = read_json(DATA / "training_preview.json")["multi_test"]
    write_json(OUT / "example_state.json", {k: sample[k] for k in ("turn", "reasoning", "prior_history", "prior_workup")})
    inputs = {"selection": digest(selection_file), "validation": digest(DATA / "validation_manifest.json"),
              "evaluator": digest(Path(__file__))}
    if (OUT / "metrics.json").exists():
        old = read_json(OUT / "metrics.json")
        if old["inputs"] == inputs and digest(OUT / "scores.npz") == old["scores_sha256"]:
            write_report(frozen, old)
            return old
    cases = {g: cases_in(DATA / (g+".jsonl")) for g in ("train", "calibration", *GROUPS)}
    if any(x & y for i,x in enumerate(cases.values()) for y in list(cases.values())[i+1:]):
        raise ValueError("Case overlap between training, development, or either RL validation set.")
    primary = frozen["chosen_seed"]
    agent = OrderSetAgent(OUT / frozen["published"]["rsi"]["file"], device)
    menu, actions = agent.cfg["tools"], agent.cfg["actions"]
    weights = {k: load_pt(OUT / v["file"]) for k,v in frozen["models"].items()}
    encoder = EvidenceEncoder(weights[f"{primary}_rsi"]["parent"], device)
    only_terms = {r["term"] for w in weights.values() for r in w["config"]["rules"]}
    scores, examples = {}, {}
    result = {"inputs": inputs, "groups": {}, "chosen_seed": primary, "serving_checks": {}}
    for group in GROUPS:
        rows = rows_for(group)
        if any(r["source"] != "RL" for r in rows):
            raise ValueError("Unanticipated validation source in " + group)
        packed = encode_rows(rows, encoder)
        y, complete = packed["y"], packed["complete"]
        yy = y[complete].numpy()
        row_cases = np.asarray([r["pmcid"] for r in rows])[complete.numpy()]
        top = np.argsort(-packed["parent"][complete].float().numpy(), axis=1, kind="stable")[:, :5]
        idx = PhraseIndex([encoder.clinical.clean.reasoning(r["reasoning"]).strip() for r in rows], only_terms)
        scores[group+"_ids"] = np.asarray([r["row_id"] for r in rows])
        metrics, paired = {}, {}
        for seed in SEEDS:
            pre, post = (weights[f"{seed}_{v}"] for v in ("base", "rsi"))
            if any(not torch.equal(value, post["state_dict"][k]) for k,value in pre["state_dict"].items()):
                raise ValueError("Matched RSI control must share the same network.")
            net = MediumSelector(len(actions)).to(device)
            net.load_state_dict(pre["state_dict"])
            margin = to_margin(predict(net, packed, device)[0])
            probs, decisions = [], []
            for name, ck in (("base", pre), ("rsi", post)):
                cfg = ck["config"]
                adjusted = add_rules(margin, idx, cfg["rules"], actions)
                p = calibrated(adjusted, cfg["affine"])
                key = f"{seed}_{name}"
                metrics[key] = measure(p, calibrated(adjusted, {"slope": 1., "intercept": 0.}),
                                       y, complete, cfg["threshold"], actions, top)
                probs.append(p[complete].numpy())
                decisions.append(probs[-1] >= cfg["threshold"])
                scores[group+"_"+key] = p.numpy()
            paired[str(seed)] = {"rsi_minus_base_brier": paired_brier(yy, probs[1], probs[0], row_cases),
                  "rsi_minus_base_f1": metrics[f"{seed}_rsi"]["complete"]["micro_f1"]-metrics[f"{seed}_base"]["complete"]["micro_f1"],
                  "f1_delta_ci95": paired_f1(yy, decisions[1], decisions[0], row_cases)}
            if seed == primary:
                result["serving_checks"][group] = check_serving(rows, p.numpy(), agent, actions, menu)
                good_before, good_after = [(d == yy).all(1) for d in decisions]
                for title, mask in (("gained_exact", ~good_before & good_after), ("lost_exact", good_before & ~good_after),
                                    ("multi_exact", good_after & (yy.sum(1)>1))):
                    hits = np.flatnonzero(mask)
                    if len(hits):
                        row = rows[np.flatnonzero(complete.numpy())[hits[0]]]
                        examples[group+"_"+title] = {"row_id": row["row_id"], "Y": row["target"], "reasoning": row["reasoning"],
                                                     "tool_calls": agent.choose(row)["tool_calls"]}
        result["groups"][group] = {"rows": len(rows), "cases": len(cases[group]), "complete": int(complete.sum()),
             "complete_cases": len(set(row_cases)), "raw_rows": manifest["stats"][group]["counts"]["raw"],
             "models": metrics, "paired": paired}
        m = metrics[f"{primary}_rsi"]
        print(group, "complete", m["complete"]["n"], "F1", m["complete"]["micro_f1"], "Brier",m["all_tools"]["brier"], flush=True)
    with (OUT / "scores.part").open("wb") as stream:
        np.savez_compressed(stream, **scores)
    (OUT / "scores.part").replace(OUT / "scores.npz")
    result["scores_sha256"] = digest(OUT / "scores.npz")
    write_json(OUT / "example_predictions.json", examples)
    write_json(OUT / "metrics.json", result)
    write_report(frozen, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(4)
    with run_lock(OUT):
        validate(torch.device(args.device))
