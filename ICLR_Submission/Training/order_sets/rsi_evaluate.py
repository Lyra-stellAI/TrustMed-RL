"""One-way evaluation of the frozen RSI checkpoint on the official RL splits."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from decision_context import digest
from experiment import OrderSetAgent, evaluate, labelled, read_json, write_json
from report_context_gru import paired_f1
from rsi_feedback import base_inputs, logits, rows_for
from rsi_learning import PhraseIndex, apply_policy
from rsi_policy import log_odds, pair_features, score_prob
from tool_catalog import tool_calls
from tool_selector import PairHead


def cases_in(path):
    with path.open(encoding="utf-8") as f:
        return {json.loads(line)["pmcid"] for line in f}


def evaluate_frozen(data, out):
    state, frozen = read_json(out / "run.json"), read_json(out / "frozen.json")
    if frozen["rounds_completed"] != len(state["rounds"]) or frozen["champion"] != state["champion"]:
        raise ValueError("The run has unfinalized rounds. Resume it to freeze the current selection.")
    records = {"starting":frozen["base_checkpoint"], "rsi":frozen["champion"]}
    checkpoints = {}
    for name, rec in records.items():
        path = out / rec["file"]
        if digest(path) != rec["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch for {name}")
        checkpoints[name] = torch.load(path, map_location="cpu", weights_only=True)
    cfg = checkpoints["starting"]["config"]
    actions, menu = cfg["actions"], cfg["tools"]
    files = read_json(data / "experiment_splits.json")["files"]
    inputs = state["inputs"]["inputs"]
    if any(digest(data / files[g]) != inputs[g+"_sha256"] for g in ("train","calibration")):
        raise ValueError("Run and evaluation use different development splits.")
    if digest(data / "tool_catalog.json") != inputs["catalog_sha256"]:
        raise ValueError("Catalog checksum mismatch")
    development = cases_in(data / files["train"]) | cases_in(data / files["calibration"])
    sets = {g:cases_in(data / files[g]) for g in ("rl_validation","rl_validation_extended","reasoning_review")}
    assert all(development.isdisjoint(ids) for ids in sets.values())
    assert sets["rl_validation"].isdisjoint(sets["rl_validation_extended"])
    assert sets["reasoning_review"] <= sets["rl_validation"]
    for k,v in checkpoints["starting"]["state_dict"].items():
        assert torch.equal(v, checkpoints["rsi"]["state_dict"][k])
    net = PairHead(cfg["width"]).eval()
    net.load_state_dict(checkpoints["starting"]["state_dict"])
    policy = OrderSetAgent(out / records["rsi"]["file"], "cpu")
    vocab = {r["term"] for ck in checkpoints.values() for r in ck["config"]["rsi_policy"]["rules"]}
    destination = out / "evaluations" / records["rsi"]["sha256"][:16]
    destination.mkdir(parents=True, exist_ok=True)
    metric = {"frozen":frozen,"groups":{},"serving_checks":[]}
    scores, examples = {}, {}
    for g in sets:
        rows = rows_for(data, g)
        y, c = labelled(rows, actions)
        mask = c.numpy()
        q, m, _ = base_inputs(rows, cfg)
        raw = logits(net, q, m, checkpoints["starting"]["tool_vectors"], torch.device("cpu")).numpy()
        margin = raw - log_odds(cfg["rsi_origin_threshold"])
        features, texts = pair_features(rows, margin, menu)
        index = PhraseIndex(texts, vocab)
        yy = y[mask].bool().numpy()
        pred = {}
        results = {}
        for arm,ck in checkpoints.items():
            setting = ck["config"]
            p = score_prob(apply_policy(margin, features, index, setting["rsi_policy"], actions))
            pred[arm] = p[mask].numpy() >= setting["threshold"]
            results[arm] = evaluate(p, y, c, setting["threshold"], actions)
            scores[g+"_"+arm] = p.numpy()
        ids = [r["row_id"] for r in rows]
        scores[g+"_ids"] = np.asarray(ids)
        cases = np.asarray([r["pmcid"] for r in rows])[mask]
        results.update(rows=len(rows),cases=len(sets[g]),sha256=digest(data / files[g]),
                       paired_f1_difference_95ci=paired_f1(yy,pred["rsi"],pred["starting"],cases))
        metric["groups"][g] = results
        final_scores = scores[g+"_rsi"]
        all_pred = final_scores >= policy.cfg["threshold"]
        checks = np.unique(np.r_[np.linspace(0,len(rows)-1,6).astype(int),
                                  np.flatnonzero(all_pred.sum(1)>1)[:1],np.flatnonzero(all_pred.sum(1)==0)[:1]])
        for i in checks:
            row = rows[int(i)]
            p = policy.tool_policy.probabilities(row)
            np.testing.assert_allclose(p.numpy(), final_scores[i], rtol=5e-4, atol=5e-5)
            expected = [a for a,v in zip(actions,all_pred[i]) if v]
            assert policy.choose(row)["tool_calls"] == tool_calls(expected, menu)
            poison = dict(row,target=[],complete=False,tool_calls=["different"],actual_action="different",
                          prior_history=[*row["prior_history"],{"turn":row["turn"]+1,"answer":"future result"}],
                          prior_workup=[*row["prior_workup"],{"turn":row["turn"],"result":"hidden result"}])
            assert torch.equal(p,policy.tool_policy.probabilities(poison))
            metric["serving_checks"].append(row["row_id"])
        if g == "rl_validation":
            old_exact = (pred["starting"]==yy).all(1)
            new_exact = (pred["rsi"]==yy).all(1)
            for key, changed in (("gained_exact",new_exact & ~old_exact),("lost_exact",old_exact & ~new_exact)):
                ix = np.flatnonzero(changed)
                if len(ix):
                    j = ix[0]
                    row = rows[np.flatnonzero(mask)[j]]
                    examples[key] = {**{k:row[k] for k in ("row_id","turn","prior_history","prior_workup","reasoning","target")},
                                     **{arm:[a for a,v in zip(actions,z[j]) if v] for arm,z in pred.items()}}
        print(g, "complete F1", results["starting"]["complete"]["micro_f1"], "->",
              results["rsi"]["complete"]["micro_f1"], flush=True)
    with (destination / "scores.part").open("wb") as f:
        np.savez_compressed(f, **scores)
    (destination / "scores.part").replace(destination / "scores.npz")
    write_json(destination / "metrics.json", metric)
    write_json(destination / "case_examples.json", examples)
    write_report(data,out,destination,state,metric)
    return metric


def write_report(data,out,destination,state,metric):
    trials = state["rounds"]
    lines = ["# 轻量下单模型的迭代纠错", "",
             f"共完成 {len(trials)} 轮，按校准晋级条件保留 {sum(t['accepted'] for t in trials)} 轮。"
             f"冻结模型来自第 {state['champion']['generation']} 轮。输入包括当前 reasoning、此前病史及当时已返回的检查结果。", "",
             "| 轮次 | 校准决定 | 拟合的词组修正数 | 晋级集 F1 | 误加项 | 漏选项 | 多项完全匹配率 |",
             "|---:|---|---:|---:|---:|---:|---:|"]
    for t in trials:
        m=t["gate_candidate"]
        lines.append(f"| {t['round']} | {'保留' if t['accepted'] else '回退'} | {len(t['proposed_rules'])} | "
                     f"{m['f1']:.3f} | {m['fp']} | {m['fn']} | {m['multi_exact']:.1%} |")
    lines += ["", "| 验证集 | 模型 | 完整回合 | Micro-F1 | 每轮误加项 | 每轮漏选项 | 多项完全匹配率 |",
              "|---|---|---:|---:|---:|---:|---:|"]
    titles = {"rl_validation":"标准 RL","rl_validation_extended":"扩展 RL","reasoning_review":"盲审抽样"}
    for g, m in metric["groups"].items():
        for arm,title in (("starting","上一版轻量模型"),("rsi","冻结的 RSI 模型")):
            v = m[arm]["complete"]
            lines.append(f"| {titles[g]} | {title} | {v['n']:,} | {v['micro_f1']:.3f} | "
                         f"{v['extras_per_turn']:.3f} | {v['misses_per_turn']:.3f} | {v['multi_exact_set']:.1%} |")
    info = state["inputs"]
    lines += ["", f"训练反馈来自 {sum(x['held_rows'] for x in info['folds']):,} 个回合的病例级三折基础预测。"
              f"校准集按病例分为 {info['tuning_cases']} 例选阈值和 {info['promotion_cases']} 例决定晋级。"
              "每次从当前模型的误加和漏选中挖掘特征，再拟合加性逻辑回归修正。完整标签使用已知正负项，部分标签仅使用已知阳性。", "",
              "只有晋级集 F1 至少提高 0.001、误加与漏选数量均未增加、多项完全匹配率未下降、"
              "已知部分阳性召回下降不超过一个百分点的模型才被保留。连续拒绝达到 patience 或完成指定轮数后冻结。", "",
              "RL 验证在冻结后单独运行。这两套验证集在本项目之前的实验中已被评估过。Y 表示从医生推理提取的下单意图。"
              "临床必要性尚缺独立标注。盲审抽样和标准 RL 共享病例，含 25 个完整参考。", ""]
    for g in ("rl_validation","rl_validation_extended"):
        lo,hi = metric["groups"][g]["paired_f1_difference_95ci"]
        lines.append(f"- {titles[g]}的病例配对 F1 差值 95% 区间为 {lo*100:+.2f} 至 {hi*100:+.2f} 个百分点。")
    rel = destination.relative_to(out).as_posix()
    preview = Path(os.path.relpath(data/"training_preview.json",out)).as_posix()
    lines += ["", f"[冻结权重]({state['champion']['file']}) · [每轮错误与修正](run.json) · "
              f"[全部指标]({rel}/metrics.json) · [真实验证样例]({rel}/case_examples.json) · [训练数据样例]({preview})"]
    temp = out / "results.part"
    temp.write_text("\n".join(lines)+"\n", encoding="utf-8")
    temp.replace(out / "results.md")
