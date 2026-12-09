"""Calibrate a precision-oriented threshold using RL-origin calibration cases only."""
import json

import numpy as np
import torch

from decision_context import digest
from experiment import OrderSetAgent, evaluate, labelled, read_json, write_json
from report_context_gru import paired_f1
from rsi_feedback import rows_for
from rsi_learning import PhraseIndex, apply_policy, cutoff_at_count, rates
from rsi_policy import log_odds, pair_features, score_prob


def fhalf_cut(p, y, default_cut, order_budget):
    """Maximize F0.5 on attainable sets subject to the deployed order-count budget."""
    scores = p.ravel()
    if not scores.size:
        raise ValueError("No complete RL calibration turns")
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:])+1, len(order)]
    n = np.r_[0, ends]
    tp = np.r_[0, np.cumsum(y.ravel()[order], dtype=np.int64)[ends-1]]
    budget = min(order_budget, int(y.sum()), int((scores >= default_cut).sum()))
    score = 1.25*tp/np.maximum(.25*y.sum()+n, 1e-12)
    count = n[np.argmax(np.where(n<=budget,score,-1.))]
    return max(default_cut, cutoff_at_count(ranked,count))


def selection(out):
    frozen, state = read_json(out / "frozen.json"), read_json(out / "run.json")
    if frozen["champion"] != state["champion"] or frozen["rounds_completed"] != len(state["rounds"]):
        raise ValueError("The selected run must be frozen before calibration or evaluation.")
    return {"starting":frozen["base_checkpoint"], "rsi":frozen["champion"]}, state


def calibrate_precision(data, out):
    records, state = selection(out)
    file = data / read_json(data / "experiment_splits.json")["files"]["calibration"]
    if digest(file) != state["inputs"]["inputs"]["calibration_sha256"]:
        raise ValueError("Unexpected calibration split")
    rows = rows_for(data,"calibration")
    with file.open(encoding="utf-8") as stream:
        rl = np.asarray([json.loads(line)["origin"]["source"]=="RL" for line in stream])
    configs = {}
    for arm, rec in records.items():
        if digest(out / rec["file"]) != rec["sha256"]:
            raise ValueError("Frozen checkpoint checksum mismatch")
        configs[arm] = torch.load(out / rec["file"],map_location="cpu",weights_only=True)["config"]
    cfg = configs["rsi"]
    with np.load(out/"feedback.npz") as f:
        assert list(f["calibration_ids"]) == [r["row_id"] for r in rows]
        raw, split = f["calibration"] - log_odds(cfg["rsi_origin_threshold"]), f["tuning"]
    y, c = labelled(rows,cfg["actions"])
    y, c = y.bool().numpy(), c.numpy()
    tune, gate = rl & split & c, rl & ~split & c
    features, texts = pair_features(rows,raw,cfg["tools"])
    terms = {r["term"] for config in configs.values() for r in config["rsi_policy"]["rules"]}
    idx = PhraseIndex(texts,terms)
    pp = {k:score_prob(apply_policy(raw,features,idx,v["rsi_policy"],cfg["actions"])).numpy() for k,v in configs.items()}
    budget = int((pp["starting"][tune] >= configs["starting"]["threshold"]).sum())
    report = {"method":"RL tuning complete turns, maximum F0.5, order budget equal to deployed parent",
              "tuning_rows":int(tune.sum()),"gate_rows":int(gate.sum()), "order_budget":budget,
              "tuning_cases":len({r["pmcid"] for r,keep in zip(rows,tune) if keep}),
              "gate_cases":len({r["pmcid"] for r,keep in zip(rows,gate) if keep}),"models":{}}
    for k,v in configs.items():
        cut = fhalf_cut(pp[k][tune],y[tune],v["threshold"],budget)
        report["models"][k] = {"threshold":cut,"checksum":records[k]["sha256"],
                               "tuning":rates(pp[k][tune],y[tune],c[tune],cut),"gate":rates(pp[k][gate],y[gate],c[gate],cut)}
    write_json(out/"precision_calibration.json",report)
    write_json(out/"precision_operating_point.json",{"arm":"decision_rsi","checkpoint_sha256":records["rsi"]["sha256"],
               "threshold":report["models"]["rsi"]["threshold"],"method":report["method"]})
    print(json.dumps(report,indent=2),flush=True)


def evaluate_precision(data, out):
    records,_ = selection(out)
    policy = read_json(out/"precision_calibration.json")["models"]
    for k, rec in records.items():
        if policy[k]["checksum"] != rec["sha256"]:
            raise ValueError("Precision threshold belongs to another frozen selection")
    dest = out/"evaluations"/records["rsi"]["sha256"][:16]
    primary = read_json(dest/"metrics.json")
    agent = OrderSetAgent(out/records["rsi"]["file"], "cpu", out/"precision_operating_point.json")
    actions = agent.cfg["actions"]
    result = {}
    lines = ["# 偏重精确率的追加评估", "",
             "默认模型冻结并评估后，针对误加检查的表现补充这一阈值分析。权重和默认结果保持在原冻结版本。"
             "仅在 RL 来源、完整参考的阈值校准病例上最大化 F0.5，同时限制预测数量不超过起始模型的开单预算。"
             "起始模型和 RSI 使用相同的标定规则。这两套验证集已有评估历史。", "",
             "| 验证集 | 模型与阈值 | 完整回合 | Micro-F1 | 每轮误加项 | 每轮漏选项 | 多项完全匹配率 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    with np.load(dest/"scores.npz") as scores:
        for g,title in (("rl_validation","标准 RL"),("rl_validation_extended","扩展 RL"),("reasoning_review","盲审抽样")):
            rows = rows_for(data,g)
            assert list(scores[g+"_ids"]) == [r["row_id"] for r in rows]
            y, c = labelled(rows,actions)
            pred, ev = {}, {}
            for k,label in (("starting_default","起始模型默认阈值"),("starting","起始模型 F0.5 阈值"),
                            ("rsi_default","RSI 默认阈值"),("rsi","RSI F0.5 阈值")):
                name = k.split("_")[0]
                p = torch.from_numpy(scores[g+"_"+name])
                cut = records[name]["threshold"] if k.endswith("_default") else policy[name]["threshold"]
                pred[k] = (p[c].numpy()>=cut)
                ev[k] = evaluate(p,y,c,cut,actions)
                v = ev[k]["complete"]
                lines.append(f"| {title} | {label} | {v['n']:,} | {v['micro_f1']:.3f} | "
                             f"{v['extras_per_turn']:.3f} | {v['misses_per_turn']:.3f} | {v['multi_exact_set']:.1%} |")
            cases = np.asarray([r["pmcid"] for r in rows])[c.numpy()]
            ev["f1_difference_vs_default_parent_ci"] = paired_f1(y[c].bool().numpy(),pred["rsi"],pred["starting_default"],cases)
            assert ev["rsi_default"]["complete"] == primary["groups"][g]["rsi"]["complete"]
            for i in (0,len(rows)-1):
                selected = agent.choose(rows[i])
                got = set(selected["test_categories"]) | {"Physical examination/"+s for s in selected["physical_examinations"]}
                assert got == {a for a,p in zip(actions,scores[g+"_rsi"][i]) if p>=policy["rsi"]["threshold"]}
            result[g] = ev
    write_json(dest/"precision_metrics.json",result)
    lines += ["", "[可加载的阈值文件](precision_operating_point.json) · [阈值校准依据](precision_calibration.json) · [默认结果](results.md)"]
    (out/"precision_results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("Precision evaluation written",flush=True)
