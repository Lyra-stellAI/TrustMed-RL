"""Compare the two development-selected large models to medium on the corresponding RL validation rows."""
import argparse
import shutil
from pathlib import Path

import numpy as np
import torch

from decision_context import digest
from experiment import OrderSetAgent, read_json, write_json
from large_rsi_calibration import result_dir
from large_rsi_model import LargeEvidenceEncoder, LargeSelector
from large_rsi_train import OUT, SEEDS, Menu, check_artifacts, probabilities, read_turns, seed_rank
from report_context_gru import paired_f1
from rlcd_data import encode_rows
from rlcd_evaluate import paired_brier
from rlcd_refine_heads import load_pt
from rlcd_refinement import MediumSelector, add_rules, calibrated, to_margin
from rlcd_rsi_evaluate import measure
from rlcd_train import predict
from rsi_evaluate import cases_in
from rsi_feedback import run_lock
from rsi_learning import PhraseIndex
from tool_catalog import tool_calls


GROUPS = ("rl_validation", "rl_validation_extended")


def publish_active(menu):
    """Use only frozen development records to identify the best model retaining an RSI correction."""
    out = result_dir(menu)
    frozen = read_json(out/"selection.json")
    candidates = [frozen["models"][f"{s}_rsi"] for s in SEEDS]
    eligible = [r for r in candidates if r["rule_count"]]
    choice = min(eligible or candidates,key=seed_rank)
    check_artifacts(out,[choice])
    file = "models/large_rsi_active.pt"
    if not (out/file).is_file() or digest(out/file)!=choice["sha256"]:
        tmp = (out/file).with_suffix(".part")
        shutil.copyfile(out/choice["file"],tmp)
        tmp.replace(out/file)
    active = {"frozen_selection_sha256":digest(out/"selection.json"),"criterion":"lowest promotion Brier among corrected candidates",
              "eligible_seeds":[r["seed"] for r in eligible],"source":choice["file"],**choice,"file":file}
    write_json(out/"active_checkpoint.json",active)
    return active


def score_setting(raw_margin, cfg, index, actions):
    z = add_rules(raw_margin, index, cfg["rules"], actions)
    return calibrated(z, {"slope": 1., "intercept": 0.}), calibrated(z, cfg["affine"])


def paired(y, a, b, thresholds, f1_values, cases):
    return {"brier": paired_brier(y, a, b, cases), "micro_f1_change": f1_values[0]-f1_values[1],
            "micro_f1_ci95": paired_f1(y, a >= thresholds[0], b >= thresholds[1], cases)}


def serving_checks(menu, agent, rows, p):
    selected = p >= agent.cfg["threshold"]
    check = np.unique(np.r_[np.linspace(0,len(rows)-1,3,dtype=int), np.flatnonzero(selected.sum(1)>1)[:1],
                            np.flatnonzero(~selected.any(1))[:1]])
    for i in check:
        row = rows[i]
        actual = agent.choose(row)
        np.testing.assert_allclose([actual["order_probabilities"][a] for a in menu.actions],
                                   p[i], rtol=.001, atol=.00012)
        calls = tool_calls([a for a,s in zip(menu.actions,selected[i]) if s], menu.catalog, menu.caps)
        if actual["tool_calls"] != calls:
            raise ValueError("Batched predictions disagree with the deployable agent.")
        hidden = dict(row, actual_action="hidden", target=["hidden"], tool_calls=["hidden"],
             prior_history=[*row["prior_history"], {"turn":row["turn"]+1, "answer":"future history"}],
             prior_workup=[*row["prior_workup"], {"turn":row["turn"], "result":"CT ECG CBC biopsy"}])
        if actual != agent.choose(hidden):
            raise ValueError("The action changed in response to hidden or future information.")
    return [rows[i]["row_id"] for i in check]


def validate(menu, device, active):
    out = result_dir(menu)
    frozen = read_json(out / "selection.json")
    feedback = frozen["rsi_feedback"]
    calibrated_feedback = frozen["calibrated_feedback"]
    if (frozen["inputs"] != menu.provenance() or feedback["initial"] != digest(menu.out/"selection.json")
            or feedback["rsi_trainer"] != digest(Path(__file__).with_name("large_rsi_crossfit.py"))
            or calibrated_feedback["implementation"] != digest(Path(__file__).with_name("large_rsi_calibration.py"))
            or calibrated_feedback["inputs"] != digest(menu.out/"crossfit/selection.json")):
        raise ValueError("Frozen data or model recipe has changed.")
    for file, checksum in frozen["seed_ledgers"].items():
        if digest(out/file) != checksum:
            raise ValueError("Changed RSI ledger " + file)
    check_artifacts(out, [*frozen["models"].values(), frozen["published"]])
    medium_records = {s: menu.medium_record(s) for s in SEEDS}
    check_artifacts(menu.medium, medium_records.values())
    source = read_json(menu.medium / "metrics.json")
    group_hashes = {g: digest(menu.data / (g+".jsonl")) for g in GROUPS}
    prior_hashes = (read_json(menu.data / "validation_manifest.json")["files"] if menu.n == 42
                    else {g+".jsonl": source["groups"][g]["sha256"] for g in GROUPS})
    if any(group_hashes[g] != prior_hashes[g+".jsonl"] for g in GROUPS):
        raise ValueError("The RL cohort has changed since medium was evaluated.")
    inputs = {"selection": digest(out/"selection.json"), "active": digest(out/"active_checkpoint.json"),
              "validation": group_hashes, "evaluator": digest(Path(__file__))}
    if (out/"metrics.json").exists():
        cached = read_json(out/"metrics.json")
        if cached["inputs"] == inputs and digest(out/"scores.npz") == cached["scores_sha256"]:
            return cached
    s_large, s_medium = frozen["selected_seed"], frozen["medium_comparator"]["seed"]
    best, base, reference = f"{s_large}_large_rsi", f"{s_large}_large_base", f"{s_medium}_medium_rsi"
    requested, requested_base = f"{active['seed']}_large_rsi", f"{active['seed']}_large_base"
    metrics = {"inputs": inputs, "primary": {"large": best, "base": base, "medium": reference,
               "active": requested, "active_base": requested_base}, "groups": {}}
    cases = [cases_in(menu.data / (g+".jsonl")) for g in ("train","calibration",*GROUPS)]
    if any(a & b for i,a in enumerate(cases) for b in cases[i+1:]):
        raise ValueError("Training, development and validation must be patient-disjoint.")
    ck_large = load_pt(out / frozen["published"]["file"])
    encoder = LargeEvidenceEncoder(ck_large["parent"], device)
    agent = OrderSetAgent(out / frozen["published"]["file"], device)
    active_agent = agent if best==requested else OrderSetAgent(out/active["file"],device)
    medium_configs = {s: load_pt(menu.medium / r["file"])["config"] for s,r in medium_records.items()}
    configs = {}
    for s in SEEDS:
        for tag in ("base", "rsi"):
            configs[f"{s}_large_{tag}"] = load_pt(out / frozen["models"][f"{s}_{tag}"]["file"])["config"]
        configs[f"{s}_medium_rsi"] = medium_configs[s]
    vocabulary = {r["term"] for c in configs.values() for r in c["rules"]}
    scores, examples = {}, {}
    state = next(r for r in read_turns(menu.export) if r["row_id"]=="train-s1-telemetry-333-t7")
    example = {k:state[k] for k in ("turn","reasoning","prior_history","prior_workup")}
    write_json(out / "example_state.json", example)
    write_json(out / "training_example.json", {"row_id":state["row_id"], "pmcid":state["pmcid"], "source":state["source"],
               "input":example, "Y":state["target"], "tool_calls":tool_calls(state["target"],menu.catalog,menu.caps)})
    for group in GROUPS:
        rows = list(read_turns(menu.data/(group+".jsonl")))
        if any(r["source"]!="RL" for r in rows):
            raise ValueError("Expected RL-only validation cases.")
        data = encode_rows(rows, encoder)
        y, comp = data["y"], data["complete"]
        yy = y[comp].numpy()
        complete_cases = np.asarray([r["pmcid"] for r in rows])[comp.numpy()]
        ids = np.asarray([r["row_id"] for r in rows])
        with np.load(menu.medium / "scores.npz", allow_pickle=False) as prior_scores:
            np.testing.assert_array_equal(ids, prior_scores[group+"_ids"])
        ix = PhraseIndex([encoder.clinical.clean.reasoning(r["reasoning"]).strip() for r in rows], vocabulary)
        top = np.argsort(-data["parent"][comp].float().numpy(), axis=1, kind="stable")[:, :5]
        group_metrics, pp = {}, {}
        for s in SEEDS:
            for size in ("large","medium"):
                if size=="large":
                    ck = load_pt(out / frozen["models"][f"{s}_rsi"]["file"])
                    control = load_pt(out / frozen["models"][f"{s}_base"]["file"])
                    if any(not torch.equal(t,control["state_dict"][k]) for k,t in ck["state_dict"].items()):
                        raise ValueError("Post-RSI and pre-RSI controls need identical network weights.")
                    del control
                    net = LargeSelector(len(menu.actions)).to(device)
                else:
                    ck = load_pt(menu.medium / medium_records[s]["file"])
                    net = MediumSelector(len(menu.actions)).to(device)
                net.load_state_dict(ck["state_dict"])
                raw = to_margin(probabilities(net,data,device) if size=="large" else predict(net,data,device)[0])
                for tag in (("base","rsi") if size=="large" else ("rsi",)):
                    name = f"{s}_{size}_{tag}"
                    cfg = configs[name]
                    before_scale, p = score_setting(raw,cfg,ix,menu.actions)
                    group_metrics[name] = measure(p,before_scale,y,comp,cfg["threshold"],menu.actions,top)
                    pp[name] = p[comp].numpy()
                    if name in (best,base,reference,requested,requested_base):
                        scores[group+"_"+name] = p.numpy()
        pairs = {}
        for label, a, b in [("large_vs_medium",best,reference),("large_rsi_vs_base",best,base),
                             ("active_vs_medium",requested,reference),("active_vs_base",requested,requested_base),
                             *[(f"paired_seed_{s}",f"{s}_large_rsi",f"{s}_medium_rsi") for s in SEEDS]]:
            pairs[label] = paired(yy,pp[a],pp[b],(configs[a]["threshold"],configs[b]["threshold"]),
                (group_metrics[a]["complete"]["micro_f1"], group_metrics[b]["complete"]["micro_f1"]),complete_cases)
        scores[group+"_ids"] = ids
        checks = serving_checks(menu,agent,rows,scores[group+"_"+best])
        active_checks = checks if best==requested else serving_checks(menu,active_agent,rows,scores[group+"_"+requested])
        medium_key = f"{s_medium}_rsi" if menu.n==42 else f"{s_medium}_medium_rsi"
        previous = source["groups"][group]["models"][medium_key]["complete"]
        now = group_metrics[reference]["complete"]
        # Batched GPU arithmetic may shift a decision immediately adjacent to the original CPU cutoff.
        reproduction = {k: now[k]-previous[k] for k in ("extra_orders","missed_orders","micro_f1")}
        crows = np.flatnonzero(comp.numpy())
        md, lg = [pp[k] >= configs[k]["threshold"] for k in (reference,requested)]
        em, el = (md==yy).all(1), (lg==yy).all(1)
        for label, mask in (("gained",el & ~em),("lost",~el & em),("multi_exact",el & (yy.sum(1)>1))):
            hits = np.flatnonzero(mask)
            if len(hits):
                i = hits[0]
                r = rows[crows[i]]
                examples[group+"_"+label] = {"row_id":r["row_id"], "reasoning":r["reasoning"], "Y":r["target"],
                    "medium":[a for a,on in zip(menu.actions,md[i]) if on], "large_calls":active_agent.choose(r)["tool_calls"]}
        metrics["groups"][group] = {"rows":len(rows),"cases":len({r["pmcid"] for r in rows}),"complete":int(comp.sum()),
            "complete_cases":len(set(complete_cases)),"positive_support":dict(zip(menu.actions, yy.sum(0).tolist())),
            "models":group_metrics,"paired":pairs,"medium_reproduction_changes":reproduction,"verified_serving_rows":checks,
            "verified_active_serving_rows":active_checks}
        print(menu.n,group,"corrected large F1",group_metrics[requested]["complete"]["micro_f1"],"medium F1",now["micro_f1"],flush=True)
    with (out/"scores.part").open("wb") as stream:
        np.savez_compressed(stream,**scores)
    (out/"scores.part").replace(out/"scores.npz")
    metrics["scores_sha256"] = digest(out/"scores.npz")
    write_json(out/"examples.json",examples)
    write_json(out/"metrics.json",metrics)
    return metrics


def report(results):
    lines = ["# 两套检查菜单的大型 RSI 决策模型", "",
             "每套菜单包含全部 21 个体检系统。模型根据当轮推理、既往病史和已返回的检查结果选择一组工具。"
             "Y 由医生推理中的明确计划自动提取，临床必要性缺少独立标注。","",
             "大版保留每套菜单的基础打分器，增加 65,536 桶文本嵌入、128 维 GRU 和跨工具联合读出。"
             "基础打分器读取全部可用既往信息。GRU 保留最初的既往事件、最近的病史和检查结果、最后五个既往事件，以及当前推理。"
             "每个种子的 3 个辅助大决策头按病例分折，在本折未参与训练的病例上预测。RSI 从这些预测发现多开和漏开，"
             "在另一批训练病例上估计校正权重。概率校准、阈值选择和校正验收各自使用独立 RL 开发病例。",""]
    for n, result in results.items():
        src = Menu(n)
        s = read_json(result_dir(src)/"selection.json")
        primary = result["primary"]
        r = read_json(result_dir(src)/"active_checkpoint.json")
        v = s["trainable_neural_parameters"]
        lines.extend([f"## {n} 项检查和 21 项体检","",
            f"大决策头有 {v['large_head']:,} 个参数，中版为 {v['medium_head']:,} 个，另有共同冻结的 {v['frozen_parent']:,} 个基础参数。"
            f"大版训练使用 {s['training_rows']:,} 个完整行动集合，来自 {s['training_cases']:,} 个病例，"
            f"其中 SFT 占 {s['training_sources']['SFT']:,} 回合，RL 占 {s['training_sources']['RL']:,} 回合。",
            f"在至少保留一条 RSI 校正的候选中，按开发病例的 Brier 分数选出大版种子 {r['seed']}。"
            f"同菜单的中版开发集对照为种子 {s['medium_comparator']['seed']}。"
            f"大版接受 {r['rounds_accepted']} 轮 RSI 校正，共 {r['rule_count']} 条，冻结阈值为 {r['threshold']:.8f}。","",
            "| RL 验证集 | 模型 | 病例 / 完整回合 | Precision | Recall | Micro-F1 | 多开 | 漏开 | 多项全对 | Brier |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for g in GROUPS:
            v = result["groups"][g]
            cn = "标准" if g==GROUPS[0] else "扩展"
            variants = [("medium","中版 RSI"),("active_base","大版校正前"),("active","大版 RSI")]
            if primary["active"]!=primary["large"]:
                variants.append(("large",f"大版开发集最优（种子 {s['selected_seed']}）"))
            for key, title in variants:
                m = v["models"][primary[key]]
                c = m["complete"]
                lines.append(f"| {cn} | {title} | {v['complete_cases']} / {c['n']:,} | {c['micro_precision']:.2%} | "
                    f"{c['micro_recall']:.2%} | {c['micro_f1']:.2%} | {c['extra_orders']:,} | {c['missed_orders']:,} | "
                    f"{c['multi_exact_set']:.2%} | {m['all_tools']['brier']:.5f} |")
        for g in GROUPS:
            v = result["groups"][g]
            cn = "标准" if g==GROUPS[0] else "扩展"
            m = v["models"][primary["active"]]
            d = v["paired"]["active_vs_medium"]
            lo,hi = d["micro_f1_ci95"]
            sel = m["selected"]
            lines.extend(["",f"{cn}集大版相对中版的 Micro-F1 变化为 {100*d['micro_f1_change']:+.2f} 个百分点，按病例重采样的 "
                f"95% 区间为 [{100*lo:+.2f}, {100*hi:+.2f}]。在大版实际选中的项目中，平均概率为 "
                f"{sel['mean_probability']:.2%}，按 Y 计的命中率为 {sel['prevalence']:.2%}。"
                f"大版单独在检查和体检上的 Micro-F1 分别为 {m['complete_test_items']['micro_f1']:.2%}、{m['complete_exam_items']['micro_f1']:.2%}。"])
        if primary["active"]!=primary["large"]:
            alt = s["models"][f"{s['selected_seed']}_rsi"]
            lines.extend(["",f"允许零条校正时，开发集 Brier 最低的是种子 {s['selected_seed']}，保留了 {alt['rule_count']} 条校正。"
                          f"其阈值为 {alt['threshold']:.8f}。[该对照权重](menu{n}/release/models/large_rsi.pt)"])
        lines.extend(["",f"[大版 RSI 权重](menu{n}/release/models/large_rsi_active.pt) · [训练样本与 Y](menu{n}/release/training_example.json) · "
            f"[三组种子的完整结果](menu{n}/release/metrics.json) · [冻结的设置](menu{n}/release/selection.json)",""])
    lines.extend(["多开和漏开按类别计数。多项全对的分母是至少有两个阳性目标的完整回合，要求全部命中且没有额外项目。"
                  "两个菜单分别标注，每个容量比较都使用同一菜单的相同行。标准和扩展 RL 验证集使用独立病例。"])
    (OUT/"results.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cuda","cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    torch.set_num_threads(3)
    menus = [Menu(n) for n in (82,42)]
    if any(not (result_dir(m)/"selection.json").is_file() for m in menus):
        p.error("Freeze both menu checkpoints before evaluating either RL cohort.")
    with run_lock(OUT):
        active = {m.n:publish_active(m) for m in menus}
        report({m.n:validate(m,torch.device(args.device),active[m.n]) for m in menus})
