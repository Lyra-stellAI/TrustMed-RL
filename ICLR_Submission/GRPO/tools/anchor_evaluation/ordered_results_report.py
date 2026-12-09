"""Aggregate completed-order counts, anchor distributions and within-patient outcomes."""
import hashlib
import json
from collections import Counter

import numpy as np
import pandas as pd

from ordered_results_credit import COUNT
from ordered_results_extract import OUT, PRIOR, SEEDS
from workup_outcomes import comparison, match


def read(label):
    return pd.concat([pd.read_parquet(OUT/f"{stem}-{label}.parquet").assign(stem=stem) for stem in SEEDS],ignore_index=True)


def rollup(frame, dimensions, counts):
    pieces = []
    for split in ("all","development","holdout"):
        sub = frame if split=="all" else frame[frame.split==split]
        for source in ("pooled","gigpo","grpo"):
            block = sub if source=="pooled" else sub[sub.stem.str.startswith(source+"-")]
            if dimensions:
                result = block.groupby(dimensions,as_index=False,observed=True)[counts].sum()
            else:
                result = block[counts].sum().to_frame().T
                result["patients"] = block.case.nunique()
                result["episodes"] = len(block)
            pieces.append(result.assign(split=split,source=source))
    return pd.concat(pieces,ignore_index=True)


def summarize():
    c = read("credit")
    totals = rollup(c,["cohort","key"],COUNT)
    rates = ["one_step","one_roll","cross","exact","material","alt","alt_mat","pos","neg","zero","unknown"]
    for col in rates:
        totals[col+"_rate"] = totals[col]/totals.n
    assert np.array_equal(totals.cross+totals.one_roll+totals.unknown,totals.n)
    assert np.array_equal(totals.pos+totals.neg+totals.zero,totals.n)
    assert (totals.material<=totals.cross).all() and (totals.alt_mat<=totals.material).all()
    totals.to_csv(OUT/"step_credit.csv",index=False)
    c.to_csv(OUT/"step_credit_by_seed.csv",index=False)

    dims = ["cohort","key","steps","rollouts"]
    h = rollup(read("sizes"),dims,["groups","decisions"])
    h.to_csv(OUT/"group_sizes_exact.csv",index=False)
    group = ["source","split","cohort","key"]
    joined = h.groupby(group).decisions.sum().to_frame().join(totals.set_index(group)[["n","unknown"]])
    assert np.array_equal(joined.decisions+joined.unknown,joined.n)
    tables = []
    for field,cuts,labels in [("rollouts",[0,1,2,4,9],["1","2","3-4","5-9"]),
                              ("steps",[0,1,2,4,8,16,np.inf],["1","2","3-4","5-8","9-16","17+"])]:
        b = h.assign(size=pd.cut(h[field],cuts,labels=labels)).groupby(group+["size"],as_index=False,observed=True)[["groups","decisions"]].sum()
        b["fraction_of_groups"]=b["groups"]/b.groupby(group)["groups"].transform("sum")
        b=b.merge(totals[group+["n"]],on=group,validate="m:1")
        b["fraction_of_all_decisions"]=b.decisions/b.n
        tables.append(b.assign(dimension=field))
    bins = pd.concat(tables,ignore_index=True)
    bins.to_csv(OUT/"group_sizes_binned.csv",index=False)

    ep = read("flow")
    fold = {c:int.from_bytes(hashlib.sha256(c.encode()).digest()[:4],"big")%5 for c in ep.case.unique()}
    ep["split"]=np.where(ep.case.map(fold)==0,"holdout","development")
    cols = ["decisions","order_actions","test_items","exam_items","completed","direct_order","delayed_only","any_delayed",
            "completed_test","completed_exam","both_test_exam","returned_items","returned_tests","returned_exams",
            "image_only","empty","partial","full","ihc_requested","ihc_returned","direct","delayed"]
    flow=rollup(ep,[],cols)
    flow["completed_share_of_orders"]=flow.completed/flow.order_actions
    flow["returned_share_of_items"]=flow.returned_items/(flow.test_items+flow.exam_items)
    flow.to_csv(OUT/"order_flow.csv",index=False)
    checked=flow.merge(totals.query("cohort=='completed_order' and key=='all_events'")[["source","split","n"]],
                       on=["source","split"],validate="1:1")
    assert np.array_equal(checked.n,checked.completed)
    audit=Counter()
    unbound_receipts=0
    for s in SEEDS:
        audit.update(json.loads((OUT/f"{s}-provenance.json").read_text()))
        receipts=pd.read_parquet(OUT/f"{s}-receipts.parquet",columns=["visit","roll","ordered_item","rid"])
        unbound_receipts+=int(receipts.rid.isna().sum())
        exams=receipts.ordered_item.str.startswith("physical examination/").astype(int)
        actual=receipts.assign(exams=exams,tests=1-exams).groupby(["visit","roll"])[["tests","exams"]].sum()
        previous=pd.read_parquet(PRIOR/"features"/f"{s}-episodes.parquet",
                                 columns=["visit","roll","new_test_reports","new_exam_reports"]).set_index(["visit","roll"])
        np.testing.assert_array_equal(actual.reindex(previous.index,fill_value=0).to_numpy(),previous.to_numpy())
    errors=sum([json.loads((OUT/f"{s}-checks.json").read_text()) for s in SEEDS],[])
    validation=dict(rollouts=len(ep),patients=ep.case.nunique(),decisions=int(ep.decisions.sum()),
                    orders=int(ep.order_actions.sum()),completed=int(ep.completed.sum()),provenance=dict(audit),
                    unbound_public_report_lines=unbound_receipts,per_rollout_test_exam_totals_verified=len(ep),
                    trainer_max_abs_error=max(e["maximum_abs_error"] for e in errors),trainer_checks=len(errors))
    assert validation["orders"]==1466133 and validation["decisions"]==2123829
    (OUT/"validation.json").write_text(json.dumps(validation,indent=2),encoding="utf-8")
    ep["case_id"]=ep.case
    matched=match(ep)
    outcomes=pd.concat([comparison(matched if arm=="pooled" else matched[matched.stem.str.startswith(arm+"-")],
                                   arm,True,metrics=["completed","returned_tests","returned_exams","returned_items",
                                                     "direct","delayed","ihc_returned"])
                        for arm in ["pooled","gigpo","grpo"]],ignore_index=True)
    outcomes.to_csv(OUT/"correct_vs_incorrect.csv",index=False)
    return flow,totals,bins,outcomes,validation


def markdown(flow,totals,bins,outcomes,validation):
    a=flow.query("source=='pooled' and split=='all'").iloc[0]
    rows=totals.query("source=='pooled' and split=='all'").set_index(["cohort","key"])
    candidates=[
        ("有结果的开单，v8","completed_order","v8"),
        ("有结果的开单，开单前全部已得结果一致","completed_order","all_events"),
        ("有结果的开单，开单前分层匹配","completed_order","event_supported"),
        ("同一组报告返回后的下一步","first_decision_after_report","same_return"),
        ("同一组报告返回后，下一步也开单且有结果","next_completed_order_after_report","same_return"),
        ("同一免疫染色报告返回后的下一步","first_decision_after_ihc_report","same_return")]
    dist=bins.query("source=='pooled' and split=='all' and dimension=='rollouts'").pivot(index=["cohort","key"],columns="size",values="fraction_of_groups")
    measures=["1","2","3-4","5-9"]
    contents=[
        "# 只统计开单且拿到结果的 workup",
        f"六份 GiGPO 和 GRPO 历史轨迹覆盖 {int(a.patients):,} 位病人。{int(a.order_actions):,} 次检查或查体订单中，"
        f"**{int(a.completed):,} 次（{a.completed/a.order_actions:.2%}）取得了至少一个可归属的新书面结果**。其中 "
        f"{int(a.direct_order):,} 次在订单或后续交付批次直接得到文字，另有 {int(a.delayed_only):,} 次到专科解读才首次得到文字。"
        f"{int(a.image_only):,} 次只取得新图像，{int(a['empty']):,} 次没有取得新文字或新图像。把已交付图像也认作结果时，共 "
        f"{int(a.completed+a.image_only):,} 次（{(a.completed+a.image_only)/a.order_actions:.2%}）。[订单流向](order_flow.csv)",
        f"一张订单可以请求多个类别。实际取得结果的请求项为 {int(a.returned_items):,} / {int(a.test_items+a.exam_items):,}"
        f"（{a.returned_share_of_items:.2%}），其中检验、病理、影像及生理检查 {int(a.returned_tests):,} 项，查体 {int(a.returned_exams):,} 项。"
        f"{int(a.partial):,} 张订单只有部分项目有结果。请求免疫染色 {int(a.ihc_requested):,} 次，其中 "
        f"{int(a.ihc_returned):,} 次取得了该项的新书面结果（{a.ihc_returned/a.ihc_requested:.2%}）。",
        "## 怎样认定一张单有结果",
        "直接回报按原订单的请求类别匹配公开返回行。分批交付按原订单回合匹配。专科解读必须有同一 rollout 之前已下单并实际交付的对应影像，以及能对应到这份研究的公开文字。结果在第一次实际返回时进入后续 anchor。对于开单步骤，事后仅用这项关联选择哪些原订单进入离线统计，anchor 本身使用开单前的状态。",
        "明确的正常或阴性所见也计入。缺项提示、空报告、尚未交付的图像和同一 rollout 再次收到的相同结果不增计。图像单列。重复开单后首次提供新结果按实际记录归属。菜单只支持按类别下单，批内动作差异按实际得到结果的请求类别集合计算。[逐项归属示例](example_order_receipts.csv)",
        "## 在有结果的订单中重新分组",
        "按原病人、采样批次和运行分别重建组。每一步需要同组至少两条不同 rollout 才给局部优势。v8 保留原来的记录数量表示。精确及分层规则的临床记录只取先前已开单并已见到的书面结果。分层规则仍固定操作条件和已得到的免疫染色报告。比较返回后的下一步时，要求两边刚刚得到同一组病人内事件 ID 及请求类别，并匹配可用动作、待解读专科、未读图像和剩余预算档。表中所有百分比均以该行决策为分母。",
        "| 样本与 anchor | 决策数 | 仅一条 rollout | 有其他 rollout | 有对照且局部优势有幅度 | 有不同合法选择且局部优势有幅度 |\n|---|---:|---:|---:|---:|---:|\n"+
        "\n".join(f"| {label} | {int(r.n):,} | {r.one_roll_rate:.2%} | {r.cross_rate:.2%} | {r.material_rate:.2%} | {r.alt_mat_rate:.2%} |"
                  for label,c,k in candidates for r in [rows.loc[(c,k)]]),
        "在开单样本中，两张单只有最终拿到结果的项目不同，才算不同选择。在报告返回后的样本中，比较的是下一步医生实际采取的合法动作。局部优势有幅度指绝对值超过 0.05。保留原时间轴上的 v6 回报、ρ = 0.10、γ = 0.99 和原动作扣分。对 GRPO 历史动作使用同样的 GiGPO 离线估计。历史 GRPO 使用轨迹级优势。[分算法与留出病人结果](step_credit.csv)",
        f"同一张订单可先返回一部分化验结果，后来再由专科送达病理报告，两次送达都可能带来下一次 workup 决策。每个收到新报告的时点只取紧随其后的第一步，结束 workup 后的动作不在这个分母中。要求两边刚得到相同报告，且此前全部已得检查结果也相同，有另一条 rollout 可比的比例为 {rows.loc[('first_decision_after_report','same_return_and_history')].cross_rate:.2%}。对于免疫染色，相应比例从仅匹配刚返回的染色报告时的 {rows.loc[('first_decision_after_ihc_report','same_return')].cross_rate:.2%} 变为 {rows.loc[('first_decision_after_ihc_report','same_return_and_history')].cross_rate:.2%}。",
        "## 每组有几条不同的 rollout",
        "这里以各方案中能够确定身份的组为分母。身份不确定的决策保留在上表的决策分母中。\n\n| 样本与 anchor | 1 条 | 2 条 | 3–4 条 | 5–9 条 |\n|---|---:|---:|---:|---:|\n"+
        "\n".join("| "+label+" | "+" | ".join(f"{dist.loc[(c,k),s]:.2%}" for s in measures)+" |" for label,c,k in candidates),
        "同一 rollout 对同一 anchor 的重复访问仍只计一条 rollout。有对照的组也可能回报都相同，此时局部优势为零。[每组步数及 rollout 数量](group_sizes_binned.csv) · [精确分布](group_sizes_exact.csv)",
        "## 正确与错误诊断",
        "只比同一病人、同一批次中既有答对又有答错的回答任务。先在该次就诊内比较，再按每位病人等权。区间按病人配对重采样 2,000 次。以下单位为每条 rollout。",
        "| 指标 | 答对 | 答错 | 差值及 95% 区间 |\n|---|---:|---:|---:|\n"+
        "\n".join(f"| {name} | {r.correct:.2f} | {r.incorrect:.2f} | {r.difference:+.2f} [{r.low:+.2f}, {r.high:+.2f}] |"
                  for key,name in [("completed","有结果的订单数"),("returned_tests","拿到结果的检验等请求项"),("returned_exams","拿到结果的查体请求项")]
                  for r in [outcomes.query("cohort=='pooled' and metric==@key").iloc[0]]),
        "病例 PMC4144218 的 rollout 8 第 12 步开了组织病理和免疫染色，第 14 步病理解读返回了 HHV-8 阳性。rollout 5 第 13 步开的组织病理也收到了报告，其请求中没有免疫染色。两条都计入有结果的组织病理订单，只有 rollout 8 计入免疫染色完成数。[两条轨迹的订单及实际结果](example_order_receipts.csv) · [同病人比较](correct_vs_incorrect.csv)",
        f"在 {validation['rollouts']:,} 条轨迹上逐条核验了新返回的检验和查体所见数，全部与独立的历史账本相符。{validation['unbound_public_report_lines']:,} 条公开结果可以确认属于请求的类别，但无法唯一绑定到历史病历的一条记录。它们计入已得到的结果，在要求精确事件 ID 的匹配中单列。全部关联使用同一历史病历版本。"
        f"在六个运行中用训练器函数核对了 {validation['trainer_checks']} 个运行、样本和 key 的组合，每组合抽取三个原 checkpoint，最大绝对误差 {validation['trainer_max_abs_error']:.3g}。按后续成功取得报告筛选，衡量的是这些历史订单内部的相对分数。评估开空单的代价或上线后的策略表现需要更宽的决策样本。[核验](validation.json)"]
    (OUT/"report.md").write_text("\n\n".join(contents)+"\n",encoding="utf-8")


if __name__=="__main__":
    result=summarize()
    markdown(*result)
    print("Verified six runs and wrote completed-order report.",flush=True)
