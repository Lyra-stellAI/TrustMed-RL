"""Build causal full-proposal sets in simulator menu v2 before fitting the no-RSI model."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from decision_context import digest
from doctor_action_data import proposed_action
from doctor_action_model import MEDICAL, parse_proposal
from legacy42_data import DATA as SOURCE, OUT as NATIVE
from legacy42_ledger import NativeLedger
from rsi_feedback import run_lock
from skip_order_data import ROOT, SKIP, read, records, write
from tool_catalog import PE


OUT = ROOT/"analysis/order_tools_legacy42_full_skip_off_20261207"
DATA = OUT/"data"
GROUPS = ("rl_validation","rl_validation_extended")
WEIGHTS = OUT/"medium_legacy42_full_explicit_skip_rsi_off_cap3.pt"
INPUT = ("turn","prior_history","prior_workup","prior_orders","reasoning","doctor_action","doctor_action_menu")


def menu_and_aliases():
    sys.path.insert(0,str(ROOT/"ICLR_Submission/GRPO/core"))
    import sp_consult as sim
    menu = read(SOURCE/"tool_catalog.json")
    actions = [t["action"] for t in menu]
    assert actions == [*sim.TEST_PAIRS_V2,*(PE+s for s in sim.PE_ORDER_NAMES)]
    cross = {a.casefold():[a] for a in actions}
    for a in sim.TEST_PAIRS_V1:
        cross[a.casefold()] = ["/".join(sim.served_pair(*a.split("/",1),2))]
    return menu,cross


def prepare(groups):
    development = "train" in groups
    source_manifest = SOURCE/("development_manifest.json" if development else "validation_manifest.json")
    manifest = read(source_manifest)
    menu,aliases = menu_and_aliases()
    actions = [t["action"] for t in menu]
    assert digest(SOURCE/"tool_catalog.json")==manifest["inputs"]["menu"] and len(actions)==63
    mapper = NativeLedger(actions,aliases)
    by_file = defaultdict(lambda:defaultdict(dict))
    groups_rows = defaultdict(list)
    subjects = {}
    for g in groups:
        path = SOURCE/(g+".jsonl")
        assert digest(path)==manifest["files"][path.name]
        group_cases = set()
        for r in records(path):
            if not r["complete"] or (g=="calibration" and r["source"]!="RL"):
                continue
            o = r["origin"]
            entry = {k:r[k] for k in ("row_id","pmcid","turn","origin","source","prior_history","prior_workup",
                                      "reasoning","decision_quote","evidence")}
            assert all(e["turn"]<r["turn"] for e in r["prior_history"]+r["prior_workup"])
            entry.update(intent_target=r["target"],doctor_action_menu="legacy",complete=True)
            queue = by_file[o["episode_file"]][o["episode_line"]]
            assert r["turn"] not in queue
            queue[r["turn"]]=entry
            groups_rows[g].append(entry)
            group_cases.add(r["pmcid"])
        assert all(group_cases.isdisjoint(s) for s in subjects.values())
        subjects[g] = group_cases
    for filename, wanted in by_file.items():
        with (ROOT/filename).open("rb") as f:
            for number,raw in enumerate(islice(f,max(wanted)),1):
                if number not in wanted:
                    continue
                ep = json.loads(raw)
                these = wanted[number]
                snapshots = mapper.ledger(ep["turns"],set(these))
                for t in ep["turns"]:
                    n = t["turn"]
                    if n not in these:
                        continue
                    row = these[n]
                    assert ep["meta"]["pmcid"]==row["pmcid"]
                    ledger,seen,_ = snapshots[n]
                    body,source = proposed_action(t)
                    pending = set(row["intent_target"])-seen
                    row.update(prior_orders=ledger, doctor_action=body, action_source=source,
                               target=sorted(pending) or [SKIP], repeats_removed=sorted(set(row["intent_target"]) & seen))
        print("Joined native proposals",Path(filename).parent.parent.name,flush=True)
    DATA.mkdir(parents=True,exist_ok=True)
    stats, previews = {}, {}
    for g,rows in groups_rows.items():
        counts, action_counts, distribution = Counter(),Counter(),Counter()
        filename = DATA/(g+".jsonl")
        tmp = filename.with_suffix(".part")
        with tmp.open("w",encoding="utf-8",newline="\n") as out:
            for r in rows:
                assert set(r["target"]) <= (set(actions)|{SKIP}) and "doctor_action" in r
                counts[r["source"]] += 1
                if r["doctor_action"]:
                    action_counts[r["source"]] += 1
                size = len(set(r["target"])-{SKIP})
                distribution[size]+=1
                out.write(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n")
                if g=="train" and r["doctor_action"] and parse_proposal(r["doctor_action"])[0] in MEDICAL:
                    kind = ("repeat_skip" if size==0 and r["repeats_removed"] else "multi_test" if size==2 and
                            all(not a.startswith(PE) for a in r["target"]) else "exam" if size==1 and
                            r["target"][0].startswith(PE) else None)
                    if kind and kind not in previews:
                        previews[kind]={"row_id":r["row_id"],"pmcid":r["pmcid"],"origin":r["origin"],
                             "input":{k:r[k] for k in INPUT},"intent_target":r["intent_target"],
                             "repeats_removed":r["repeats_removed"],"Y":r["target"],"decision_quote":r["decision_quote"]}
        tmp.replace(filename)
        stats[g]={"rows":len(rows),"patients":len(subjects[g]),"sources":dict(counts),
                  "with_pre_execution_proposal":dict(action_counts),"next_order_set_sizes":dict(distribution),
                  "sha256":digest(filename)}
    if development:
        write(DATA/"tool_catalog.json",menu)
        write(DATA/"legacy_crosswalk.json",aliases)
        write(DATA/"training_preview.json",previews)
        (DATA/"loss.md").write_text(
            "# 原菜单中版的训练目标\n\n"
            "每行输入为当前 reasoning、此前的病史和检查、此前已确认开过的原生类别，以及医生在执行前提交的动作类型和填写项目。"
            "原菜单提供 42 项检查、21 项体检，另有一个互斥的 Skip。\n\n"
            "完整 reasoning 的本轮意图记为 intent_target。剔除已开类别得到下单头的目标 Y，剩余为空时 Y 为 Skip。"
            "检查结果与当前回合实际执行的动作均不用于生成 Y。多项请求保留整个目标集合，包括超过三项的目标。\n\n"
            "1. 复用在训练患者上三折交叉拟合的原菜单监督编码器。新中版读出网络以原始 63 位意图向量为目标，"
            "对每条证据路径把各类别的二元交叉熵相加。先训练读出层 6 轮，再训练 5 轮 RLCD。"
            "RLCD 每例采样 4 条证据路径，损失为平均读出损失 + 0.30 ×（策略梯度损失 + 0.04 × 路径分布与可用路径均匀分布的 KL）。\n"
            "2. 动作头学习去重后的 Y。损失为可选类别多标签二元交叉熵之和，加上 1.5 × 动作族参数平方和与 7 × 类别参数平方和，再除以训练行数。\n"
            "3. 显式 Skip 头学习 Y 是否为空。损失为逐行二元交叉熵之和，加上 1.5 × 权重平方和，再除以训练行数。\n\n"
            "原始动作缺失的 SFT 回合仍用于中版意图网络。动作头及 Skip 头使用有原始医生动作的训练行。"
            "分数的斜率和截距只在按患者分开的 RL 开发子集拟合。检查阈值 0.40、体检阈值 0.60、显式 Skip 阈值 0.50。"
            "每轮检查和体检合计最多三项。RSI 修正规则为零。\n",encoding="utf-8")
    write(DATA/("development.json" if development else "validation.json"),
          {"source_manifest_sha256":digest(source_manifest),"original_catalog_sha256":digest(SOURCE/"tool_catalog.json"),
           "original_inputs_sha256":{g:manifest["files"][g+".jsonl"] for g in groups},
           "splits":stats,"labels":"complete native reasoning requests minus previously acknowledged native categories",
           "actions":"original pre-execution <action> in doctor_raw or raw"})
    print(json.dumps(stats,ensure_ascii=True),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=["development","validation"])
    with run_lock(OUT):
        prepare(("train","calibration") if cli.parse_args().stage=="development" else GROUPS)
