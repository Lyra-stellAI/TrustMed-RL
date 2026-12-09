"""Compare historical selector decisions against common next-new-order labels and patient results."""
import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from all_model_outcomes import ANALYSIS, GROUPS, LEGACY, OUT, PRIOR
from doctor_action_model import limit_orders
from selected_result_yield import SOURCE, digest
from skip_order_data import ROOT, SKIP, read, records, write
from tool_catalog import PE


def directory(prefix):
    return next(ANALYSIS.glob(prefix+"_20*"))


@dataclass
class Arm:
    key: str
    name: str
    family: str
    n: int
    pred: np.ndarray
    limited: np.ndarray
    valid: np.ndarray
    file: str
    cutoff: str
    cap: str
    domain: str


class Comparison:
    def __init__(self):
        self.rows = list(records(OUT/"turn_evidence.jsonl"))
        self.ids = {r["row_id"]:i for i,r in enumerate(self.rows)}
        self.patients = np.array([r["pmcid"] for r in self.rows])
        self.menu = {82:read(directory("order_tools_reasoning")/"actions.json"),
                     42:[r["action"] for r in read(LEGACY/"data/tool_catalog.json")]}
        self.col = {n:{a:j for j,a in enumerate(names)} for n,names in self.menu.items()}
        self.truth = {}
        for n, names in self.menu.items():
            y, patient, new = (np.zeros((len(self.rows),len(names)),bool) for i in range(3))
            valid = np.zeros(len(y), bool)
            for i,r in enumerate(self.rows):
                if r[f"Y{n}"] is None:
                    continue
                valid[i] = True
                for mat, field in [(y,"Y"),(patient,"patient"),(new,"new")]:
                    for a in r[field+str(n)]:
                        mat[i,self.col[n][a]] = True
            assert not (new & ~patient).any()
            self.truth[n] = (valid,y,patient,new)
        self.arms = {}

    def arm(self, key, name, family, path, n=82, *, cutoff="", cap="历史解码", domain="all"):
        assert key not in self.arms
        blank = np.zeros((len(self.rows),len(self.menu[n])),bool)
        arm = Arm(key,name,family,n,blank,blank.copy(),
                  np.zeros(len(self.rows),bool),Path(path).relative_to(ROOT).as_posix(),str(cutoff),cap,domain)
        self.arms[key] = arm
        return arm

    def choices(self, arm, rid, values):
        if rid not in self.ids:
            return
        i = self.ids[rid]
        assert not arm.valid[i], (arm.key,rid)
        arm.valid[i] = True
        labels = set(values)-{SKIP}
        assert not (labels and SKIP in values)
        arm.pred[i, [self.col[arm.n][a] for a in labels]] = True
        if len(labels)<=3:
            arm.limited[i] = arm.pred[i]

    def matrix(self, arm, rows, matrix, names=None, excluded=frozenset(), *, limited=None):
        names = self.menu[arm.n] if names is None else names
        assert set(names) == set(self.menu[arm.n]) and matrix.shape == (len(rows),len(names))
        rr, ss = [], []
        for i,rid in enumerate(rows):
            j = self.ids.get(rid)
            if j is not None and self.patients[j] not in excluded:
                rr.append(j)
                ss.append(i)
        assert not arm.valid[rr].any() and len(set(rr)) == len(rr)
        arm.valid[rr] = True
        arm.pred[np.ix_(rr,[self.col[arm.n][a] for a in names])] = matrix[ss]
        if limited is not None:
            arm.limited[np.ix_(rr,[self.col[arm.n][a] for a in names])] = limited[ss]

    def scores(self, archive, configs, *, row_ids=None, n=82, source_names=None):
        with np.load(archive, allow_pickle=False) as scores:
            for stem, key, name, family, cut, blocked in configs:
                arm = self.arm(key,name,family,archive,n,cutoff=f"{cut:.9g}")
                for group in GROUPS:
                    ids = row_ids[group] if row_ids else scores[group+"_ids"]
                    values = scores[stem.format(g=group)]
                    values_selected = values >= cut
                    self.matrix(arm,ids,values_selected,source_names,blocked,limited=limit_orders(values_selected,values))

    def clone(self, old, key, name, domain, *, group=None, cap=None, mask=None):
        arm = self.arms[old]
        new = self.arm(key,name,group or arm.family,ROOT/arm.file,arm.n,cutoff=arm.cutoff,
                       domain=domain,cap=cap or arm.cap)
        new.valid = arm.valid.copy()
        new.pred = arm.pred.copy()
        new.limited = arm.limited.copy()
        if mask is not None:
            new.pred &= mask
            new.limited &= mask
        return new


NAMES = {"decision":"轻量 Decision","bert":"BiomedBERT","smollm":"SmolLM2-360M","qwen":"Qwen3-0.6B","openjev":"OpenJEV 9B"}
MENUS = {"descriptions":"说明＋示例","names":"仅类别名","examples_and_aliases":"示例＋别名"}


def early(c):
    pilot = OUT/"single_action_predictions.json"
    arm = c.arm("single","首版单项 Decision","单项试验",pilot,cap="1")
    for rid, labels in read(pilot).items():
        c.choices(arm,rid,labels)
    d = directory("order_sets_sft_rl")
    assert read(d/"actions.json") == c.menu[82]
    native = read(d/"calibrated_thresholds.json")["models"]
    splits = read(directory("order_sets")/"splits.json")["included_articles"]
    blocked = set(splits["train"]) | set(splits["calibration"]) | set(read(d/"case_splits.json")["old_fit_or_tune"])
    for model, settings in native.items():
        path = d/"models"/(model+"_scores.npz")
        configs = []
        for when, train in (("old","SFT"),("new","SFT＋RL")):
            for which,cut in settings[when].items():
                label = {"native":"原阈值","calibrated_f1":"开发集 F1 阈值","matched_extra_budget":"控制多开阈值"}[which]
                configs.append(("{g}_"+when,f"sets.{when}.{model}.{which}",f"{NAMES[model]} · {train} · {label}",
                                "早期集合模型",cut,blocked if when == "old" else set()))
        c.scores(path,configs)
    d = directory("order_tools_reasoning")
    for prefix,path,grp,ids in [
            ("plan",d,"仅 reasoning",{g:[r["row_id"] for r in records(d/(g+".jsonl"))] for g in GROUPS}),
            ("pilot",d/"pilot_before_inline_filter","早期未清理内嵌动作",read(OUT/"pilot_ids.json"))]:
        for archive in sorted((path/"models").glob("*_scores.npz")):
            stem = archive.name.removesuffix("_scores.npz")
            arch = stem.split("_")[0]
            info = read(archive.with_name(stem+"_metrics.json"))
            configs = [(variant+"_{g}", f"{prefix}.{arch}.{variant}",f"{NAMES[arch]} · {MENUS[variant]}",grp,
                        setting["threshold"],set()) for variant,setting in info["variants"].items()]
            c.scores(archive,configs,row_ids=ids)
    for stem,kind in [("decision_context","hash"),("context_gru","gru")]:
        d = directory("order_tools_decision_context" if kind=="hash" else "order_tools_history_gru")/"models"
        archive = d/(stem+"_scores.npz")
        metric = read(d/(stem+"_metrics.json"))
        with np.load(archive) as z:
            variants = [k.removesuffix("_rl_validation") for k in z.files if k.endswith("_rl_validation")]
        configs = []
        for v in variants:
            if kind=="hash":
                cut = metric["thresholds"].get(v,metric["thresholds"]["context"])
            else:
                cut = metric["variants"]["reasoning_only" if v=="reasoning_only" else "context"]["threshold"]
            label = {"context":"全输入","reasoning_only":"仅 reasoning 训练","reasoning_refit":"仅 reasoning 重训",
                     "archived_reasoning":"旧 reasoning 权重","context_reasoning_only":"推理时仅 reasoning",
                     "without_history":"隐藏病史","without_workup":"隐藏既往检查",
                     "context_without_history":"隐藏病史","context_without_workup":"隐藏既往检查"}[v]
            configs.append((v+"_{g}",kind+"."+v,kind.upper()+" · "+label,"历史上下文",cut,set()))
        c.scores(archive,configs)
    d = directory("order_tools_rsi")
    f = read(d/"frozen.json")
    p = read(d/"precision_calibration.json")["models"]
    configs = []
    for arm, k in (("starting","base_checkpoint"),("rsi","champion")):
        for op, cut in [("原阈值",f[k]["threshold"]),("精度阈值",p[arm]["threshold"])]:
            configs.append(("{g}_"+arm, "hash_rsi."+arm+"."+op, ("哈希基线" if arm=="starting" else "哈希 RSI")+" · "+op,
                            "首版 RSI",cut,set()))
    c.scores(next((d/"evaluations").glob("*/scores.npz")),configs)


def recurrent(c):
    abbr = {"base":"无 RSI","rsi":"RSI","stage1":"一阶段","readout":"仅读出层",
            "rlcd":"RLCD","exact":"精确目标对照","small":"小版","medium":"中版",
            "initial":"初始","crossfit":"交叉拟合","release":"发布"}
    d = directory("order_tools_rlcd")
    thresholds = read(d/"metrics.json")["groups"][GROUPS[0]]["models"]
    c.scores(d/"scores.npz", [("{g}_"+k,"prob."+k,"父模型 · "+j,"RLCD 对照",thresholds[k]["threshold"],set())
                              for k,j in [("rsi_deployed","原校准"),("rsi_platt","Platt 校准")]])
    sel = read(LEGACY/"selection.json")["models"]
    c.scores(LEGACY/"scores.npz",[("{g}_"+k,"42.medium."+k,"中版 · "+abbr[k.split("_")[1]]+" · "+k.split("_")[0],
                                  "42 类中版",r["threshold"],set()) for k,r in sel.items()],n=42)
    for n in (82,42):
        path = OUT/f"replay{n}.npz"
        meta = read(path.with_suffix(".json"))
        assert digest(path) == meta["predictions_sha256"]
        with np.load(path) as z:
            ids, actions = z["ids"], list(z["actions"])
            for k,v in meta["models"].items():
                tokens = k.split("_")
                if tokens[0] == "large":
                    _,stage,seed,kind = tokens
                    group = f"{n} 类大版"
                    name = f"大版 · {abbr[stage]} · {abbr[kind]} · {seed}"
                elif tokens[0] == "capacity":
                    _,seed,size,kind = tokens
                    group = "RLCD 容量与 RSI"
                    name = f"{abbr[size]} · {abbr[kind]} · {seed}"
                else:
                    _,seed,kind = tokens
                    group = "RLCD 训练对照"
                    name = f"小版 · {abbr[kind]} · {seed}"
                arm = c.arm(f"{n}.{k}",name,group,ROOT/v["source"],n,cutoff=f'{v["threshold"]:.9g}')
                c.matrix(arm,ids,z[k],actions,limited=z[k+"__top3"])


def recent(c):
    specs = [
        ("skip","order_tools_skip", "联合与分头", "predictions", [
            ("medium_joint","中版联合"),("medium_split","中版分头"),("large_joint","大版联合"),("large_split","大版分头")]),
        ("menu","order_tools_clinical_l3","菜单说明","",[
            ("original","旧说明＋少量示例"),("clinical_l3","专业说明＋1,036 个 L3"),
            ("descriptions_only","专业长说明，无示例或别名")]),
        ("precision","order_tools_precision_rsi","精度 RSI","",[
            ("baseline","旧菜单基线"),("threshold_only","只优化阈值"),("baseline_at_rsi_threshold","基线用 RSI 阈值"),
            ("rsi_at_original_threshold","RSI 用原阈值"),("rsi","标准精度 RSI"),("high_precision_rsi","高精度 RSI")]),
        ("gate","order_tools_skip_comparison","Skip 策略","",[
            ("baseline","精度基线"),("rsi","精度 RSI"),("baseline_at_rsi_threshold","基线用 RSI 阈值"),
            ("rsi_at_original_threshold","RSI 用原阈值"),("without_any_rsi","完全关闭 RSI"),("lower_cut","降低阈值"),
            ("independent","独立 Skip 头"),("rescue_only","空选挽回"),("names_only","按名称挽回"),
            ("combined","组合挽回"),("archived_explicit_head_short_menu","短菜单显式头")]),
        ("action","order_tools_doctor_action","医生动作消融","predictions",[
            ("rsi","RSI 基线"),("rescue","挽回基线"),("no_action","无动作输入"),("verb","仅动作类型"),
            ("full","类型＋填写项目"),("action_only","仅用医生动作"),("full_if_empty","空选时读填写项目")]),
        ("full","order_tools_action_skip_rsi_ab","显式 Skip · 动作含项目","models",[
            ("rsi_off","无 RSI"),("joint_rsi","联合 RSI"),("rsi_on","历史 RSI"),("switch_off","历史开关关闭")]),
        ("full_empty","order_tools_action_skip_rsi_ab","含项目 · 只复核空选","empty_review",[
            ("rsi_off","无 RSI"),("joint_rsi","联合 RSI"),("rsi_on","历史 RSI")]),
        ("verb","order_tools_verb_skip_rsi_ab","显式 Skip · 仅动作类型","models",[
            ("rsi_off","无 RSI"),("joint_rsi","联合 RSI"),("full_rsi_off","含项目无 RSI 对照"),
            ("full_joint_rsi","含项目联合 RSI 对照")])]
    for prefix,ds,group,sub,variants in specs:
        d = directory(ds)
        paths = ([d/(g+"_predictions.jsonl") for g in GROUPS] if prefix=="skip" else
                 sorted(d.glob("*predictions.jsonl")))
        arms = {k:c.arm(prefix+"."+k,name,group,paths[0],cap="3" if prefix in ("action","full","full_empty","verb")
                        else "历史解码") for k,name in variants}
        for path in paths:
            for row in records(path):
                if row["row_id"] not in c.ids:
                    continue
                vals = row[sub] if sub else row
                for k,arm in arms.items():
                    labels = vals[k]
                    c.choices(arm,row["row_id"],labels["decision_actions"] if isinstance(labels,dict) else labels)
        for arm in arms.values():
            assert arm.valid.all()
            if arm.cap == "3":
                assert np.all(arm.pred.sum(1)<=3)
    tests = np.array([not a.startswith(PE) for a in c.menu[82]])
    for size, label in [("medium","中版"),("large","大版")]:
        for domain, columns, tag in [("tests",tests,"检查专头"),("exams",~tests,"体检专头")]:
            c.clone("skip."+size+"_split",f"head.{size}.{domain}",label+tag,domain,
                    group="独立专头",mask=columns)
    add_skip_replays(c)
    empty = c.arm("always_skip","始终 Skip","规则对照",directory("order_tools_skip")/"metrics.json")
    empty.valid[:] = True
    teacher = c.arm("teacher","弱标签生成规则（参照上限）","规则对照",directory("order_tools_skip")/"rule_only_baseline.json")
    teacher.valid, teacher.pred = c.truth[82][0].copy(), c.truth[82][1].copy()


def add_skip_replays(c):
    path = directory("order_tools_skip")
    sel = read(path/"selection.json")
    winner = {k:r["seed"] for k,r in sel["models"].items()}
    configs = read(OUT/"skip_history.json")
    large = directory("order_tools_large_rsi")/"menu82/release"
    source = large/"scores.npz"
    settings = read(large/"selection.json")
    for group in GROUPS:
        with np.load(OUT/(group+"_skip_history.npz")) as z, np.load(source) as history:
            ids, names = z["ids"], list(z["actions"])
            ix = [c.ids[i] for i in ids]
            assert names==c.menu[82]
            for k, description in configs[group].items():
                arm,seed = k.rsplit("_",1)
                if int(seed)==winner[arm]:
                    existing = c.arms["skip."+arm]
                    np.testing.assert_array_equal(existing.pred[ix],z[k])
                    existing.limited[ix] = z[k+"__top3"]
                    continue
                key = "skip_seed."+k
                if key not in c.arms:
                    c.arm(key,c.arms["skip."+arm].name+" · "+seed,"联合与分头 · 其余种子",
                          ROOT/description["sources"][0],cutoff=str(description["thresholds"]))
                c.matrix(c.arms[key],ids,z[k],limited=z[k+"__top3"])
            for size in ("large","medium"):
                for domain in ("tests","exams"):
                    c.arms[f"head.{size}.{domain}"].limited[ix] = z[f"{size}_{domain}__top3"]
            for k,name in [("hidden_ledger","中版联合 · 隐藏账本"),("output_filter_only","中版联合 · 解码后去重")]:
                key = "dedup."+k
                if key not in c.arms:
                    c.arm(key,name,"账本消融",path/"medium_joint_dedup_ablation.json")
                c.matrix(c.arms[key],ids,z[k],limited=z[k+"__top3"])
            pos = {rid:i for i,rid in enumerate(history[group+"_ids"])}
            jj = [pos[i] for i in ids]
            for size, stem, cut, label in [
                    ("medium","73_medium_rsi",settings["medium_comparator"]["threshold"],"旧中版 RSI"),
                    ("large","41_large_rsi",settings["models"]["41_rsi"]["threshold"],"旧大版 RSI")]:
                p = history[group+"_"+stem][jj]
                m = (p>=cut) & ~z["seen"]
                k = "mask."+size
                if k not in c.arms:
                    c.arm(k,label+"＋输出去重","账本消融",source,cutoff=cut)
                c.matrix(c.arms[k],ids,m,limited=limit_orders(m,p))
                if size=="medium":
                    original = c.arms["menu.original"]
                    np.testing.assert_array_equal(m,original.pred[ix])
                    original.limited[ix] = c.arms[k].limited[ix]
            for key,arm in c.arms.items():
                prefix,_,v = key.partition(".")
                if key=="gate.archived_explicit_head_short_menu":
                    arm.limited[ix] = c.arms["skip.medium_joint"].limited[ix]
                elif prefix == "menu" and v!="original":
                    arm.limited[ix] = limit_orders(arm.pred[ix],-z["rank_"+v].astype(np.int16))
                elif prefix in ("precision","gate"):
                    name = ("base" if v in ("baseline","baseline_at_rsi_threshold","threshold_only") else
                            "without_any_rsi" if v=="without_any_rsi" else "rsi")
                    arm.limited[ix] = limit_orders(arm.pred[ix],-z["rank_"+name].astype(np.int16))


def statistics(c, arm, mask, unit, limit=False):
    columns = np.array([unit=="all" or (unit=="exams")==a.startswith(PE) for a in c.menu[arm.n]])
    _,y,patient,new = c.truth[arm.n]
    prediction = arm.limited if limit else arm.pred
    p, y, patient, new = [m[np.ix_(mask,columns)] for m in [prediction,y,patient,new]]
    chosen, target, tp, got, novel = (int(x.sum()) for x in (p,y,p&y,p&patient,p&new))
    assert novel<=got<=chosen and tp<=min(chosen,target)
    extra, miss = chosen-tp, target-tp
    def rate(a,b):
        return a/b if b else None
    return dict(turns=int(mask.sum()), patients=len(set(c.patients[mask])), selected=chosen, target=target,
                extra=extra, miss=miss, hit=tp, verified=got, new=novel, over=rate(extra,chosen),
                missed=rate(miss,target), precision=rate(tp,chosen), patient_rate=rate(got,chosen),
                new_rate=rate(novel,chosen), over_three_turns=int((prediction[mask].sum(1)>3).sum()))


def percent(v):
    return f"{100*v:.2f}%" if v is not None else "—"


METRICS = [("多选百分比","over"),("漏选百分比","missed"),("命中 Y 百分比","precision"),
           ("当轮核实有患者结果","patient_rate"),("当轮核实有新基线结果","new_rate")]


def report(c):
    masks = [a.valid & c.truth[a.n][0] for a in c.arms.values()]
    common = np.logical_and.reduce(masks)
    assert common.any()
    output, summary, equal = [], [], {}
    for a,valid in zip(c.arms.values(),masks):
        signature = hashlib.sha256(a.pred[valid].tobytes()+valid.tobytes()+str(a.n).encode()+a.domain.encode()).hexdigest()
        equivalent = equal.setdefault(signature,a.key)
        cohorts = [("available",valid),("paired",common)]
        if a.key!="teacher":
            assert not (a.limited & ~a.pred).any(), a.key
            np.testing.assert_array_equal(a.limited[valid].sum(1),np.minimum(a.pred[valid].sum(1),3),err_msg=a.key)
            cohorts.extend([("cap3",valid),("paired_cap3",common)])
        for scope,mask in cohorts:
            for domain in ("tests","exams","all"):
                if a.domain!="all" and domain!=a.domain:
                    continue
                result = statistics(c,a,mask,domain,limit="cap3" in scope)
                row = {"key":a.key, "group":a.family,"name":a.name,"menu":a.n,"cohort":scope,"unit":domain,
                       **result, "historical_cap":a.cap,"threshold":a.cutoff,"source":a.file,
                       "same_output_as":equivalent if a.key!=equivalent else ""}
                output.append(row)
                if domain=="tests" and scope=="available":
                    summary.append(row)
    latest = read(PRIOR/"summary.json")["groups"]["medical_proposal"]
    anchors = (("full.rsi_off","full_rsi_off"),("full.joint_rsi","full_joint_rsi"),
               ("verb.rsi_off","rsi_off"),("verb.joint_rsi","joint_rsi"))
    for key,original in anchors:
        r = next(x for x in summary if x["key"]==key)
        counts = latest[original]["counts"]
        assert (r["selected"],r["hit"],r["verified"],r["new"]) == (
            counts["selected"],counts["selected_in_Y"],counts["observed_any_stage"],counts["observed_new_baseline"])
    with (OUT/"metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
    public = {"tests":"检查","exams":"体检","all":"检查与体检"}
    for scope, filename in [("available","comparison"),("paired","same_turns"),("cap3","cap3"),("paired_cap3","same_turns_cap3")]:
        with (OUT/(filename+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            w = csv.writer(f)
            w.writerow(["实验","模型或策略","菜单（检查＋体检）","统计对象","轮数","患者数","已选","Y 项数",
                        *(s for s,k in METRICS),"多选数","漏选数","命中数","有患者结果项数","有新基线结果项数",
                        "整轮选超三项的轮数","配置 ID","冻结预测或权重"])
            for r in output:
                if r["cohort"]==scope:
                    w.writerow([r["group"],r["name"],f'{r["menu"]}+21',public[r["unit"]],r["turns"],r["patients"],r["selected"],r["target"],
                                *(percent(r[k]) for s,k in METRICS),*(r[k] for k in ("extra","miss","hit","verified","new",
                                    "over_three_turns","key","source"))])
    write(OUT/"summary.json",{"configurations":len(c.arms),"prediction_patterns":len(equal),
          "paired_turns":int(common.sum()),"paired_patients":len(set(c.patients[common])),
          "cohort_sizes":dict(Counter(int(m.sum()) for m in masks)),"verified_reference":dict(anchors),
          "evidence_sha256":digest(OUT/"turn_evidence.jsonl")})
    write(OUT/"paired_row_ids.json",[r["row_id"] for r,keep in zip(c.rows,common) if keep])
    write_markdown(output,c,common)


def write_markdown(output,c,common):
    same_patients = len(set(c.patients[common]))
    preamble = [
        "# 已跑过的检查与体检选择模型", "",
        f"原始 GiGPO RL 验证集含 431 名患者、4,822 个医生实际提交检查或体检的回合。共 {len(c.arms)} 个模型配置及对照，包含不同阈值、种子和消融。下表使用各配置有逐轮预测且所在菜单 Y 完整的回合。所有配置共同覆盖 {same_patients} 名患者、{common.sum():,} 轮。[共同回合比较](same_turns.md)",
        "", "每一项是某一回合中一个被选中的类别，同一类返回多条记录只计一项。主表只计检查，后面另列表格统计体检及两者合计。Skip 记为零项。完整组命中和模型输出的概率均不参与五列的计算。",
        "", "多选 = 已选但不在 Y / 全部已选。漏选 = Y 中未选 / 全部 Y。命中 Y = 已选且在 Y / 全部已选。Y 来自本轮 reasoning 中可映射的明确请求，再剔除历史上已确认开过的类别。两套菜单各自标注。", "",
        "有患者结果 = 已选且原始轨迹在该轮返回可归属该患者的文字或图像 / 全部已选。有新基线结果还要求证据属于基线，并且相同的结果此前未在轨迹中展示。只要有合格结果，正常和异常都计入。分子含 Y 外有结果的已选项。", "",
        "历史表使用各版本冻结的决策方式。另将每个模型本已选择的检查和体检放在一起，按自己的类别分数取前三项，同分按原菜单顺序。CSV 列有各项计数和历史上超过三项的轮数。历史医生没有执行的选择无法从当轮核实。这里衡量已记录证据的获取率，诊断改变或诊断不确定性下降需要另外评估。[每轮最多三项的全表](cap3.md)", "",
        "最早的 SFT 集合模型只评估与训练及调参无重叠的患者。未清理内嵌动作的早期试验可能读到 reasoning 内的类别文字。重建的逐轮顺序已与原验证集的标签分布、整组准确率及精确率核对。42 类按原菜单生成去重 Y，并按原回包的服务归属核实结果。82 类按可唯一归属的细分类记录核实。比较两套菜单时，类别粒度仍然不同。",
        "", "分头模型的专头行只统计相应动作族。生成 Y 的规则没有给类别排序，三项上限表仅保留有可复核决策或排序的策略。训练过程中的 epoch 由冻结模型代表。早期未通过预训练权重核验的 OpenJEV 产物已由核验后的 9B 版本取代，表中使用核验后的版本。", "",
        "有归档逐项决策或分数时优先使用原记录。仅保存权重的版本采用冻结权重重新推理。对于重新推理与原记录在阈值边界的微小差异，表内使用归档决定。[容量模型复核记录](replay82.json) · [Skip 分头复核记录](skip_history.json)", "",
        "[历史全量 CSV](comparison.csv) · [同回合 CSV](same_turns.csv) · [限三项 CSV](cap3.csv) · [同回合且限三项 CSV](same_turns_cap3.csv) · [原始分子与分母](metrics.csv) · [逐轮证据](turn_evidence.jsonl)", ""]
    for cohort,filename in [("available","results.md"),("paired","same_turns.md"),
                            ("cap3","cap3.md"),("paired_cap3","same_turns_cap3.md")]:
        if cohort=="available":
            lines = preamble.copy()
        else:
            paired = cohort.startswith("paired")
            capped = "cap3" in cohort
            lines = ["# "+("相同回合" if paired else "各模型最大覆盖范围")+(" · 每轮最多三项" if capped else " · 历史解码"), "",
                     f"统一比较范围为 {same_patients} 名患者、{common.sum():,} 轮。" if paired else
                     "每行使用该模型可复核且 Y 完整的验证回合。轮数列标出覆盖范围。",
                     "在每轮已选检查和体检中按本模型分数合并取前三项。" if capped else "沿用每个版本的归档解码。",
                     "各自使用对应菜单的去重 Y。[指标定义](results.md) · [相同回合且每轮最多三项](same_turns_cap3.md)",""]
        if cohort=="cap3":
            lines += ["## 常用版本的检查结果", "", "同一行的后两列均以全部已选检查为分母。详细表另列体检和检查与体检合计。",
                      "", "| 实验 | 模型 | 可比回合 | 已选检查 | 多选 | 漏选 | 命中 Y | 有患者结果 | 有新基线结果 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
            keys = ["single", *["sets.new."+model+".native" for model in NAMES], "hash.context","gru.context",
                    "82.rlcd_41_rlcd","42.medium.73_rsi","42.large_release_41_rsi","82.capacity_73_medium_rsi",
                    "82.large_release_101_rsi","skip.medium_joint","skip.medium_split","skip.large_joint","skip.large_split",
                    "menu.original","menu.clinical_l3","menu.descriptions_only","precision.rsi","precision.high_precision_rsi",
                    "action.action_only","verb.rsi_off","verb.joint_rsi","full.rsi_off","full.joint_rsi"]
            by_key = {r["key"]:r for r in output if r["cohort"]==cohort and r["unit"]=="tests"}
            for key in keys:
                r = by_key[key]
                cells = [r["group"],r["name"],f'{r["turns"]:,}',f'{r["selected"]:,}',*(percent(r[k]) for _,k in METRICS[:3]),
                         *(f'{percent(r[k])}（{r[count]:,}）' for k,count in [("patient_rate","verified"),("new_rate","new")])]
                lines.append("| "+" | ".join(cells)+" |")
            lines += ["", "[整表 CSV](cap3.csv) · [所有模型共同回合](same_turns_cap3.md) · [各版本历史原始解码](results.md)", ""]
        for domain, title in [("tests","检查"),("exams","体检"),("all","检查与体检合计")]:
            lines += ["## "+title, "", "| 实验 | 模型或策略 | 菜单 | 轮数 | 已选 | 多选百分比 | 漏选百分比 | 命中 Y 百分比 | 当轮核实有患者结果 | 当轮核实有新基线结果 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for r in output:
                if r["cohort"]==cohort and r["unit"]==domain:
                    cells = [r["group"],r["name"],f'{r["menu"]}+21',f'{r["turns"]:,}',f'{r["selected"]:,}',
                             *(percent(r[k]) for _,k in METRICS)]
                    lines.append("| "+" | ".join(cells)+" |")
            lines.append("")
        (OUT/filename).write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__ == "__main__":
    compare = Comparison()
    early(compare)
    recurrent(compare)
    recent(compare)
    report(compare)
