"""把 OOD 的分数和主数据集摆到同一张表上（同一个 judging protocol 之下）。

    python ood/compare_ood.py --arm qwen3-vl-8b-instruct                    # 默认 protocol v2-41mini
    python ood/compare_ood.py --arm qwen3-vl-8b-instruct --protocol v2-primary

`--protocol` 决定读哪组字段：主表 `scores<sfx>.json` / 轨迹里的 `fused_t_reward<sfx>`
（baselines/common.PROTOCOLS，v2-41mini 的后缀是 `_v2m`）。两边必须是同一个 protocol
打的分，否则这张表不成立；脚本拒绝混用。

用主表 `scores<sfx>.json` 的定义重算两边，避免最常见的那个陷阱：

  * 分母是**全部 solvable episode**，弃权的 fused 计 0 —— 不是只在 dx 上取均值。
    只在 dx 上取均值会让一个"很少回答但答得准"的模型看起来遥遥领先。
  * 主数据集 2500 例里有 375 例 `difficulty == unsolvable`（本来就该弃权），
    必须剔除；OOD 两个语料每一例都是 solvable。不剔除的话弃权率完全没法比。

脚本会先验证自己的重算能复现 `scores.json` 的数字，对不上就报警 —— 这样定义
一旦漂移会被当场发现，而不是安静地产出一张不可比的表。
"""

from __future__ import annotations
import argparse, json, statistics, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
ROOT = CODE.parent                 # <bundle>
BASE = ROOT.parent                 # runs/ 和 runs_ood/ 所在
for _p in (str(CODE), str(CODE / "baselines")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as C                 # noqa: E402  baselines/common.py: PROTOCOLS

DEFAULT_PROTOCOL = "v2-41mini"


def seg(files, keep=None, sfx=""):
    per = []
    for f in files:
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        if keep:
            rows = [r for r in rows if r["meta"]["pmcid"] in keep]
        m = [r["metrics"] for r in rows]
        n = len(m)
        if not n:
            continue
        # score_arm's per-episode `score`: a judged dx = its fused t_reward, a
        # non-dx outcome = 0, an unjudged dx = excluded
        scores = []
        for x in m:
            if x.get("outcome_kind") == "dx":
                v = x.get(f"fused_t_reward{sfx}")
                if v is not None:
                    scores.append(float(v))
            else:
                scores.append(0.0)
        dx = [x for x in m if x.get("outcome_kind") == "dx"]
        if not scores:
            continue
        # the case's picture reached the doctor (only cases that have one count)
        fig = [x for x in m if (x.get("records_expected") or 0) > 0]
        per.append(dict(
            n=n,
            fused_primary=sum(scores) / len(scores),
            pass_at_085=sum(1 for x in scores if x >= 0.85) / len(scores),
            dx_rate=len(dx) / n,
            invalid_per_ep=sum(x.get("invalid_turns", 0) for x in m) / n,
            fact_recall=sum(x.get("fact_recall", 0.0) for x in m) / n,
            figure_seen=(sum(1 for x in fig if (x.get("assets_injected") or 0) > 0) / len(fig)
                         if fig else None),
        ))
    if not per:
        return None
    out = {"n_episodes": sum(p["n"] for p in per), "n_passes": len(per)}
    for k in per[0]:
        if k == "n":
            continue
        vals = [p[k] for p in per if p[k] is not None]   # figure_seen: None without a figure
        if not vals:
            out[k] = None
            continue
        out[k] = round(statistics.fmean(vals), 4)
        out[k + "_std"] = round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0
        out[k + "_per_pass"] = [round(v, 4) for v in vals]
    # 条件准确率：只在真的给出诊断的 episode 上
    if out["dx_rate"]:
        out["fused_given_dx"] = round(out["fused_primary"] / out["dx_rate"], 4)
        out["pass085_given_dx"] = round(out["pass_at_085"] / out["dx_rate"], 4)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--arm", default="qwen3-vl-8b-instruct")
    p.add_argument("--runs", type=Path, default=BASE / "runs")
    p.add_argument("--runs-ood", type=Path, default=BASE / "runs_ood")
    p.add_argument("--passes", type=int, default=3)
    p.add_argument("--protocol", choices=tuple(C.PROTOCOLS), default=DEFAULT_PROTOCOL,
                   help="judging protocol both sides were scored under (fields suffix)")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args(argv)
    proto = C.protocol(a.protocol)
    if proto.get("compose"):
        raise SystemExit(f"protocol {proto['name']!r} is test-set only (composed); no OOD scores exist for it")
    sfx = proto["suffix"]

    import pandas as pd
    df = pd.read_parquet(ROOT / "data" / "test.parquet")
    solvable = set(df.loc[df["difficulty"] != "unsolvable", "pmcid"])

    R = {}
    ind_files = [a.runs / a.arm / f"pass{i}" / "clean" / "trajectories.jsonl"
                 for i in range(a.passes)]
    if all(f.is_file() for f in ind_files):
        R["in_distribution_solvable"] = seg(ind_files, solvable, sfx)
    for ds in ("medqa", "nejm", "mtmeddialog"):
        fs = [a.runs_ood / ds / a.arm / f"pass{i}" / "trajectories.jsonl"
              for i in range(a.passes)]
        # 分母只含有 gold 的病例（见 make_tables_ood 里的同一条规则）
        pf = ROOT / "data" / "ood" / f"{ds}_profiles.jsonl"
        ids = ({json.loads(l)["pmcid"] for l in pf.open(encoding="utf-8") if l.strip()}
               if pf.is_file() else None)
        if all(f.is_file() for f in fs):
            R[f"ood_{ds}"] = seg(fs, ids, sfx)

    # 自检：能不能复现同一 protocol 的 scores<sfx>.json
    check = {}
    sj = a.runs / a.arm / f"scores{sfx}.json"
    if sj.is_file() and "in_distribution_solvable" in R:
        ref = json.loads(sj.read_text(encoding="utf-8")).get("solvable", {})
        mine = R["in_distribution_solvable"]
        for k in ("fused_primary", "pass_at_085", "dx_rate"):
            if k in ref:
                d = abs(mine[k] - ref[k]["mean"])
                check[k] = {"mine": mine[k], "scores_json": round(ref[k]["mean"], 4),
                            "match": d < 0.006}
        bad = [k for k, v in check.items() if not v["match"]]
        if bad:
            print(f"⚠ 与 scores.json 对不上: {bad} —— 定义可能漂移了，这张表不可比",
                  file=sys.stderr)

    doc = {"arm": a.arm, "protocol": proto["name"], "judges": list(proto["judges"]),
           "rubric": proto["rubric"], "fields_suffix": sfx,
           "note": f"分母为全部 solvable episode，弃权 fused 计 0（与 scores{sfx}.json 同定义）；"
                   "主数据集已剔除 375 例 difficulty==unsolvable；OOD 表无弃权动作",
           "reproduces_scores_json": check, "results": R}

    out = a.out or a.runs_ood / f"comparison_{a.arm}.json"
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")

    hdr = f"{'':28s} {'n':>6} {'fused':>16} {'pass@0.85':>16} {'dx_rate':>9} {'fig seen':>9}"
    lines = [hdr, "-" * len(hdr)]
    label = {"in_distribution_solvable": "主数据集 (solvable)",
             "ood_medqa": "OOD MedQA", "ood_nejm": "OOD NEJM",
             "ood_mtmeddialog": "OOD MTMedDialog (无检查面)"}
    for k, v in R.items():
        lines.append(f"{label.get(k,k):28s} {v['n_episodes']:6d} "
                     f"{v['fused_primary']:9.4f}±{v['fused_primary_std']:<5.4f} "
                     f"{v['pass_at_085']:9.4f}±{v['pass_at_085_std']:<5.4f} "
                     f"{v['dx_rate']:9.4f} "
                     + ("—".rjust(9) if v.get("figure_seen") is None
                        else f"{v['figure_seen']:9.4f}"))
    lines += ["", "条件准确率（只在给出诊断的 episode 上）:"]
    for k, v in R.items():
        if "fused_given_dx" in v:
            lines.append(f"  {label.get(k,k):26s} fused|dx={v['fused_given_dx']:.4f}"
                         f"   pass@0.85|dx={v['pass085_given_dx']:.4f}")
    txt = "\n".join(lines)
    print(txt)
    out.with_suffix(".txt").write_text(txt + "\n", encoding="utf-8")
    print(f"\n-> {out}\n-> {out.with_suffix('.txt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
