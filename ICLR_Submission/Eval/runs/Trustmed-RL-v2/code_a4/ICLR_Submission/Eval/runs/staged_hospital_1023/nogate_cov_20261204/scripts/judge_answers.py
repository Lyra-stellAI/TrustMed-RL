"""judge_answers.py LABEL=RUN_DIR[,RUN_DIR...] ... --out FILE.json [--xlsx FILE.xlsx] -- are the final answers right?

    python judge_answers.py own=runs/one_case/own_p0,... bank=BANK --out reports/judge_answers.json

Every distinct final diagnosis of the runs given is put to the project's own diagnosis judge (Eval/code/judge_adapter:
the frozen rubric of code/eval/Reward.py plus the strict-entity addendum = rubric v2, gpt-5-mini, three samples, the
Tversky score with alpha 0.3 / beta 0.7 over FULL 1.0 / CORE 0.85 / PARTIAL 0.5), against TWO ground truths:

    official   what score_records.gold_of gives the judge in every table of the paper: orpha_name, else diagnosis
    complete   the profile's `gold_answer` sentence (Amber 2026-12-04 06:34 EST: "按照完整的答案判断")

Pass bar: 0.85 (run_eval.PASS_BAR). This is ONE judge of the rubric, not the paper's three-model panel with its
ontology floor (that panel needs an Anthropic key and MedGemma-27B on a GPU). An abstention has no diagnosis and is
not judged. Nothing is written into a run folder; the trajectories are only read. Needs OPENAI_API_KEY.
"""
from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVAL_CODE = HERE.parents[3] / "code"                             # ICLR_Submission/Eval/code
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(EVAL_CODE))
import report                                                   # noqa: E402
import judge_adapter as J                                       # noqa: E402
from score_records import gold_of                               # noqa: E402

PASS_BAR = 0.85
RUBRIC = "v2"


def judge(gt: str, pred: str) -> dict:
    prompt = J.judge_prompt(gt, pred, RUBRIC)
    verdicts = [v for v in (J._one_sample(prompt, J._default_sample) for _ in range(J.JUDGE_SAMPLES)) if v is not None]
    scores = []
    for v in verdicts:
        try:
            scores.append(float(J.compute_diagnosis_reward(v, return_details=True)["t_reward"]))
        except (KeyError, TypeError, ValueError):
            continue
    return {"t_reward": statistics.fmean(scores) if scores else None, "samples": scores, "verdicts": verdicts}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="LABEL=RUN_DIR[,RUN_DIR...]; RUN_DIR `BANK` = the three bank passes")
    ap.add_argument("--profiles", type=Path, default=HERE.parents[1] / "data" / "staged_profiles.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--xlsx", type=Path)
    ap.add_argument("--max-pairs", type=int, default=80, help="refuse to send more distinct pairs than this")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rows = []                                                    # (arm, run, case, kind, diagnosis)
    for spec in a.arms:
        label, _, dirs = spec.partition("=")
        for d in dirs.split(","):
            for run in (report.BANK if d == "BANK" else [Path(d)]):
                for rec in report.records(run):
                    f = rec.get("final") or {}
                    name = run.parent.name + "/" + run.name if run in report.BANK else run.name
                    rows.append((label, name, rec["meta"]["pmcid"], f.get("kind") or "?",
                                 (f.get("diagnosis") or "").strip(), str(f.get("reason") or "")))
    # only the cases of the FIRST arm (as report.py does): the bank holds every case of the test set, and judging is
    # paid per distinct pair — on 2026-12-04 a first version without this line sent the bank's answers on every case
    first = a.arms[0].partition("=")[0]
    cases = {r[2] for r in rows if r[0] == first}
    rows = [r for r in rows if r[2] in cases]
    gold: dict[str, dict] = {}
    with a.profiles.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                p = json.loads(line)
                if p.get("pmcid") in cases:
                    gold[p["pmcid"]] = {"official": gold_of(p), "complete": str(p.get("gold_answer") or "").strip()}
    rows = [r for r in rows if r[2] in gold]
    pairs = sorted({(r[2], which, r[4]) for r in rows if r[3] == "final_diagnosis" and r[4] for which in ("official", "complete")
                    if gold[r[2]][which]})
    print(f"{len(rows)} final answers on {len(cases)} case(s), {len(pairs)} distinct (case, ground truth, answer) pairs "
          f"to judge with {J.JUDGE_MODEL} x{J.JUDGE_SAMPLES} = {len(pairs) * J.JUDGE_SAMPLES} calls, rubric {RUBRIC} "
          f"({J.rubric_sha(RUBRIC)})", flush=True)
    if len(pairs) > a.max_pairs:
        sys.exit(f"judge_answers: {len(pairs)} pairs is more than --max-pairs {a.max_pairs}: nothing sent")
    with ThreadPoolExecutor(8) as pool:
        got = dict(zip(pairs, pool.map(lambda k: judge(gold[k[0]][k[1]], k[2]), pairs)))
    out = {"judge": J.JUDGE_MODEL, "samples": J.JUDGE_SAMPLES, "rubric": RUBRIC, "rubric_sha": J.rubric_sha(RUBRIC),
           "pass_bar": PASS_BAR, "gold": gold,
           "pairs": [{"case": c, "ground_truth": w, "answer": d, **got[(c, w, d)]} for c, w, d in pairs],
           "runs": [{"arm": r[0], "run": r[1], "case": r[2], "kind": r[3], "answer": r[4], "reason": r[5]} for r in rows]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    def cell(case, which, d):
        v = got.get((case, which, d))
        return None if v is None or v["t_reward"] is None else round(v["t_reward"], 3)

    def said(case, which, d):
        v = got.get((case, which, d))
        if not v or not v["verdicts"]:
            return ""
        x = v["verdicts"][0]
        m = "; ".join(f"{t.get('ground_truth')} ~ {t.get('predicted')} [{t.get('level')}]" for t in x.get("matches") or [])
        return f"gt {x.get('gt_count')}, pred {x.get('pred_count')}: " + (m or "no match")

    for case, g in gold.items():
        print(f"\n{case}\n  official ground truth: {g['official']}\n  complete ground truth: {g['complete']}")
    by_arm: dict[str, list] = collections.defaultdict(list)
    for r in rows:
        by_arm[r[0]].append(r)
    for label, rs in by_arm.items():
        n = len(rs)
        ok = {w: sum(1 for r in rs if (cell(r[2], w, r[4]) or 0) >= PASS_BAR) for w in ("official", "complete")}
        mean = {w: statistics.fmean([(cell(r[2], w, r[4]) or 0.0) for r in rs]) for w in ("official", "complete")}
        print(f"\n{label}: {n} answers | pass (>= {PASS_BAR}) official {ok['official']}/{n}, complete {ok['complete']}/{n}"
              f" | mean score official {mean['official']:.3f}, complete {mean['complete']:.3f} (an abstention scores 0 here)")
        for (kind, d, why), k in collections.Counter((r[3], r[4], r[5]) for r in rs).most_common():
            case = rs[0][2]
            if kind != "final_diagnosis" or not d:
                print(f"  x{k}  (no diagnosis: {kind} {why[:60]})")
                continue
            print(f"  x{k}  {d[:110]}")
            print(f"        official {cell(case, 'official', d)}  [{said(case, 'official', d)[:150]}]")
            print(f"        complete {cell(case, 'complete', d)}  [{said(case, 'complete', d)[:150]}]")
    if a.xlsx:
        from openpyxl import Workbook
        wb = Workbook()
        ws = wb.active
        ws.title = "逐次回答"
        ws.append(["组别", "运行", "病例", "结局", "模型的最终诊断", "标准答案（评分用）", "得分（评分用标准答案）", "是否通过(≥0.85)",
                   "完整标准答案", "得分（完整标准答案）", "是否通过(≥0.85)", "judge 的匹配（完整标准答案）"])
        for r in rows:
            g = gold[r[2]]
            so, sc = cell(r[2], "official", r[4]), cell(r[2], "complete", r[4])
            ws.append([r[0], r[1], r[2], r[3] if r[3] == "final_diagnosis" else f"{r[3]}: {r[5]}", r[4], g["official"],
                       so if so is not None else "未给诊断", "是" if (so or 0) >= PASS_BAR else "否", g["complete"],
                       sc if sc is not None else "未给诊断", "是" if (sc or 0) >= PASS_BAR else "否", said(r[2], "complete", r[4])])
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = min(70, max(10, max(len(str(c.value or "")) for c in col) + 2))
        a.xlsx.parent.mkdir(parents=True, exist_ok=True)
        wb.save(a.xlsx)
        print(f"\n{a.xlsx}")
    print(f"{a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
