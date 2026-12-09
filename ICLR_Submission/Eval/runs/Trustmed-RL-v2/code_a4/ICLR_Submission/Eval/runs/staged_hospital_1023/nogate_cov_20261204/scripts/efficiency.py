"""efficiency.py RUN [RUN ...] [--same-as REF] [--xlsx FILE] -- accuracy, and what the workup turns bought, per run.

Amber 2026-12-06 03:50 EST: "总结results，包括准确率和actions的efficiency，how many are unavailable, 多少workup轮数是没有任何
information gain".

RUN is a folder under runs/ of this folder; its scored snapshot is read (runs/RUN/_snap/<arm>/: per_case_v2.parquet
and pass0/clean/{trajectories,dialogue,order_entry}.jsonl), so the scores and the counts are of the same episodes.
--same-as REF: a run that holds more cases than REF is also shown in two parts, the cases REF holds and the others.
No model is called. The cases are frozen test cases: counting and scoring only.

WHAT THE WORDS MEAN (written into the workbook too)
  information turn      a workup turn spent on getting information: order_tests, physical_examination, search,
                        consult_specialist, and a LOST turn (every answer of the turn was refused: "No action taken").
                        The turn of the final answer is not one.
  no information gain   an information turn that brought nothing: an order or an examination of which NO item had a
                        result (every item "not available" or returned before), a lost turn, a search that returned
                        no passage, a consultation that returned no reading.
  new finding           an order or examination with at least one result, or a specialist's reading
  literature            a search that returned passages (knowledge, no finding of this patient)
  items run / with result / not available / again
                        test categories and examination systems the environment ran, by its own stage report
                        (scripts/monitor.py: item_result). "not available" = the record holds nothing under the item.
  Acc / Strict / Dx     scripts/testset_table.py: lenient vote / strict vote / a diagnosis was given; no diagnosis = wrong
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import monitor as M              # noqa: E402  (item_result: available / unavailable / again)
import testset_table as T        # noqa: E402

PASSAGE = re.compile(r"^\[E\d+ \|", re.M)
SKIP_OUTCOME = re.compile(r"(?:no tests were ordered|no physical examination was performed) on this attempt", re.I)
ACTION = re.compile(r"<action>(.*?)</action>", re.S)
DEFS = [(k.strip(), " ".join(v.split())) for k, v in re.findall(
    r"^  (\S[^\n]*?)\s{2,}(\S.*?)(?=^  \S|\Z)", __doc__.split("WHAT THE WORDS MEAN (written into the workbook too)\n")[1], re.M | re.S)]


def rows(path: Path):
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as fh:            # the file object: never splitlines (U+2028 in JSON strings)
        for line in fh:
            if line.strip():
                yield json.loads(line)


def run_dir(name: str, arm: str) -> tuple[Path, Path]:
    """(the folder that holds per_case_v2.parquet, the folder of the episodes) of a run: its scored snapshot."""
    ts = HERE.parent / "runs" / name
    snap = ts / "_snap" / arm
    return snap, snap / "pass0" / "clean"


def live_dir(name: str, arm: str) -> Path:
    """The run's own output folder: dialogue.jsonl, order_entry.jsonl and launcher.json are written there only (the
    snapshot copies what the scoring reads). Its rows are cut to the snapshot's cases where they are used."""
    return HERE.parent / "runs" / name / arm / "pass0" / "clean"


def words(text) -> int:
    return len(str(text or "").split())


def episode(rec: dict) -> dict:
    c: collections.Counter = collections.Counter()
    empty = []                                                     # the turns without information gain, one row each
    workup_turn = 0

    def note(t: dict, why: str, what: str) -> None:
        empty.append({"pmcid": rec["meta"]["pmcid"], "workup 回合": workup_turn, "动作": t.get("verb"),
                      "为什么没有 information gain": why, "内容": " ".join(str(what).split())[:300]})

    for t in rec.get("turns") or []:
        if t.get("phase") not in ("workup", "conclude"):
            continue
        workup_turn += 1
        verb, obs = t.get("verb"), str(t.get("observation") or "")
        if verb in ("order_tests", "physical_examination"):
            staged, payload = t.get("staged"), t.get("payload")
            kind = "order" if verb == "order_tests" else "exam"
            names = list(staged) if staged else [str(x) for x in (payload or [])]
            got = [M.item_result(item, staged, obs) for item in names]
            c[f"{kind}_turns"] += 1
            c[f"{kind}_items"] += len(got)
            for how in ("available", "unavailable", "again"):
                c[f"{kind}_{how}"] += got.count(how)
            if got.count("available"):
                c["finding_turns"] += 1
            else:
                c[f"nogain_{kind}"] += 1
                note(t, ("开单" if kind == "order" else "体检") + "：执行的项全部没有结果",
                     "; ".join(f"{n} [{'not available' if h == 'unavailable' else h}]" for n, h in zip(names, got)))
        elif verb == "search":
            c["search_turns"] += 1
            if PASSAGE.search(obs):
                c["literature_turns"] += 1
            else:
                c["nogain_search"] += 1
                note(t, "search：没有返回文献", t.get("payload"))
        elif verb == "consult_specialist":
            c["consult_turns"] += 1
            if re.search(r"^- ", obs, re.M):
                c["finding_turns"] += 1
            else:
                c["nogain_consult"] += 1
                note(t, "consult：没有返回解读", t.get("payload"))
        elif verb == "invalid":
            c["lost_turns"] += 1
            by_skip = bool(SKIP_OUTCOME.search(str(t.get("error") or "") + " " + obs))
            c["lost_to_skip"] += by_skip
            note(t, "丢失的回合：" + ("decision model 连续 Skip" if by_skip else "回答全部被拒"), t.get("error") or obs)
        else:                                                      # final_diagnosis, defer_to_human
            c["final_turns"] += 1
            c["ended_at_concluding_prompt"] += t.get("phase") == "conclude"
    info = c["order_turns"] + c["exam_turns"] + c["search_turns"] + c["consult_turns"] + c["lost_turns"]
    nogain = c["nogain_order"] + c["nogain_exam"] + c["nogain_search"] + c["nogain_consult"] + c["lost_turns"]
    items = c["order_items"] + c["exam_items"]
    met, fin = rec.get("metrics") or {}, rec.get("final") or {}
    return {
        "pmcid": rec["meta"]["pmcid"], "outcome": fin.get("kind"), "answer": fin.get("diagnosis"),
        "info_turns": info, "nogain_turns": nogain, "finding_turns": c["finding_turns"],
        "literature_turns": c["literature_turns"],
        "order_turns": c["order_turns"], "exam_turns": c["exam_turns"], "search_turns": c["search_turns"],
        "consult_turns": c["consult_turns"], "lost_turns": c["lost_turns"], "lost_to_skip": c["lost_to_skip"],
        "nogain_order": c["nogain_order"], "nogain_exam": c["nogain_exam"], "nogain_search": c["nogain_search"],
        "nogain_consult": c["nogain_consult"],
        "items_run": items, "items_with_result": c["order_available"] + c["exam_available"],
        "items_unavailable": c["order_unavailable"] + c["exam_unavailable"], "items_again": c["order_again"] + c["exam_again"],
        "tests_run": c["order_items"], "tests_with_result": c["order_available"], "tests_unavailable": c["order_unavailable"],
        "exams_run": c["exam_items"], "exams_with_result": c["exam_available"], "exams_unavailable": c["exam_unavailable"],
        "ended_at_concluding_prompt": c["ended_at_concluding_prompt"],
        "decision_skips": met.get("decision_skips"), "adaptive_prompt_from_turn": met.get("over_workup_prompt_from"),
        "_empty": empty,
    }


def answers(run: Path) -> pd.DataFrame:
    """Every workup answer of the doctor (refused ones included): its words, and whether it came after the message
    of a binding Skip in the same turn."""
    out = []
    for r in rows(run / "dialogue.jsonl"):
        if r.get("agent") != "doctor" or r.get("phase") != "workup" or not isinstance(r.get("raw"), str):
            continue
        raw = r.get("doctor_raw") or r["raw"]
        after = any(m.get("role") == "user" and SKIP_OUTCOME.match(str(m.get("text") or ""))
                    for m in (r.get("messages") or [])[1:])
        cap = (r.get("request") or {}).get("max_completion_tokens")
        act = ACTION.search(raw)
        verb = re.split(r"[:(\s]", act.group(1).strip(), maxsplit=1)[0].lower() if act else "no_action"
        out.append({"pmcid": r["pmcid"], "after_skip_message": after, "words": words(raw), "token_limit": cap,
                    "verb": verb})
    return pd.DataFrame(out)


def load(name: str, arm: str) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    snap, run = run_dir(name, arm)
    all_eps = [episode(rec) for rec in rows(run / "trajectories.jsonl")]
    empty = pd.DataFrame([row for e in all_eps for row in e.pop("_empty")])
    eps = pd.DataFrame(all_eps).drop_duplicates("pmcid")
    pc = T.scored(pd.read_parquet(snap / "per_case_v2.parquet"))
    pc = pc[pc["pass"] == 0].drop_duplicates("pmcid")[["pmcid", "acc", "strict", "dx", "wrong_dx"]]
    d = eps.merge(pc, on="pmcid", how="left")
    live = live_dir(name, arm)
    skips = collections.Counter(); binding = collections.Counter(); calls = collections.Counter()
    for r in rows(live / "order_entry.jsonl"):
        calls[r["pmcid"]] += 1
        skips[r["pmcid"]] += bool(r.get("skip")); binding[r["pmcid"]] += bool(r.get("skip_binding"))
    d["decision_calls"] = d["pmcid"].map(lambda p: calls.get(p, 0))
    d["skip_answers"] = d["pmcid"].map(lambda p: skips.get(p, 0))
    d["skips_binding"] = d["pmcid"].map(lambda p: binding.get(p, 0))
    launcher = {}
    if (live / "launcher.json").is_file():
        launcher = json.loads((live / "launcher.json").read_text(encoding="utf-8"))
    return d, answers(live), launcher, empty


def summarise(label: str, d: pd.DataFrame, ans: pd.DataFrame) -> dict:
    n = len(d)
    tot = d.sum(numeric_only=True)
    per = lambda col: round(float(tot[col]) / n, 2) if n else None                     # noqa: E731
    share = lambda a, b: round(100.0 * float(tot[a]) / float(tot[b]), 1) if n and tot[b] else None   # noqa: E731
    judged = d["acc"].notna().sum()
    a = ans[ans["pmcid"].isin(set(d["pmcid"]))] if len(ans) else ans
    after = a[a["after_skip_message"]] if len(a) else a
    other = a[~a["after_skip_message"]] if len(a) else a
    then = (lambda *verbs: round(100.0 * float(after["verb"].isin(verbs).mean()), 1)) if len(after) else (lambda *verbs: None)   # noqa: E731
    return {
        "组": label, "病例数": n, "已评分": int(judged),
        "Acc %": round(100 * d["acc"].mean(), 1) if judged else None,
        "Strict %": round(100 * d["strict"].mean(), 1) if judged else None,
        "Dx %": round(100 * d["dx"].mean(), 1) if judged else None,
        "information 回合总数": int(tot["info_turns"]) if n else None,
        "无 information gain 回合总数": int(tot["nogain_turns"]) if n else None,
        "每例 information 回合": per("info_turns"),
        "每例 无 information gain 回合": per("nogain_turns"),
        "无 gain 占 information 回合 %": share("nogain_turns", "info_turns"),
        "每例 有新发现的回合": per("finding_turns"),
        "每例 search 有结果的回合": per("literature_turns"),
        "无 gain：开单全不可得（每例）": per("nogain_order"),
        "无 gain：体检全不可得（每例）": per("nogain_exam"),
        "无 gain：丢失的回合（每例）": per("lost_turns"),
        "其中因 Skip 丢失（每例）": per("lost_to_skip"),
        "无 gain：search 无结果（每例）": per("nogain_search"),
        "每例 开单回合": per("order_turns"), "每例 体检回合": per("exam_turns"),
        "每例 search 回合": per("search_turns"), "每例 consult 回合": per("consult_turns"),
        "每例 执行项数": per("items_run"), "每例 有结果": per("items_with_result"),
        "每例 not available": per("items_unavailable"),
        "not available 占执行项 %": share("items_unavailable", "items_run"),
        "每例 test 类别 not available": per("tests_unavailable"), "test 类别 not available %": share("tests_unavailable", "tests_run"),
        "每例 体检系统 not available": per("exams_unavailable"), "体检系统 not available %": share("exams_unavailable", "exams_run"),
        "每个有结果的项花的 information 回合": round(float(tot["info_turns"]) / float(tot["items_with_result"]), 2) if n and tot["items_with_result"] else None,
        "用完 20 回合才下结论的病例 %": round(100.0 * float((d["ended_at_concluding_prompt"] > 0).mean()), 1) if n else None,
        "每例 decision model 被调用": per("decision_calls"),
        "每例 decision model 答 Skip": per("skip_answers"), "其中 Skip 生效（binding）": per("skips_binding"),
        "prompt 带自适应段的病例 %": round(100.0 * float(d["adaptive_prompt_from_turn"].notna().mean()), 1) if n else None,
        "自适应段出现的回合（中位）": (float(d["adaptive_prompt_from_turn"].median()) if d["adaptive_prompt_from_turn"].notna().any() else None),
        "workup 回答数": len(a), "回答平均词数（非 Skip 后）": round(float(other["words"].mean()), 0) if len(other) else None,
        "Skip 提示语之后的回答数": len(after), "回答平均词数（Skip 提示语后）": round(float(after["words"].mean()), 0) if len(after) else None,
        "Skip 提示语后：再开 test / 体检 %": then("order_tests", "physical_examination"),
        "Skip 提示语后：search / consult %": then("search", "consult_specialist"),
        "Skip 提示语后：给出诊断 %": then("final_diagnosis", "defer_to_human"),
        "Skip 提示语后：没有合法 action %": (round(100.0 * float((~after["verb"].isin(
            ["order_tests", "physical_examination", "search", "consult_specialist", "final_diagnosis", "defer_to_human"])).mean()), 1)
            if len(after) else None),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--same-as", default=None, help="a run whose cases split a larger run in two parts")
    ap.add_argument("--arm", default=T.ARM)
    ap.add_argument("--xlsx", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    ref_cases = None
    if a.same_as:
        ref_cases = {rec["meta"]["pmcid"] for rec in rows(run_dir(a.same_as, a.arm)[1] / "trajectories.jsonl")}
    table, per_case, notes, empties = [], [], [], []
    for name in a.runs:
        d, ans, launcher, empty = load(name, a.arm)
        d.insert(0, "run", name)
        per_case.append(d)
        if len(empty):
            empty.insert(0, "run", name)
            empties.append(empty)
        table.append(summarise(name, d, ans))
        if ref_cases and len(set(d["pmcid"]) - ref_cases):
            table.append(summarise(f"{name} · {a.same_as} 的同一批病例", d[d["pmcid"].isin(ref_cases)], ans))
            table.append(summarise(f"{name} · 其余病例（此前没跑过）", d[~d["pmcid"].isin(ref_cases)], ans))
        limits = sorted({int(x) for x in ans["token_limit"].dropna().unique()}) if len(ans) and "token_limit" in ans else []
        notes.append({"run": name, "doctor model": next((launcher["argv"][i + 1] for i, x in enumerate(launcher.get("argv") or [])
                                                        if x == "--doctor-model"), None),
                      "decision_skip": launcher.get("decision_skip"), "exam_cap": launcher.get("exam_cap"),
                      "doctor_max_tokens": launcher.get("doctor_max_tokens"),
                      "after Skip": (launcher.get("decision_skip_then") or {}).get("message"),
                      "adaptive prompt read by": ", ".join(launcher.get("over_workup_read_by") or []),
                      "token limits of the doctor's workup requests": ", ".join(map(str, limits))})
    out = pd.DataFrame(table)
    wide = out.set_index("组").T
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 44):
        print(wide.to_string())
    print()
    for nrow in notes:
        print("   " + "  ".join(f"{k}: {v}" for k, v in nrow.items()))
    if a.xlsx:
        with pd.ExcelWriter(a.xlsx, engine="openpyxl") as xw:
            wide.reset_index().rename(columns={"index": "指标"}).to_excel(xw, sheet_name="汇总", index=False)
            pd.DataFrame(notes).to_excel(xw, sheet_name="各轮设置", index=False)
            pd.DataFrame(DEFS, columns=["词", "含义"]).to_excel(xw, sheet_name="定义", index=False)
            pd.concat(per_case).to_excel(xw, sheet_name="逐例", index=False)
            if empties:
                pd.concat(empties).to_excel(xw, sheet_name="无 gain 的回合（逐条）", index=False)
            for ws in xw.book.worksheets:
                ws.freeze_panes = "B2"
                for col in ws.columns:
                    width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                    ws.column_dimensions[col[0].column_letter].width = min(max(10, int(width * 1.3) + 2), 70)
        print(f"\n{a.xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
