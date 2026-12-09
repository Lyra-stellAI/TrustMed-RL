"""doctor_hit_orders.py RUN [--arm ARM] [--xlsx FILE] -- every order of the doctor that held a result, with what the
decision model answered to it.

Amber 2026-12-06 16:19 EST: "Show me all cases where that doctor ordered tests, at least one of the tests has results,
the corresponding decision model results." / "... the corresponding decision model skip."

ONE ROW = one answer of the doctor with an order of tests or an examination whose own list holds at least one name
with a result. The list is read as the environment would read it (selection_compare.Reader: the run's own reader, the
run's limits per action); a name run in an earlier turn, off the menu or over the limit would not have been run and
is not counted. Each name that would have run is looked up in the case:
   有结果          the case holds a record under the category / system, and it was not closed in an earlier turn
   not available   the case holds nothing under it
Where the very name was run in that answer, what the environment returned decides instead of the lookup.

BESIDE IT, what the decision model (archived_medium_guard.pt) answered to that very answer. It reads the doctor's
reasoning, the history and the earlier results -- never the doctor's list (nogate_run.decide):
   Skip                  nothing over its threshold among the tools not ordered yet: the order is refused (binding),
                         the doctor is told to reevaluate and answers again in the same turn
   its own list          the names over the threshold replace the doctor's list and are run
   nothing of this kind  it named nothing for this action and did not Skip: the doctor's list is run as written
and what became of the answer (after_skip.follow) and of the doctor's names that held a result (obtained in this
answer / later in the turn / in a later turn / never in the episode).
No model is called. The cases are frozen test cases: listing only.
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
import after_skip as A           # noqa: E402  (load, follow: one row per answer of the doctor, with its ending)
import efficiency as E           # noqa: E402  (ACTION)
import monitor as M              # noqa: E402  (item_result)
import selection_compare as SC   # noqa: E402  (Reader, staged_key, rows, RIGHT / NONE / CLOSED)
import skipped_tests as K        # noqa: E402  (stages, pct)
import testset_table as T        # noqa: E402

LISTS = ("order_tests", "physical_examination")
HIT, MISS, STALE, DONE, NOT_RUN = "有结果", "not available", "没有新内容", "之前已拿到", "环境没有执行"
REAL = {"available": HIT, "unavailable": MISS, "again": STALE}
TAG = re.compile(r"</?[A-Za-z_]+>")
BAD = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")          # characters a workbook cell may not hold
SKIP, OWN, ASIS = "Skip", "自己选了一张单", "没有选出这一类的项（按医生原单执行）"
CLASS = "decision model 的结果（归类）"
K_SKIP = "Skip：医生的单被拒"
K_SAME = "选中了医生单里有结果的项，拿到结果"
K_DROP = "选中了医生单里有结果的项，但环境没有执行它"
K_ELSE = "没选医生有结果的项，选了别的有结果的项"
K_NONE = "没选医生有结果的项，选的全部没有结果"
K_ASIS = "没有选出这一类的项，按医生原单执行"
ORDER = [K_SKIP, K_SAME, K_DROP, K_ELSE, K_NONE, K_ASIS]
LOST, SAME_TURN = "整个 episode 没拿到", "同一回合稍后拿到"
ENDING = {"invalid": "回合丢失（三次回答都被拒）", "order_tests": "本回合执行了一张单", "physical_examination": "本回合执行了一次体检",
          "search": "本回合改为 search", "consult_specialist": "本回合改为 consult"}
SHEETS = ("说明与汇总", "1 医生单里有结果（全部）", "2 其中 decision model Skip", "每个病例")


def clean_text(text, n: int = 30000) -> str:
    return BAD.sub(" ", str(text or ""))[:n]


def build(run: str, arm: str) -> dict:
    """The rows of the list (one per answer of the doctor whose own list holds a result), and what they were made
    from. `matched`: every row of order_entry.jsonl with the place of its answer in the turn (0 = first answer);
    `by_turn[(case, turn)]`: the answers of a turn as dialogue.jsonl holds them, in that order."""
    clean = HERE.parent / "runs" / run / arm / "pass0" / "clean"
    launcher = json.loads((clean / "launcher.json").read_text(encoding="utf-8"))
    cut = float((launcher.get("decision_model") or {}).get("threshold") or 0)
    traj = {}
    for r in SC.rows(clean / "trajectories.jsonl"):
        traj.setdefault(r["meta"]["pmcid"], r)
    have = {r["pmcid"]: set(r.get("items_with_records") or []) for r in SC.rows(clean / "order_audit.jsonl")}
    rd = SC.Reader(launcher, next(iter(traj.values())).get("budgets") or {})
    cap = {"order_tests": rd.cap["order_tests"],
           "physical_examination": min(int(launcher.get("exam_cap") or 99), rd.cap["physical_examination"])}
    closed_at, got_turns, turn_verb = K.stages(traj)
    cases, turns, catalog, by_turn = A.load(run, arm)
    d, odd = A.follow(cases, turns, catalog, by_turn)          # it sorts the answers of every turn in place
    ans = {(r["pmcid"], r["回合"], r["第几次回答"]): r for r in d.to_dict("records")}

    def state(case: str, step: int, kind: str, name: str) -> str:
        if closed_at[case].get((kind, name.lower()), SC.NEVER) < step:
            return SC.CLOSED
        return SC.RIGHT if ("test:" if kind == "test" else "pe:") + name.lower() in have.get(case, ()) else SC.NONE

    def got_from(case: str, key: tuple, turn: int):
        return next((x for x in got_turns[case].get(key, []) if x >= turn), None)

    # what the doctor wrote in every answer of a turn: (action, reasoning), in the order of the answers
    texts = {}
    for key, lst in by_turn.items():
        got = []
        for r in lst:
            raw = r.get("doctor_raw") or r["raw"]
            m = E.ACTION.search(raw)
            got.append((" ".join(m.group(1).split()) if m else "",
                        " ".join(TAG.sub(" ", raw[:m.start()] if m else raw).split())))
        texts[key] = got

    at, note, fixes, out, matched = collections.Counter(), collections.Counter(), collections.Counter(), [], []
    for e in SC.rows(clean / "order_entry.jsonl"):
        case, step, verb = e["pmcid"], int(e["step"]), e["verb"]
        if case not in traj or e.get("error"):
            note["rows left out (no trajectory or a model error)"] += 1
            continue
        note["answers with an order or an examination"] += 1
        lst = texts.get((case, step), [])
        j = next((i for i in range(at[(case, step)], len(lst)) if lst[i][0] == e["doctor_action"]), None)
        if j is None:                                          # the two readers of the action tag differ: go by order
            j = next((i for i in range(at[(case, step)], len(lst)) if lst[i][0].lower().startswith(LISTS)), None)
            note["matched to its answer by order, not by text"] += j is not None
        if j is None:
            note["no answer found in dialogue.jsonl"] += 1
            continue
        at[(case, step)] = j + 1
        matched.append((e, j))
        row = ans[(case, step, j + 1)]
        executed = row["结局"] == "执行"
        real = {}
        if executed:
            t = turns[(case, step)]
            staged, obs = t.get("staged") or {}, str(t.get("observation") or "")
            for item in staged:
                real[SC.staged_key(t["verb"], item)] = REAL.get(M.item_result(item, staged, obs))

        # --- the doctor's own list, as the environment would have run it ------------------------------------------
        names, off, _ = rd.read(e["doctor_action"])
        D = [(kd, nm, state(case, step, kd, nm)) for kd, nm in names]
        open_ = [x for x in D if x[2] in (SC.RIGHT, SC.NONE)]
        doc = []
        for kd, nm, st in open_[:cap[verb]]:
            read = HIT if st == SC.RIGHT else MISS
            now = real.get((kd, nm.lower())) or read
            if now != read:
                fixes[f"read {read}, the environment returned {now}"] += 1
            doc.append((kd, nm, now, read))
        note["the doctor's list holds a result, by the lookup alone"] += any(x[3] == HIT for x in doc)
        doc_hit = [x for x in doc if x[2] == HIT]
        if not doc_hit:
            continue
        not_run = ([f"{nm} [{DONE}]" for _, nm, st in D if st == SC.CLOSED] + [f"{x} [不在 menu]" for x in off]
                   + [f"{nm} [超出每次 {cap[verb]} 项]" for _, nm, _ in open_[cap[verb]:]])

        # --- the decision model's answer -------------------------------------------------------------------------
        skip, sel, top = bool(e.get("skip")), e.get("selected") or {}, e.get("top") or {}
        low_top = {k.lower(): float(v) for k, v in top.items()}
        kind = "test" if verb == "order_tests" else "exam"
        mod = []
        for nm in e.get("names") or []:
            st = state(case, step, kind, nm)
            read = HIT if st == SC.RIGHT else MISS if st == SC.NONE else DONE
            # an executed answer: what the environment returned; a name it did not run returned nothing (of an order
            # with both `Imaging/Ultrasonography` and `Imaging/Doppler and vascular ultrasonography`, in either
            # order, the run's reader keeps the second alone)
            now = (real.get((kind, nm.lower())) or NOT_RUN) if executed else read
            note["names of the decision model the environment did not run"] += now == NOT_RUN
            mod.append((nm, now, sel.get(nm, sel.get(SC.PE + nm))))
        said = SKIP if skip else OWN if mod else ASIS
        hit_keys = {(kd, nm.lower()) for kd, nm, *_ in doc_hit}
        if skip:
            klass = K_SKIP
        elif not mod:
            klass = K_ASIS
        elif any((kind, nm.lower()) in hit_keys for nm, now, _ in mod if now == HIT):
            klass = K_SAME
        elif any((kind, nm.lower()) in hit_keys for nm, now, _ in mod if now == NOT_RUN):
            klass = K_DROP
        else:
            klass = K_ELSE if any(now == HIT for _, now, _ in mod) else K_NONE
        if mod:
            chosen = "; ".join(f"{nm} {sc:.3f} [{now}]" if isinstance(sc, (int, float)) else f"{nm} [{now}]" for nm, now, sc in mod)
        elif not skip and sel:                                  # over the threshold, but of the other kind or closed
            chosen = "（过阈值的不是这一类或已拿到：" + "; ".join(f"{k} {float(v):.3f}" for k, v in sel.items()) + "）"
        else:
            chosen = ""

        # --- what became of the doctor's names that held a result -------------------------------------------------
        fates = []
        for kd, nm, *_ in doc_hit:
            key = (kd, nm.lower())
            if real.get(key) == HIT:
                fates.append((nm, "这次回答拿到"))
                continue
            got = got_from(case, key, step)
            fates.append((nm, LOST if got is None else SAME_TURN if got == step else f"第 {got} 回合拿到"))
        scores, best = [], None
        for kd, nm, *_ in doc_hit:
            sc = low_top.get((nm if kd == "test" else SC.PE + nm).lower())
            scores.append(f"{nm} {sc:.3f}" if sc is not None else f"{nm} 不在前 5 名")
            best = sc if sc is not None and (best is None or sc > best) else best
        tv = turn_verb.get((case, step))
        out.append({
            "pmcid": case, "回合": step, "第几次回答": j + 1, "本回合回答数": len(lst),
            "类型": "开 test" if verb == "order_tests" else "体检",
            "医生写的 action": clean_text(e["doctor_action"]),
            "医生单里有结果的项": "; ".join(nm for _, nm, *_ in doc_hit),
            "医生单里其余会执行的项": "; ".join(f"{nm} [{now}]" for _, nm, now, _ in doc if now != HIT),
            "医生单里不会执行的项": "; ".join(not_run),
            "decision model 的回答": said,
            "decision model 选的项（分数，结果）": chosen,
            CLASS: klass,
            "医生有结果的项在 decision model 的分数": "; ".join(scores),
            "其中最高分": best,
            "decision model 最高 5 个分数": "; ".join(f"{k} {float(v):.3f}" for k, v in top.items()),
            "阈值": round(cut, 4),
            "这次回答的结局": "执行" if executed else f"{row['结局']}：{row['被拒原因']}",
            "环境执行的项与结果": row["执行的项"].replace("[available]", f"[{HIT}]").replace("[again]", f"[{STALE}]"),
            "医生有结果的项后来": "; ".join(f"{nm}：{f}" for nm, f in fates),
            "有结果的项数": len(doc_hit), "其中整个 episode 没拿到": sum(f == LOST for _, f in fates),
            "本回合结局": ENDING.get(tv, "本回合给出诊断"),
            "环境返回内容": clean_text(row["返回内容"]),
            "医生的 reasoning": clean_text(lst[j][1]),
            "_hits": [(kd, nm.lower(), nm, f) for (kd, nm, *_), (_, f) in zip(doc_hit, fates)],
            # the doctor's whole list as read: (kind, name, what it is at this answer)
            "_list": ([(kd, nm, now) for kd, nm, now, _ in doc] + [(kd, nm, DONE) for kd, nm, st in D if st == SC.CLOSED]
                      + [(kd, nm, f"超出每次 {cap[verb]} 项") for kd, nm, _ in open_[cap[verb]:]]),
            "_off": list(off),
        })
    full = pd.DataFrame(out).sort_values(["pmcid", "回合", "第几次回答"]).reset_index(drop=True)
    return {"clean": clean, "launcher": launcher, "cut": cut, "traj": traj, "cap": cap, "by_turn": by_turn,
            "note": note, "fixes": fixes, "odd": odd, "out": out, "full": full, "matched": matched,
            "rd": rd, "state": state, "have": have}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--arm", default=T.ARM)
    ap.add_argument("--xlsx", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    B = build(a.run, a.arm)
    traj, cut, cap, note, fixes, odd, out, full = (B[k] for k in ("traj", "cut", "cap", "note", "fixes", "odd", "out", "full"))
    skipped = full[full["decision model 的回答"] == SKIP]

    print(f"{a.run}: {len(traj)} cases; " + "; ".join(f"{k}: {v}" for k, v in note.items()))
    print(f"limits per action as read: {cap}; decision model threshold {cut:.4f}; things to look at in the answers: {len(odd)}")
    print(f"the lookup corrected by what the environment returned: {dict(fixes) or 'none'}")
    print(f"answers of the doctor whose own list holds a result: {len(full)} "
          f"(tests {int((full['类型'] == '开 test').sum())}, examinations {int((full['类型'] == '体检').sum())}), "
          f"in {full.groupby(['pmcid', '回合']).ngroups} turns of {full['pmcid'].nunique()} cases")
    print(f"   the decision model answered Skip: {len(skipped)} "
          f"(tests {int((skipped['类型'] == '开 test').sum())}, examinations {int((skipped['类型'] == '体检').sum())}), "
          f"in {skipped.groupby(['pmcid', '回合']).ngroups} turns of {skipped['pmcid'].nunique()} cases")
    odd_end = full[(full["decision model 的回答"] == SKIP) != full["这次回答的结局"].str.contains("decision_skip")]
    print(f"   rows where the Skip and the answer's ending disagree: {len(odd_end)}; "
          f"answers not Skip and not executed: {int(((full['decision model 的回答'] != SKIP) & (full['这次回答的结局'] != '执行')).sum())}")

    # --- tables -------------------------------------------------------------------------------------------------
    def by_class(g: pd.DataFrame, unit: str = "回答数") -> pd.DataFrame:
        c = g.groupby(CLASS).size().reindex(ORDER, fill_value=0).rename(unit).reset_index()
        c["占比 %"] = [K.pct(x, len(g)) for x in c[unit]]
        c.loc[len(c)] = ["合计", len(g), 100.0 if len(g) else None]
        return c
    first = full.drop_duplicates(["pmcid", "回合"])               # sorted: the first such answer of a turn
    tables = {"医生单里有结果的全部回答：decision model 怎么回答": by_class(full),
              "　其中开 test": by_class(full[full["类型"] == "开 test"]),
              "　其中体检": by_class(full[full["类型"] == "体检"]),
              "同一回合只算第一次这样的回答": by_class(first, "回合数")}
    best = skipped["其中最高分"].astype(float)
    bins = [("不在最高 5 个分数里", best.isna()), ("低于 0.10", best < 0.10), ("0.10 到 0.30", (best >= 0.10) & (best < 0.30)),
            (f"0.30 到阈值 {cut:.4f}", (best >= 0.30) & (best < cut)), ("达到阈值", best >= cut)]
    tables["被 Skip 的回答：医生有结果的项在 decision model 那里的最高分"] = pd.DataFrame(
        [{"分数": k, "回答数": int(m.sum()), "占比 %": K.pct(int(m.sum()), len(skipped))} for k, m in bins])
    items = pd.DataFrame([{"pmcid": r["pmcid"], "回合": r["回合"], CLASS: r[CLASS], "kind": kd, "key": key, "项": nm, "后来": f}
                          for r in out for kd, key, nm, f in r["_hits"]])
    items["后来（归类）"] = items["后来"].map(lambda f: "之后的回合拿到" if f.startswith("第 ") else f)
    sk_items = items[items[CLASS] == K_SKIP]
    rows_fate = sk_items.groupby("后来（归类）").size().rename("项次").reset_index()
    rows_fate["占比 %"] = [K.pct(x, len(sk_items)) for x in rows_fate["项次"]]
    tables["被 Skip 的回答里，医生有结果的项后来（每次回答每项算一次）"] = rows_fate
    once = sk_items.sort_values("回合").drop_duplicates(["pmcid", "kind", "key"])
    once_fate = once.groupby("后来（归类）").size().rename("项数").reset_index()
    once_fate["占比 %"] = [K.pct(x, len(once)) for x in once_fate["项数"]]
    tables["同上，同一病例同一项只算一次（按第一次被 Skip 时算）"] = once_fate
    turn_end = skipped.drop_duplicates(["pmcid", "回合"]).groupby("本回合结局").size().rename("回合数").reset_index()
    tables["被 Skip 的回答所在的回合：结局"] = turn_end
    for k, v in tables.items():
        print(f"\n--- {k}")
        with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_colwidth", 70):
            print(v.to_string(index=False))
    lost = once[once["后来（归类）"] == LOST]
    print(f"\nnames held a result, refused by Skip, never obtained: {len(lost)} in {lost['pmcid'].nunique()} cases; "
          f"most often: {lost['项'].value_counts().head(8).to_dict()}")

    per_case = []
    for p, g in full.groupby("pmcid"):
        gi = items[items["pmcid"] == p]
        never = sorted(set(gi[(gi[CLASS] == K_SKIP) & (gi["后来"] == LOST)]["项"]))
        per_case.append({"pmcid": p, "医生单里有结果的回答数": len(g), **{k: int((g[CLASS] == k).sum()) for k in ORDER},
                         "有结果的项（每项一次）": gi.drop_duplicates(["kind", "key"]).shape[0],
                         "被 Skip 挡过且整个 episode 没拿到的项": "; ".join(never)})
    per_case = pd.DataFrame(per_case)

    if a.xlsx:
        words = pd.DataFrame([
            ["一行", "医生的一次回答（一个回合里医生最多回答三次），这次回答开了 test 或体检，而且医生自己写的单里至少一项有结果。"
                     "同一张单在同一回合里重交几次，就有几行。"],
            [HIT, "病历在这个类别 / 体检系统下有记录，而且之前的回合还没有拿完。这次回答里真的执行了这一项的，以环境实际返回为准"
                  f"（按查病历算是 {note['the doctor'+chr(39)+'s list holds a result, by the lookup alone']} 行，其中 "
                  f"{note['the doctor'+chr(39)+'s list holds a result, by the lookup alone'] - len(full)} 行执行后环境没有返回新内容，已去掉）。"],
            [MISS, "病历在这个类别 / 体检系统下没有记录。"],
            ["医生单里不会执行的项", "之前的回合已经拿到的、不在 menu 上的、超出每次上限的项。环境不会执行它们，所以不计入。"],
            ["decision model", "archived_medium_guard.pt。它读的是医生这次回答的 reasoning、病史和之前的结果，不读医生写的单；"
                               f"分数达到阈值（{cut:.4f}）而且还没开过的项就是它选的项。"],
            [SKIP, "没有任何还没开过的项达到阈值。这次回答的单被拒，医生收到 Carefully reevaluate 的提示，在同一回合里再回答。"],
            [OWN, "decision model 选出的项替换医生的单，由环境执行。"],
            [ASIS, "decision model 没有 Skip，但没有选出这一类的项（达到阈值的是另一类或已经拿到的项）：医生的单原样执行。"],
            [K_DROP, "decision model 选了这一项，但环境没有执行它：同一张单里 Imaging/Ultrasonography 和 "
                     "Imaging/Doppler and vascular ultrasonography 挨着写时，frozen 的 reader 只读出后者（不论先后）。"
                     f"这张表的行里，decision model 选的项有 {note['names of the decision model the environment did not run']} 个因此没有执行。"
                     "这是这个 run 当时的情况；原因已在环境里修掉（list_reading.py，2026-12-06 19:00 EST 之后的 run 每个名字都会执行）。"],
            ["医生有结果的项后来", f"这次回答拿到 / {SAME_TURN}（同一回合里后面的回答被放行）/ 第 N 回合拿到 / {LOST}。"],
            ["数据", f"{a.run}，{len(traj)} 个 frozen test cases，pass 0。只是列出和计数，没有调用任何模型。"],
        ], columns=["词", "意思"])
        cols = [c for c in full.columns if not c.startswith("_")]
        with pd.ExcelWriter(a.xlsx, engine="openpyxl") as xw:
            words.to_excel(xw, sheet_name=SHEETS[0], index=False)
            start = len(words) + 3
            for k, v in tables.items():
                pd.DataFrame([[k]]).to_excel(xw, sheet_name=SHEETS[0], index=False, header=False, startrow=start)
                v.to_excel(xw, sheet_name=SHEETS[0], index=False, startrow=start + 1)
                start += len(v) + 4
            full[cols].to_excel(xw, sheet_name=SHEETS[1], index=False)
            skipped[cols].to_excel(xw, sheet_name=SHEETS[2], index=False)
            per_case.to_excel(xw, sheet_name=SHEETS[3], index=False)
            for ws in xw.book.worksheets:
                if ws.title != SHEETS[0]:
                    ws.freeze_panes = "C2"
                    ws.auto_filter.ref = ws.dimensions
                for col in ws.columns:
                    width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                    ws.column_dimensions[col[0].column_letter].width = min(max(10, int(width * 1.2) + 2), 60)
        print(f"\n{a.xlsx}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
