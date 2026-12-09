#!/usr/bin/env python
"""selection_compare.py RUN [--xlsx PATH] — the doctor model and the decision model name the items of the same order:
whose names return a result, how often is one right where the other is wrong, how often do they name the same?

In a run of `--arm decision` every answer of the doctor that carries an order (order_tests) or an examination
(physical_examination) is one row of order_entry.jsonl: what the doctor wrote (doctor_action), what the decision model
selected over its threshold (selected, with its scores), its five highest scores (top), and which list went on to
the environment (kept: entry = the decision model's names, doctor = the doctor's own list). The decision model reads
the doctor's reasoning of that very answer: the two are not independent readers of the case.

RIGHT, for one name: it is on the order list, it is not closed (already used, nothing later on record), and the case
holds a record under it — ordering it returns a result. WRONG: the case holds nothing under it ("not available"),
or it is closed (a repeat), or it is on no list (off the menu).

Where that comes from — no model call, no environment run:
  the doctor's action   read by the environment's own reader (category_only.parse_order over the frozen parser with
                        NAME_BEFORE_DASH, on the run's order list): the code that read it in the run
  what a case holds     order_audit.jsonl, items_with_records
  what was closed       the stage reports of the earlier turns of the episode (trajectories.jsonl: turns[].staged)
The last block of the report checks this reading against what the environment did at every executed order.

    python scripts/selection_compare.py first_later_100_rsi_all_na --xlsx runs/first_later_100_rsi_all_na/reports/selection_compare.xlsx

The cases of Eval/runs are frozen test cases: this describes a run; nothing may be tuned on it.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]              # nogate_cov_20261204
ROOT = HERE.parent                                      # runs/staged_hospital_1023
CODE = ROOT.parents[1] / "code"                         # Eval/code
PE = "Physical examination/"                            # the decision model's name of an examination system
EXAM_CAP = 3                                            # nogate_run.EXAM_CAP: the decision model's examinations per action
NEVER = 10 ** 9
RIGHT, NONE, CLOSED, OFF = "result", "not available", "closed", "off menu"
STATES = (RIGHT, NONE, CLOSED, OFF)


def rows(path: Path):
    with open(path, encoding="utf-8") as f:              # the file object: a record may hold U+2028
        for line in f:
            if line.strip():
                yield json.loads(line)


def flag(argv: list[str], name: str, default=None):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
    return default


def pct(a, b) -> str:
    return f"{100.0 * a / b:.1f}%" if b else "-"


class Reader:
    """The environment's reading of an action, as in the run: the staged environment on the run's order list, the
    category order of the notebooks, NAME_BEFORE_DASH on (what nogate_run.install() puts in force)."""

    def __init__(self, launcher: dict, budgets: dict):
        argv = launcher["argv"]
        sys.dont_write_bytecode = True
        for p in (HERE, ROOT / "scripts", ROOT / "notebooks", CODE):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import sp_consult as S
        import staged_consult as G
        import category_only as co
        self.S, self.G, self.co = S, G, co
        self.contract, self.menu = int(budgets.get("prompt_contract", 3)), int(budgets.get("menu_version", 2))
        cats = int(flag(argv, "--max-categories", budgets.get("max_test_categories", 3)))
        G.install(later_hint=True, order_level=flag(argv, "--order-level", "hospital"),
                  catalog=flag(argv, "--test-catalog"), max_categories=cats)
        co._FROZEN.update(parse=S.parse_doctor_ex)
        co.NAME_BEFORE_DASH = True
        # how the run read the names of an order: list_reading.py since 2026-12-06 19:00 EST (launcher.json says
        # which of its readings); a run without the field was read by the frozen reader, which loses one of two
        # neighbouring names when one holds every word of the other, and reads `Imaging/CT` as CT angiography
        import list_reading as R
        self.list_reading = R.use(S, R.mode_of(launcher.get("list_reading")), catalog=G._catalog())
        self.pairs = set(S.test_pairs(self.menu))
        per_action = int(budgets.get("max_items_per_action", 4))
        self.cap = {"order_tests": min(cats, per_action), "physical_examination": per_action}
        self.pe_head = S.PE_VIRTUAL_L1.lower() + "/"

    def read(self, action: str) -> tuple[list[tuple[str, str]], list[str], str | None]:
        """(the names the environment reads, each (kind, name); what it reads as no name of a list; its error)."""
        pa = self.co.parse_order(f"<reasoning>.</reasoning>\n<action>{action}</action>", self.contract, self.menu)
        got = [str(x) for x in pa.payload] if isinstance(pa.payload, (list, tuple)) else []
        names = []
        for x in dict.fromkeys(got):
            pair = self.G.split_item(x)[0] if pa.verb == "order_tests" else x
            if pa.verb == "order_tests" and pair.lower().startswith(self.pe_head):
                names.append(("exam", pair[len(self.pe_head):]))             # an examination written inside an order
            else:
                names.append(("test" if pa.verb == "order_tests" else "exam", pair))
        # `L1/L2: a test` is kept in dropped by parse_order for the environment's note; its category stands above
        off = [str(d) for d in (pa.dropped or ())
               if not (self.G.split_item(str(d))[1] and self.G.split_item(str(d))[0] in self.pairs)]
        return list(dict.fromkeys(names)), off, pa.error


def staged_key(verb: str, item: str) -> tuple[str, str]:
    low = item.lower()
    if low.startswith("physical examination/"):
        return "exam", low[len("physical examination/"):]
    return ("exam" if verb == "physical_examination" else "test"), low


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run")
    ap.add_argument("--xlsx", type=Path, default=None)
    a = ap.parse_args()
    run = HERE / "runs" / a.run
    clean = next(iter(sorted(run.glob("*/pass0/clean"))), None)
    if clean is None or not (clean / "order_entry.jsonl").exists():
        sys.exit(f"selection_compare: no order_entry.jsonl under {run} (a run of --arm decision is needed)")
    launcher = json.loads((clean / "launcher.json").read_text(encoding="utf-8"))
    traj = {r["meta"]["pmcid"]: r for r in rows(clean / "trajectories.jsonl")}
    have = {r["pmcid"]: set(r.get("items_with_records") or []) for r in rows(clean / "order_audit.jsonl")}
    budgets = next(iter(traj.values())).get("budgets") or {}
    rd = Reader(launcher, budgets)
    cut = float((launcher.get("decision_model") or {}).get("threshold") or 0)
    # examination systems of the model per action: the run's --exam-cap (launcher.json since 2026-12-05 21:21 EST)
    exam_cap = min(int(launcher.get("decision_exam_cap") or EXAM_CAP), rd.cap["physical_examination"])

    # what was closed, and since which turn; what each executed list turn did
    closed_at: dict[str, dict] = {}
    done: dict[tuple, dict] = {}
    for case, rec in traj.items():
        c = closed_at.setdefault(case, {})
        for t in rec.get("turns") or []:
            if t.get("verb") in ("order_tests", "physical_examination") and isinstance(t.get("staged"), dict):
                done[(case, str(t.get("turn")))] = t
                for item, s in t["staged"].items():
                    if isinstance(s, dict) and s.get("closed"):
                        c.setdefault(staged_key(t["verb"], item), int(t.get("turn") or 0))

    def state(case: str, step: int, kind: str, name: str) -> str:
        if closed_at.get(case, {}).get((kind, name.lower()), NEVER) < step:
            return CLOSED
        return RIGHT if ("test:" if kind == "test" else "pe:") + name.lower() in have.get(case, ()) else NONE

    E = list(rows(clean / "order_entry.jsonl"))
    by_step = collections.defaultdict(list)
    for r in E:
        by_step[(r["pmcid"], str(r["step"]))].append(r)

    out = []                                              # one dict per answer
    chk = collections.Counter()
    bad = []
    for (case, step), group in by_step.items():
        for k, r in enumerate(group):
            verb, n = r["verb"], int(r["step"])
            names, off, err = rd.read(r["doctor_action"])
            D = [(kd, nm, state(case, n, kd, nm)) for kd, nm in names] + [("off", x, OFF) for x in off]
            sel = r.get("selected") or {}
            if verb == "order_tests":
                M0 = [("test", m) for m in sel if not m.startswith(PE)]
            else:
                M0 = [("exam", m[len(PE):]) for m in sel if m.startswith(PE)]
            M = [(kd, nm, state(case, n, kd, nm)) for kd, nm in M0]
            capD, capM = rd.cap[verb], (rd.cap[verb] if verb == "order_tests" else exam_cap)
            D_run = [x for x in D if x[2] in (RIGHT, NONE)][:capD]
            M_run = [x for x in M if x[2] in (RIGHT, NONE)][:capM]
            # the highest name of the model that is still open, among its five logged scores (for a row it left empty)
            kind = "test" if verb == "order_tests" else "exam"
            best = None
            for nm, sc in (r.get("top") or {}).items():
                kd, short = ("exam", nm[len(PE):]) if nm.startswith(PE) else ("test", nm)
                if kd == kind and (st := state(case, n, kd, short)) != CLOSED:
                    best = (short, float(sc), st)
                    break
            # --- checks against the run -------------------------------------------------------------------------
            if not r.get("error"):
                mine = sorted(nm.lower() for _, nm, st in M if st == CLOSED)
                theirs = sorted(str(x).lower() for x in r.get("closed") or [])
                chk["closed list: same as the run's"] += mine == theirs
                chk["closed list: rows"] += 1
                if mine != theirs:
                    bad.append(("closed", case, step, mine, theirs))
                ran = [nm.lower() for _, nm, _ in M_run]
                chk["model's list as run: same as the run's"] += ran == [str(x).lower() for x in r.get("names") or []]
                chk["model's list as run: rows"] += 1
                if ran != [str(x).lower() for x in r.get("names") or []]:
                    bad.append(("names", case, step, ran, r.get("names")))
            t = done.get((case, step))
            executed = bool(t is not None and k == len(group) - 1 and t.get("verb") == verb)
            if executed:
                went = D_run if r["kept"] == "doctor" else M_run
                staged = {staged_key(verb, item): s for item, s in t["staged"].items() if isinstance(s, dict)}
                mine = {(kd, nm.lower()) for kd, nm, _ in went}
                who = "doctor's list" if r["kept"] == "doctor" else "model's list"
                chk[f"executed, {who}: orders"] += 1
                chk[f"executed, {who}: same items as the environment ran"] += mine == set(staged)
                if mine != set(staged):
                    bad.append(("items", case, step, sorted(mine), sorted(staged)))
                for kd, nm, st in went:
                    s = staged.get((kd, nm.lower()))
                    if s is None:
                        continue
                    real = RIGHT if int(s.get("stage") or 0) >= 1 else (NONE if int(s.get("of") or 0) == 0 else "nothing new")
                    chk["executed names: all"] += 1
                    chk["executed names: outcome as read here"] += real == st
                    if real != st:
                        chk[f"executed names: read {st}, environment {real}"] += 1
                        bad.append(("outcome", case, step, nm, st, real))
            out.append(dict(case=case, step=n, answer=k + 1, answers=len(group), verb=verb, kept=r["kept"],
                            error=r.get("error"), action=r["doctor_action"], D=D, M=M, D_run=D_run, M_run=M_run,
                            best=best, top=r.get("top") or {}, sel=sel, executed=executed, read_error=err,
                            skip=r.get("skip"), n_ledger=r.get("n_ledger"), skip_binding=bool(r.get("skip_binding"))))

    def klass(run_list) -> str:
        if not run_list:
            return "nothing to run"
        return "hit" if any(x[2] == RIGHT for x in run_list) else "miss"

    print(f"{a.run}: {len(E)} answers with an order or an examination, at {len(by_step)} turns of {len(traj)} cases; "
          f"decision model threshold {cut:.2f}")
    print("frozen test cases: description of a run, not tuning data\n")
    table_rows = []
    for verb, label in (("order_tests", "TEST ORDERS"), ("physical_examination", "EXAMINATIONS")):
        R = [o for o in out if o["verb"] == verb and not o["error"]]
        if not R:
            continue
        print("=" * 100)
        print(f"{label}: {len(R)} answers (the decision model's names went on in {sum(o['kept'] == 'entry' for o in R)}, "
              f"the doctor's own list in {sum(o['kept'] == 'doctor' for o in R)})")
        if any(o["skip"] is not None for o in R):         # a guard model: its Skip answer
            sk = [o for o in R if o["skip"]]
            print(f"  the model answered Skip (nothing new to order) in {len(sk)}; in {sum(1 for o in sk if not o['n_ledger'])} "
                  f"of them nothing had been ordered yet; the doctor's own list then had: "
                  + ", ".join(f"{k} {v}" for k, v in collections.Counter(klass(o['D_run']) for o in sk).most_common()))
            if any(o["skip_binding"] for o in sk):        # launcher.json decision_skip = binding (nogate_run.SKIP_ERR)
                bound = [o for o in sk if o["skip_binding"]]
                print(f"  the Skip was BINDING in {len(bound)}: the order was not carried out "
                      f"({sum(1 for o in bound if o['D_run'])} of them had something to run and were refused for the Skip; "
                      f"the rest were refused as repeats or off the menu); carried out all the same: "
                      f"{sum(1 for o in bound if o['executed'])}")
        # ---- A. every name -------------------------------------------------------------------------------------
        cd = collections.Counter(st for o in R for _, _, st in o["D"])
        cm = collections.Counter(st for o in R for _, _, st in o["M"])
        nd, nm_ = sum(cd.values()), sum(cm.values())
        print("\n[A] every name written / selected")
        print(f"  {'':<16}{'names':>7}{'returns a result':>19}{'not available':>16}{'closed (repeat)':>17}{'off menu':>10}"
              f"{'right of all':>14}{'right of open':>15}")
        for who, c, n in (("doctor", cd, nd), ("decision model", cm, nm_)):
            print(f"  {who:<16}{n:>7}{c[RIGHT]:>19}{c[NONE]:>16}{c[CLOSED]:>17}{c[OFF]:>10}{pct(c[RIGHT], n):>14}"
                  f"{pct(c[RIGHT], c[RIGHT] + c[NONE]):>15}")
            table_rows.append({"块": "A 每个名字", "类型": label, "谁": who, "名字数": n, "有结果": c[RIGHT], "not available": c[NONE],
                               "已关闭(重复)": c[CLOSED], "不在菜单": c[OFF], "正确率(全部)": pct(c[RIGHT], n),
                               "正确率(仅open)": pct(c[RIGHT], c[RIGHT] + c[NONE])})
        print(f"  answers where the decision model selected nothing for this action: {sum(not o['M'] for o in R)} of {len(R)}; "
              f"where the doctor wrote no name of a list: {sum(not [x for x in o['D'] if x[2] != OFF] for o in R)}")
        # ---- B. the same names? ---------------------------------------------------------------------------------
        agree = collections.Counter()
        grp = {g: collections.Counter() for g in ("both", "doctor only", "doctor only, model selected something",
                                                  "doctor only, model selected nothing", "model only")}
        for o in R:
            ds = {(kd, nm.lower()): st for kd, nm, st in o["D"]}
            ms = {(kd, nm.lower()): st for kd, nm, st in o["M"]}
            if not ms:
                how = "the model selected nothing"
            elif set(ds) == set(ms):
                how = "the same names"
            elif set(ms) < set(ds):
                how = "the model's names are part of the doctor's"
            elif set(ds) < set(ms):
                how = "the doctor's names are part of the model's"
            elif set(ds) & set(ms):
                how = "some shared, each has its own"
            else:
                how = "no name shared"
            agree[how] += 1
            o["agree"] = how                                    # the row's own label (the xlsx column)
            for key, st in ds.items():
                if key in ms:
                    grp["both"][st] += 1
                else:
                    grp["doctor only"][st] += 1
                    grp["doctor only, model selected something" if ms else "doctor only, model selected nothing"][st] += 1
            for key, st in ms.items():
                if key not in ds:
                    grp["model only"][st] += 1
        print("\n[B] do they name the same? per answer")
        for kname in ("the same names", "the model's names are part of the doctor's", "the doctor's names are part of the model's",
                      "some shared, each has its own", "no name shared", "the model selected nothing"):
            print(f"  {kname:<46}{agree[kname]:>5}  {pct(agree[kname], len(R)):>6}")
            table_rows.append({"块": "B 是否一致(按回答)", "类型": label, "谁": kname, "名字数": agree[kname],
                               "正确率(全部)": pct(agree[kname], len(R))})
        both_n = sum(grp["both"].values())
        union = both_n + sum(grp["doctor only"].values()) + sum(grp["model only"].values())
        print(f"  names of either: {union}; named by both: {both_n} ({pct(both_n, union)})")
        print("\n    per name, by who named it" + " " * 22 + f"{'names':>7}{'result':>8}{'not avail.':>12}{'closed':>8}{'off menu':>10}{'right':>8}")
        for g in ("both", "doctor only", "doctor only, model selected something", "doctor only, model selected nothing", "model only"):
            c = grp[g]
            n = sum(c.values())
            print(f"    {g:<44}{n:>7}{c[RIGHT]:>8}{c[NONE]:>12}{c[CLOSED]:>8}{c[OFF]:>10}{pct(c[RIGHT], n):>8}")
            table_rows.append({"块": "B 按名字,谁选的", "类型": label, "谁": g, "名字数": n, "有结果": c[RIGHT], "not available": c[NONE],
                               "已关闭(重复)": c[CLOSED], "不在菜单": c[OFF], "正确率(全部)": pct(c[RIGHT], n)})
        # ---- C. the order as it would run -----------------------------------------------------------------------
        x = collections.Counter((klass(o["D_run"]), klass(o["M_run"])) for o in R)
        print("\n[C] the list as it would run (closed and off-menu names dropped, the cap applied): hit = at least one "
              "name returns a result")
        print(f"  {'doctor \\ decision model':<28}{'hit':>8}{'miss':>8}{'nothing to run':>16}{'all':>8}")
        for dk in ("hit", "miss", "nothing to run"):
            print(f"  {dk:<28}{x[dk, 'hit']:>8}{x[dk, 'miss']:>8}{x[dk, 'nothing to run']:>16}"
                  f"{sum(v for (p, _), v in x.items() if p == dk):>8}")
            table_rows.append({"块": "C 按回答(list能否拿到结果)", "类型": label, "谁": f"doctor {dk}",
                               "model hit": x[dk, "hit"], "model miss": x[dk, "miss"], "model nothing to run": x[dk, "nothing to run"]})
        print(f"  {'all':<28}{sum(v for (_, q), v in x.items() if q == 'hit'):>8}{sum(v for (_, q), v in x.items() if q == 'miss'):>8}"
              f"{sum(v for (_, q), v in x.items() if q == 'nothing to run'):>16}{len(R):>8}")
        dh = sum(v for (p, _), v in x.items() if p == "hit")
        mh = sum(v for (_, q), v in x.items() if q == "hit")
        print(f"  doctor's list hits: {dh} of {len(R)} ({pct(dh, len(R))}); decision model's list hits: {mh} of {len(R)} ({pct(mh, len(R))})")
        both_run = [o for o in R if o["D_run"] and o["M_run"]]
        dd = sum(klass(o["D_run"]) == "hit" for o in both_run)
        mm = sum(klass(o["M_run"]) == "hit" for o in both_run)
        more = collections.Counter()
        for o in both_run:
            d, m = sum(s == RIGHT for *_, s in o["D_run"]), sum(s == RIGHT for *_, s in o["M_run"])
            more["doctor's list returns more results" if d > m else ("model's list returns more results" if m > d else "the same number")] += 1
        print(f"  answers where both have a list to run: {len(both_run)}; doctor hits {dd} ({pct(dd, len(both_run))}), "
              f"model hits {mm} ({pct(mm, len(both_run))}); {dict(more)}")
        print(f"  DOCTOR RIGHT, MODEL WRONG: {x['hit', 'miss']} (model named only unavailable) + {x['hit', 'nothing to run']} (model had nothing to run)")
        print(f"  MODEL RIGHT, DOCTOR WRONG: {x['miss', 'hit']} (doctor named only unavailable) + {x['nothing to run', 'hit']} (doctor had nothing to run)")
        # ---- D. where the model left the row empty: its highest open name -----------------------------------------
        empty = [o for o in R if not o["M_run"]]
        cand = [o for o in empty if o["best"]]
        y = collections.Counter((klass(o["D_run"]), o["best"][2]) for o in cand)
        print(f"\n[D] the {len(empty)} answers where the decision model had nothing to run: its highest-scored open name "
              f"(among the five scores logged; {len(empty) - len(cand)} answers have none there)")
        tr = sum(o["best"][2] == RIGHT for o in cand)
        dr = sum(klass(o["D_run"]) == "hit" for o in cand)
        sc = sorted(o["best"][1] for o in cand)
        print(f"  that one name returns a result in {tr} of {len(cand)} ({pct(tr, len(cand))}); the doctor's whole list hits in "
              f"{dr} of {len(cand)} ({pct(dr, len(cand))})" + (f"; its score: median {sc[len(sc) // 2]:.2f}, lowest {sc[0]:.3f}" if sc else ""))
        print(f"  {'doctor \\ model top open name':<30}{'result':>8}{'not available':>15}")
        for dk in ("hit", "miss", "nothing to run"):
            print(f"  {dk:<30}{y[dk, RIGHT]:>8}{y[dk, NONE]:>15}")
            table_rows.append({"块": "D 模型没选时,它分数最高的open项", "类型": label, "谁": f"doctor {dk}",
                               "model hit": y[dk, RIGHT], "model miss": y[dk, NONE]})
        for lo, hi in ((0.0, 0.05), (0.05, 0.2), (0.2, 0.35), (0.35, 2.0)):
            g = [o for o in cand if lo <= o["best"][1] < hi]
            print(f"    score {lo:.2f}-{min(hi, cut):.2f}: {len(g):>4} answers, the name returns a result in "
                  f"{sum(o['best'][2] == RIGHT for o in g)} ({pct(sum(o['best'][2] == RIGHT for o in g), len(g))})")
        print()

    print("=" * 100)
    print("CHECK of this reading against the run (every executed order; a mismatch means the truth used above is off there)")
    for key in sorted(chk):
        print(f"  {key:<62}{chk[key]:>6}")
    for b in bad[:12]:
        print("   ", b)
    if len(bad) > 12:
        print(f"    ... {len(bad) - 12} more")

    if a.xlsx:
        import pandas as pd

        def show(items, score=None):
            return "; ".join(f"{nm} [{st}]" + (f" {score.get(nm, score.get(PE + nm, 0)):.2f}" if score else "") for _, nm, st in items)
        df = pd.DataFrame([{
            "病例": o["case"], "workup turn": o["step"], "本turn第几次回答": f"{o['answer']}/{o['answers']}",
            "动作": "开检查" if o["verb"] == "order_tests" else "体格检查",
            "最后用了谁的list": {"entry": "decision model", "doctor": "doctor"}[o["kept"]], "环境执行了这次回答": "是" if o["executed"] else "否",
            "doctor写的action": o["action"], "doctor的名字(判定)": show(o["D"]), "decision model选的(判定,分数)": show(o["M"], o["sel"]),
            "doctor的list结果": klass(o["D_run"]), "decision model的list结果": klass(o["M_run"]),
            "两者是否一致": o.get("agree", ""),
            "model没东西可跑时,它分数最高的open项": (f"{o['best'][0]} [{o['best'][2]}] {o['best'][1]:.3f}" if (not o["M_run"] and o["best"]) else ""),
            "model分数前5": "; ".join(f"{k} {v:.3f}" for k, v in o["top"].items()),
            "model出错": o["error"] or ""} for o in sorted(out, key=lambda o: (o["case"], o["step"], o["answer"]))])
        a.xlsx.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(a.xlsx) as w:
            pd.DataFrame(table_rows).to_excel(w, sheet_name="汇总", index=False)
            df.to_excel(w, sheet_name="逐条", index=False)
            pick = df[(df["doctor的list结果"] == "hit") & (df["decision model的list结果"] != "hit")]
            pick.to_excel(w, sheet_name="doctor对model错", index=False)
            pick = df[(df["doctor的list结果"] != "hit") & (df["decision model的list结果"] == "hit")]
            pick.to_excel(w, sheet_name="model对doctor错", index=False)
        print(f"\nwrote {a.xlsx}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
