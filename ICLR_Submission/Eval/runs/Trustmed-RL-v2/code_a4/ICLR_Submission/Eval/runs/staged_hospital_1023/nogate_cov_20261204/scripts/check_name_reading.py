#!/usr/bin/env python
"""check_name_reading.py [RUN ... | all] [--xlsx FILE] — a name that is not on the list is read by the order list
itself (rule 2 of ../list_reading.py), checked against the frozen reader.

    python -B scripts/check_name_reading.py                              the reader alone, on the order list
    python -B scripts/check_name_reading.py sp_consult_82_adaptive_200   + every order of tests of that run
    python -B scripts/check_name_reading.py all --xlsx reports/name_reading.xlsx      + every run, and the table

What is checked, on the order list of this folder (82 test categories; its tests from the hospital catalogue):
  1. the defect is there in the frozen reader: `Imaging/CT` is carried out as CT angiography, `Imaging/PET/CT` as
     computed tomography, `Imaging/Radiology` as audiology, and of `A; B` only B is read;
  2. the list is read off without a guess: a test name that two categories list is read by neither;
  3. every category as listed (also in lower case, with underscores, without its group) is read as the frozen reader
     reads it; every ordered pair of categories is read as those two, whether `,`, `;` or ` and ` stands between;
  4. every test of the order list — its name, and the words before its " — " — written alone and under each
     group is read as the ONE category that lists it;
  5. the names of 1 are read right, a specialist or a group is read as no category, a category followed by words
     in brackets is that category;
  6. the frozen table of everyday names (sp_consult.L2_SYNONYMS), each under every group: where the two readers
     differ, the list files a test of that name under the category now read (shown);
  7. examinations are read as before: every name of the examination vocabulary inside an order, and every list of
     one and two examination systems;
  8. with RUN: every order of tests a doctor wrote in that run, read through the launcher's own chain
     (category_only.parse_order) both ways. No category written letter for letter is lost; every other change is
     counted by kind and shown.
No model is called and nothing is run. Exit code 1 when a check fails. The runs are test cases: what a doctor wrote
there is counted and shown, never used to make a rule.
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]              # nogate_cov_20261204
sys.dont_write_bytecode = True
for _p in (HERE, HERE / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import selection_compare as SC   # noqa: E402  (Reader: the frozen modules set up as in a run of this folder)

REFERENCE = "sp_consult_82_adaptive_200"                # any run of this folder: its launcher names the order list
FAILED: list[str] = []
K_SAME, K_RIGHT, K_MORE, K_NONE, K_OTHER = ("读法不变", "原来执行了另一个类别，现在按清单执行", "原来没读出来，现在读出来了",
                                           "原来读成一个类别，现在不读（告诉医生不在清单上）", "其他变化")


RULES = {      # the tag a reader gives a name -> said in words (the table of --xlsx)
    None: "名字里的每个词都只出现在这一个类别名里",
    "item_l2_synonym": "别名表（为 sp_consult 原来的类别写的）",
    "item_l1_corrected": "最后一个斜杠后面是一个类别名，前面的组名不对：改组名",
    "item_l2_both": "最后一个斜杠后面是一个类别名，没写组名",
    "item_fuzzy": "拼写相近（相似度 0.85 以上）",
    "pe_in_order": "读成体检项目",
    "item_described": "类别原名，后面带说明：取类别原名",
    "item_list_test": "医院清单里叫这个名字的检查所在的类别",
    "item_within": "名字里逐字写着的类别",
}


def rule(tag, read) -> str:
    return RULES.get(tag, str(tag)) if read else "没有规则读得出"


def check(ok: bool, what: str) -> None:
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        FAILED.append(what)


def clean_dir(run: str) -> Path | None:
    return next(iter(sorted((HERE / "runs" / run).glob("*/pass0/clean"))), None)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--xlsx", type=Path, default=None)
    a = ap.parse_args()
    runs = a.runs
    if runs == ["all"]:
        runs = sorted(p.name for p in (HERE / "runs").iterdir() if p.is_dir() and clean_dir(p.name))
    ref = clean_dir(REFERENCE)
    launcher = json.loads((ref / "launcher.json").read_text(encoding="utf-8"))
    rd = SC.Reader({**launcher, "list_reading": "frozen"}, next(SC.rows(ref / "trajectories.jsonl")).get("budgets") or {})
    S, G, menu = rd.S, rd.G, rd.menu
    import list_reading as R
    catalog = G._catalog()
    old = R.frozen_resolve(S)
    L = R.serve(S, catalog, menu)

    def new(item):
        R.use(S, R.NAME, catalog, menu)
        try:
            return R.resolve_test_item(item, menu)
        finally:
            R.use(S, "frozen")

    def listed(payload, mode):
        R.use(S, mode, catalog, menu)
        try:
            return R.split_items_ex(payload, "order_tests", menu)
        finally:
            R.use(S, "frozen")

    def chain(action, mode):
        R.use(S, mode, catalog, menu)
        try:
            return rd.read(action)
        finally:
            R.use(S, "frozen")

    pairs = list(S.test_pairs(menu))
    groups = L["groups"]
    by_name = L["by_name"]
    print(f"order list: {len(pairs)} test categories in {len(groups)} groups; {sum(len(catalog.tests(p)) for p in pairs)} "
          f"lines of tests; {len(by_name)} test names read to one category; reading {R.NAME}")

    print("1. the frozen reader")
    for item, wrong in (("Imaging/CT", "Imaging/CT angiography and venography"), ("CT", "Imaging/CT angiography and venography"),
                        ("Imaging/PET/CT", "Imaging/Computed tomography"), ("Imaging/Radiology", "Physiologic/Audiology")):
        check(old(item, menu)[0] == [wrong], f"frozen: `{item}` -> {old(item, menu)[0]} (the list files it under {R.filed_under(item)})")
    two = "Pathology/Surgical pathology; Pathology/Immunohistochemistry"
    check(listed(two, R.WHOLE)[0] == ["Pathology/Immunohistochemistry"], f"frozen: `{two}` -> {listed(two, R.WHOLE)[0]}")

    print("2. the list is read off without a guess")
    amb = L["ambiguous"]
    check(all(len(v) > 1 for v in amb.values()) and not set(amb) & set(by_name),
          f"test names that several categories list, read by none of them: {len(amb)} {sorted(amb)[:6]}")
    own = {R.plain(p.split('/', 1)[1]) for p in pairs}
    check(not own & set(by_name), "no test name takes the place of a category's own name")
    short = sorted(k for k in by_name if len(k.split()) == 1)
    print(f"        one-word test names ({len(short)}): {', '.join(short)}")

    print("3. the categories of the list")
    diff = []
    for p in pairs:
        for text in (p, p.lower(), p.replace(" ", "_"), p.split("/", 1)[1], p.upper()):
            if new(text) != old(text, menu):
                diff.append((text, old(text, menu), new(text)))
    check(not diff, f"{len(pairs)} categories x 5 spellings read as the frozen reader reads them; otherwise: {diff[:4]}")
    for sep in (", ", "; ", " and "):
        wrong = [(x, y) for x, y in itertools.permutations(pairs, 2)
                 if listed(f"{x}{sep}{y}", R.NAME) != ([x, y], (), ())]
        check(not wrong, f"{len(pairs) * (len(pairs) - 1)} ordered pairs joined by `{sep}`: read otherwise {len(wrong)} {wrong[:2]}")

    print("4. every test of the order list is read as the category that lists it")
    said = collections.defaultdict(set)
    for p in pairs:
        for test in catalog.tests(p):
            for words in (test, R._DASH.split(test, 1)[0]):
                if R.plain(words) in by_name:
                    said[words].add(p)
    wrong = []
    for words, cats in said.items():
        for text in [words] + [f"{g}/{words}" for g in groups]:
            # a test name that holds a comma is split by the list reader before it comes here (the frozen rule)
            got = new(text)[0]
            if got != [next(iter(cats))]:
                wrong.append((text, got, sorted(cats)))
    check(not wrong, f"{len(said)} test names and heads, alone and under each of the {len(groups)} groups "
                     f"({len(said) * (len(groups) + 1)} names): read otherwise {len(wrong)} {wrong[:4]}")

    print("5. the names of 1, and what is no category")
    for item, right in (("Imaging/CT", "Imaging/Computed tomography"), ("imaging/CT", "Imaging/Computed tomography"),
                        ("CT", "Imaging/Computed tomography"), ("Imaging/CT (brain)", "Imaging/Computed tomography"),
                        ("Imaging/CT angiography", "Imaging/CT angiography and venography"),
                        ("Imaging/PET", "Imaging/Nuclear medicine"), ("Imaging/PET/CT", "Imaging/Nuclear medicine"),
                        ("PET/CT", "Imaging/Nuclear medicine"), ("Imaging/Nuclear medicine (PET/CT)", "Imaging/Nuclear medicine"),
                        ("Imaging/MRI", "Imaging/Magnetic resonance imaging"), ("Imaging/Ultrasound", "Imaging/Ultrasonography"),
                        ("Laboratory/Urinalysis", "Laboratory/Urine studies"),
                        ("Laboratory/Basic metabolic panel", "Laboratory/Electrolytes and minerals"),
                        ("Laboratory/Imaging/Computed tomography", "Imaging/Computed tomography"),
                        ("Pathology/Molecular genetics", "Laboratory/Molecular genetics"),
                        ("Imaging/Image-guided sampling — CT-", "Diagnostic procedures/Image-guided sampling"),
                        ("CT — Chest / Abdomen", "Imaging/Computed tomography"),
                        ("Imaging/Computed tomography (chest/abdomen)", "Imaging/Computed tomography")):
        check(new(item)[0] == [right], f"`{item}` -> {new(item)[0]}")
    for item, right in (("Imaging/MRI — Laboratory/Immunology and autoantibodies",
                         ["Imaging/Magnetic resonance imaging", "Laboratory/Immunology and autoantibodies"]),
                        ("Laboratory/Pathology — Pathology/Surgical pathology (skin biopsy)", ["Pathology/Surgical pathology"]),
                        ("Imaging/Computed tomography angiography and venography", []),
                        ("Physiologic/Mental status", ["Physical Examination/mental status"])):
        check(new(item)[0] == right, f"`{item}` -> {new(item)[0]}")
    for item in ("Imaging/Radiology", "radiology", "pathology", "Laboratory/Pathology", "laboratory_medicine", "imaging",
                 "dermatology", "cardiology"):
        check(new(item)[0] == [], f"`{item}` -> {new(item)[0]} (frozen: {old(item, menu)[0]})")
    for text, right in ((two, two.split("; ")),
                        ("Imaging/Ultrasound and Imaging/Magnetic resonance imaging", ["Imaging/Ultrasonography", "Imaging/Magnetic resonance imaging"]),
                        ("Imaging/CT — CT brain and CT neck; Laboratory/Endocrinology", ["Imaging/Computed tomography", "Laboratory/Endocrinology"]),
                        ("Laboratory/Endocrinology, Imaging/PET", ["Laboratory/Endocrinology", "Imaging/Nuclear medicine"])):
        check(listed(text, R.NAME)[0] == right, f"`{text}` -> {listed(text, R.NAME)[0]}")

    print("6. the frozen table of everyday names, under every group")
    changed = collections.defaultdict(list)
    unexplained = []
    for word in S.L2_SYNONYMS:
        for text in [word] + [f"{g}/{word}" for g in groups]:
            was, now = old(text, menu)[0], new(text)[0]
            if was != now:
                changed[(tuple(was), tuple(now))].append(text)
                if not (len(now) == 1 and R.filed_under(text) == now[0]):
                    unexplained.append((text, was, now))
    for (was, now), texts in sorted(changed.items(), key=lambda kv: -len(kv[1])):
        print(f"        {list(was)} -> {list(now)}: {len(texts)} spellings, e.g. {texts[:5]}")
    check(not unexplained, f"{len(S.L2_SYNONYMS)} everyday names x {len(groups) + 1} spellings; read differently "
                           f"{sum(map(len, changed.values()))}, of which not by a test of the list: {unexplained[:4]}")

    print("7. examinations")
    diff = [(v, old(v, menu), new(v)) for v in list(S.PE_VOCAB) + list(S.PE_ORDER_NAMES) + list(S.PE_ALIASES)
            for v in (v, f"{S.PE_VIRTUAL_L1}/{v}", f"physical_examination: {v}")
            if old(v, menu)[1] == "pe_in_order" and new(v) != old(v, menu)]
    check(not diff, f"an examination written inside an order is read as before; otherwise {diff[:3]}")
    exams = list(S.PE_MENU_MAP)
    fr = R.frozen(S)
    diff = 0
    for k in (1, 2):
        for combo in itertools.permutations(exams, k):
            R.use(S, R.NAME, catalog, menu)
            got = R.split_items_ex(", ".join(combo), "physical_examination", menu)
            R.use(S, "frozen")
            diff += got != fr(", ".join(combo), "physical_examination", menu)
    check(diff == 0, f"lists of one and two of the {len(exams)} examination systems: read unlike the frozen reader {diff}")

    # --- 8. the orders of the logged runs --------------------------------------------------------------------------
    table = collections.Counter()               # (run, what the doctor wrote, old, new, filed, kind) -> times
    per_run = {}
    orders = []                                 # every order read differently
    for run in runs:
        clean = clean_dir(run)
        if clean is None or not (clean / "dialogue.jsonl").exists():
            print(f"8. {run}: no dialogue.jsonl")
            continue
        said_by = json.loads((clean / "launcher.json").read_text(encoding="utf-8")).get("list_reading") if (clean / "launcher.json").exists() else None
        was_mode = R.mode_of(said_by)
        n = collections.Counter()
        lost_exact, cache = [], {}
        with open(clean / "dialogue.jsonl", encoding="utf-8") as f:          # the file object: U+2028 inside a record
            for line in f:
                if '"workup"' not in line:
                    continue
                r = json.loads(line)
                if r.get("agent") != "doctor" or r.get("phase") != "workup":
                    continue
                for who, raw in (("doctor", r.get("doctor_raw") or r.get("raw")), ("handed", r.get("raw"))):
                    if not isinstance(raw, str):
                        continue
                    m = S.ACTION_RE.search(raw)
                    body = " ".join(m.group(1).split()) if m else ""
                    if not body or G._order_payload(f"<action>{body}</action>") is None:
                        continue
                    n[f"{who}: orders of tests"] += 1
                    if body not in cache:
                        cache[body] = (chain(body, was_mode), chain(body, R.NAME))
                    was, now = cache[body]
                    if was == now:
                        continue
                    n[f"{who}: read differently"] += 1
                    a_, b_ = [x for k_, x in was[0]], [x for k_, x in now[0]]
                    gone, come = [x for x in a_ if x not in b_], [x for x in b_ if x not in a_]
                    kind = (K_RIGHT if gone and come else K_MORE if come else K_NONE if gone else K_OTHER)
                    n[f"{who}: {kind}"] += 1
                    if who == "doctor":
                        payload = G._order_payload(rd.co.cut_descriptions(f"<action>{body}</action>", menu)) or ""
                        exact = [L["canon"][S._canon(x)] for x in payload.split(",") if S._canon(x) in L["canon"]]
                        if [x for x in exact if x in a_ and x not in b_]:
                            lost_exact.append((r.get("pmcid"), r.get("step"), body[:160], a_, b_))
                        orders.append((run, r.get("pmcid"), r.get("step"), body, a_, b_, list(was[1]), list(now[1]), was[2], now[2], kind))
                        # ... and name by name, as the frozen reader cuts the list (at its commas)
                        for frag in [x.strip() for x in payload.split(",") if x.strip()]:
                            if S._canon(frag) in L["canon"]:
                                continue
                            o_, t_ = old(frag, menu)
                            t_ = rule(t_, o_)
                            R.use(S, R.NAME, catalog, menu)
                            n_, tags, _ = R.split_items_ex(frag, "order_tests", menu)       # (items, tags, dropped)
                            R.use(S, "frozen")
                            if o_ == n_:
                                continue
                            nt = "；".join(dict.fromkeys(rule(t, n_) for t in (tags or (None,)))) if n_ else rule(None, n_)
                            parts = [x.strip() for x in L["sep"].split(frag) if x and x.strip()]
                            filed = [R.filed_under(x) or R.filed_under(R._proper(x)) for x in parts]
                            k2 = (K_RIGHT if o_ and [x for x in o_ if x not in n_] and n_ else K_MORE if n_ and not [x for x in o_ if x not in n_]
                                  else K_NONE if o_ and not n_ else K_OTHER)
                            table[(run, frag, "; ".join(o_), t_, "; ".join(n_), nt, "; ".join(x for x in filed if x), k2)] += 1
        per_run[run] = n
        print(f"8. {run}: " + "; ".join(f"{k} {v}" for k, v in sorted(n.items())))
        for o in [o for o in orders if o[0] == run and o[10] == K_OTHER][:4]:      # same categories, another word on the rest
            print(f"        {K_OTHER}: {o[1]} turn {o[2]}: {o[3][:150]} | not read {o[6]} -> {o[7]} | error {o[8]!r} -> {o[9]!r}")
        check(not lost_exact, f"{run}: orders in which a category written letter for letter is no longer read: "
                              f"{len(lost_exact)} {lost_exact[:2]}")

    if runs:
        total = collections.Counter()
        for (run, frag, o_, t_, n_, nt, filed, kind), times in table.items():
            total[kind] += times
        print("\nnames the doctors wrote that are read differently, all runs:", dict(total))
        agg = collections.Counter()
        for (run, frag, o_, t_, n_, nt, filed, kind), times in table.items():
            agg[(kind, frag.lower() if len(frag) < 40 else frag, o_, n_)] += times
        for kind in (K_RIGHT, K_NONE, K_OTHER, K_MORE):
            rows_ = sorted(((k, v) for k, v in agg.items() if k[0] == kind), key=lambda kv: -kv[1])
            print(f"\n== {kind}: {sum(v for _, v in rows_)} names, {len(rows_)} spellings")
            for (k, frag, o_, n_), v in rows_[:(400 if kind != K_MORE else 60)]:
                print(f"   {v:4d}  {frag[:78]!r:82} {o_ or '(not read)'}  =>  {n_ or '(not read)'}")

    real = [run for run in per_run if not run.startswith("_")]          # `_test_*`: trials of the launcher, no run
    if real:
        total = collections.Counter()
        for (run, frag, o_, t_, n_, nt, filed, kind), times in table.items():
            if run in real:
                total[kind] += times
        print(f"\nthe {len(real)} runs (without the `_test_*` folders): names read differently {dict(total)}; orders of the "
              f"doctor read differently {sum(per_run[r]['doctor: read differently'] for r in real)} of "
              f"{sum(per_run[r]['doctor: orders of tests'] for r in real)}; of the orders the environment was handed "
              f"{sum(per_run[r]['handed: read differently'] for r in real)} of {sum(per_run[r]['handed: orders of tests'] for r in real)}")

    if a.xlsx and real:
        import pandas as pd
        out = a.xlsx if a.xlsx.is_absolute() else HERE / a.xlsx
        out.parent.mkdir(parents=True, exist_ok=True)
        heads = ["医生写的名字", "原来环境读成", "原来按哪条规则", "现在环境读成", "现在按哪条规则", "医院清单把叫这个名字的检查放在", "变化"]
        names = pd.DataFrame([{"run": run, heads[0]: frag, heads[1]: o_ or "（没读出来，告诉医生不在清单上）", heads[2]: t_,
                               heads[3]: n_ or "（不读，告诉医生不在清单上）", heads[4]: nt, heads[5]: filed, heads[6]: kind, "次数": times}
                              for (run, frag, o_, t_, n_, nt, filed, kind), times in table.items() if run in real])
        low = names.assign(**{heads[0]: names[heads[0]].map(lambda x: x.lower() if len(x) < 40 else x)})
        allruns = (low.groupby(heads, as_index=False)["次数"].sum().sort_values(["变化", "次数"], ascending=[True, False]))
        whole = pd.DataFrame([{"run": run, "pmcid": case, "回合": step, "医生写的 action": body, "原来读成的类别": "; ".join(a_),
                               "现在读成的类别": "; ".join(b_), "原来没读的名字": "; ".join(o1), "现在没读的名字": "; ".join(o2),
                               "原来的报错": e1 or "", "现在的报错": e2 or "", "变化": kind}
                              for run, case, step, body, a_, b_, o1, o2, e1, e2, kind in orders if run in real])
        kinds = (K_RIGHT, K_MORE, K_NONE, K_OTHER)
        count = pd.DataFrame([{
            "run": run, "医生写的 order_tests 单数": per_run[run]["doctor: orders of tests"],
            "其中读法变了的单": per_run[run]["doctor: read differently"],
            **{f"医生的单：{k}": per_run[run][f"doctor: {k}"] for k in kinds},
            "环境实际执行的单里读法变了的": per_run[run]["handed: read differently"],
            **{f"执行的单：{k}": per_run[run][f"handed: {k}"] for k in kinds}} for run in real])
        notes = pd.DataFrame({"说明": [
            "这张表：把每个 run 里医生写过的每一张 order_tests 单，用原来的读法和现在的读法各读一遍，列出读法不同的地方。没有调用模型，没有重跑任何 run。",
            "这些 run 都是测试集病例：这里只是统计和展示医生写了什么，没有用它们来定规则。新规则的名字全部来自医院检查清单（hospital_catalog_coarse.json）。",
            "",
            "原来的读法（冻结的 sp_consult 读名字规则）是为 sp_consult 原来的类别清单写的：一张别名表、“名字里的每个词只出现在一个类别名里”、“只看最后一个斜杠后面的词”、拼写相近。",
            "现在的读法（list_reading.py 规则 2）：医生写的名字如果不是清单上的类别，先在医院清单的 1,118 条检查里找叫这个名字的检查，读成列出它的那个类别；找不到再用原来的规则。分号和 “and + 组名” 也当作分隔符。",
            "",
            f"变化 = {K_RIGHT}：原来环境执行了医生没要的类别，没有告诉医生；现在执行清单上放这个名字的类别。",
            f"变化 = {K_MORE}：原来告诉医生 “not on the menu, skipped”；现在读成一个类别并执行。",
            f"变化 = {K_NONE}：原来读成一个不相干的类别（例如 Imaging/Radiology 读成 Physiologic/Audiology）；现在不读，告诉医生不在清单上。",
            f"变化 = {K_OTHER}：读出的类别相同，只是没读出来的那部分文字切法不同。",
            "",
            "表 1：每种写法一行，所有 run 合计（按逗号把医生的单切开后逐个名字比较）。",
            "表 2：同表 1，按 run 分开。",
            "表 3：每一张读法变了的单一行（走环境真实的解析链 category_only.parse_order），含医生写的整个 action。",
            "表 4：每个 run 的数量。“环境实际执行的单”在 decision 臂里是 decision model 选出的名字（都是清单原名），所以变化主要来自直接执行医生自己那张单的回合。",
            "",
            "生成：python -B scripts/check_name_reading.py all --xlsx <本文件>；规则与检查见 list_reading.py、scripts/check_name_reading.py。",
        ]})
        with pd.ExcelWriter(out) as xl:
            notes.to_excel(xl, sheet_name="说明", index=False)
            allruns.to_excel(xl, sheet_name="1 每种写法（所有 run 合计）", index=False)
            names.sort_values(["run", "变化", "次数"], ascending=[True, True, False]).to_excel(xl, sheet_name="2 每种写法（按 run）", index=False)
            whole.to_excel(xl, sheet_name="3 每一张读法变了的单", index=False)
            count.to_excel(xl, sheet_name="4 每个 run 的数量", index=False)
            for name, widths in (("说明", [150]), ("1 每种写法（所有 run 合计）", [58, 44, 40, 52, 40, 44, 40, 8]),
                                 ("2 每种写法（按 run）", [30, 58, 44, 40, 52, 40, 44, 40, 8]),
                                 ("3 每一张读法变了的单", [30, 14, 6, 90, 60, 60, 40, 40, 30, 30, 38]),
                                 ("4 每个 run 的数量", [32] + [22] * 10)):
                sheet = xl.sheets[name]
                for i, w in enumerate(widths):
                    sheet.column_dimensions[chr(ord("A") + i)].width = w
                sheet.freeze_panes = "A2"
        print(f"\nwrote {out}: {len(allruns)} spellings, {len(whole)} orders, {len(real)} runs")

    print(f"\n{'FAILED: ' + str(len(FAILED)) if FAILED else 'all checks passed'}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
