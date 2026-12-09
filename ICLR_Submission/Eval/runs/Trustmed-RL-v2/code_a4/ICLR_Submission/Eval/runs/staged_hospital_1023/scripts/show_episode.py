"""show_episode.py — one episode of a run_luna.py run, as it happened: a page to read and a workbook to filter.

    python show_episode.py <out dir> [--case PMC...] [--md FILE] [--xlsx FILE] [--title TEXT] [--also <out dir> ...]

Offline. Reads `trajectories.jsonl` (the record), `dialogue.jsonl` (every request and answer, rejected ones
included), `order_audit.jsonl` (what the case holds, and which order returns it) and `launcher.json` (for the
profiles file, which gives the case's diagnosis). Outcomes are score_orders.py's, not recomputed here.

--md    the episode turn by turn: what the doctor wrote, what the environment answered, every list it was shown
--xlsx  three sheets, one row per thing: the orders the doctor placed, the records the case holds, the counts.
        `--also` adds the same case from other out dirs (e.g. another order level) to the same workbook.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import score_orders as SC      # noqa: E402

OUTCOME = {  # outcome -> (English, 中文)
    "hit": ("returned a result", "拿到了结果"),
    "unavailable": ("not available in the case record", "病例里没有这项检查"),
    "nothing_new": ("on record, but already returned", "病例里有，但之前已经返回过"),
    "answered_by_other": ("answered by another order of this action", "同一次医嘱里的另一项已经返回了它"),
    "not_on_list": ("left out: not on the list", "不在清单上，被跳过"),
    "not_on_menu": ("left out: not a category of the menu", "不是菜单上的类别，被跳过"),
    "already_used": ("left out: already ordered and closed", "已经开过且没有更多结果，被跳过"),
    "no_test_chosen": ("left out: no test chosen in this category", "这个类别下没有选具体检查，被跳过"),
    "over_cap": ("left out: over the per-action limit", "超过每次医嘱的数量上限，被跳过"),
    "other": ("left out", "被跳过"),
    "unreported": ("no outcome recorded", "没有记录结果"),
}


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def load(out_dir: Path, case: str | None) -> dict:
    recs = read_jsonl(out_dir / "trajectories.jsonl")
    if case:
        recs = [r for r in recs if r["meta"]["pmcid"] == case]
    if not recs:
        sys.exit(f"no record for {case or 'any case'} in {out_dir}")
    rec = recs[-1]
    pmcid = rec["meta"]["pmcid"]
    audit = None
    for a in read_jsonl(out_dir / "order_audit.jsonl"):
        if a.get("pmcid") == pmcid and "records" in a:
            audit = a
    dialogue = [d for d in read_jsonl(out_dir / "dialogue.jsonl") if d.get("pmcid") == pmcid]
    gold = {}
    lists: dict[str, list[str]] = {}          # category (lower case) -> the tests its list offers
    launcher = out_dir / "launcher.json"
    if launcher.is_file():
        argv = json.loads(launcher.read_text(encoding="utf-8")).get("argv", [])
        if "--test-catalog" in argv:
            try:
                sys.path.insert(0, str(HERE.parents[2] / "code"))
                import hospital_catalog as H
                cat = H.load(Path(argv[argv.index("--test-catalog") + 1]))
                lists = {pair.lower(): list(cat.tests(pair)) for pair in cat.pairs}
            except Exception as e:                                       # noqa: BLE001 — the columns stay empty
                print("order list not loaded:", repr(e)[:200], file=sys.stderr)
        if "--profiles" in argv:
            profiles = Path(argv[argv.index("--profiles") + 1])
            if profiles.is_file():
                for line in profiles.open(encoding="utf-8"):
                    if f'"{pmcid}"' in line[:200]:
                        row = json.loads(line)
                        if row.get("pmcid") == pmcid:
                            gold = {"diagnosis": row.get("diagnosis"), "gold_answer": row.get("gold_answer")}
                            break
    return {"dir": out_dir, "rec": rec, "audit": audit, "dialogue": dialogue, "gold": gold, "lists": lists,
            "score": SC.score_episode(rec, audit)}


def lines_for(observation: str | None, item: str) -> str:
    """The part of a turn's return that answers one item (its line, and bracketed course notes above it)."""
    if not observation:
        return ""
    out = [ln for ln in observation.split("\n") if ln.startswith(item + ":") or ln.startswith(item + " —")
           or ln.startswith(item + " -")]
    return " ".join(out)[len(item):].lstrip(" :—-").strip() if out else ""


def order_rows(ep: dict) -> list[dict]:
    rec, score = ep["rec"], ep["score"]
    obs = {t["turn"]: t.get("observation") for t in rec["turns"]}
    good: dict[str, list[str]] = {}           # category (lower case) -> the tests of it that return a record here
    for r in (ep["audit"] or {}).get("records", ()):
        for label in r["orders"] or [k.split(":", 1)[1] for k, _, _ in r["items"] if k.startswith("test:")]:
            pair, test = SC.split_item(label)
            good.setdefault(pair.lower(), [])
            if test and test not in good[pair.lower()]:
                good[pair.lower()].append(test)
    rows = []
    for it in score["items"]:
        item = it["item"]
        if it["kind"] == "left out":
            label = item.rsplit(": ", 1)[0] if ": " in item else item         # "<item>: not on the list, skipped"
            pair, test = SC.split_item(label)
            came = item[len(label):].lstrip(": ")
        else:
            pair, test = SC.split_item(item)
            came = lines_for(obs.get(it["turn"]), item)
        is_test = it["kind"] != "examination" and "/" in pair
        rows.append({"case": score["case"], "level": score["order_level"], "turn": it["turn"], "kind": it["kind"],
                     "category": pair, "test": test or "", "outcome": it["outcome"],
                     "stage": "" if it.get("of") is None else f'{it["stage"]} of {it["of"]}', "came_back": came,
                     "category_on_record": (pair.lower() in good) if is_test and ep["audit"] else None,
                     "returning_tests": good.get(pair.lower(), []) if is_test else [],
                     "list_size": len(ep["lists"].get(pair.lower(), [])) if is_test else 0})
    return rows


def record_rows(ep: dict) -> list[dict]:
    audit, score = ep["audit"], ep["score"]
    if not audit:
        return []
    rows = []
    for r in audit["records"]:
        orders = r["orders"] or [k.split(":", 1)[1] for k, _, _ in r["items"]]
        got = sorted({item for _, item in r["returned"]})
        rows.append({"case": score["case"], "level": score["order_level"], "record": r["name"],
                     "section": r["l1"], "category": r["category"], "picture": r["picture"],
                     "shown_upfront": r["prior"], "orders": orders, "units": r["units"],
                     "returned": len(r["returned"]), "by": got})
    return rows


# ---------------------------------------------------------------------------------------------------- markdown
def md_cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def fold(summary: str, text: str) -> list[str]:
    return ["<details><summary>" + summary + "</summary>", "", "```text", text.replace("```", "'''"), "```", "",
            "</details>", ""]


def render_md(ep: dict, title: str | None) -> str:
    rec, score, audit, dialogue = ep["rec"], ep["score"], ep["audit"], ep["dialogue"]
    m, b = rec["metrics"], rec.get("budgets", {})
    out = [f"# {title or score['case'] + ' — order level ' + score['order_level']}", ""]
    out += [f"- case `{score['case']}`; diagnosis on file: **{ep['gold'].get('diagnosis') or '?'}**"
            + (f" ({ep['gold']['gold_answer']})" if ep["gold"].get("gold_answer") else ""),
            f"- doctor `{rec.get('models', {}).get('doctor')}`, patient `{rec.get('models', {}).get('patient')}`",
            f"- order level `{score['order_level']}`"
            + (f", order list `{b.get('test_catalog')}`" if b.get("test_catalog") else "")
            + f", search {'on' if b.get('search_enabled') else 'off'}",
            f"- ended with `{m.get('outcome')}`: **{m.get('final_answer')}**",
            f"- {m.get('asks_used')} questions to the patient, {m.get('workup_turns')} workup turns, "
            f"{m.get('gate_turns')} picture checks, {m.get('doctor_retries')} rejected answers, "
            f"{m.get('invalid_turns')} forfeited turns", ""]

    out += ["## 1. What the doctor ordered", "",
            "| turn | category | test | outcome | what came back | does the case hold a record in this category? |",
            "|---|---|---|---|---|---|"]
    for r in order_rows(ep):
        held = ("" if r["category_on_record"] is None else "no" if not r["category_on_record"] else
                "yes" + (f" — returned by: {'; '.join(r['returning_tests'])}" if r["returning_tests"] else "")
                + (f" (list of {r['list_size']})" if r["list_size"] else ""))
        out.append(f"| {r['turn']} | {md_cell(r['category'])} | {md_cell(r['test'])} | "
                   f"{OUTCOME.get(r['outcome'], (r['outcome'],))[0]}"
                   + (f" ({r['stage']})" if r["stage"] else "") + f" | {md_cell(r['came_back'][:220])} | {md_cell(held)} |")
    t, e = score["test_items"], score["exam_items"]
    out += ["", f"Tests: {score['test_items_total']} ordered — {t.get('hit', 0)} returned a result, "
            f"{t.get('unavailable', 0)} not available in the record, {t.get('nothing_new', 0)} already returned. "
            f"Examination items: {score['exam_items_total']} — {e.get('hit', 0)} returned, "
            f"{e.get('unavailable', 0)} not available.", ""]

    if audit:
        out += ["## 2. What the case record holds", "",
                "| record | section / category | picture | orders that return it | returned in this episode |",
                "|---|---|---|---|---|"]
        for r in record_rows(ep):
            got = ("shown with the history, no order needed" if r["shown_upfront"] and not r["returned"] else
                   "no" if not r["returned"] else
                   ("yes" if r["returned"] >= r["units"] else f"{r['returned']} of {r['units']} values")
                   + " — by " + "; ".join(r["by"]))
            out.append(f"| {md_cell(r['record'])} | {r['section']} / {md_cell(r['category'])} | "
                       f"{'yes' if r['picture'] else ''} | {md_cell('; '.join(r['orders']))} | {md_cell(got)} |")
        out.append("")

    out += ["## 3. Turn by turn", ""]
    opening = rec.get("opening") or {}
    if opening.get("answer"):
        out += [f"**Patient (opening):** {opening['answer']}", ""]
    by_step: dict[int, list[int]] = {}
    for i, d in enumerate(dialogue):
        if d["agent"] == "doctor" and d.get("step") is not None:
            by_step.setdefault(d["step"], []).append(i)
    first_prompt_shown: set[str] = set()
    for turn in rec["turns"]:
        n = turn["turn"]
        payload = turn.get("payload")
        action = turn["verb"] + (": " + ("; ".join(payload) if isinstance(payload, list) else str(payload))
                                 if payload not in (None, "", []) else "")
        out += [f"### Turn {n} — {turn['phase']} — `{md_cell(action)[:300]}`", ""]
        calls = by_step.get(n, [])
        for k, i in enumerate(calls):
            d = dialogue[i]
            prompt = d["messages"][-1]["text"] if d.get("messages") else ""
            if k == 0 and d["phase"] not in first_prompt_shown:
                first_prompt_shown.add(d["phase"])
                out += fold(f"the full prompt of this turn (first {d['phase']} prompt of the episode)", prompt)
            elif k > 0:
                # what the environment sent back inside the turn: a rejection, or the lists that were asked for
                kind = "rejected" if prompt.lstrip().startswith("Rejected") else "environment, inside the turn"
                if len(prompt) > 600:
                    out += fold(f"{kind}: {md_cell(prompt[:110])}…", prompt)
                else:
                    out += [f"*{kind}:* {prompt.strip()}", ""]
            out += [f"**Doctor{' (answer ' + str(k + 1) + ' of ' + str(len(calls)) + ')' if len(calls) > 1 else ''}"
                    f"** — {d.get('seconds')} s", "", "```text", (d.get("raw") or d.get("error") or "").strip(), "```", ""]
        if not calls and turn.get("think"):
            out += ["**Doctor's reasoning:** " + turn["think"], ""]
        for shown in turn.get("test_listing") or []:
            extra = "".join(f"; not a category of the menu: {', '.join(shown[k])}" for k in ("unknown",) if shown.get(k)) \
                + "".join(f"; over the limit, not listed: {', '.join(shown[k])}" for k in ("unlisted",) if shown.get(k))
            out += [f"*lists shown for:* {', '.join(shown.get('categories', []))}{extra}", ""]
        for note in turn.get("notes") or []:
            out += [f"*left out:* {note}", ""]
        if turn.get("error"):
            out += [f"*refused:* {turn['error']}", ""]
        if turn.get("patient"):
            p = turn["patient"]
            out += ["**Patient:** " + (p.get("answer") if isinstance(p, dict) else str(p)), ""]
        if turn.get("observation"):
            out += ["**Environment:**", "", "```text", turn["observation"], "```", ""]
        if turn.get("gate"):
            g = turn["gate"]
            out += [f"*picture check:* verdict `{g.get('verdict')}` on {len(g.get('assets', []))} picture(s); "
                    f"the pictures were {'NOT ' if g.get('gt_mismatch') else ''}this patient's", ""]
    return "\n".join(out) + "\n"


# -------------------------------------------------------------------------------------------------------- xlsx
def write_xlsx(eps: list[dict], path: Path) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font
    wb = Workbook()
    ws = wb.active
    ws.title = "医生开的检查 orders"
    ws.append(["病例 case", "环境 order level", "轮次 turn", "类型 kind", "类别 category", "具体检查 test",
               "结果 outcome", "结果说明", "第几次结果 stage", "环境返回的内容 what came back",
               "这个类别在病例里有记录吗 category on record", "这个类别里能拿到结果的检查 tests that return a record",
               "这个类别清单的长度 list size"])
    for ep in eps:
        for r in order_rows(ep):
            en, zh = OUTCOME.get(r["outcome"], (r["outcome"], r["outcome"]))
            held = "" if r["category_on_record"] is None else ("有 yes" if r["category_on_record"] else "没有 no")
            ws.append([r["case"], r["level"], r["turn"], r["kind"], r["category"], r["test"], en, zh, r["stage"],
                       r["came_back"][:1500], held, "\n".join(r["returning_tests"]), r["list_size"] or ""])
    ws2 = wb.create_sheet("病例里有的记录 records")
    ws2.append(["病例 case", "环境 order level", "记录 record", "大类 section", "原类别 category", "有图片 picture",
                "不用开医嘱就能看到 shown upfront", "哪些医嘱能调出它 orders that return it",
                "这一局拿到了吗 returned", "由哪个医嘱拿到 by which order"])
    for ep in eps:
        for r in record_rows(ep):
            got = ("没拿到 no" if not r["returned"] else
                   "拿到了 yes" if r["returned"] >= r["units"] else f"部分 {r['returned']}/{r['units']}")
            ws2.append([r["case"], r["level"], r["record"], r["section"], r["category"], "是" if r["picture"] else "",
                        "是" if r["shown_upfront"] else "", "\n".join(r["orders"]), got, "\n".join(r["by"])])
    ws3 = wb.create_sheet("汇总 summary")
    ws3.append(["指标 measure"] + [f'{ep["score"]["case"]} / {ep["score"]["order_level"]}' for ep in eps])

    def row(label, fn):
        ws3.append([label] + [fn(ep["score"], ep["rec"]["metrics"]) for ep in eps])
    row("结局 outcome", lambda s, m: f'{m.get("outcome")}: {m.get("final_answer")}')
    row("开的检查项数 test items ordered", lambda s, m: s["test_items_total"])
    row("  拿到结果 returned a result", lambda s, m: s["test_items"].get("hit", 0))
    row("  病例里没有 not available in record", lambda s, m: s["test_items"].get("unavailable", 0))
    row("  已返回过 already returned", lambda s, m: s["test_items"].get("nothing_new", 0))
    row("体格检查项数 examination items", lambda s, m: s["exam_items_total"])
    row("  病例里没有 not available in record", lambda s, m: s["exam_items"].get("unavailable", 0))
    row("被跳过的项 left out (by reason)", lambda s, m: json.dumps({k: v for k, v in s["left_out"].items() if v}))
    row("点名的类别数 categories named", lambda s, m: s["categories"].get("named", 0))
    row("  其中病例里有记录的 right categories", lambda s, m: s["categories"].get("right", 0))
    row("在对的类别里选的检查数 tests chosen in right categories", lambda s, m: s["in_right_categories"].get("chosen", ""))
    row("  其中拿到结果 hits", lambda s, m: s["in_right_categories"].get("hit", ""))
    row("病例里需要开医嘱才能看到的记录单位 record units to order", lambda s, m: (s.get("recall") or {}).get("units", ""))
    row("  拿到的 units returned", lambda s, m: (s.get("recall") or {}).get("units_returned", ""))
    row("问病人的次数 questions", lambda s, m: m.get("asks_used"))
    row("检查阶段轮数 workup turns", lambda s, m: m.get("workup_turns"))
    row("被拒绝重答的次数 rejected answers", lambda s, m: m.get("doctor_retries"))
    for sheet, widths in ((ws, (14, 12, 7, 12, 38, 44, 34, 30, 12, 90, 16, 50, 12)), (ws2, (14, 12, 44, 16, 30, 9, 14, 60, 14, 50)),
                          (ws3, (52, 44, 44, 44))):
        for i, w in enumerate(widths):
            sheet.column_dimensions[chr(65 + i)].width = w
        for c in sheet[1]:
            c.font = Font(bold=True)
        sheet.freeze_panes = "A2"
        for r in sheet.iter_rows(min_row=2):
            for c in r:
                c.alignment = Alignment(wrap_text=True, vertical="top")
    wb.save(path)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dir", type=Path)
    p.add_argument("--case")
    p.add_argument("--md", type=Path)
    p.add_argument("--xlsx", type=Path)
    p.add_argument("--title")
    p.add_argument("--also", type=Path, nargs="*", default=[], help="other out dirs holding the same case")
    a = p.parse_args()
    ep = load(a.out_dir, a.case)
    if a.md:
        a.md.parent.mkdir(parents=True, exist_ok=True)
        a.md.write_text(render_md(ep, a.title), encoding="utf-8")
        print("written", a.md)
    if a.xlsx:
        eps = [ep] + [load(d, ep["score"]["case"]) for d in a.also]
        a.xlsx.parent.mkdir(parents=True, exist_ok=True)
        write_xlsx(eps, a.xlsx)
        print("written", a.xlsx)
    if not a.md and not a.xlsx:
        print(render_md(ep, a.title))


if __name__ == "__main__":
    main()
