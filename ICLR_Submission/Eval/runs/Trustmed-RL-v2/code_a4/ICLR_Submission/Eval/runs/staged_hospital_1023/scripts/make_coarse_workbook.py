"""One Excel workbook, in Chinese, of the coarser order list `make_coarse_list.py` writes.

    python make_coarse_workbook.py   -> ../data/hospital_menu_coarse.xlsx

Read: data/coarse_list.csv, data/coarse_mapping.csv, data/coarse_readings.csv (make_coarse_list.py),
data/order_audit_coarse.json (audit_orders.py --catalog data/hospital_catalog_coarse.json --out
data/order_audit_coarse.json), data/last_line_names.csv (what only a last line returned under the v4 list:
list_last_line.py) and data/other_only_names_20261128.csv (the names only a last line returned on 2026-11-28, in the
four groups the user decided on). Test, order and category names stay as they are (English).
"""
import csv
import json
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

DATA = Path(__file__).resolve().parent.parent / "data"
sys.stdout.reconfigure(encoding="utf-8")
OTHER = "Other test in this category"
SECTION = {"Laboratory": "检验 Laboratory", "Imaging": "影像 Imaging", "Pathology": "病理 Pathology",
           "Physiologic": "功能检查 Physiologic", "Diagnostic procedures": "诊断性操作 Diagnostic procedures"}
WHAT = {"kept": "保留", "merged into": "并入另一行", "replaced by": "换成按方法的一行", "dropped": "删去"}
SPECIMEN = {    # the specimen a record's name states (hospital_catalog.SPECIMEN_HOME) -> (in Chinese, its category)
    "Urine": ("尿", "Laboratory/Urine studies"), "Stool": ("粪便", "Laboratory/Stool studies"),
    "CSF": ("脑脊液", "Laboratory/CSF and other body fluids"),
    "Pleural fluid": ("胸水", "Laboratory/CSF and other body fluids"),
    "Ascitic / peritoneal fluid": ("腹水", "Laboratory/CSF and other body fluids"),
    "Pericardial fluid": ("心包积液", "Laboratory/CSF and other body fluids"),
    "Synovial fluid": ("关节液", "Laboratory/CSF and other body fluids"),
}
KIND = {    # the kinds of list_last_line.py, as make_review_workbook.py words them
    "Imaging: another particular test": "影像：其他具体检查",
    "Imaging: no machine named": "影像：没说用什么设备",
    "Imaging: photograph or bedside eye / skin examination, not an imaging order": "影像：临床照片、裂隙灯等床旁检查（不是影像科订单）",
    "Laboratory: a group of tests under one name (panel, serology, work-up, screen)": "检验：一组检查的统称（panel / serology / work-up / screen）",
    "Laboratory: another particular test": "检验：其他具体项目",
    "Laboratory: culture / susceptibility": "检验：培养 / 药敏",
    "Laboratory: gene or molecular test": "检验：基因 / 分子检测",
    "Laboratory: names no particular test": "检验：没说是哪项检查（笼统）",
    "Laboratory: stimulation / suppression test": "检验：激发 / 抑制试验",
    "Pathology: another particular test": "病理：其他具体检查",
    "Pathology: autopsy or gross examination": "病理：尸检 / 大体检查",
    "Pathology: flow cytometry": "病理：流式细胞",
    "Pathology: in situ hybridisation or other molecular pathology": "病理：原位杂交等分子病理",
    "Pathology: smear or direct microscopy": "病理：涂片 / 直接镜检",
    "Physiologic: another particular test": "功能检查：其他具体检查",
    "Physiologic: bedside monitoring or measured pressure": "功能检查：床旁监测 / 测压",
    "Physiologic: other eye function test": "功能检查：其他眼功能检查",
    "Physiologic: rating scale or score": "功能检查：量表 / 评分",
    "Physiologic: vestibular or hearing test": "功能检查：前庭 / 听力",
    "Physiologic: visual acuity": "功能检查：视力",
}
NOT_A_TEST = {
    "a radiograph does not show the brain; a film of the head is a skull radiograph": "X 线片看不到脑；拍头部的 X 线片叫颅骨片（skull radiograph）",
    "not an examination a radiology department offers": "放射科没有这项检查",
    "Treponema pallidum is not cultured in a clinical laboratory": "梅毒螺旋体在临床实验室里不做培养",
    "the specimen is said twice; the same as the row without it": "标本说了两遍；和不带标本的那一行是同一订单",
    "the capsid antigen is tested by the antibodies to it (VCA IgG / IgM), listed separately": "衣壳抗原是通过它的抗体（VCA IgG / IgM）来查的，清单上另有这些订单",
    "EBNA is a protein, tested by the antibody to it; the nucleic-acid test is of EBV DNA": "EBNA 是蛋白，查的是它的抗体；核酸检测查的是 EBV DNA",
    "the hepatitis B antibodies ordered are surface, core and e; 'envelope antibody' is none of their names": "乙肝开的抗体是 surface / core / e，“envelope antibody” 不是其中任何一个的名字",
    "the hepatitis B antigens ordered are the surface and the e antigen; 'envelope antigen' is neither's name": "乙肝开的抗原是 surface antigen 和 e antigen，“envelope antigen” 不是其中任何一个的名字",
    "HBsAg is a hepatitis B antigen, not a hepatitis C test": "HBsAg 是乙肝的抗原，不是丙肝的检查",
    "'surface antibody' is a hepatitis B test; hepatitis C has none": "“surface antibody” 是乙肝的检查，丙肝没有这一项",
    "p24 is ordered as an antigen": "p24 开的是抗原，不是抗体",
    "no HIV test of that name": "HIV 没有叫这个名字的检查",
    "the record read as this order is of the 'pancreatic head': 'head' was read as the brain": "被读成这个订单的病历记录是 “pancreatic head”：胰头的 head 被读成了脑",
    "the records read as this order are of a 'pancreatic head mass': 'head' was read as the brain": "被读成这个订单的病历记录是 “pancreatic head mass”：胰头的 head 被读成了脑",
    "the records read as this order are of a 'renal pelvic mass': the renal pelvis is part of the kidney, not the pelvis": "被读成这个订单的病历记录是 “renal pelvic mass”：肾盂（renal pelvis）是肾的一部分，不是盆腔",
}
RULE = {    # the reason make_coarse_list.py gives, by how it starts -> (the rule's number, in Chinese)
    "a gene test is ordered by its method": ("1 基因检测按方法", "基因检测改成按方法下单，不再一个基因一行"),
    "one order: what follows the dash": ("2 Orbital imaging 合成一行", "破折号后面写的是检查目的或疾病阶段，不是部位；没有任何病历记录对应这一行"),
    "another name of the same test": ("3 同一检查的两个名字", "和另一行是同一个检查的两种写法，留一个"),
    "not a test": ("4 名字本身不成立", ""),
    "none of this examination's orders": ("5 整种检查没有对应记录", "这种检查的各行都没有病历记录正好对应：合成不分部位的一行，这种检查的任何记录都由它取回"),
    "the same field as another order": ("6 同一部位写了两遍", "和同一种检查的另一行是同一个部位（只是多写了相邻结构或备注）"),
    "joins body parts": ("7 几个部位拼成的一行", ""),
    "no record of the cases is returned whole": ("8 从没完整取回过记录的部位行", "在全部病例里，这一行从没完整取回过任何记录；它沾边的记录都能由同一种检查的其他行取回"),
}
GROUPS = (      # the four groups of 2026-11-28 (data/other_only_names_20261128.csv), as the user was shown them
    "A 清单上有同一检查的行，只是写法不同",
    "B 医院里不是开单项目（床旁检查、照片、评分、监测）",
    "C 名字没说具体是哪项检查（笼统 / 一组检查的统称）",
    "D 清单上没有这项检查",
)
BASIS = {       # the `basis` column of the names read by hand (code/hospital_readings.csv), in Chinese
    "another wording of a listed order": "同一检查的另一种写法（逐个读名字核对，我的判断）",
    "a culture is ordered by its specimen (culture rule)": "培养规则：按标本 / 病原接到清单上的培养订单",
    "a finding of the bedside examination": "床旁检查所见（逐个读名字核对，我的判断）",
    "not on the list: its one category": "清单上没有这项检查：我给它定的一个类别",
    "no examination and not on the list: one category": "不是体格检查，清单上也没有：我给它定的一个类别",
    "": "",
}
untranslated: set = set()


def read(name: str) -> list[dict]:
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def reason(why: str) -> tuple[str, str]:
    if not why:
        return "", ""
    for start, (rule, text) in RULE.items():
        if why.startswith(start):
            if start == "not a test":
                detail = why.partition(": ")[2]
                if detail not in NOT_A_TEST:
                    untranslated.add(detail)
                return rule, NOT_A_TEST.get(detail, detail)
            if start == "joins body parts":
                m = re.match(r"joins body parts and (no|\d+) records? (?:is|are) that combination \(fewer than (\d+)\)", why)
                n = "0" if m.group(1) == "no" else m.group(1)
                return rule, (f"把几个部位拼在一起，而数据里正好是这种组合的记录只有 {n} 条（少于 {m.group(2)} 条）；"
                              "多部位的检查仍可由每个部位各自的那一行取回")
            return rule, text
    untranslated.add(why)
    return "", why


audit = json.loads((DATA / "order_audit_coarse.json").read_text(encoding="utf-8"))
by_order = audit["by order"]
new_rows = read("coarse_list.csv")
mapping = read("coarse_mapping.csv")
was_last = {(r["section"], r["record name"].lower()): r for r in read("last_line_names.csv")}   # under the v4 list
specimen_of = {(key.split("|")[0], key.split("|")[1].lower()): entry["specimen"]            # as the builder read it
               for key, entry in json.loads((DATA / "hospital_catalog_coarse.json").read_text(encoding="utf-8"))[
                   "records"].items() if entry.get("specimen")}

# what every order of the new list took in
came: dict[tuple, list[str]] = {}
for m in mapping:
    if m["what became of it"] in ("merged into", "replaced by"):
        came.setdefault((m["section"], m["category of the new order"], m["order of the new list"]), []).append(
            m["order of the v4 list"])
v4 = {(m["section"], m["category"], m["order of the v4 list"]) for m in mapping}

menu = []
for r in new_rows:
    key = (r["L1"], r["L2"], r["L3"])
    got = by_order.get(f"{r['L1']}/{r['L2']}: {r['L3']}", {})
    took = came.get(key, [])
    origin = ("新增：按名字里的词取回一类检查" if r["returns"] and key not in v4 else
              "原有，现在也按名字里的词取回一类检查" if r["returns"] else
              "新增：不分部位的一行" if key not in v4 else
              f"原有，并入了 {len(took)} 行" if took else "原有")
    menu.append({
        "大类": SECTION[r["L1"]], "类别": r["L2"], "订单（新菜单）": r["L3"], "来历": origin,
        "并入 / 换掉的原菜单行（个数）": len(took), "这些原菜单行": "; ".join(took),
        "能取回的病历记录条数": got.get("records", 0), "涉及病例数": got.get("cases", 0),
        "取回的记录名字举例": "; ".join(f"{n} ×{c}" if c > 1 else n for n, c in list(got.get("names", {}).items())[:4])})

fates = []
for m in mapping:
    rule, text = reason(m["why"])
    fates.append({
        "大类": SECTION[m["section"]], "类别": m["category"], "原菜单上的订单": m["order of the v4 list"],
        "处理": WHAT[m["what became of it"]],
        "新菜单上对应的订单": (m["order of the new list"] if m["category of the new order"] in ("", m["category"])
                      else f"{m['category of the new order']}: {m['order of the new list']}"),
        "按哪条规则": rule, "原因": text,
        "数据里“就是这个订单”的记录数": int(m["records that are this order"]),
        "它能整份取回的记录数": int(m["records it returns whole"])})

groups = []
for r in new_rows:
    if not r["returns"]:
        continue
    got = by_order.get(f"{r['L1']}/{r['L2']}: {r['L3']}", {})
    for name, count in got.get("names", {}).items():
        before = any(k[1] == name.lower() for k in was_last)
        groups.append({
            "类别": r["L2"], "订单（新菜单）": r["L3"], "它取回的病历记录名字": name, "条数": count,
            "原菜单下": "只能点某个类别的 Other 行" if before else "有具体订单能取回"})

placed = []
for item in audit["records only a last line returns"]:
    old = was_last.get((item["section"], item["name"].lower()))
    homes = item["categories"]
    row = {
        "大类": SECTION[item["section"]], "病历里的记录名字": item["name"], "条数": item["records"],
        "种类（按名字里的关键词）": KIND.get(old["kind (by the words of the name)"], "") if old else "",
        "现在在几个类别的 Other 行": len(homes), "现在这些类别": "; ".join(h.split("/", 1)[1] for h in homes),
        "原来在几个类别的 Other 行": int(old["categories whose last line returns it"]) if old else "",
        "原来这些类别": old["those categories"] if old else ""}
    said, shelf = SPECIMEN.get(specimen_of.get((item["section"], item["name"].lower()), ""), ("", ""))
    if shelf in homes:
        placed.append({"名字里写明的标本": said, **row,
                       "有没有变": "没变" if old and int(old["categories whose last line returns it"]) == len(homes)
                       and all(h.split("/", 1)[1] in old["those categories"] for h in homes) else "变了"})
ORDER = [said for said, _ in SPECIMEN.values()]
placed.sort(key=lambda r: (ORDER.index(r["名字里写明的标本"]), -r["条数"], r["病历里的记录名字"]))

# what became of every name only a last line returned on 2026-11-28 (the four groups the user decided on): read
# from the environment's own audit, with what it was read as by hand (data/coarse_readings.csv) beside it
now_last = {(i["section"], i["name"].lower()): i["categories"] for i in audit["records only a last line returns"]}
now_exam = {(i["section"], i["name"].lower()): i["examinations"]
            for i in audit.get("records the physical examination returns", ())}
by_hand = {(r["section"], r["record name"].lower()): r for r in read("coarse_readings.csv")}
group_orders = {name.lower(): order for order, got in by_order.items() if not order.endswith(OTHER)
                for name in got.get("names", {})}       # every name of an order that names a group; four of the others
then = read("other_only_names_20261128.csv")
assert set(now_last) <= {(r["section"], r["record name"].lower()) for r in then}, "a name only a last line returns is new"
ORDERED, EXAMINED, ONE, OPEN = ("1 接到清单上的订单：点这个订单就能取回", "2 体格检查的一项：做这项体格检查时直接给出",
                                "3 留在 Other 行，只在一个类别", "4 待定（C 组）：按原规则留在 Other 行")
became = []
for r in then:
    key = (r["section"], r["record name"].lower())
    hand = by_hand.get(key, {})
    basis = hand.get("basis", "")
    gone = " — that order is not on this list: its category"
    why = BASIS.get(basis.replace(gone, ""), basis) + ("；它对应的订单在这份清单上已删去" if gone in basis else "")
    if key in now_exam:
        now, target = EXAMINED, "physical_examination: " + " / ".join(now_exam[key])
    elif key in now_last:
        homes = now_last[key]
        now = ONE if len(homes) == 1 and hand else OPEN
        target = "; ".join(f"{h}: {OTHER}" if len(homes) == 1 else h.split("/", 1)[1] for h in homes)
    else:
        now, target = ORDERED, hand.get("order") or group_orders.get(key[1], "（按规则由清单上的订单取回）")
    became.append({
        "现在怎么处理": now, "现在由什么取回": target, "现在在几个类别": len(now_last.get(key, ())) or "",
        "原分组（11-28）": GROUPS[int("ABCD".index(r["group"]))], "大类": SECTION[r["section"]],
        "病历里的记录名字": r["record name"], "条数": int(r["records"]), "依据": why,
        "原来在几个类别的 Other 行": int(r["categories whose last line returned it"]), "原来这些类别": r["those categories"]})
became.sort(key=lambda r: (r["现在怎么处理"], r["原分组（11-28）"], -r["条数"], r["病历里的记录名字"].lower()))
outcome = {(now, g): (sum(r["条数"] for r in became if r["现在怎么处理"] == now and r["原分组（11-28）"] == g),
                      sum(1 for r in became if r["现在怎么处理"] == now and r["原分组（11-28）"] == g))
           for now in (ORDERED, EXAMINED, ONE, OPEN) for g in GROUPS}

n_old, n_new = len(mapping), len(new_rows)
by_what = {w: sum(1 for m in mapping if m["what became of it"] == w) for w in WHAT}
returned = audit["records by what returns them"]
listed = sum(v for k, v in returned.items() if "a listed order" in k)
grouped = sum(v for k, v in returned.items() if "names a group" in k)
last = sum(v for k, v in returned.items() if "last line" in k)
examined = sum(v for k, v in returned.items() if "physical examination" in k)
last_one = audit["categories whose last line returns a record only a last line returns"].get("1", 0)
NOTES = [
    ("这个文件是什么", f"按“不要分得过细”合并后的菜单：{n_old} 行 → {n_new} 行（82 个类别不变）。全部离线算出，没有调用任何模型，"
                 "也没有改 v4 清单文件。它是一个备选清单，默认目录仍用 v4 清单。"),
    ("工作表 1  新菜单", f"{len(menu)} 行，一行一个订单：它从哪来、并入了原菜单的哪些行、在 1,023 个病例里能取回多少条病历记录。"
                   "每个类别的最后还有一行 “Other test in this category”，没有列在表里。"),
    ("工作表 2  原菜单每一行的去向", f"{len(fates)} 行，原菜单的每个订单：保留 {by_what['kept']}、并入另一行 {by_what['merged into']}、"
                         f"换成按方法的一行 {by_what['replaced by']}、删去 {by_what['dropped']}，以及原因。"),
    ("工作表 3  按一类检查取回的记录", f"{len(groups)} 行。新菜单里有几行不是一个具体检查，而是一类检查（如 “RNA testing”、“Orbital imaging”）："
                          "记录名字里出现相应的词就由它取回。这里列出每一行实际取回的记录名字，方便核对有没有取错。"),
    ("工作表 4  尿、粪便、体液的检查", f"{len(placed)} 行。名字里写明标本是尿、粪便、脑脊液或其他体液、而清单上没有具体订单的记录："
                          "现在放在 Urine studies / Stool studies / CSF and other body fluids 的 Other 行；右边是原来放在哪里。"),
    ("工作表 5  Other行名字的处理结果", f"{len(became)} 行 = 2026-11-28 那天只能点 Other 行的 {len(became)} 个名字"
                               f"（{sum(r['条数'] for r in became)} 条记录），每个名字现在怎么处理（已经改进目录，不再只是建议）。"
                               "第一列“现在怎么处理”有四种，第二列是现在由哪个订单 / 哪项体格检查 / 哪个类别的 Other 行取回。\n"
                               + "\n".join(f"{now}：" + "；".join(f"原 {g[0]} 组 {n} 条记录 / {names} 个名字"
                                                              for g in GROUPS for n, names in [outcome[(now, g)]] if names)
                                           for now in (ORDERED, EXAMINED, ONE, OPEN))
                               + "\n“依据”一列写着“我的判断”的，是我逐个读名字定的，可以直接在 code\\hospital_readings.csv 里改。"),
    ("11-28 的三条决定怎么落实的", "A 同一检查支持不同写法：记录接到清单上那个订单（点订单就取回）。\n"
                           "B 当作体格检查的一项：记录归到 physical_examination 的某一项（eyes、skin、vital signs……），"
                           "做这项体格检查时直接给出；带照片的照片也一起给。检查时间在就诊之后的，重复这项体格检查时给出。\n"
                           "D 留在 Other 行：每个名字只放一个类别。\n"
                           "C 没有动，等你看完例子再定。\n"
                           "逐个读名字时有少数名字换了组（我的判断）：B 组里其实是清单上某个订单的 → 接订单；"
                           "B 组里不是体格检查的（尸检、家系图、甲襞毛细血管镜、静脉窦测压）→ 按 D 处理；"
                           "D 组里其实是床旁检查的（验光、音叉试验、牙髓活力试验等）→ 按 B 处理；"
                           "D 组里清单上其实有同一检查的（培养+药敏、EMG 等）→ 按 A 处理。"),
    ("合并规则（工作表 2 的“按哪条规则”）", "1 基因检测按方法下单（测序/突变、基因 panel、融合/重排、RNA、FISH），不再一个基因一行。\n"
                              "2 “Orbital imaging — 各种目的/阶段” 合成一行 “Orbital imaging”，取回所有眼眶的影像检查。\n"
                              "3 同一检查的两个名字只留一个。\n4 名字本身不成立、且没有记录对应的行删去（我的判断）。\n"
                              "5 整种检查在数据里没有对应记录的，合成不分部位的一行。\n6 同一部位写了两遍的合成一行。\n"
                              "7 几个部位拼成的一行，数据里正好是这种组合的记录不到 3 条就删去（每个部位各自的那一行仍能取回）。\n"
                              "8 某种检查里，从没完整取回过任何记录的部位行删去（如 “PET — Knee”、“Catheter angiography — Breast”）。"),
    ("没有动的部分", "免疫组化仍然一个标志物一行（107 行）；病毒学仍然“病毒 × 检测方法”一行（91 行）；功能检查 52 行没动。"),
    ("环境层面的结果", f"{audit['counts']['test records']} 条检查记录：{listed} 条由具体订单取回，{grouped} 条只由“按一类检查”的行取回，"
                 f"{examined} 条由体格检查给出，{last} 条只能点 Other 行（其中 {last_one} 条只在一个类别，"
                 f"{last - last_one} 条在多个类别）；没有任何订单能取回的 {audit['counts']['not returned by any order']} 条。"),
    ("来源", f"目录 data\\hospital_catalog_coarse.json（sha {audit['catalog']}），清单 data\\coarse_list.csv，对照 data\\coarse_mapping.csv，"
           "人工核对表 code\\hospital_readings.csv（v4 清单的写法）和 data\\coarse_readings.csv（这份清单的写法），"
           "11-28 的分组 data\\other_only_names_20261128.csv；"
           "脚本 scripts\\make_coarse_list.py、scripts\\audit_orders.py、scripts\\make_coarse_workbook.py。"),
]

book = Workbook()
first = book.active
first.title = "说明"
for i, (what, text) in enumerate(NOTES, start=1):
    first.cell(row=i, column=1, value=what).font = Font(bold=True)
    first.cell(row=i, column=1).alignment = Alignment(wrap_text=True, vertical="top")
    first.cell(row=i, column=2, value=text).alignment = Alignment(wrap_text=True, vertical="top")
first.column_dimensions["A"].width = 36
first.column_dimensions["B"].width = 120
WIDE = {"订单（新菜单）": 60, "原菜单上的订单": 60, "新菜单上对应的订单": 60, "这些原菜单行": 80, "取回的记录名字举例": 80,
        "它取回的病历记录名字": 70, "病历里的记录名字": 60, "原因": 70, "类别": 34, "大类": 22, "来历": 34, "按哪条规则": 30,
        "现在这些类别": 50, "原来这些类别": 70, "种类（按名字里的关键词）": 40, "原菜单下": 26,
        "现在怎么处理": 44, "现在由什么取回": 66, "原分组（11-28）": 44, "依据": 46}
for title, table in (("新菜单", menu), ("原菜单每一行的去向", fates), ("按一类检查取回的记录", groups),
                     ("尿、粪便、体液的检查", placed), ("Other行名字的处理结果", became)):
    sheet = book.create_sheet(title)
    heads = list(table[0])
    sheet.append(heads)
    for row in table:
        sheet.append([row[h] for h in heads])
    for i, h in enumerate(heads, start=1):
        cell = sheet.cell(row=1, column=i)
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="DDDDDD")
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        sheet.column_dimensions[get_column_letter(i)].width = WIDE.get(h, 16)
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
out = DATA / "hospital_menu_coarse.xlsx"
book.save(out)
print(out, "-", {s.title: s.max_row - 1 for s in book.worksheets[1:]})
print("values without a translation:", sorted(untranslated) or "none")
print("records:", {"listed": listed, "group": grouped, "examination": examined, "last line": last, "in one": last_one})
for (now, g), (n, names) in outcome.items():
    if names:
        print(f"  {now[:14]} <- {g[:1]}: {n} records, {names} names")
