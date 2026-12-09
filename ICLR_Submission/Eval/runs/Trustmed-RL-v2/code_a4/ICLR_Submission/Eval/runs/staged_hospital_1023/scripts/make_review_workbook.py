"""One Excel workbook, in Chinese, of the four lists `list_last_line.py` and `list_menu_oddities.py` write as CSV.

    python make_review_workbook.py   -> ../data/hospital_menu_review.xlsx

Test names, order names and result text stay as they are (English); the headings, the kinds and the reasons are
translated. A value this script has no translation for is written as it is and reported.
"""
import csv
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

DATA = Path(__file__).resolve().parent.parent / "data"
sys.stdout.reconfigure(encoding="utf-8")

SECTION = {"Laboratory": "检验 Laboratory", "Imaging": "影像 Imaging", "Pathology": "病理 Pathology",
           "Physiologic": "功能检查 Physiologic", "Diagnostic procedures": "诊断性操作 Diagnostic procedures"}
KIND = {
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
WHY_NONE = {"the name is not read as any order": "规则没把这个名字读成任何订单",
            "the name is read as an order the list does not carry": "规则读出了一个订单，但清单上没有这个订单"}
HOW = {"read by hand": "逐个读名字核对", "culture rule": "培养规则（按标本/病原归到清单上的培养订单）", "": ""}
PROBLEM = {
    "A. no machine named, or a purpose / disease where the body part should be": "A 没写用什么设备，或把检查目的/疾病写在了部位的位置",
    "B. joins body parts that are not next to each other": "B 把身体上不相连的部位拼成一个订单",
    "C. the same parts as another order, written in another order": "C 和另一个订单部位相同，只是顺序不同",
    "D. one of two names read as one test": "D 两个名字其实是同一个检查",
    "E. not a test a laboratory or department offers (my reading)": "E 名字本身不成立（我的判断）",
    "F. listed under the wrong category (my reading)": "F 放错了类别（我的判断）",
}
REASON = {
    "HBsAg is a hepatitis B antigen, not a hepatitis C test": "HBsAg 是乙肝的抗原，不是丙肝的检查",
    "'surface antibody' is a hepatitis B test; hepatitis C has none": "“surface antibody” 是乙肝的检查，丙肝没有这一项",
    "'antigen' is written twice; the same test as 'Hepatitis B e antigen'": "antigen 写了两遍；和 “Hepatitis B e antigen” 是同一检查",
    "the hepatitis B antigens ordered are the surface and the e antigen; 'envelope antigen' is neither's name": "乙肝开的抗原是 surface antigen 和 e antigen，“envelope antigen” 不是其中任何一个的名字",
    "the hepatitis B antibodies ordered are surface, core and e; 'envelope antibody' is none of their names": "乙肝开的抗体是 surface / core / e，“envelope antibody” 不是其中任何一个的名字",
    "EBNA is a protein, tested by the antibody to it; the nucleic-acid test is of EBV DNA": "EBNA 是蛋白，查的是它的抗体；核酸检测查的是 EBV DNA",
    "the capsid antigen is tested by the antibodies to it (VCA IgG / IgM), listed separately": "衣壳抗原是通过它的抗体（VCA IgG / IgM）来查的，清单上另有这些订单",
    "no HIV test of that name": "HIV 没有叫这个名字的检查",
    "p24 is ordered as an antigen": "p24 开的是抗原，不是抗体",
    "Treponema pallidum is not cultured in a clinical laboratory": "梅毒螺旋体在临床实验室里不做培养",
    "the specimen is said twice; the same as the row without it": "标本说了两遍；和不带标本的那一行是同一订单",
    "a radiograph does not show the brain; a film of the head is a skull radiograph": "X 线片看不到脑；拍头部的 X 线片叫颅骨片（skull radiograph）",
    "not an examination a radiology department offers": "放射科没有这项检查",
    "the record behind it is an intravascular ultrasound, done during cardiac catheterisation": "它背后的病历记录是血管内超声，在心导管术中做",
    "the records read as this order are of a 'renal pelvic mass': the renal pelvis is part of the kidney, not the pelvis": "被读成这个订单的病历记录是 “renal pelvic mass”：肾盂（renal pelvis）是肾的一部分，不是盆腔",
    "the records read as this order are of a 'pancreatic head mass': 'head' was read as the brain": "被读成这个订单的病历记录是 “pancreatic head mass”：胰头的 head 被读成了脑",
    "an MRI, listed under Mammography": "这是 MRI，却放在 Mammography 类下",
    "a biopsy procedure, listed under Mammography": "这是活检操作，却放在 Mammography 类下",
    "catheter angiography, listed under Fluoroscopy although the list has a Catheter angiography category": "这是导管造影，清单另有 Catheter angiography 类，却放在 Fluoroscopy 类下",
    "echocardiography has its own category": "心脏超声清单另有 Echocardiography 类",
    "vascular ultrasound has its own category (Doppler and vascular ultrasonography)": "血管超声清单另有 Doppler and vascular ultrasonography 类",
    "ultrasound of the eye and orbit is listed under Ophthalmic imaging as well": "眼和眼眶超声在 Ophthalmic imaging 类下也列了一遍",
}
ZONE = {"head": "头", "neck": "颈", "chest": "胸", "abdomen": "腹", "pelvis": "盆腔", "upper limb": "上肢", "lower limb": "下肢"}
untranslated: set = set()


def said(table: dict, value: str) -> str:
    if value not in table:
        untranslated.add(value)
    return table.get(value, value)


def reason(problem: str, why: str) -> str:
    if problem.startswith("A"):
        m = re.fullmatch(r"'Orbital imaging' names no machine(?:; '(.+)' is a purpose or a disease, not a body part)?", why)
        if m:
            return "“Orbital imaging” 没说用什么设备" + (f"；“{m.group(1)}” 是检查目的或疾病，不是身体部位" if m.group(1) else "")
    if problem.startswith("B"):
        return "分属不相连的区域： " + " ｜ ".join(" + ".join(ZONE.get(z, z) for z in group.split(" + "))
                                            for group in why.split(" | "))
    if why.startswith("also listed: "):
        return "清单上还有： " + why[len("also listed: "):]
    return said(REASON, why)


def read(name: str) -> list[dict]:
    with (DATA / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def number(text: str):
    return int(text) if text.isdigit() else text


records = [{
    "病例": r["case"], "大类": said(SECTION, r["section"]), "病历里的记录名字": r["record name"],
    "档案里的检查类型": r["test type in the profile"], "时间": r["when"], "有图": "是" if r["picture"] else "",
    "种类（按名字里的关键词）": said(KIND, r["kind (by the words of the name)"]),
    "清单上同一检查的订单（有但没连上）": r["listed order that is the same test"],
    "这个订单怎么找到的": said(HOW, r["how that order was found"]),
    "为什么没有具体订单能取回它": said(WHY_NONE, r["why no listed order returns it"]),
    "规则把名字读成": r["read as"],
    "哪些类别的 Other 行能取回它（个数）": number(r["categories whose last line returns it"]),
    "这些类别": r["those categories"], "结果摘要": r["result"]} for r in read("last_line_records.csv")]
names = [{
    "大类": said(SECTION, r["section"]), "病历里的记录名字": r["record name"], "记录数": number(r["records"]),
    "病例数": number(r["cases"]), "带图的记录数": number(r["pictures"]),
    "种类（按名字里的关键词）": said(KIND, r["kind (by the words of the name)"]),
    "清单上同一检查的订单（有但没连上）": r["listed order that is the same test"],
    "这个订单怎么找到的": said(HOW, r["how that order was found"]),
    "为什么没有具体订单能取回它": said(WHY_NONE, r["why no listed order returns it"]),
    "规则把名字读成": r["read as"], "档案里的检查类型": r["test type in the profile"],
    "哪些类别的 Other 行能取回它（个数）": number(r["categories whose last line returns it"]),
    "这些类别": r["those categories"]} for r in read("last_line_names.csv")]
odd = [{
    "大类": said(SECTION, r["section"]), "类别": r["category"], "菜单上的订单": r["order"],
    "怪在哪里": said(PROBLEM, r["problem"]), "依据": reason(r["problem"], r["why"]),
    "数据里“就是这个订单”的记录数": number(r["records that are this order"]), "这些记录的名字": r["their names"],
    "它能整份取回的记录数": number(r["records it returns whole"]),
    "在 1,023 个病例里点了什么都拿不到": "是" if r["returns nothing in any case"] else ""} for r in read("menu_odd_names.csv")]
menu = [{
    "大类": said(SECTION, r["section"]), "类别": r["category"], "菜单上的订单": r["order"],
    "数据里“就是这个订单”的记录数": number(r["records that are this order"]), "这些记录的名字": r["their names"],
    "它能整份取回的记录数": number(r["records it returns whole"]),
    "在 1,023 个病例里点了什么都拿不到": "是" if r["returns nothing in any case"] else "",
    "同一病原体的订单数（8 个及以上才标）": number(r["orders for the same agent"]),
    "名字的问题（A-F，见“菜单上的怪名字”）": r["problems of the name"]} for r in read("menu_orders.csv")]

NOTES = [
    ("这个文件是什么", "医院清单层级（order level “hospital”）下的四张清单，全部离线算出，没有调用任何模型。"),
    ("工作表 1  只能点Other的记录", f"{len(records)} 行，一行一条病历记录：清单上没有任何具体订单能取回它，医生只能点某个类别最后一行 "
                              "“Other test in this category” 才拿得到。"),
    ("工作表 2  只能点Other-按名字", f"{len(names)} 行，同一批记录按名字汇总，出现最多的排最前。"),
    ("工作表 3  菜单上的怪名字", f"{len(odd)} 行，一行一个订单和它的一个问题（A-F）。A-D 是机械规则筛出的，E、F 是我的判断。"),
    ("工作表 4  菜单全部订单", f"{len(menu)} 行，菜单上的每个订单：数据里有多少条记录“就是它”、它能取回多少条、是否点了永远拿不到东西。"),
    ("“种类”一列", "按记录名字里的关键词归的类，不是逐条临床审核；规则在 scripts\\list_last_line.py 的 KINDS。"),
    ("“清单上同一检查的订单”一列", "清单上其实有同一检查的订单、只是名字写法不同所以没连上。培养类按规则归，其余是我逐个读名字后写的对照表"
                         "（scripts\\list_last_line.py 的 FITS），属于我的判断。"),
    ("来源", "目录 hospital_catalog.json（sha e3bc2b3f574b），档案 data\\staged_profiles.jsonl；"
           "脚本 scripts\\list_last_line.py、scripts\\list_menu_oddities.py、scripts\\make_review_workbook.py。"),
]

book = Workbook()
first = book.active
first.title = "说明"
for i, (what, text) in enumerate(NOTES, start=1):
    first.cell(row=i, column=1, value=what).font = Font(bold=True)
    first.cell(row=i, column=2, value=text).alignment = Alignment(wrap_text=True, vertical="top")
first.column_dimensions["A"].width = 34
first.column_dimensions["B"].width = 120
WIDE = {"病历里的记录名字": 52, "菜单上的订单": 58, "结果摘要": 80, "这些类别": 60, "依据": 70, "这些记录的名字": 70,
        "种类（按名字里的关键词）": 44, "清单上同一检查的订单（有但没连上）": 58, "怪在哪里": 46, "规则把名字读成": 40,
        "为什么没有具体订单能取回它": 40, "档案里的检查类型": 30, "类别": 34, "大类": 22, "这个订单怎么找到的": 26, "时间": 30}
for title, table in (("只能点Other的记录", records), ("只能点Other-按名字", names), ("菜单上的怪名字", odd),
                     ("菜单全部订单", menu)):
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
out = DATA / "hospital_menu_review.xlsx"
book.save(out)
print(out, "-", {s.title: s.max_row - 1 for s in book.worksheets[1:]})
print("values without a translation:", sorted(untranslated) or "none")
