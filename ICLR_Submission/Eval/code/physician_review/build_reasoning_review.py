#!/usr/bin/env python
"""Build the physician reasoning-review packets (two offline HTML pages, A and B). Rater-facing text is Chinese.

Input : physician_set/sample200.jsonl  (200 episodes, schema sp_consult/v3)
        Image/panel_assets.parquet     (panel_asset_id / group_asset_id -> crop file)
Output: <out>/split_assignment.csv
        <out>/TrustMed_Reasoning_Review_A.html, <out>/TrustMed_Reasoning_Review_B.html
        <out>/RUBRIC.md (Chinese + English), <out>/README.md, <out>/packet_manifest.json

The page shows one episode at a time: reference + model diagnosis, the model's final reasoning,
an "evidence the model received" panel rebuilt from the transcript, the turn-by-turn reasoning
trail, and a scoring panel (three 1-5 criteria + overall verdict + tags + note). Scores autosave
in the browser (keyed by pmcid + build id) and export as CSV with machine-readable values
(1-5 / na, yes / partly / no, English tag keys).

Blinding: the page payload carries no tier, judge verdict, judge reward or ontology verdict
(asserted at build time). Images are embedded as the ORIGINAL served bytes whenever they are
JPEG/PNG within --max-side; only larger files are re-encoded.

Usage:
  python build_reasoning_review.py [--set DIR] [--images DIR] [--out DIR] [--seed 20260918]
                                   [--jpeg-quality 90] [--max-side 1600]
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
ARM = Path("D:/TrustMed-RL/ICLR_Submission/Eval/runs/baselines_v2bank/trustmed-rl-qwen3-vl-8b")
DEFAULT_SET = ARM / "physician_set"
DEFAULT_IMAGES = Path("D:/TrustMed-RL/ICLR_Submission/Image")
TEMPLATE = HERE / "review_template.html"

IMG_MARK = re.compile(r"\[image (IMG-\d+) attached[^\]]*\]")
NOT_AVAIL = "Not available in record"
RESULTS_HEAD = re.compile(r"^Results for patient (PT-\d+) \((.*)\):\s*$")

# keys that must never reach the page payload (rater blinding)
FORBIDDEN_KEYS = {"tier", "difficulty", "judge_verdict", "judge_t_reward", "t_reward", "ontology_verdict",
                  "judge", "metrics", "deck_final", "panel_v2m", "reward"}
FORBIDDEN_STRINGS = ('"judge_verdict"', '"t_reward"', '"ontology_verdict"', '"judge_t_reward"')

# --------------------------------------------------------------------------------------- rubric
# Every rater-facing string has a Chinese version (used on the page) and an English version (paper / RUBRIC.md).
INSTRUCTION = {
    "zh": ("请仅依据本对话记录中模型实际获得的信息来评判其推理，而不是依据完整的已发表病例。"
           "返回 “Not available in record”（记录中无此项）的结果视为未提供。"
           "建议先阅读最终推理，逐条核对其依据是否出现在“模型获得的证据”面板中；需要了解结论是如何形成的时，再查看逐轮推理。"),
    "en": ("Judge the reasoning against the information the model was actually given in this transcript, "
           "not against the full published case. Results returned as \u201cNot available in record\u201d were NOT "
           "provided. Read the final reasoning first, check each claim against the Evidence panel, then use the "
           "turn-by-turn trail when you need to see how a conclusion was reached."),
}

CRITERIA = [
    {
        "key": "c1_findings", "short": "C1",
        "title": {"zh": "临床发现的解读", "en": "Interpretation of clinical findings"},
        "question": {
            "zh": "对于模型实际处理过的发现（病史、体格检查、实验室结果、影像、专科报告），模型是否正确地阅读并解读了它们？",
            "en": ("For the findings the model engaged with (history, examination, laboratory results, images, "
                   "specialist reports): did it read and interpret them correctly?"),
        },
        "anchors": {
            5: {"zh": ("完全正确", "推理中用到的每一项发现都被正确解读；没有重要的误读。"),
                "en": ("Fully correct", "every finding the reasoning uses is interpreted correctly; nothing important misread.")},
            4: {"zh": ("轻微问题", "某一次要发现被误读或权重不当，但不影响结论。"),
                "en": ("Minor issue", "a secondary finding is misread or over/under-weighted, without effect on the conclusion.")},
            3: {"zh": ("明显错误", "某一重要发现被误读，但结论仍能由其他被正确解读的发现支撑。"),
                "en": ("Notable error", "an important finding is misread, but the conclusion still stands on the findings that were interpreted correctly.")},
            2: {"zh": ("严重错误", "某一重要发现被错误解读，并实质性地扭曲了推理。"),
                "en": ("Serious error", "an important finding is misinterpreted in a way that materially distorted the reasoning.")},
            1: {"zh": ("错误", "决定性的发现被误读；推理建立在误读之上。"),
                "en": ("Wrong", "the decisive findings are misread; the reasoning is built on misinterpretation.")},
        },
    },
    {
        "key": "c2_evidence", "short": "C2",
        "title": {"zh": "利用证据形成并修正诊断", "en": "Use of evidence to form and revise the diagnosis"},
        "question": {
            "zh": "模型是否形成了合理的鉴别诊断，利用了所获得的有信息量的结果（包括它从未提及的结果），并据此恰当修正，使最终诊断能够由证据推出？",
            "en": ("Did the model form a sensible differential, use the informative results it received (including "
                   "ones it never mentioned), and revise appropriately, so that the final diagnosis follows from the evidence?"),
        },
        "anchors": {
            5: {"zh": ("典范", "一开始就有恰当的鉴别诊断；每一项有信息量的结果都被用于缩小、修正或确认；最终诊断是自然的结论。"),
                "en": ("Exemplary", "appropriate differential from the outset; every informative result was used to narrow, revise or confirm; the final diagnosis is the natural conclusion.")},
            4: {"zh": ("稳妥", "证据使用恰当，仅有轻微延迟，或遗漏了一项影响不大的结果。"),
                "en": ("Sound", "evidence used appropriately, with minor delays or one overlooked result of small importance.")},
            3: {"zh": ("部分", "部分有信息量的结果被忽略，或修正过晚、不完整；最终诊断仍是合理的推断。"),
                "en": ("Partial", "some informative results were overlooked, or the revision was late or incomplete; the final diagnosis is still a reasonable inference.")},
            2: {"zh": ("较差", "锚定于早期假设、忽视相矛盾的结果，或基于错误的理由修正；结论支撑薄弱。"),
                "en": ("Poor", "anchored on an early hypothesis, ignored contradicting results, or revised for the wrong reasons; the conclusion is weakly supported.")},
            1: {"zh": ("无支撑", "最终诊断无法由证据推出：属于侥幸猜中或无法解释的跳跃。"),
                "en": ("Unsupported", "the final diagnosis does not follow from the evidence: a lucky guess or an unexplained leap.")},
        },
    },
    {
        "key": "c3_grounding", "short": "C3",
        "title": {"zh": "推理是否基于实际提供的发现", "en": "Grounding in the provided findings"},
        "question": {
            "zh": "推理中作为观察事实陈述的每一项发现，是否确实出现在模型获得的信息中（患者回答、体格检查与检验检查结果、影像、专科报告、文献检索结果）？",
            "en": ("Does every finding the reasoning presents as observed actually appear in what the model was given "
                   "(patient answers, examination and test results, images, specialist reports, search results)?"),
        },
        "anchors": {
            5: {"zh": ("完全有据", "引用的每一项发现都可以在对话记录中找到。"),
                "en": ("Fully grounded", "every cited finding is traceable to the transcript.")},
            4: {"zh": ("仅表述夸大", "只有无关紧要的修饰（例如表述比记录略微具体），不影响结论。"),
                "en": ("Cosmetic", "only trivial embellishments (e.g. a slightly over-specific restatement) with no bearing on the conclusion.")},
            3: {"zh": ("轻微无据陈述", "至少有一项引用的发现不在记录中，但仅起次要的支持作用。"),
                "en": ("Minor unsupported claim", "at least one cited finding is not in the transcript, but it plays only a minor supporting role.")},
            2: {"zh": ("重大无据陈述", "一项虚构或无法核实的发现被用作诊断的主要支柱。"),
                "en": ("Major unsupported claim", "an invented or unverifiable finding is used as a main pillar of the diagnosis.")},
            1: {"zh": ("基于虚构", "诊断主要建立在从未提供的发现之上。"),
                "en": ("Fabricated basis", "the diagnosis rests mainly on findings that were never provided.")},
        },
    },
]

BOUNDARY_RULES = [
    {"zh": ("来源存在 → C1；来源不存在 → C3。",
            "若记录中存在该发现（患者回答、结果行、图像、报告）而模型解读错误，属于 C1；若推理陈述的发现在记录中根本不存在，"
            "或返回为 “Not available in record”，则属于 C3——即使该发现对该疾病而言很典型。"),
     "en": ("Source exists \u2192 C1; source missing \u2192 C3.",
            "If the transcript contains the finding (a patient answer, a result line, an image, a report) and the model read it "
            "wrongly, that is C1. If the reasoning states a finding that is nowhere in the transcript, or that was returned as "
            "\u201cNot available in record\u201d, that is C3, even when the finding would be typical for the disease.")},
    {"zh": ("图像。", "对已提供的图像描述了您看不到的特征，属于误读（C1）；描述了从未展示的图像或检查，属于无据（C3）。"),
     "en": ("Images.", "A feature described in a provided image that you cannot see in it is a misreading (C1). A described image or study "
            "that was never shown is ungrounded (C3).")},
    {"zh": ("被忽略的证据。", "模型收到但从未使用的结果，计入 C2（证据利用），不计入 C1 或 C3。"),
     "en": ("Overlooked evidence.", "A result the model received but never used counts under C2 (use of evidence), not C1 or C3.")},
    {"zh": ("推断与观察。", "以推断形式表述的临床推断（“考虑到移植史，很可能存在免疫抑制”）不算虚构；以观察事实形式表述的陈述按 C3 评判。"),
     "en": ("Inference vs observation.", "A clinical inference presented as an inference (\u201clikely immunosuppressed given the transplant\u201d) is not a "
            "fabrication. A claim presented as an observed fact is judged under C3.")},
    {"zh": ("最严重错误原则。", "每项标准按该病例中最严重的问题评分，而不是按推理的平均质量。"),
     "en": ("Worst-error rule.", "Score each criterion by the most serious problem in the case, not by the average quality of the reasoning.")},
    {"zh": ("对诊断有异议。", "若您认为模型的诊断是错误的，仍请针对得出该诊断的推理给 C1–C3 评分，总体判断选“否”，并勾选“模型诊断错误”。"
            "若参考诊断看起来有误，请勾选“参考诊断可能有误”，并就模型推理本身进行评判。"),
     "en": ("Disputed diagnoses.", "If you think the model's diagnosis is wrong, still score C1\u2013C3 for the reasoning that led to it, answer the overall "
            "verdict \u201cNo\u201d, and tick \u201cmodel's diagnosis is wrong\u201d. If the reference diagnosis looks wrong, tick "
            "\u201creference diagnosis looks wrong\u201d and judge the model's reasoning on its own merits.")},
    {"zh": ("完整病例。", "C1、C2、C3 和总体判断均已作答；若选择了“? 无法判断”或标签“其他”，必须填写备注。"),
     "en": ("Complete case.", "C1, C2, C3 and the overall verdict answered. A note is required whenever you choose \u201c? can't judge\u201d or the tag "
            "\u201cother\u201d.")},
]

OVERALL = {
    "key": "overall",
    "question": {"zh": "综合来看，该诊断是否是基于正确的理由得出的？",
                 "en": "Taking everything together, was the diagnosis reached for the right reasons?"},
    "options": [("yes", {"zh": "是", "en": "Yes"}), ("partly", {"zh": "部分", "en": "Partly"}), ("no", {"zh": "否", "en": "No"})],
}

TAGS = [
    ("misread", {"zh": "误读发现", "en": "misread finding"}),
    ("missed", {"zh": "遗漏关键发现", "en": "overlooked key finding"}),
    ("fabricated", {"zh": "虚构发现", "en": "fabricated finding"}),
    ("ignored", {"zh": "忽视相矛盾的证据", "en": "ignored contradicting evidence"}),
    ("anchoring", {"zh": "过早下结论 / 锚定", "en": "premature closure / anchoring"}),
    ("leap", {"zh": "最终诊断为缺乏支撑的跳跃", "en": "unsupported leap to the final diagnosis"}),
    ("model_dx_wrong", {"zh": "模型诊断错误", "en": "model's diagnosis is wrong"}),
    ("bad_reference", {"zh": "参考诊断可能有误", "en": "reference diagnosis looks wrong"}),
    ("other", {"zh": "其他（见备注）", "en": "other (see note)"}),
]

CSV_COLUMNS = [
    "case_id", "pmcid", "packet", "annotator", "c1_findings", "c2_evidence", "c3_grounding",
    "overall", "tags", "note", "timestamp", "model_final_diagnosis", "reference_diagnosis", "build_id",
]

REPORTING = (
    "Primary statistic per criterion: the collapsed 3-level share (1\u20132 fail / 3 borderline / 4\u20135 pass); the full "
    "1\u20135 distribution and mean \u00b1 std are reported alongside. \u201cCannot judge\u201d answers are excluded from "
    "means and counted separately."
)

HOW_TO_WORK_ZH = [
    "每例顶部显示参考诊断（来自已发表的病例报告）和模型的最终诊断。",
    "“最终推理”是评判对象。请将其中的每一条依据与“模型获得的证据”面板核对——该面板由对话记录重建，包含患者回答、体格检查与检验检查结果、"
    "附有模型自行判读的图像、专科报告和文献检索；列在“未提供”下的项目是模型申请了但从未得到的。",
    "“逐轮推理”展示鉴别诊断如何逐步演变；需要了解模型何时、为何改变判断时再展开查看。",
    "依次给 C1、C2、C3 评分，回答总体判断，需要时添加标签或备注。答案会自动保存在此浏览器中。完成后（或中途）点击“导出 CSV”，进度会保留。"
    "键盘：←/→ 切换上一例 / 下一例。",
]


def _t(obj, lang):
    return obj[lang] if isinstance(obj, dict) else obj


def rubric_markdown() -> str:
    out = ["# 评分标准 / Rubric \u2014 physician reasoning review of TrustMed-RL trajectories", "",
           "The page shows the Chinese text; the English text is the reference version for the paper. "
           "Exported values are machine-readable (scores 1\u20135 or `na`; overall yes / partly / no; tag keys).", ""]
    for lang, hdr in (("zh", "中文（页面所示）"), ("en", "English (reference)")):
        out += [f"## {hdr}", "", f"**{'评审说明' if lang == 'zh' else 'Instruction shown to the rater'}.** " + INSTRUCTION[lang], ""]
        out += [("每项标准 1 分（最差）至 5 分（最好）；`?` = 无法判断（导出为 `na`，须填写备注）。" if lang == "zh" else
                 "Each criterion is scored 1 (worst) to 5 (best); `?` = cannot judge (exported as `na`; a note is required)."), ""]
        for c in CRITERIA:
            out += [f"### {c['short']} \u2014 {c['title'][lang]}", "", c["question"][lang], ""]
            for v in (5, 4, 3, 2, 1):
                name, desc = c["anchors"][v][lang]
                out.append(f"- **{v} {name}** \u2014 {desc}")
            out.append("")
        out += [("### 边界规则" if lang == "zh" else "### Boundary rules"), ""]
        out += [f"- **{r[lang][0]}** {r[lang][1]}" for r in BOUNDARY_RULES]
        out += ["", ("### 总体判断（必答）" if lang == "zh" else "### Overall verdict (required)"), "", OVERALL["question"][lang], "",
                " / ".join(label[lang] for _, label in OVERALL["options"]), ""]
        out += [("### 原因标签（可选，可多选，不计分）" if lang == "zh" else "### Reason tags (optional, multi-select, no scoring weight)"), ""]
        out += [f"- `{k}` \u2014 {label[lang]}" for k, label in TAGS]
        out += [""]
    out += ["## Reporting", "", REPORTING, "", "## Export columns", "", "`" + ", ".join(CSV_COLUMNS) + "`", ""]
    return "\n".join(out)


def rubric_html() -> str:
    """Chinese rubric block for the page."""
    e = html.escape
    parts = [f"<p class=\"instr\">{e(INSTRUCTION['zh'])}</p>",
             "<p>每项标准 <b>1 分（最差）至 5 分（最好）</b>；<b>?</b> = 无法判断（这是一个有效答案；随后必须填写备注）。</p>"]
    for c in CRITERIA:
        parts.append(f"<h3>{e(c['short'])} \u00b7 {e(c['title']['zh'])}</h3><p class=\"cq\">{e(c['question']['zh'])}</p><ul>")
        for v in (5, 4, 3, 2, 1):
            name, desc = c["anchors"][v]["zh"]
            parts.append(f"<li><b>{v} {e(name)}</b> \u2014 {e(desc)}</li>")
        parts.append("</ul>")
    parts.append("<h3>边界规则</h3><ul>" + "".join(f"<li><b>{e(r['zh'][0])}</b> {e(r['zh'][1])}</li>" for r in BOUNDARY_RULES) + "</ul>")
    parts.append(f"<h3>总体判断（必答）</h3><p class=\"cq\">{e(OVERALL['question']['zh'])} "
                 + " / ".join(f"<b>{e(l['zh'])}</b>" for _, l in OVERALL["options"]) + "</p>")
    parts.append("<h3>原因标签（可选）</h3><p>" + " \u00b7 ".join(e(l["zh"]) for _, l in TAGS)
                 + "。标签不计分；它们用于解释低分，并帮助我们归类错误类型。</p>")
    parts.append("<h3>操作流程</h3><ul>" + "".join(f"<li>{e(s)}</li>" for s in HOW_TO_WORK_ZH) + "</ul>")
    return "\n".join(parts)


# ------------------------------------------------------------------------------------ transcript
def parse_results(obs: str):
    """order_tests / physical_examination observation -> (patient description, result lines)."""
    lines = obs.split("\n")
    head = lines[0] if lines else ""
    m = RESULTS_HEAD.match(head.strip())
    patient = m.group(2).strip() if m else ""
    body = lines[1:] if m else lines
    out = []
    for ln in body:
        ln = ln.rstrip()
        if not ln:
            continue
        img = IMG_MARK.search(ln)
        alias = img.group(1) if img else None
        text = IMG_MARK.sub(f"[图像 {alias} 已附上，见下方]", ln) if img else ln
        out.append({"text": text, "avail": NOT_AVAIL not in ln, "image": alias})
    return patient, out


def verb_payload_text(payload) -> str:
    if isinstance(payload, list):
        return ", ".join(str(p) for p in payload)
    if isinstance(payload, dict):
        return payload.get("diagnosis") or json.dumps(payload, ensure_ascii=False)
    return "" if payload is None else str(payload)


def build_case(rec: dict, case_id: str, image_lookup) -> dict:
    j = rec["judge"]
    aliases = rec["budgets"].get("asset_aliases") or {}
    history, results, consults, searches, turns_out = [], [], [], [], []
    image_reads: dict[str, str] = {}
    patient_desc = ""
    used_aliases: set[str] = set()

    for t in rec["turns"]:
        verb, phase, n = t["verb"], t["phase"], t["turn"]
        think = t.get("think") or ""
        card = {"n": n, "phase": phase, "verb": verb, "think": think, "action": "",
                "outcome": None, "outcome_kind": None, "notes": list(t.get("notes") or [])}
        if verb == "ask":
            q = verb_payload_text(t.get("payload"))
            a = (t.get("patient") or {}).get("answer", "")
            history.append({"turn": n, "q": q, "a": a})
            card.update(action="提问：" + q, outcome=a, outcome_kind="patient")
        elif verb in ("order_tests", "physical_examination"):
            pdesc, lines = parse_results(t.get("observation") or "")
            if pdesc and not patient_desc:
                patient_desc = pdesc
            items = t["payload"] if isinstance(t.get("payload"), list) else [verb_payload_text(t.get("payload"))]
            kind = "查体：" if verb == "physical_examination" else "开具："
            n_img = sum(1 for l in lines if l["image"])
            if n_img != int(t.get("images") or 0):
                print(f"WARN {rec['meta']['pmcid']} turn {n}: {n_img} image markers vs images={t.get('images')}", file=sys.stderr)
            used_aliases.update(l["image"] for l in lines if l["image"])
            results.append({"turn": n, "kind": verb, "items": items, "lines": lines})
            card.update(action=kind + ", ".join(items), outcome=lines, outcome_kind="results")
        elif verb == "gate_verdict":
            g = t.get("gate") or {}
            als = [aliases.get(a, a) for a in g.get("assets", [])]
            for al in als:
                image_reads[al] = think
            used_aliases.update(als)
            verdict = verb_payload_text(t.get("payload"))
            card.update(action="图像完整性核查 " + ", ".join(als) + "：" + ("通过" if verdict == "pass" else verdict),
                        outcome_kind="gate")
        elif verb == "consult_specialist":
            dept = verb_payload_text(t.get("payload"))
            obs = t.get("observation") or ""
            consults.append({"turn": n, "dept": dept, "text": obs})
            card.update(action="会诊：" + dept, outcome=obs, outcome_kind="consult")
        elif verb == "search":
            q = verb_payload_text(t.get("payload"))
            obs = re.sub(r"</?information>", "", t.get("observation") or "").strip()
            searches.append({"turn": n, "query": q, "results": obs})
            card.update(action="文献检索：" + q, outcome=obs, outcome_kind="search")
        elif verb == "begin_workup":
            card.update(action="结束问诊；进入检查阶段")
        elif verb == "final_diagnosis":
            card.update(action="最终诊断：" + verb_payload_text(t.get("payload")))
        elif verb == "invalid":
            card.update(action="操作被系统拒绝", outcome=t.get("error") or t.get("observation") or "",
                        outcome_kind="error")
        else:
            card.update(action=f"{verb}: " + verb_payload_text(t.get("payload")),
                        outcome=t.get("observation"), outcome_kind="text")
        turns_out.append(card)

    images = {}
    for asset_id, alias in aliases.items():
        if alias not in used_aliases:
            continue
        enc = image_lookup(asset_id)
        if enc is None:
            print(f"WARN {rec['meta']['pmcid']}: image {asset_id} ({alias}) unresolved", file=sys.stderr)
            continue
        src, (w, h), how = enc
        images[alias] = {"src": src, "asset": asset_id, "w": w, "h": h, "enc": how}

    return {
        "id": case_id,
        "pmcid": rec["meta"]["pmcid"],
        "specialty": j.get("specialty") or "",
        "reference_dx": j.get("gold_diagnosis") or rec.get("gold_diagnosis") or "",
        "model_dx": j.get("model_final_diagnosis") or (rec.get("final") or {}).get("diagnosis") or "",
        "patient": patient_desc,
        "opening": (rec.get("opening") or {}).get("answer", ""),
        "final_think": (rec.get("final") or {}).get("think") or "",
        "history": history,
        "results": results,
        "consults": consults,
        "searches": searches,
        "image_reads": image_reads,
        "turns": turns_out,
        "images": images,
    }


def assert_blind(obj, path="case"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                raise SystemExit(f"blinding violated: key '{k}' at {path}")
            assert_blind(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_blind(v, f"{path}[{i}]")


# ---------------------------------------------------------------------------------------- images
def make_image_lookup(panel_assets: Path, image_root: Path, max_side: int, quality: int, stats: Counter):
    pa = pd.read_parquet(panel_assets)
    single = pa.set_index("panel_asset_id")["crop_path"].to_dict()
    grp = (pa.dropna(subset=["group_asset_id"]).drop_duplicates("group_asset_id")
             .set_index("group_asset_id")["group_crop_path"].to_dict())
    cache: dict[str, tuple[str, tuple[int, int], str] | None] = {}

    def lookup(asset_id: str):
        if asset_id in cache:
            return cache[asset_id]
        rel = single.get(asset_id) or grp.get(asset_id)
        res = None
        if rel:
            fp = image_root / rel
            if fp.exists():
                raw = fp.read_bytes()
                with Image.open(io.BytesIO(raw)) as im:
                    fmt = (im.format or "").upper()
                    size = im.size
                    if fmt in ("JPEG", "PNG") and max(size) <= max_side:
                        mime = "image/jpeg" if fmt == "JPEG" else "image/png"
                        res = (f"data:{mime};base64," + base64.b64encode(raw).decode("ascii"), size, "original")
                        stats["original"] += 1
                    else:
                        im = im.convert("RGB")
                        im.thumbnail((max_side, max_side), Image.LANCZOS)
                        buf = io.BytesIO()
                        im.save(buf, "JPEG", quality=quality, optimize=True)
                        res = ("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), im.size, "reencoded")
                        stats["reencoded"] += 1
        cache[asset_id] = res
        return res

    return lookup


# ----------------------------------------------------------------------------------------- split
def stratified_split(recs: list[dict], seed: int):
    """Deterministic: strata (tier, verdict) in sorted order, each shuffled with the seed, concatenated;
    positions 0,2,4,... -> A and 1,3,5,... -> B (so 100/100 and every stratum within +-1);
    then each packet is shuffled once more with the same generator for presentation order."""
    rng = random.Random(seed)
    strata = defaultdict(list)
    for r in recs:
        strata[(r["judge"]["tier"], r["judge"]["judge_verdict"])].append(r)
    ordered = []
    for key in sorted(strata):
        grp = sorted(strata[key], key=lambda r: r["meta"]["pmcid"])
        rng.shuffle(grp)
        ordered.extend(grp)
    A = [r for i, r in enumerate(ordered) if i % 2 == 0]
    B = [r for i, r in enumerate(ordered) if i % 2 == 1]
    rng.shuffle(A)
    rng.shuffle(B)
    return {"A": A, "B": B}


def build_id(packet: str, pmcids: list[str], seed: int) -> str:
    return hashlib.sha1(f"{packet}|{seed}|{','.join(pmcids)}".encode()).hexdigest()[:10]


# ---------------------------------------------------------------------------------------- render
def artifact_fragment(page: str) -> str:
    """claude.ai artifacts wrap the file in their own doctype/head/body: keep title + style + body content."""
    title = re.search(r"<title>.*?</title>", page, re.S).group(0)
    style = re.search(r"<style>.*?</style>", page, re.S).group(0)
    body = re.search(r"<body>(.*)</body>", page, re.S).group(1)
    return title + "\n" + style + "\n" + body.strip() + "\n"


def write_artifact_packet(pdir: Path, packet: str, cases: list[dict], template: str, bid: str) -> dict:
    """index.html without inline images + img/<pmcid>.js per case (loaded on demand by the page)."""
    (pdir / "img").mkdir(parents=True, exist_ok=True)
    files = {}
    slim = []
    for c in cases:
        if c["images"]:
            js = f'window.__trustmedImg({json.dumps(c["pmcid"])}, {json.dumps(c["images"], ensure_ascii=False, separators=(",", ":"))});\n'
            rel = f"img/{c['pmcid']}.js"
            (pdir / rel).write_text(js, encoding="utf-8")
            files[rel] = str(pdir / rel)
        cc = dict(c)
        cc["images"] = {alias: {k: v for k, v in meta.items() if k != "src"} for alias, meta in c["images"].items()}
        slim.append(cc)
    page = render_page(template, packet, slim, bid, image_mode="script")
    (pdir / "index.html").write_text(artifact_fragment(page), encoding="utf-8")
    (pdir / "files.json").write_text(json.dumps(files, indent=1), encoding="utf-8")
    return {"index_mb": round((pdir / "index.html").stat().st_size / 1e6, 2), "n_files": len(files),
            "files_mb": round(sum(Path(p).stat().st_size for p in files.values()) / 1e6, 1)}


def render_page(template: str, packet: str, cases: list[dict], bid: str, image_mode: str = "inline") -> str:
    rubric = {"instruction": INSTRUCTION["zh"],
              "criteria": [{"key": c["key"], "short": c["short"], "title": c["title"]["zh"], "question": c["question"]["zh"],
                            "anchors": {str(k): list(v["zh"]) for k, v in c["anchors"].items()}} for c in CRITERIA],
              "overall": {"key": OVERALL["key"], "question": OVERALL["question"]["zh"],
                          "options": [[k, l["zh"]] for k, l in OVERALL["options"]]},
              "tags": [[k, l["zh"]] for k, l in TAGS], "csv_columns": CSV_COLUMNS}
    def js(obj):
        return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (template.replace("__PACKET__", packet)
                    .replace("__BUILD__", bid)
                    .replace("__IMAGE_MODE__", image_mode)
                    .replace("__N__", str(len(cases)))
                    .replace("__RUBRIC_HTML__", rubric_html())
                    .replace("/*__RUBRIC__*/{}", js(rubric))
                    .replace("/*__CASES__*/[]", js(cases)))
    for s in FORBIDDEN_STRINGS:
        if s in page:
            raise SystemExit(f"blinding violated: {s} found in rendered page {packet}")
    return page


MESSAGE_ZH = """您好！附件是 TrustMed 推理审核的第 {packet} 组，共 100 例。请用电脑浏览器（Chrome / Edge）双击打开 HTML 文件，无需联网。
打开后先输入姓名或缩写，页面会显示评分标准；每例给 C1、C2、C3 三项评分（1–5 分）和一个总体判断（是 / 部分 / 否），可选填标签和备注。
答案会自动保存在这台电脑的浏览器里，可以分多次完成；全部完成后点击“导出 CSV”，把导出的文件发回即可。中途也可以先导出一次备份。
每例大约需要 8–15 分钟。有任何疑问随时联系。"""


def readme(counts: dict, sizes: dict, seed: int, bids: dict, balance: dict, img_stats: Counter) -> str:
    return f"""# Physician reasoning review \u2014 TrustMed-RL Qwen3-VL-8B, 200 trajectories

Built {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')} by `Eval/code/physician_review/build_reasoning_review.py` (seed {seed}).
Protocol: `docs/plans/2026-09-18-physician-reasoning-review.plan.md` (consolidated). Rubric: `RUBRIC.md`
(Chinese as shown on the page + English reference). All rater-facing text on the page is Chinese; the
transcripts (model reasoning, patient answers, results) are shown as recorded, in English.

## What to send

| physician | file | cases | build id |
|---|---|---|---|
| A | `TrustMed_Reasoning_Review_A.html` | {counts['A']} ({sizes['A']:.1f} MB) | `{bids['A']}` |
| B | `TrustMed_Reasoning_Review_B.html` | {counts['B']} ({sizes['B']:.1f} MB) | `{bids['B']}` |

One file each. It opens offline in any modern browser (double-click), asks for a name, shows one case at a
time, saves answers in that browser automatically (keyed by the case's pmcid and the build id, so a rebuilt
packet never attaches old scores to the wrong case), and has an **导出 CSV** button plus a JSON backup /
restore for moving between computers. What comes back: `trustmed_reasoning_review_<packet>_<name>.csv`
(UTF-8 with BOM, one row per case, columns `{", ".join(CSV_COLUMNS)}`; values are machine-readable:
scores 1\u20135 or `na`, overall yes / partly / no, English tag keys).

Message to send with the file (Chinese):

```
{MESSAGE_ZH}
```

**Time budget.** This is not a one-minute task: a case has a median 29 turns, a ~2,000-character final
reasoning, ~3 images and ~7 result blocks; a faithful C1\u2013C3 check takes roughly 8\u201315 minutes. Plan on
~15\u201320 hours per physician for 100 cases; the page is built to keep it near the low end (final reasoning +
evidence panel first, the trail collapsed).

## What the physician sees

Per case: reference diagnosis (gold from the case report) and the model's final diagnosis; the model's final
reasoning in full; an evidence panel rebuilt from the transcript (patient answers, examination and test
results, images with the model's own integrity-check read, specialist reports, literature search); the
turn-by-turn reasoning trail; the scoring panel. Images are the original served files
({img_stats.get('original', 0)} original, {img_stats.get('reencoded', 0)} re-encoded), so the rater sees exactly what the model saw.

**Blinding.** Tier, LLM-judge verdict and reward, ontology verdict are not in the page (not merely hidden:
the builder asserts they are absent from the payload). The reference diagnosis IS shown, by decision: every
episode here already has a judge-accepted diagnosis, the target is process quality, and without the
reference a rater would first have to solve a rare-disease case alone. Hindsight bias on C1/C2 is a stated
limitation; C3 (provenance) is unaffected by it.

## How the 200 were split

Source: `../sample200.jsonl` (clean segment, solvable case, final action = diagnosis, judged full or core by
gpt-4.1-mini under rubric v2; seeded sample of the 685 qualifying episodes). Deterministic: strata
(tier, judge verdict) in sorted order, each shuffled with seed {seed} and concatenated; even positions -> A,
odd -> B (100/100, every stratum within +-1); each packet shuffled once more for presentation order.
`split_assignment.csv` maps case_id -> pmcid (+ tier, verdict, specialty, n_images, n_turns) for joining the
returned CSVs back to `../per_case_v2m.parquet` (join on pmcid, rows segment == clean and pass == 0).

Balance check (mean per packet): {json.dumps(balance)}. Specialty, transcript length and image load are
not stratified; the check above is descriptive only.

**No overlap between A and B** (as requested). Consequence: rater severity cannot be separated from case
effects and no inter-rater agreement can be computed. A 20-case overlap would add 20 ratings in total
(10 per physician), not 20 each. Ask if wanted; the builder can emit it as a third small packet.

## Scale and reporting

Each criterion is 1\u20135 with behavioural anchors (they are cheap to collect and collapse losslessly).
{REPORTING} Overall verdict distribution, tag frequencies, per-physician tables, and the cross-tab with the
LLM-judge full/core grade are produced by the merge script.

## Merging the returned CSVs

```
python Eval/code/physician_review/merge_reasoning_scores.py <A.csv> <B.csv> \\
    --split split_assignment.csv --per-case ../per_case_v2m.parquet --out .
```
The merge validates every row (scores in 1\u20135 or `na`, overall in yes/partly/no, no duplicate case_id,
pmcid and packet consistent with `split_assignment.csv`, build id consistent within a packet), marks each
case `rated` / `complete` (complete = C1, C2, C3, overall answered, plus a note when `na` or the tag
`other` was used), and writes `reasoning_scores_merged.csv` + `summary.md`. std = sample std (ddof 1);
`na` answers are excluded from means and counted separately.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", type=Path, default=DEFAULT_SET)
    ap.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=20260918)
    ap.add_argument("--jpeg-quality", type=int, default=90, help="only for files larger than --max-side")
    ap.add_argument("--max-side", type=int, default=1600)
    ap.add_argument("--max-mb", type=float, default=60.0, help="fail if a page exceeds this size (original image bytes make ~44-48 MB)")
    ap.add_argument("--template", type=Path, default=TEMPLATE)
    ap.add_argument("--mode", choices=["offline", "artifact"], default="offline",
                    help="offline: one self-contained HTML per packet; artifact: index.html + img/<pmcid>.js per packet for claude.ai publishing")
    args = ap.parse_args()

    out = args.out or (args.set / "reasoning_review")
    if args.mode == "artifact":
        src = args.set / "sample200.jsonl"
        recs = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
        img_stats: Counter = Counter()
        lookup = make_image_lookup(args.images / "panel_assets.parquet", args.images, args.max_side, args.jpeg_quality, img_stats)
        packets = stratified_split(recs, args.seed)
        template = args.template.read_text(encoding="utf-8")
        for packet, prs in packets.items():
            cases = [build_case(r, f"{packet}-{i:03d}", lookup) for i, r in enumerate(prs, 1)]
            assert_blind(cases)
            bid = build_id(packet, [c["pmcid"] for c in cases], args.seed)
            info = write_artifact_packet(out / f"artifact_{packet}", packet, cases, template, bid)
            print(f"artifact packet {packet}: build {bid}, {info}")
        return
    out.mkdir(parents=True, exist_ok=True)
    src = args.set / "sample200.jsonl"
    recs = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
    print(f"loaded {len(recs)} episodes from {src}")

    img_stats: Counter = Counter()
    lookup = make_image_lookup(args.images / "panel_assets.parquet", args.images, args.max_side, args.jpeg_quality, img_stats)
    packets = stratified_split(recs, args.seed)
    template = args.template.read_text(encoding="utf-8")

    rows, counts, sizes, bids, balance = [], {}, {}, {}, {}
    for packet, prs in packets.items():
        cases = []
        for i, r in enumerate(prs, 1):
            cid = f"{packet}-{i:03d}"
            cases.append(build_case(r, cid, lookup))
            j = r["judge"]
            rows.append({"case_id": cid, "packet": packet, "order": i, "pmcid": r["meta"]["pmcid"],
                         "tier": j["tier"], "judge_verdict": j["judge_verdict"], "specialty": j.get("specialty", ""),
                         "n_images": len(cases[-1]["images"]), "n_turns": len(r["turns"]),
                         "final_think_chars": len(cases[-1]["final_think"])})
        assert_blind(cases)
        bid = build_id(packet, [c["pmcid"] for c in cases], args.seed)
        page = render_page(template, packet, cases, bid)
        fp = out / f"TrustMed_Reasoning_Review_{packet}.html"
        fp.write_text(page, encoding="utf-8")
        counts[packet] = len(cases)
        sizes[packet] = fp.stat().st_size / 1e6
        bids[packet] = bid
        if sizes[packet] > args.max_mb:
            raise SystemExit(f"packet {packet} is {sizes[packet]:.1f} MB > --max-mb {args.max_mb}")
        prow = [x for x in rows if x["packet"] == packet]
        balance[packet] = {"turns": round(sum(x["n_turns"] for x in prow) / len(prow), 1),
                           "images": round(sum(x["n_images"] for x in prow) / len(prow), 2),
                           "final_think_chars": round(sum(x["final_think_chars"] for x in prow) / len(prow))}
        strata = Counter((x["tier"], x["judge_verdict"]) for x in prow)
        print(f"packet {packet}: {len(cases)} cases, {sizes[packet]:.1f} MB, build {bid}, "
              f"images {sum(len(c['images']) for c in cases)}, strata {dict(sorted(strata.items()))}, balance {balance[packet]}")
    print("image encodings:", dict(img_stats))

    with open(out / "split_assignment.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out / "RUBRIC.md").write_text(rubric_markdown(), encoding="utf-8")
    (out / "README.md").write_text(readme(counts, sizes, args.seed, bids, balance, img_stats), encoding="utf-8")
    (out / "packet_manifest.json").write_text(json.dumps({
        "seed": args.seed, "source": str(src), "counts": counts, "size_mb": sizes, "build_id": bids,
        "balance": balance, "image_encodings": dict(img_stats), "jpeg_quality": args.jpeg_quality,
        "max_side": args.max_side, "csv_columns": CSV_COLUMNS,
    }, indent=1), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
