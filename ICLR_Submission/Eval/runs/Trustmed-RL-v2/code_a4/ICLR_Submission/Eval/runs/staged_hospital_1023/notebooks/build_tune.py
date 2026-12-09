"""build_tune.py — writes tune_prompts.ipynb (the short notebook) and order_wording.py beside this file.

    .venv/Scripts/python.exe build_tune.py [--out NAME.ipynb] [--force]

The short notebook holds the two prompts of an order, each ONE cell whose text is the whole message the doctor model
is sent, and the cells that run the model on them from the first workup turn:

    CATEGORY_PROMPT      the workup prompt; the 82 categories of the order list are its tools, one line each
    TEST_CHOICE_PROMPT   the prompt for the tests of one category

CATEGORY_PROMPT is put together here from the wording of build_notebook.py (the order line, TOOLS, the rules) and
the texts of the code under Eval/code, and checked: filled in, it is byte for byte the prompt those pieces give.
order_wording.py is the small print of an order (the note the turn's conversation keeps, what a refused answer is
told, one reworded line), which stepper.use_prompts() reads. After the notebook exists it is the place to edit.
"""
from __future__ import annotations

import argparse
import sys

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

import build_notebook as B

st, HERE = B.st, B.HERE
S = st.S
MC, MT = "\x01max_categories\x01", "\x01max_tests\x01"       # stand-ins for the two limits: str.format leaves them alone
PER_TURN = ("history_facts", "workup_log", "used_line", "awaiting_line", "remaining_workup_turns")

# the tests of one category: the category and the reasoning of the answer that named it, the options, how many to
# choose, the answer. It is sent only after that answer, as a conversation of its own: the doctor reads this text alone
TEST_CELL = r'''TEST_CHOICE_PROMPT = """You are an expert doctor in the diagnostic workup phase of a clinical consultation.

In your previous turn you selected the test category {{ category }}. Your reasoning in that turn:
<previous_reasoning>
{{ reasoning }}
</previous_reasoning>
{% if typed %}

With this category you wrote: {{ typed|join(", ") }}. The list below may name it differently: find the listed test that means the same and select it by its listed name. If the list holds no such test, leave it out.
{% endif %}

Now select the tests to perform from the list of {{ category }}:
{% for test in tests %}
  - {{ test.name }}{{ " (" ~ test.mark ~ ")" if test.mark else "" }}
{% endfor %}

Select only the tests of this list that your reasoning calls for — at most {{ max_tests }} (a ceiling, not a target). Write each test name exactly as listed.
Only tests of this list can be selected in this step. A test your reasoning names that is not on this list belongs to another category: leave it out here.
{% if others %}
The tests of {{ others|join(", ") }} are selected in a separate step.
{% endif %}
{% if marks %}
A note in brackets saying that a test is already used, or holds a later result, is not part of its name. A test marked already used returns nothing more: do not select it. A test marked with a later result can be selected again for its next result.
{% endif %}

Reason briefly within <reasoning> </reasoning> tags, then give your selection within <action> </action> tags:
<reasoning>[which tests of this list you select and why]</reasoning>
<action>[test name], [test name]</action>
If no test of this list serves your reasoning, the action is: <action>none</action>"""'''

WORDING_HEAD = '''"""order_wording.py — the small print of an order, read by stepper.use_prompts().

    TEST_CHOICE_RECAP    the note the turn's conversation keeps in place of the test lists (a Jinja text)
    rejection_message    what a refused answer is told
    REWRITES             wording that sits inside the code's loop and has no text of its own

Written by build_tune.py from the cells of build_notebook.py. Edit it here: it is read at every use_prompts().
"""
'''


# a refused test choice is told the answer shape of TEST_CELL (test names alone), not the one of the long prompt
NAMES_ONLY = (
    ('"Write the tests after the category — order_tests: {category}: test, test."',
     '"Write the test names in the action, exactly as the list shows them."'),
    ('CHOICE_TAIL = ("Answer again with your <reasoning> and one <action>: order_tests: {category}: [test from the list] — or, "\n'
     '               "to order nothing from this category, order_tests: {category}: none.")',
     'CHOICE_TAIL = ("Answer again with your <reasoning> and one action: <action>[test name], [test name]</action> — or, "\n'
     '               "to order nothing from this category, <action>none</action>.")'),
)


def reject_cell() -> str:
    text = B.REJECT_CELL
    for old, new in NAMES_ONLY:
        assert text.count(old) == 1, f"build_notebook.REJECT_CELL no longer holds: {old}"
        text = text.replace(old, new)
    return text


def pieces() -> dict:
    """The wording of an order as build_notebook.py holds it, piece by piece."""
    return {"ORDER_TESTS_LINE": B.ORDER_TESTS_LINE, "RESULT_RULE": B.RESULT_RULE,
            "AUX_TESTS_RULES": B.AUX_TESTS_RULES, "TOOLS": B.TOOLS_TEXT}


def category_prompt() -> str:
    """The workup prompt those pieces give, as ONE text (Jinja). Needs st.setup()."""
    held = {k: v.replace("{max_categories}", MC).replace("{max_tests}", MT) for k, v in pieces().items()}
    st.apply(held, quiet=True)
    cfg = st._ST["cfg"]
    full, brief, menu = S.workup_rules(cfg, 0), S.workup_rules(cfg, 1), S.workup_menu(cfg, 0, wk_used=0)
    # what one text takes as fixed for this setup: the menu is the same at every turn, the last one included; no
    # search action; nothing written between the workup log and the closing instruction
    assert menu == S.workup_menu(cfg, 0, wk_used=5) == S.workup_menu(cfg, 0, wk_used=5, must_end=True), "the menu moves"
    assert not cfg.search_url and S.integrity_module(cfg, 2) == "", "a search line or an integrity module is on"
    for name, text in (("the rules", full + brief), ("the menu", menu), ("WORKUP_TEMPLATE", S.WORKUP_TEMPLATE_V3)):
        assert not any(mark in text for mark in ("{{", "{%", "{#")), f"{name} holds template syntax of its own"
    rules = "{% if first_workup_turn %}\n" + full + "\n{% else %}\n" + brief + "\n{% endif %}"
    text = S.WORKUP_TEMPLATE_V3.format(rules_module=rules, action_menu=menu, integrity_module="",
                                       **{name: "{{ " + name + " }}" for name in PER_TURN})
    return text.replace(MC, "{{ max_categories }}").replace(MT, "{{ max_tests }}")


def build(out) -> None:
    st.setup(B.CASE, order_level="hospital", max_categories=B.MAX_CATEGORIES, max_tests=B.MAX_TESTS, quiet=True)
    cat = st.catalog()
    n_tests = sum(len([t for t in cat.tests(p) if t != "Other test in this category"]) for p in cat.pairs)
    category = category_prompt()
    (HERE / "order_wording.py").write_text(
        WORDING_HEAD + "\n\n".join((B.RECAP_CELL, reject_cell(), B.REWRITES_CELL)) + "\n", encoding="utf-8", newline="\n")
    cells = []
    md, code = (lambda s: cells.append(new_markdown_cell(s))), (lambda s: cells.append(new_code_cell(s)))

    md(f"""# 调 prompt：category prompt → test prompt

医生模型 GiGPO no-cov 8B · 病例 {B.CASE} · hospital 级 order 列表：{len(cat.pairs)} 个 category（= {len(cat.pairs)} 个 tool），{n_tests:,} 个 test。

一次 order 两步，各一个 prompt，各一个 cell。**cell 里的文字就是模型收到的整条消息**，没有拼接：

1. **`CATEGORY_PROMPT`** — workup 每一轮发给模型的整条消息。{len(cat.pairs)} 个 tool 每个一行（名字 — 一句话说明），模型按名字选，一次最多 {B.MAX_CATEGORIES} 个。
2. **`TEST_CHOICE_PROMPT`** — 模型选了哪个 tool，就单独收到一条这个 tool 的消息，从它的 test 列表里选，最多 {B.MAX_TESTS} 个。选了两个 tool 就同时问两条。

用法：第 1、2 节是这两个 prompt 的原文；第 3 节一轮一轮跑模型，每一轮都打印模型的回答和环境对它的反应。改 prompt = 改 cell 里的文字，运行该 cell，再到 3.4 重试同一轮。

prompt 文字里只有三种不是原样发送的东西：

- `{{{{ 名字 }}}}`：每一轮由环境填入（病史、已做的检查和结果……）。
- `{{% if 条件 %}}` … `{{% else %}}` … `{{% endif %}}`：条件成立发前一段，否则发后一段。这三个标记各占一行，本身不发送。
- `{{% for test in tests %}}` … `{{% endfor %}}`：每个 test 重复一行。""")

    code(f"""import sys
from pathlib import Path
HERE = Path(r"{HERE}")
sys.path.insert(0, str(HERE if (HERE / "stepper.py").is_file() else Path.cwd()))
import stepper as st
if getattr(st, "stale", lambda: ["stepper.py"])():       # kernel 里还是旧的 stepper.py
    raise RuntimeError("stepper.py changed on disk after this kernel loaded it: restart the kernel, then run the cells from the top")

MAX_CATEGORIES, MAX_TESTS = {B.MAX_CATEGORIES}, {B.MAX_TESTS}      # 一次 order 最多几个 category；每个 category 最多几个 test
st.setup("{B.CASE}", order_level="hospital", max_categories=MAX_CATEGORIES, max_tests=MAX_TESTS);""")

    md(f"""## 1 · `CATEGORY_PROMPT` — 模型选 tool

整条 workup 消息。`first_workup_turn`：workup 第一轮发完整规则（`{{% if %}}` 到 `{{% else %}}` 之间），之后每轮只发一句短规则（`{{% else %}}` 到 `{{% endif %}}` 之间）。

tool 那 {len(cat.pairs)} 行：破折号前面的名字是环境认的名字，不要改；破折号后面那句话随便改。第 3 节会检查每个 category 正好一行。""")
    cells.append(B.prompt_cell(B.lit("CATEGORY_PROMPT", category)))
    assert cells[-1].source.startswith('CATEGORY_PROMPT = """'), "the category prompt is not written as plain text"

    md("""## 2 · `TEST_CHOICE_PROMPT` — 某一个 tool 的 test

模型选了 category 之后才收到的整条消息：每个 category 一条，各是一个新对话 —— 模型在里面看不到 category prompt，只看到这个 cell 的文字。先是它上一步选的 category 和当时写的 reasoning，再是这个 category 的 test 列表，再是怎么回答。回答里只写 test 名即可（`<action>Complete blood count with differential, Hemoglobin</action>`），也接受 `order_tests: 类别: test, test`。

可填入的名字：`history_facts`、`workup_log`、`used_line`、`category`、`tests`（每个有 `.name` 和 `.mark`）、`max_tests`、`max_categories`、`named`（这次点的所有 category）、`reasoning`（模型点 category 时写的理由）、`others`、`over_limit`、`not_recognised`、`typed`、`written`、`marks`、`other_line`。""")
    cells.append(B.prompt_cell(TEST_CELL))

    md("""## 3 · 一轮一轮跑模型

**3.0 准备（不调模型）** — 让上面两个 prompt 生效；从录好的 8 轮问诊之后开始，所以第一轮就是 workup 的第一个动作（T9）；然后打印**下一条要发给模型的 prompt 原文**（病史等已填好）。

每一轮都存盘在 `tune_1` 这个名字下：重启 kernel 后再运行这个 cell 会接着上次的位置继续；换个名字（如 `"tune_2"`）就从 T9 重新开始。""")
    code("""st.use_prompts(CATEGORY_PROMPT, TEST_CHOICE_PROMPT)
ses = st.Session.from_run(st.ROOT / "smoke_luna_20261129" / "hospital_live", "tune_1", interview_only=True)
ses.sees();""")
    md("""**3.1 模型** — 医生模型在租的 GPU 上。第一行看状态；没开机就去掉第二行的 `#` 再运行（3–5 分钟，$0.39/小时）；用完运行第三行关机。""")
    code("""st.box("status");
# st.box("up");        # 开机
# st.box("stop");      # 关机""")
    md("""**3.2 跑下一步** — 运行一次走一步。`order_tests` 的一轮分两步：第一次运行只发 `CATEGORY_PROMPT`，打印模型选的 category 后停下（各 category 的 test prompt 已填好，标 `NOT SENT`，没有发出）；再运行一次才发 `TEST_CHOICE_PROMPT`、执行 order、结束这一轮。其他动作（体格检查、问诊、诊断）运行一次就是一整轮。两次运行之间 `ses.prompt_at()` 打印待发的 test prompt（不调模型）；`ses.step(full=True, split=False)` 一次跑完整轮。输出是这一轮模型和环境的全部往来，按发生顺序：

- `WHY` / `ACTION` — 模型回答里的 `<reasoning>` 和 `<action>`，原文不截断
- `ENV` — 环境对这个回答的反应：拒绝时是环境回给模型的原话（模型随后重答）；`order_tests` 时是它接着分别去问哪几个 category
- `the tests of …` — 模型对该 category 的 test prompt 的回答
- `ORDER` — 各 category 的回答合成的那条 order，环境实际执行的就是它
- `RESULT` / `COUNT` — 环境返回给模型的结果，下一轮出现在 prompt 的 "Workup so far" 里""")
    code("""st.use_prompts(CATEGORY_PROMPT, TEST_CHOICE_PROMPT)
ses.step(full=True);""")
    md("""**3.3 这一轮实际发出的 prompt 原文** — 刚才那一轮发给模型的每一条消息（category prompt、每个 category 的 test prompt、拒绝语）和对应的回答，按发送顺序。不调模型。""")
    code("ses.show(ses.last_turn, prompt=True, full=True)")
    md("""**3.4 改 prompt，重试这一轮** — 改上面的 prompt cell 并运行它，再运行下面三个 cell 之一。同一个 prompt 每次回答都不一样，一个改动要看 3 次采样。

环境拒绝一个回答时回给模型的话，在同目录的 `order_wording.py` 里；改完保存，下面的 cell 会重新读它。""")
    code("""st.use_prompts(CATEGORY_PROMPT, TEST_CHOICE_PROMPT)
ses.try_turn(ses.last_turn, n=3, full=True);                    # 这一轮重新采样 3 次，记录不变 —— 改了 CATEGORY_PROMPT 看这个""")
    code("""st.use_prompts(CATEGORY_PROMPT, TEST_CHOICE_PROMPT)
ses.try_turn(ses.last_turn, n=3, keep_order=True, full=True);   # category 保持不变，只重选 test 3 次 —— 改了 TEST_CHOICE_PROMPT 看这个""")
    code("""st.use_prompts(CATEGORY_PROMPT, TEST_CHOICE_PROMPT)
ses.rerun(ses.last_turn, full=True);                            # 用现在的 prompt 重跑这一轮并替换记录，然后回 3.2 继续下一轮""")
    md("**3.5 到目前为止** — 每轮一行。")
    code("ses.status()")

    nb = new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "agent", "language": "python"},
        "language_info": {"name": "python"}})
    nbformat.validate(nb)
    nbformat.write(nb, out)

    # the notebook's own two cells, run here: they load, name only real categories, list every category as a tool,
    # and the one text gives byte for byte the prompt of the pieces — on the first workup turn and on a later one
    ns = st.load_notebook_prompts(out)
    assert ns["CATEGORY_PROMPT"] == category
    st.use_prompts(ns["CATEGORY_PROMPT"], ns["TEST_CHOICE_PROMPT"], quiet=True)
    bad = st.check_names(quiet=True)
    assert not bad, bad
    assert st._ST["choice"] and st._ST["category"], "the two prompts are not both in force"
    whole = {phase: st.preview(phase) for phase in ("workup", "workup_later")}
    sha, differs = st._ST["prompt_sha"], ", ".join(st.changed())
    st.apply(pieces(), quiet=True)
    for phase, text in whole.items():
        assert st.preview(phase) == text, f"{phase}: the one text and the pieces give different prompts"
    print(f"{out.name}: {len(cells)} cells ({sum(c.cell_type == 'code' for c in cells)} code); CATEGORY_PROMPT "
          f"{len(category):,} chars, {len(category.splitlines())} lines, {len(cat.pairs)} tools; the first workup turn "
          f"{len(whole['workup']):,} chars, a later one {len(whole['workup_later']):,}; prompt set {sha}; differs from "
          f"frozen in: {differs}")
    st.teardown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="tune_prompts.ipynb")
    ap.add_argument("--force", action="store_true", help="overwrite an existing notebook")
    a = ap.parse_args()
    target = HERE / a.out
    if target.exists() and not a.force:
        sys.exit(f"{target.name} exists: it is the place to edit. --force writes a fresh copy over it.")
    build(target)
