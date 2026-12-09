"""prompt_page.py — the prompts of the staged consult as one page to read (HTML).

    st.page(ses)          the latest order on the tape of `ses`: the category prompt (the workup turn's prompt), the
                          doctor's answer, the test-choice prompt of each category it named, their answers, what was
                          run and what came back — then the other prompts of the consult, from the patient's opening
                          to the conclusion
    st.page(ses, 12)      the order of turn 12
    st.page()             no session: the same prompts with <placeholders> where a turn would fill them in

Every message is shown whole, as it is sent under the wording NOW in force: the turns come from the tape and no
model is called. Each part of a message carries the name of the notebook cell it comes from.

HOW THE PARTS ARE FOUND. The prompts are put together a second time by the same code, with every text of the prompt
set wrapped in a pair of marker characters and every value TEST_CHOICE_PROMPT is filled with printed between two more
(stepper._Mark). The markers come out wherever the code put the text; the fields a template was filled with are
found by laying the template's fixed words over what came out. A message gets its labels only if, the markers taken
out, it is character for character the message as it is really sent — otherwise it is shown without labels, and the
foot of the page says how many were.
"""
from __future__ import annotations

import contextlib
import html
import json
import os
import re
import string
import time
import webbrowser
from pathlib import Path
from typing import Any

import stepper as st

_MTIME = os.path.getmtime(__file__)                    # this file as the kernel loaded it: stepper.stale()

OPEN, END, CLOSE = "", "", ""         # private-use characters: no prompt text holds one
SENTINELS = frozenset((OPEN, END, CLOSE))
TOKEN = re.compile(f"{OPEN}([pf])([^{END}]*){END}|{CLOSE}")
PAGES = st.HERE / "pages"
# the cells of notebook section 1.1: the wording of an order
ORDER = ("CATEGORY_PROMPT", "ORDER_TESTS_LINE", "TOOLS", "render_test_menu", "TEST_CHOICE_PROMPT", "TEST_CHOICE_RECAP",
         "rejection_message", "render_test_lists", "RESULT_RULE", "AUX_TESTS_RULES")
EXAMPLE_PAIRS = ("Laboratory/Hematology", "Physiologic/Cardiac rhythm testing")
PROMPT_OF = {"history": "interview prompt", "workup": "category prompt", "gate": "integrity check",
             "conclude": "conclusion prompt"}
LAST: dict[str, Any] = {}                              # the page made last: file, turn, messages, how many unlabelled


# --- the wording, marked ------------------------------------------------------------------------------------------
def _wrap(name: str, text: Any) -> str:
    return f"{OPEN}p{name}{END}{text}{CLOSE}"


def _marked_ns(ns: dict, fz: dict) -> dict:
    """The prompt set `ns` (frozen where it defines nothing) with every text wrapped in a pair of markers."""
    out: dict[str, Any] = {name: _wrap(name, ns.get(name, fz[name])) for name, _, _, _ in st.TEXTS}
    for piece in st.PIECES:
        if piece in fz:
            out[piece] = _wrap(piece, ns.get(piece, fz[piece]))
    if isinstance(ns.get("TEST_CHOICE_PROMPT"), str):
        for name in st.CHOICE_TEXTS:
            out[name] = _wrap(name, ns[name])
    if isinstance(ns.get(st.CATEGORY_TEXT), str):      # the workup prompt as one text, in place of the pieces
        out[st.CATEGORY_TEXT] = _wrap(st.CATEGORY_TEXT, ns[st.CATEGORY_TEXT])
    if isinstance(ns.get("TOOLS"), str):               # the categories as tools: one text, in place of the menu
        out["TOOLS"] = _wrap("TOOLS", ns["TOOLS"].strip("\n"))
    else:
        menu = ns.get("render_test_menu") or fz["render_test_menu"]
        out["render_test_menu"] = lambda pairs: _wrap("render_test_menu", menu(pairs))
    lists = ns.get("render_test_lists")
    if lists:
        out["render_test_lists"] = lambda *a, **k: _wrap("render_test_lists", lists(*a, **k))
    reject = ns.get("rejection_message") or fz["rejection_message"]
    out["rejection_message"] = lambda err, category=None: _wrap("rejection_message", st._reject(reject, err, category))
    for name in ("REWRITES", "FILED_UNDER"):
        if name in ns:
            out[name] = ns[name]
    return out


@contextlib.contextmanager
def _marked_wording():
    """The wording in force with its markers on, for the length of the block; then the wording as it was. Yields
    {template name: its marked text, fields unfilled} — what the fields of a rendered template are found with."""
    s = st._need()
    before = s.get("prompt_ns")
    marked = _marked_ns(dict(before or {}), s["frozen"])
    s["marking"] = True
    try:
        st.apply(marked, quiet=True)
        eff = st._compose(marked, s["frozen"])
        yield {name: eff[name][len(name) + 3:-1] for name, _, _, kind in st.TEXTS if kind == "template"}
    finally:
        s.pop("marking", None)
        st.apply(before, quiet=True)


# --- from a marked text to its parts ------------------------------------------------------------------------------
class _Node:
    __slots__ = ("kind", "name", "start", "end", "ms", "me", "depth", "parent")

    def __init__(self, kind: str, name: str, start: int, ms: int):
        self.kind, self.name, self.start, self.ms = kind, name, start, ms
        self.end = self.me = self.depth = 0
        self.parent: "_Node | None" = None


def _parse(marked: str) -> tuple[str, list[_Node]]:
    """(the text without its markers, the marked parts with their place in it). ValueError: markers do not pair."""
    parts, nodes, stack, pos, n = [], [], [], 0, 0
    for m in TOKEN.finditer(marked):
        chunk = marked[pos:m.start()]
        parts.append(chunk)
        n += len(chunk)
        pos = m.end()
        if m.group(1):
            stack.append(_Node(m.group(1), m.group(2), n, m.end()))
        else:
            if not stack:
                raise ValueError("a closing marker without its opening")
            node = stack.pop()
            node.end, node.me, node.depth = n, m.start(), len(stack)
            nodes.append(node)
    parts.append(marked[pos:])
    plain = "".join(parts)
    if stack or SENTINELS & set(plain):
        raise ValueError("markers do not pair")
    return plain, nodes


def _field_pattern(template: str) -> tuple[re.Pattern, list[str]]:
    """A template as a pattern over what it renders to: its fixed words, and one group per run of fields."""
    rx: list[str] = []
    groups: list[list[str]] = []
    run: list[str] | None = None
    for literal, field, _, _ in string.Formatter().parse(template):
        if literal:
            rx.append(re.escape(literal))
            run = None
        if field is not None:
            if run is None:
                run = []
                groups.append(run)
                rx.append("(.*?)")
            run.append(field)
    return re.compile("".join(rx), re.S), [" + ".join(g) for g in groups]


def _with_fields(marked: str, templates: dict[str, str]) -> str:
    """`marked` with a pair of markers round every field value of the templates in it (a value that holds a marked
    text of its own is left as it is: that text says what it is)."""
    _, nodes = _parse(marked)
    cuts = []
    for node in nodes:
        template = templates.get(node.name) if node.kind == "p" else None
        if not template:
            continue
        try:
            pattern, names = _field_pattern(template)
        except ValueError:
            continue
        inner = marked[node.ms:node.me]
        m = pattern.fullmatch(inner)
        if not m:
            continue
        for k, name in enumerate(names, 1):
            a, b = m.span(k)
            if b > a and not SENTINELS & set(inner[a:b]):
                cuts.append((node.ms + a, node.ms + b, name))
    for a, b, name in sorted(cuts, reverse=True):
        marked = f"{marked[:a]}{OPEN}f{name}{END}{marked[a:b]}{CLOSE}{marked[b:]}"
    return marked


def _labelled(true: str, marked: str | None, templates: dict[str, str]) -> list[_Node] | None:
    """The parts of the message `true`, from its marked twin — or None when the two are not the same text."""
    if marked is None:
        return None
    try:
        plain, nodes = _parse(_with_fields(marked, templates))
    except ValueError:
        return None
    if plain != true:
        if plain.rstrip("\n") != true.rstrip("\n"):
            return None
        for node in nodes:                             # a template's last line break, kept inside its markers
            node.start, node.end = min(node.start, len(true)), min(node.end, len(true))
    return [n for n in nodes if n.end > n.start]


# --- HTML ---------------------------------------------------------------------------------------------------------
def esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _kind(node: _Node) -> str:
    return "fill" if node.kind == "f" else "order" if node.name in ORDER else "base"


def _chip(node: _Node, changed: set[str]) -> str:
    kind = _kind(node)
    if kind == "fill":
        return f'<span class="chip k-fill">filled in: {esc(node.name)}</span>'
    edited = ' <span class="ed">edited</span>' if kind == "base" and node.name in changed else ""
    return f'<span class="chip k-{kind}">{esc(node.name)}</span>{edited}'


def _lines(text: str, nodes: list[_Node] | None, changed: set[str]) -> str:
    """A message as lines: a part that takes whole lines is a block with its name above it; a part inside a line
    is a span."""
    if not nodes:
        return "".join(f'<div class="ln">{esc(line) or "<br>"}</div>' for line in text.split("\n"))
    nodes = sorted(nodes, key=lambda n: (n.start, -n.end, n.depth))
    children: dict[int, list[_Node]] = {0: []}
    stack: list[_Node] = []
    for node in nodes:
        while stack and not (stack[-1].start <= node.start and node.end <= stack[-1].end):
            stack.pop()
        node.parent = stack[-1] if stack else None
        children.setdefault(id(node.parent) if node.parent else 0, []).append(node)
        stack.append(node)
    said: set[int] = set()

    def inline(a: int, b: int, parent: _Node | None) -> str:
        out, at = [], a
        for child in children.get(id(parent) if parent else 0, []):
            ca, cb = max(a, child.start), min(b, child.end)
            if cb <= ca:
                continue
            out.append(esc(text[at:ca]))
            chip = "" if id(child) in said or child.kind == "f" else _chip(child, changed)
            said.add(id(child))
            out.append(f'<span class="in k-{_kind(child)}" title="{esc(child.name)}">{chip}{inline(ca, cb, child)}</span>')
            at = cb
        out.append(esc(text[at:b]))
        return "".join(out)

    out: list[str] = []
    opened: list[_Node] = []
    pos = 0
    for line in text.split("\n"):
        a, b = pos, pos + len(line)
        pos = b + 1
        chain = [n for n in nodes if (n.start <= a and n.end >= b if b > a else n.start < a and n.end > b)]
        k = 0
        while k < len(opened) and k < len(chain) and opened[k] is chain[k]:
            k += 1
        out.append("</div>" * (len(opened) - k))
        del opened[k:]
        fresh = []
        for node in chain[k:]:
            out.append(f'<div class="blk k-{_kind(node)}">')
            opened.append(node)
            if id(node) not in said:
                fresh.append(node)
                said.add(id(node))
        if fresh:
            out.append('<div class="chips">' + '<span class="sep">›</span>'.join(_chip(n, changed) for n in fresh) + "</div>")
        out.append(f'<div class="ln">{inline(a, b, chain[-1] if chain else None) or "<br>"}</div>')
    out.append("</div>" * len(opened))
    return "".join(out)


def _num(n: Any) -> str:
    return f"{int(n):,}"


def _answer_html(raw: str) -> str:
    return re.sub(r"(&lt;action&gt;.*?&lt;/action&gt;)", r"<b>\1</b>", esc(raw), flags=re.S)


class _Page:
    def __init__(self, texts: dict[str, str], labels: dict[str, list[_Node] | None], changed: set[str]):
        self.texts, self.labels, self.changed = texts, labels, changed
        self.parts: list[str] = []
        self.toc: list[tuple[str, str, int]] = []
        self.where: dict[str, list[tuple[str, str]]] = {}     # text name -> [(anchor, where it shows)]
        self.unlabelled = self.sheets = 0

    def add(self, markup: str) -> None:
        self.parts.append(markup)

    def h2(self, anchor: str, title: str, lead: str = "") -> None:
        self.toc.append((anchor, title, 2))
        self.add(f'<h2 id="{anchor}">{esc(title)}</h2>' + (f'<p class="lead">{lead}</p>' if lead else ""))

    def h3(self, anchor: str, title: str, lead: str = "") -> None:
        self.toc.append((anchor, title, 3))
        self.add(f'<h3 id="{anchor}">{esc(title)}</h3>' + (f'<p class="lead">{lead}</p>' if lead else ""))

    def sheet(self, key: str, who: str, what: str, *, anchor: str = "", fold: bool = False, note: str = "") -> None:
        """One message, whole."""
        text = self.texts[key]
        nodes = self.labels.get(key)
        self.sheets += 1
        self.unlabelled += nodes is None
        anchor = anchor or f"m{self.sheets}"
        for node in nodes or []:
            if node.kind == "p" and (anchor, what) not in self.where.setdefault(node.name, []):
                self.where[node.name].append((anchor, what))
        head = (f'<span class="who">{esc(who)}</span><span class="what">{esc(what)}</span>'
                f'<span class="size">{_num(len(text))} characters</span>')
        body = f'<div class="prompt">{_lines(text, nodes, self.changed)}</div>'
        note = f'<p class="note">{note}</p>' if note else ""
        if fold:
            self.add(f'<details class="sheet" id="{anchor}"><summary>{head}</summary>{note}{body}</details>')
        else:
            self.add(f'<article class="sheet" id="{anchor}"><header>{head}</header>{note}{body}</article>')

    def answer(self, e: dict, who: str = "The doctor's answer") -> None:
        facts = []
        if e.get("model") == "(hand-written)":
            facts.append("written by hand")
        else:
            if e.get("seconds") is not None:
                facts.append(f"{e['seconds']} s")
            u = e.get("usage") or {}
            if u.get("in") is not None:
                facts.append(f"{_num(u['in'])} tokens in, {_num(u.get('out') or 0)} out")
        sha = e.get("prompt_set")
        if sha is None:
            facts.append("from the recorded run")
        elif sha != st._need().get("prompt_sha"):
            facts.append(f"given under another wording (prompt set {sha})")
        self.add(f'<article class="answer"><header><span class="who">{esc(who)}</span>'
                 f'<span class="what">{esc(" · ".join(facts))}</span></header>'
                 f'<div class="raw">{_answer_html(e.get("raw") or "")}</div></article>')

    def box(self, title: str, body: str) -> None:
        self.add(f'<article class="env"><header>{esc(title)}</header>{body}</article>')


# --- what the page shows ------------------------------------------------------------------------------------------
def _gather(ses: Any) -> dict:
    """Every message of the tape as it is sent under the wording in force, what is sent next, and the turns."""
    out: dict[str, Any] = {"texts": {}, "log": [], "next": [], "turns": [], "drift": set(), "finished": False}
    if ses is None or not ses.tape:
        return out
    twin = st.Session(ses.name, ses.dir, ses.meta, list(ses.tape), keep=False)
    twin._log = []
    res = twin._play(None, live=False, show=None, quiet=True, peek=True)
    if res["status"] in ("diverged", "failed"):
        raise RuntimeError(f"session {ses.name!r} does not replay under the wording now in force, so its page cannot "
                           f"be made: {res.get('why')} — apply the prompt set its answers were given under, or "
                           f"ses.rerun(K) from the turn that differs; st.page() shows the prompts without a session")
    out.update(log=twin._log, next=twin.next_messages or [], turns=twin._turns, drift=set(twin._drift),
               finished=res["status"] == "finished")
    for i, item in enumerate(twin._log):
        for j, m in enumerate(item["messages"]):
            out["texts"][f"x{i}.{j}"] = m["text"]
    for j, m in enumerate(out["next"]):
        out["texts"][f"n{j}"] = m["text"]
    return out


def _previews(pairs: list[str]) -> dict[str, str]:
    """The prompts with <placeholders> where a turn would fill them in."""
    s = st._need()
    texts = {f"p:{phase}": st.preview(phase) for phase in ("history", "workup", "workup_later", "gate", "conclude")}
    texts["p:patient"] = st.S.PATIENT_PROMPT
    if s.get("choice"):
        for k, pair in enumerate(pairs):
            texts[f"p:choice{k}"] = st.preview_choice(pair, named=pairs)
        texts["p:recap"] = st.preview_recap(pairs)
    return texts


def _refusals(category: str | None) -> list[tuple[str, str, str]]:
    """(where, the environment's reason, what the doctor is told) under the wording in force."""
    fn = st.HOOKS["rejection"] or st._need()["frozen"]["rejection_message"]
    mc, mt = st._need()["caps"]                        # the samples are written for 3 and 3: say the limits in force
    samples = [err.replace("at most 3 test categories", f"at most {mc} test categories")
               .replace("choose 1-3 tests", f"choose 1-{mt} tests") for err in st.SAMPLE_REFUSALS]
    rows = [("an action of the turn", err, st._reject(fn, err)) for err in samples]
    if category and st._need().get("choice"):
        rows += [(f"the tests of {category}", err, st._reject(fn, err, category)) for err in st.choice_refusals(category)]
    return rows


def _order_turn(log: list[dict], turns: list[dict], turn: int | None) -> int | None:
    held = sorted({it["e"]["turn"] for it in log if it["e"]["agent"] == "doctor" and it["e"].get("turn")})
    if turn is not None:
        if turn not in held:
            raise ValueError(f"turn {turn} is not on the tape (it holds answers for T{held[0]}..T{held[-1]})" if held
                             else "the tape holds no turn yet")
        return turn
    per_category = [it["e"]["turn"] for it in log if it["e"].get("sub")]
    named = [it["e"]["turn"] for it in log if it["e"].get("listing")]
    ordered = [t["turn"] for t in turns if t.get("verb") == "order_tests"]
    for found in (per_category, named, ordered):
        if found:
            return max(found)
    return None


def _result_html(t: dict) -> str:
    rows = []
    listing = (t.get("test_listing") or [{}])[-1]
    order = listing.get("order")
    if order:
        rows.append(f'<p class="kv"><span>Run as one order</span><code>{esc(order)}</code></p>')
    elif t.get("verb"):
        payload = t.get("payload")
        rows.append(f'<p class="kv"><span>Action taken</span><code>{esc(t["verb"])}: '
                    f'{esc("; ".join(payload) if isinstance(payload, list) else payload or "")}</code></p>')
    choices = listing.get("choices") or []
    if choices:
        body = "".join(
            f"<tr><td>{esc(c['category'])}</td><td>{c.get('answers', 1)}</td>"
            f"<td>{esc(', '.join(c.get('tests') or []) or ('none — the doctor chose none' if c.get('none') else '—'))}</td>"
            f"<td>{esc('; '.join(c.get('left_out') or []) or c.get('refused') or '')}</td></tr>" for c in choices)
        rows.append('<div class="scroll"><table><thead><tr><th>Category</th><th>Answers</th><th>Tests run</th>'
                    f'<th>Left out or refused</th></tr></thead><tbody>{body}</tbody></table></div>')
    if t.get("staged"):
        c = st._count(t)
        rows.append(f'<p class="kv"><span>Outcome</span>{c["executed"]} run: {c["hit"]} returned something, '
                    f'{c["unavailable"]} not in the record'
                    + (f', {c["nothing_new"]} nothing new' if c["nothing_new"] else "")
                    + (f' · {c["left_out"]} left out' if c["left_out"] else "") + "</p>")
    if t.get("verb") == "invalid":
        rows.append(f'<p class="kv"><span>Turn lost</span>{esc(t.get("error"))}</p>')
    if t.get("observation"):
        rows.append('<p class="kv"><span>What came back</span>shown to the doctor under “Workup so far” from the next '
                    f'prompt on</p><div class="obs">{esc(t["observation"])}</div>')
    return "".join(rows)


def _step(title: str, detail: str, values: list[str]) -> str:
    shown = "".join(f"<code>{esc(v)}</code>" for v in values if v)
    return f'<li><div><div class="t">{esc(title)}</div><div class="d">{detail}</div>{shown}</div></li>'


def build(ses: Any = None, turn: int | None = None, *, path: Path | str | None = None, show: bool = True,
          bare: bool = False) -> Path:
    """Write the page and return its file. `bare`: without the document frame, for a host that supplies its own."""
    s = st._need()
    changed = set(s.get("prompt_changed") or [])
    true = _gather(ses)
    log, turns = true["log"], {t["turn"]: t for t in true["turns"]}
    k = _order_turn(log, true["turns"], turn) if log else None
    mine = [(i, it) for i, it in enumerate(log) if it["e"].get("turn") == k and it["e"]["agent"] == "doctor"] if k else []
    listing = next((it["e"]["listing"] for _, it in mine if it["e"].get("listing")), None)
    menu = st.menu_pairs()
    pairs = list((listing or {}).get("pairs") or []) or [p for p in EXAMPLE_PAIRS if p in menu] or list(menu[:2])
    true["texts"].update(_previews(pairs))
    labels: dict[str, list[_Node] | None] = {}
    why_plain = ""
    try:
        with _marked_wording() as templates:
            marked = _gather(ses)["texts"]
            marked.update(_previews(pairs))
        labels = {key: _labelled(text, marked.get(key), templates) for key, text in true["texts"].items()}
    except Exception as e:                                                   # noqa: BLE001 — the page still reads
        why_plain = f"{type(e).__name__}: {str(e)[:200]}"
    pg = _Page(true["texts"], labels, changed)
    caps = s["caps"]
    per_category = bool(s.get("choice"))

    # ---- 1. one order
    if mine:
        t = turns.get(k) or {}
        phase = mine[0][1]["e"]["phase"]
        what = PROMPT_OF.get(phase, f"{phase} prompt")
        subs = [it["e"] for _, it in mine if it["e"].get("sub")]
        looked = {d: hit for _, it in mine if not it["e"].get("sub") for d, hit in (it["e"].get("found") or {}).items()}
        is_order = bool(subs or listing or looked)
        refused = sum(1 for e in subs if e["sub"]["attempt"] > 1) + sum(1 for _, it in mine[1:] if it["e"].get("rejected"))
        last = (t.get("test_listing") or [{}])[-1]
        steps = [_step(what.capitalize(), f"the prompt of turn T{k}: the doctor answers with one action"
                                          + (" — here an order, which names categories" if subs or listing else
                                             " — here an order that names its test at once" if looked else ""),
                       [st._why_action(mine[0][1]["e"]["raw"])[1]])]
        if looked:
            steps.append(_step("The test named is looked up", "a test written with its category is searched on the list "
                                                              "of that category and run as it stands: no test prompt is "
                                                              "sent for it (stepper.find_test)",
                               [f"{d} = {hit}" for d, hit in looked.items()]))
        if subs:
            n = len({e["sub"]["category"] for e in subs})
            steps.append(_step("Single-test prompt", f"one per category named — {n} here — sent at the same time, each a "
                                                     "conversation of its own: the context of the turn, then the tests of "
                                                     "that one category",
                               [st._why_action(e["raw"])[1] for e in subs if e["sub"]["attempt"] == 1]))
            steps.append(_step("Each answer is checked", "by the environment’s own rules for an order. An answer of which "
                                                         f"nothing can be run is refused and asked again in its own "
                                                         f"conversation, up to {s['cfg'].policy_retries + 1} answers. "
                                                         f"Refused here: {refused}.", []))
            steps.append(_step("The choices are run as one order", "written by the notebook’s engine from the answers, "
                                                                   "in the order the categories were named",
                               [last.get("order") or ""]))
        elif any(e.get("kind") == "x" and e.get("turn") == k and e.get("sub") for e in ses.tape):
            steps.append(_step("The tests were chosen category by category",
                               "the tape holds this turn’s answers to one prompt per category; the wording now in force "
                               "has no prompt per category (no TEST_CHOICE_PROMPT), so those prompts are not shown — "
                               "apply the notebook’s wording (PROMPTS = \"fixed\", section 2) and make the page again",
                               [last.get("order") or ""]))
        elif listing:
            steps.append(_step("The lists of all named categories", "one message in the same conversation (the wording "
                                                                    "of the code: no TEST_CHOICE_PROMPT in force); the "
                                                                    "doctor answers with the tests of all of them",
                               [st._why_action(mine[-1][1]["e"]["raw"])[1]] if len(mine) > 1 else []))
        if t:
            c = st._count(t) if t.get("staged") else None
            steps.append(_step("What comes back", (f"{c['executed']} run: {c['hit']} returned something, "
                                                   f"{c['unavailable']} not in the record" if c else
                                                   f"the turn ended as: {esc(t.get('verb'))}") +
                               " — shown under “Workup so far” in the next prompt", []))
        else:
            steps.append(_step("Not finished", f"turn T{k} is still under way on the tape: ses.step() goes on", []))
        pg.h2("order", "One order, start to end" if is_order else "One turn, start to end",
              f"Turn T{k} of session <code>{esc(ses.name)}</code>. An order takes at most {caps[0]} "
              f"categor{'y' if caps[0] == 1 else 'ies'}, and at most {caps[1]} test{'' if caps[1] == 1 else 's'} of each."
              + ("" if is_order else f" This turn holds no order: <code>st.page(ses, K)</code> shows the order of turn K."))
        pg.add(f'<ol class="flow">{"".join(steps)}</ol>')

        # ---- 2. the messages of the turn, in the order they are sent
        pg.h2("category", what.capitalize(),
              "The prompt of a workup turn. The doctor takes one action; <code>order_tests</code> names categories "
              "(L1/L2 pairs) and runs nothing by itself." if phase == "workup" else "")
        shown = 0
        choice_open = False
        answered: list[str] = []                       # the doctor's own answers in the turn's conversation so far
        for i, it in mine:
            e, msgs = it["e"], it["messages"]
            sub = e.get("sub")
            if sub:
                if not choice_open:
                    choice_open = True
                    pg.h2("tests", "Single-test prompt",
                          "One prompt per category the order named, all sent at the same time. Each is a conversation of "
                          "its own, so it carries the context of the turn first, then the tests of its category.")
                if sub["attempt"] == 1:
                    pg.sheet(f"x{i}.0", "Sent to the doctor", f"the tests of {sub['category']} — prompt {sub['k']} of {sub['of']}",
                             anchor=f"tests{sub['k']}", fold=sub["k"] > 1,
                             note="Same context as the prompt above; its own category and list." if sub["k"] > 1 else "")
                else:
                    pg.sheet(f"x{i}.{len(msgs) - 1}", "Sent to the doctor",
                             f"refusal — the tests of {sub['category']}, before answer {sub['attempt']}")
                pg.answer(e, f"The doctor's answer — {sub['category']}" + (f", answer {sub['attempt']}" if sub["attempt"] > 1 else ""))
                continue
            for j in range(shown, len(msgs)):
                m = msgs[j]
                if m["role"] != "user":
                    if m["text"] not in answered:      # not an answer of the doctor: the order the engine wrote
                        pg.box("In the turn's conversation as the doctor's message — the choices per category, written "
                               "as one order by the engine", f'<div class="obs">{esc(m["text"])}</div>')
                    continue
                if j == 0:
                    pg.sheet(f"x{i}.0", "Sent to the doctor", f"{what} — turn T{k}",
                             anchor="category-prompt",
                             note="" if phase != "workup" or _is_first_workup(log, k) else
                             "From the second workup turn on, the rules at the top are the short ones. The long ones — "
                             "the plan for the examination, the rounds of tests (AUX_TESTS_RULES), the course of the "
                             'case — are in <a href="#first-workup">the first workup turn</a> below.')
                elif j == len(msgs) - 1 and e.get("rejected"):
                    pg.sheet(f"x{i}.{j}", "Sent to the doctor", f"refusal — the answer before was not taken (turn T{k})")
                elif j == len(msgs) - 1 and e.get("listing"):
                    pg.sheet(f"x{i}.{j}", "Sent to the doctor", "the tests of every category named, in one message")
                else:
                    pg.sheet(f"x{i}.{j}", "Kept in the turn's conversation",
                             "in place of the lists — the doctor reads it only if the order is then refused")
            shown = len(msgs)
            answered.append(e.get("raw") or "")
            pg.answer(e)
        t = turns.get(k)
        if t:
            pg.h2("result", "What was run and what came back")
            pg.box(f"Turn T{k}, as the environment recorded it", _result_html(t))
        after = [(i, it) for i, it in enumerate(log) if it["e"].get("turn") == k + 1 and it["e"]["agent"] == "doctor"]
        if after:
            i, it = after[0]
            pg.sheet(f"x{i}.0", "Sent to the doctor", f"the next prompt — turn T{k + 1} ({it['e']['phase']})",
                     anchor="next-prompt", fold=True)
        elif true["next"] and t:
            for j, m in enumerate(true["next"]):
                pg.sheet(f"n{j}", "Sent to the doctor next", m.get("label") or f"the prompt of turn T{k + 1}",
                         anchor=f"next-prompt{j or ''}", fold=True)
    else:
        pg.h2("category", "Category prompt",
              "The prompt of a workup turn, with &lt;placeholders&gt; where a turn fills it in. This is the first workup "
              "turn, which carries the long rules; later turns carry the short ones. The doctor takes one action; "
              "<code>order_tests</code> names categories (L1/L2 pairs) and runs nothing by itself.")
        if true["next"]:
            for j, m in enumerate(true["next"]):
                pg.sheet(f"n{j}", "Sent to the doctor next", m.get("label") or "the prompt the tape stops at",
                         anchor=f"category-prompt{j or ''}")
        else:
            pg.sheet("p:workup", "Sent to the doctor", "category prompt — the first workup turn", anchor="category-prompt")
        if per_category:
            pg.h2("tests", "Single-test prompt",
                  f"One prompt per category the order named, all sent at the same time — here as if the order had named "
                  f"{esc(' and '.join(pairs))}. Each is a conversation of its own, so it carries the context of the turn "
                  "first, then the tests of its category.")
            for n, pair in enumerate(pairs):
                pg.sheet(f"p:choice{n}", "Sent to the doctor", f"the tests of {pair} — prompt {n + 1} of {len(pairs)}",
                         anchor=f"tests{n + 1}", fold=n > 0)

    # ---- 3. refusals
    rows = _refusals(pairs[0] if pairs else None)
    pg.h2("refusals", "When an answer is refused",
          "The same conversation goes on: the doctor is sent one line and answers again, up to "
          f"{s['cfg'].policy_retries + 1} answers. The line is written by <code>rejection_message</code> from the "
          "environment’s own reason.")
    pg.add('<div class="scroll"><table class="refusals"><thead><tr><th>Refused</th><th>The environment’s reason</th>'
           '<th>What the doctor is sent</th></tr></thead><tbody>'
           + "".join(f"<tr><td>{esc(a)}</td><td>{esc(b)}</td><td>{esc(c)}</td></tr>" for a, b, c in rows)
           + "</tbody></table></div>")
    if "p:recap" in pg.texts:
        pg.sheet("p:recap", "Kept in the turn's conversation",
                 "in place of the test-choice prompts — the doctor reads it only if the order is then refused",
                 anchor="recap")

    # ---- 4. the rest of the consult
    pg.h2("rest", "The rest of the consult", "In the order of an episode.")
    opening = next(((i, it) for i, it in enumerate(log) if it["e"]["agent"] == "patient"), None)
    pg.h3("patient", "The patient model")
    if opening:
        i, it = opening
        pg.sheet(f"x{i}.0", "Sent to the patient model", "its instructions, the same in every call", anchor="patient-system", fold=True)
        pg.sheet(f"x{i}.{len(it['messages']) - 1}", "Sent to the patient model", "the opening: what it is asked first")
        pg.answer(it["e"], "The patient model's answer")
    else:
        pg.sheet("p:patient", "Sent to the patient model", "its instructions, the same in every call", anchor="patient-system", fold=True)
    pg.h3("interview", "An interview turn")
    asked = next(((i, it) for i, it in enumerate(log) if it["e"]["agent"] == "doctor" and it["e"]["phase"] == "history"), None)
    if asked:
        i, it = asked
        pg.sheet(f"x{i}.0", "Sent to the doctor", f"interview prompt — turn T{it['e']['turn']}", anchor="interview-prompt")
        pg.answer(it["e"])
        reply = next(((j, x) for j, x in enumerate(log) if j > i and x["e"]["agent"] == "patient"), None)
        if reply:
            j, x = reply
            pg.sheet(f"x{j}.{len(x['messages']) - 1}", "Sent to the patient model", "the question, with what it may draw on", fold=True)
            pg.answer(x["e"], "The patient model's answer")
    else:
        pg.sheet("p:history", "Sent to the doctor", "interview prompt — the first turn", anchor="interview-prompt")
    w = next(((i, it) for i, it in enumerate(log) if it["e"]["agent"] == "doctor" and it["e"]["phase"] == "workup"), None)
    if w and w[1]["e"]["turn"] != k:
        pg.h3("first-workup", "The first workup turn",
              "The same prompt as the category prompt, with the long rules: the plan for the examination, the rounds of "
              "tests, the course of the case. From the second workup turn on the short rules take their place.")
        pg.sheet(f"x{w[0]}.0", "Sent to the doctor", f"category prompt — the first workup turn, T{w[1]['e']['turn']}")
        pg.answer(w[1]["e"])
    elif mine:
        pg.h3("later-workup", "A later workup turn", "From the second workup turn on, the short rules take the place of the long ones.")
        pg.sheet("p:workup_later", "Sent to the doctor", "category prompt — a later workup turn, with <placeholders>", fold=True)
    gate = next(((i, it) for i, it in enumerate(log) if it["e"]["phase"] == "gate"), None)
    pg.h3("gate", "The integrity check", "Sent with the pictures when an order returns one, before the result is used.")
    if gate:
        pg.sheet(f"x{gate[0]}.0", "Sent to the doctor", f"integrity check — turn T{gate[1]['e']['turn']}")
        pg.answer(gate[1]["e"])
    else:
        pg.sheet("p:gate", "Sent to the doctor", "integrity check, with <placeholders>")
    end = next(((i, it) for i, it in enumerate(log) if it["e"]["phase"] == "conclude"), None)
    pg.h3("conclude", "The conclusion", f"The last turn, once the {s['cfg'].max_workup_turns} workup turns are spent.")
    if end:
        pg.sheet(f"x{end[0]}.0", "Sent to the doctor", f"conclusion prompt — turn T{end[1]['e']['turn']}")
        pg.answer(end[1]["e"])
    else:
        pg.sheet("p:conclude", "Sent to the doctor", "conclusion prompt, with <placeholders>")

    # ---- 5. where each text is edited
    if pg.where:
        pg.h2("cells", "Where each part is edited",
              "Every name is a cell of <code>doctor_turn_by_turn.ipynb</code>, section 1. Edit the cell, run section 2 "
              "(apply), make the page again.")
        body = []
        for name, places in pg.where.items():
            section = "tune_prompts.ipynb, section 1" if name == st.CATEGORY_TEXT else \
                "1.1 — the order of a test" if name in ORDER else \
                "1.3 — the patient’s prompt" if name == "PATIENT_PROMPT" else "1.2 — the doctor’s other prompts"
            differs = "yes" if name in changed else "no"
            links = ", ".join(f'<a href="#{a}">{esc(w)}</a>' for a, w in places[:4]) + (" …" if len(places) > 4 else "")
            body.append(f'<tr><td><code>{esc(name)}</code></td><td>{section}</td><td>{differs}</td><td>{links}</td></tr>')
        pg.add('<div class="scroll"><table><thead><tr><th>Cell</th><th>Notebook section</th><th>Differs from the code’s '
               f'wording</th><th>Shown in</th></tr></thead><tbody>{"".join(body)}</tbody></table></div>')

    # ---- the frame
    facts = [f"case {esc(s['case'])}"]
    if ses is not None and k:
        facts.append(f"session {esc(ses.name)}, turn T{k}")
    facts.append(f"at most {caps[0]} categor{'y' if caps[0] == 1 else 'ies'} per order, {caps[1]} "
                 f"test{'' if caps[1] == 1 else 's'} per category")
    facts.append(f"prompt set {esc(s.get('prompt_sha'))}" + (f" ({len(changed)} cells differ from the code’s wording)"
                                                             if changed else " (the code’s wording, unedited)"))
    facts.append(f"doctor {esc(s['doctor_model'])}")
    facts.append(time.strftime("made %Y-%m-%d %H:%M"))
    notes = []
    drift = sorted(true["drift"] & ({k} if k else set()))
    if drift:
        notes.append(f"The answers of turn T{k} were given under another wording than is in force now: the prompts on "
                     "this page are the wording now in force, the answers are the ones on the tape. "
                     f"<code>ses.rerun({k})</code> or <code>ses.try_turn({k}, n=5)</code> draws new ones.")
    if pg.unlabelled:
        notes.append(f"{pg.unlabelled} of the {pg.sheets} messages are shown without cell names: "
                     + (esc(why_plain) if why_plain else "their marked twin did not come out as the same text."))
    toc = "".join(f'<li class="l{level}"><a href="#{a}">{esc(title)}</a></li>' for a, title, level in pg.toc)
    content = (
        '<div class="wrap"><nav class="rail" aria-label="Contents and legend">'
        f'<div class="rail-h">On this page</div><ol class="toc">{toc}</ol>'
        '<div class="rail-h">Colours</div><ul class="legend">'
        '<li><i class="sw k-order"></i>The order wording — notebook section 1.1</li>'
        '<li><i class="sw k-base"></i>Other wording — sections 1.2 and 1.3</li>'
        '<li><i class="sw k-fill"></i>Filled in for the turn</li>'
        '<li><i class="sw k-answer"></i>What a model answered</li></ul>'
        '<label class="toggle"><input type="checkbox" id="show-names" checked> Show the cell names</label></nav>'
        '<main><header class="top"><h1>Staged consult prompts</h1>'
        f'<p class="meta">{" · ".join(facts)}</p>'
        '<p class="lead">Every message below is whole, as the model is sent it under the wording now in force. The '
        'rule at the left of a part and the small name above it say which notebook cell the part comes from.</p>'
        + "".join(f'<p class="note">{n}</p>' for n in notes) + "</header>"
        + "".join(pg.parts) + "</main></div>")
    head = (f"<title>Staged consult prompts</title>\n"
            '<meta name="claude:viewport-fit-sides" content="cover">\n'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600'
            '&family=IBM+Plex+Sans:wght@400;500;600&display=swap">\n'
            f"<style>{CSS}</style>\n")
    if bare:
        doc = head + content + SCRIPT
    else:
        doc = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
               '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
               f"{head}</head>\n<body>\n{content}{SCRIPT}\n</body>\n</html>\n")
    if path is None:
        PAGES.mkdir(exist_ok=True)
        path = PAGES / (f"{ses.name}_T{k}.html" if ses is not None and k else
                        f"{ses.name}_next.html" if ses is not None and ses.tape else "prompts.html")
    path = Path(path)
    path.write_text(doc, encoding="utf-8")
    LAST.clear()
    LAST.update(path=path, turn=k, messages=pg.sheets, unlabelled=pg.unlabelled, why=why_plain,
                cells=sorted(pg.where), drift=sorted(true["drift"]))
    print(f"page: {path}  ({pg.sheets} messages" + (f", {pg.unlabelled} without cell names" if pg.unlabelled else "") + ")")
    if show:
        webbrowser.open(path.resolve().as_uri())
    return path


def _is_first_workup(log: list[dict], turn: int | None) -> bool:
    first = next((it["e"]["turn"] for it in log if it["e"]["agent"] == "doctor" and it["e"]["phase"] == "workup"), None)
    return first is None or first == turn


SCRIPT = """<script>
(function () {
  var box = document.getElementById('show-names');
  if (!box) return;
  function set() { document.body.classList.toggle('plain', !box.checked); }
  box.addEventListener('change', set);
  set();
})();
</script>"""

CSS = """
/* layout: a reading column of whole messages beside a sticky rail (contents, what the colours mean) */
:root{
  --bg:#f4f6f8; --surface:#ffffff; --ink:#18212e; --muted:#5a6676; --line:#d7dde6;
  --order:#0a6b7e; --order-tint:#e2f1f4;
  --fill:#93570a; --fill-tint:#fbf1dd;
  --base:#7a8799;
  --answer:#5a3a96; --answer-tint:#f0ebf9;
  --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,"Cascadia Code",Consolas,"SF Mono",Menlo,monospace;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --bg:#10141a; --surface:#171c24; --ink:#e3e8ef; --muted:#98a4b4; --line:#2a323e;
    --order:#58c4d8; --order-tint:#12303a;
    --fill:#e3ad57; --fill-tint:#30260f;
    --base:#7f8b9d;
    --answer:#bba2ec; --answer-tint:#241e38;
    color-scheme:dark;
  }
}
:root[data-theme="dark"]{
  --bg:#10141a; --surface:#171c24; --ink:#e3e8ef; --muted:#98a4b4; --line:#2a323e;
  --order:#58c4d8; --order-tint:#12303a;
  --fill:#e3ad57; --fill-tint:#30260f;
  --base:#7f8b9d;
  --answer:#bba2ec; --answer-tint:#241e38;
  color-scheme:dark;
}
*,*::before,*::after{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 var(--sans);
  padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));
  padding-block:28px 80px}
a{color:var(--order)}
a:focus-visible,summary:focus-visible,input:focus-visible{outline:2px solid var(--order);outline-offset:2px}
code{font:0.9em var(--mono)}
.wrap{max-width:1240px;margin-inline:auto;display:grid;grid-template-columns:236px minmax(0,1fr);gap:40px;align-items:start}
main{min-width:0;display:flex;flex-direction:column;gap:14px}
.rail{position:sticky;top:calc(env(safe-area-inset-top,0px) + 16px);max-height:calc(100vh - 32px);overflow:auto;
  font-size:13px;line-height:1.45;display:flex;flex-direction:column;gap:8px}
.rail-h{font-weight:600;font-size:11.5px;letter-spacing:.07em;text-transform:uppercase;color:var(--muted);margin-top:10px}
.toc,.legend{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:5px}
.toc a{color:var(--ink);text-decoration:none}
.toc a:hover{color:var(--order);text-decoration:underline}
.toc .l3{padding-left:14px;color:var(--muted)}
.toc .l3 a{color:var(--muted)}
.legend li{display:grid;grid-template-columns:14px minmax(0,1fr);gap:8px;align-items:start}
.sw{width:4px;height:1.3em;border-radius:2px;background:var(--base);justify-self:center}
.sw.k-order{background:var(--order)}
.sw.k-fill{width:14px;background:var(--fill-tint);border-left:3px solid var(--fill);border-radius:0 3px 3px 0}
.sw.k-answer{width:14px;background:var(--answer-tint);border-left:3px solid var(--answer);border-radius:0 3px 3px 0}
.toggle{display:flex;gap:8px;align-items:center;margin-top:10px;cursor:pointer}
.top{display:flex;flex-direction:column;gap:8px}
h1{font:600 30px/1.15 var(--sans);letter-spacing:-.01em;margin:0;text-wrap:balance}
h2{font:600 21px/1.25 var(--sans);margin:30px 0 0;text-wrap:balance;scroll-margin-top:16px}
h3{font:600 16px/1.3 var(--sans);margin:16px 0 0;scroll-margin-top:16px}
.meta{margin:0;color:var(--muted);font-size:13.5px}
.lead{margin:0;max-width:72ch}
.note{margin:0;max-width:78ch;font-size:13.5px;color:var(--muted)}
.top .note{color:var(--ink);border-left:3px solid var(--fill);padding-left:10px}
.sheet{background:var(--surface);border:1px solid var(--line);border-radius:8px;min-width:0;scroll-margin-top:16px}
.sheet>header,.sheet>summary{display:flex;flex-wrap:wrap;gap:2px 14px;align-items:baseline;padding:9px 16px;font-size:13px}
.sheet>header,.sheet[open]>summary{border-bottom:1px solid var(--line)}
.sheet>summary{cursor:pointer;list-style:none}
.sheet>summary::-webkit-details-marker{display:none}
.sheet>summary::before{content:"+";font:600 14px/1 var(--mono);color:var(--order);width:10px}
.sheet[open]>summary::before{content:"\\2212"}
.who{font-weight:600}
.what{color:var(--muted);min-width:0}
.size{margin-left:auto;color:var(--muted);font-variant-numeric:tabular-nums;white-space:nowrap}
.sheet>.note{padding:8px 16px 0}
.prompt{font:13px/1.62 var(--mono);padding:12px 16px 16px;overflow-wrap:anywhere}
.ln{white-space:pre-wrap;min-height:1.62em}
.blk{border-left:2px solid var(--base);padding-left:12px;margin:5px 0}
.blk.k-order{border-left-color:var(--order)}
.blk.k-fill{border-left-color:var(--fill);background:var(--fill-tint);padding:3px 8px 3px 12px;border-radius:0 5px 5px 0}
.chips{display:flex;flex-wrap:wrap;gap:0 7px;font:600 10.5px/1.6 var(--mono);letter-spacing:.03em;
  user-select:none;-webkit-user-select:none}
.chip{color:var(--base)}
.chip.k-order{color:var(--order)}
.chip.k-fill{color:var(--fill)}
.chips .sep{color:var(--muted);font-weight:400}
.ed{color:var(--fill);font-weight:500}
.in{border-radius:3px}
.in.k-fill{background:var(--fill-tint)}
.in.k-order{background:var(--order-tint)}
.in>.chip{font:600 10px/1 var(--mono);letter-spacing:.03em;margin-right:6px;user-select:none;-webkit-user-select:none}
.plain .chips,.plain .in>.chip,.plain .in>.ed{display:none}
.plain .blk{border-left:0;padding:0;margin:0;background:none}
.plain .in{background:none}
.answer{border-left:3px solid var(--answer);background:var(--answer-tint);border-radius:0 8px 8px 0;
  padding:9px 16px 12px;min-width:0}
.answer>header{display:flex;flex-wrap:wrap;gap:2px 14px;align-items:baseline;font-size:13px;margin-bottom:6px}
.answer .who{color:var(--answer)}
.raw{font:13px/1.62 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}
.raw b{font-weight:600}
.env{border:1px dashed var(--base);border-radius:8px;padding:10px 16px 14px;min-width:0;display:flex;flex-direction:column;gap:10px}
.env>header{font-size:13px;font-weight:600}
.kv{margin:0;display:grid;grid-template-columns:150px minmax(0,1fr);gap:4px 14px;font-size:13.5px}
.kv>span{color:var(--muted)}
.kv code,.flow code{overflow-wrap:anywhere}
.obs{font:13px/1.62 var(--mono);white-space:pre-wrap;overflow-wrap:anywhere;background:var(--surface);
  border:1px solid var(--line);border-radius:6px;padding:10px 14px}
.flow{list-style:none;margin:0;padding:0;counter-reset:step;background:var(--surface);border:1px solid var(--line);border-radius:8px}
.flow li{counter-increment:step;display:grid;grid-template-columns:26px minmax(0,1fr);gap:0 10px;padding:11px 16px;
  border-top:1px solid var(--line)}
.flow li:first-child{border-top:0}
.flow li::before{content:counter(step);font:600 13px/1.7 var(--mono);color:var(--order)}
.flow .t{font-weight:600}
.flow .d{color:var(--muted);font-size:13.5px;max-width:78ch}
.flow code{display:block;margin-top:4px;color:var(--ink)}
.scroll{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;vertical-align:top;padding:8px 14px;border-top:1px solid var(--line)}
thead th{border-top:0;font-weight:600;font-size:12.5px;color:var(--muted);white-space:nowrap}
td:first-child{white-space:nowrap}
table.refusals td:first-child{white-space:normal;min-width:130px}
table.refusals td{min-width:220px}
@media (max-width:1000px){
  .wrap{grid-template-columns:minmax(0,1fr);gap:18px}
  .rail{position:static;max-height:none}
  .kv{grid-template-columns:minmax(0,1fr)}
  .blk{padding-left:8px}
  td:first-child{white-space:normal}
}
"""
