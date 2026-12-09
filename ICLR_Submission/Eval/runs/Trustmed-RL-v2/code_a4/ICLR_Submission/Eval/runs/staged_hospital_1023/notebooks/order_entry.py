"""order_entry.py — the order of a workup turn, written from the doctor's reasoning alone.

    import stepper as st
    import category_only as co
    import order_entry as oe

    co.setup("PMC3717428", max_categories=2)
    co.use_prompt(CATEGORY_PROMPT)
    oe.on(show=True)            # from here on; oe.off() takes it out again

WHAT IT DOES. The doctor answers a workup turn with <reasoning> and one <action>. When that action is an order of
tests, a second, short request — the order-entry step — reads the REASONING ONLY (plus the 82 catalogue lines and the
categories already used) and names at most `max_categories` catalogue categories. Those names take the place of the
category list the doctor wrote; the reasoning stays as it is. Everything after that is the environment as before.

    doctor wrote:   order_tests: Laboratory/Endocrinology, Laboratory/Enzymes and metabolic chemistry, ...
    its reasoning:  "... Therefore I will order an ECG plus basic laboratory studies."
    ordered:        order_tests: Physiologic/Cardiac rhythm testing, Laboratory/Hematology

When the step names nothing (the reasoning asks for no test, the request failed, every name it gave is already used),
the doctor's own action stands. Other actions (examination, consultation, final diagnosis) and every other agent are
never touched, and outside the category-only order (category_only.py) the step does nothing at all.

WHO CHOOSES. By default the doctor model itself, asked with ORDER_ENTRY_PROMPT at temperature 0, its output restricted
by the server to the catalogue names (SCHEMA). Any other chooser — a trained model — plugs in as
`oe.on(chooser=f)` with `f(reasoning, catalogue, state) -> Entry`.

HOW. Nothing in stepper.py, category_only.py or Eval/code is edited: `on()` wraps `stepper._REAL["complete"]`, the one
function every live model call goes through. The tape records the answer as handed to the environment (the rewritten
action), so a replay calls no model and gives the same turn; what the doctor wrote is in `oe.LOG` and in the log file.

Names of stepper.py / category_only.py this file uses — renaming one breaks it: st._REAL, st._ST, st._text_of, st.S, st.G,
co.LEVEL; of a tape row: step, n_messages, raw.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import jinja2

import stepper as st
import category_only as co

S, G = st.S, st.G

# The whole message of the order-entry step, as the model gets it (a Jinja text; the five fields are filled per turn).
ORDER_ENTRY_PROMPT = """You are the order-entry clerk of a hospital. A doctor has written the reasoning below and is about to order tests.
Turn the tests the doctor says they will order NOW into category names of the hospital order catalogue.

Rules
- Use only category names of the catalogue, written exactly as they stand before the dash.
- A test belongs to the category whose description covers it. Go by the description, never by a similar-looking name.
- Keep the doctor's own priority: the test the doctor calls most important comes first, then the order in which the doctor names them.
- Name at most {{ max_categories }} categories.
- Never name a category listed under "Already used". A category listed under "May be ordered again" may be named when the doctor wants its next result.
- A test the doctor only mentions for later ("if this is negative, then ...") is not ordered now.
- If the reasoning names no test to order now, answer with an empty list. Never add a test the doctor did not ask for.

Catalogue (category name — what it covers)
{{ catalogue }}

Already used
{{ used }}

May be ordered again
{{ again }}

Doctor's reasoning
{{ reasoning }}

Answer with JSON only: {"categories": ["<category name>", ...]}
"""
INPUT = "whole"            # "whole": the whole reasoning · "tail": its last TAIL_CHARS characters
TAIL_CHARS = 1200
SCHEMA = True              # ask the server to restrict the answer to the catalogue names (turned off by a 400)
MAX_TOKENS = 120
TIMEOUT = 60
LOG: list[dict] = []       # one row per order answer the step looked at, in this process

MARK = "Already used (inadmissible, never repeat):"
_LINE = re.compile(r"(?m)^([A-Z][A-Za-z ]*/[^—–\n]+?)[ \t]+[—–][ \t]+(\S.*)$")
_TAGS = re.compile(r"</?(?:think|thinking|reasoning)>", re.I)
_JINJA = jinja2.Environment(undefined=jinja2.StrictUndefined, keep_trailing_newline=True)


@dataclasses.dataclass(frozen=True)
class State:
    used: tuple[str, ...]      # categories already ordered in this workup
    again: tuple[str, ...]     # of those, the ones with later results on record: they may be ordered again
    cap: int                   # categories per order


@dataclasses.dataclass(frozen=True)
class Entry:
    names: tuple[str, ...]     # what the chooser named, in its order
    answer: str                # its raw answer
    seconds: float
    error: str | None
    schema: bool | None = None  # this answer was asked with the restricted format (None: not asked by translate)
    requests: int = 0           # model requests this answer took (translate: 1, or 2 when the format was refused)
    unknown: tuple[str, ...] = ()   # names in the answer that are no catalogue name (left out of `names`)


Chooser = Callable[[str, dict, State], Entry]


# --- reading the doctor's prompt and answer -------------------------------------------------------------------------
def catalogue(prompt_text: str) -> dict[str, str]:
    """{category name: its description}, in the order of the prompt: the lines `L1/L2 — description`."""
    out: dict[str, str] = {}
    for m in _LINE.finditer(prompt_text):
        out.setdefault(m.group(1).strip(), m.group(2).strip())
    return out


def _text(message: dict) -> str:
    if "content" not in message and "text" in message:          # a message as a tape stores it
        return str(message.get("text") or "")
    return st._text_of(message.get("content"))


def prompt_of(messages: Sequence[dict]) -> str:
    """The workup prompt among the messages of one request: the last user message that holds the state block. On a
    second or third answer of a turn the last message is only the refusal; the prompt is the first one."""
    for m in reversed(list(messages)):
        if m.get("role") == "user":
            text = _text(m)
            if MARK in text:
                return text
    return ""


def state_of(prompt_text: str, pairs: Sequence[str], cap: int) -> State:
    """What the state block of the prompt says is used, and what may be ordered again."""
    at = prompt_text.rfind(MARK)
    if at < 0:
        return State((), (), int(cap))
    block = prompt_text[at + len(MARK):].lstrip("\n").split("\n\n", 1)[0]
    spelled = {p.lower(): p for p in pairs}
    used: list[str] = []
    again: list[str] = []
    for line in block.split("\n"):
        later = line.startswith("Later results on record")
        if later:
            part = line.rsplit("order_tests:", 1)[1] if "order_tests:" in line else ""
            part = re.sub(r"\([^)]*\)", "", part).split(";", 1)[0]
        else:
            m = re.search(r"order_tests:([^;]*)", line)
            part = m.group(1) if m else ""
        into = again if later else used
        for name in part.split(","):
            pair = spelled.get(name.strip().lower())
            if pair and pair not in into:
                into.append(pair)
    return State(tuple(used), tuple(again), int(cap))


def reasoning_of(raw: str) -> str:
    """The doctor's reasoning: the first reasoning block, or everything before the action when the block is not closed."""
    m = S.THINK_RE.search(raw)
    if m:
        return m.group(1).strip()
    at = raw.lower().find("<action>")
    return _TAGS.sub("", raw if at < 0 else raw[:at]).strip()


# --- the request ----------------------------------------------------------------------------------------------------
def build_prompt(reasoning: str, cat: dict[str, str], state: State) -> str:
    text = reasoning if INPUT == "whole" else reasoning[-int(TAIL_CHARS):]
    return _JINJA.from_string(ORDER_ENTRY_PROMPT).render(
        catalogue="\n".join(f"{name} — {says}" for name, says in cat.items()),
        used=", ".join(state.used) or "(none)", again=", ".join(state.again) or "(none)",
        reasoning=text.strip(), max_categories=state.cap)


def schema(pairs: Sequence[str], cap: int) -> dict:
    """`response_format` of chat.completions: {"categories": [...]} with every item one of the catalogue names."""
    return {"type": "json_schema", "json_schema": {"name": "order", "strict": True, "schema": {
        "type": "object",
        "properties": {"categories": {"type": "array", "items": {"type": "string", "enum": list(pairs)}, "maxItems": int(cap)}},
        "required": ["categories"], "additionalProperties": False}}}


def clean(names: Sequence[Any], pairs: Sequence[str], state: State) -> tuple[str, ...]:
    """Catalogue names only (as the catalogue spells them), once each, none that is used unless it may be ordered
    again, at most `cap`, in the order given."""
    spelled = {p.lower(): p for p in pairs}
    out: list[str] = []
    for n in names:
        pair = spelled.get(str(n).strip().lower())
        if pair and pair not in out and (pair not in state.used or pair in state.again):
            out.append(pair)
    return tuple(out[: state.cap])


def parse_answer(answer: str) -> list | None:
    """The `categories` list of the first JSON object in the answer. None when the answer holds no such list, or the
    list holds anything but text (`[null]`): an answer that cannot be read is not the same as an answer that names
    nothing."""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", answer or ""):
        try:
            obj, _ = decoder.raw_decode(answer, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict):
            cats = obj.get("categories")
            return cats if isinstance(cats, list) and all(isinstance(c, str) for c in cats) else None
    return None


def read_answer(answer: str, pairs: Sequence[str], state: State) -> tuple[str, ...]:
    """The `categories` list of the first JSON object in the answer, cleaned. Anything else: nothing."""
    cats = parse_answer(answer)
    return clean(cats, pairs, state) if cats is not None else ()


def rewrite(raw: str, names: Sequence[str]) -> str:
    """The doctor's answer with the content of its first <action> replaced by an order of `names`."""
    m = S.ACTION_RE.search(raw)
    if not m:
        return raw
    return raw[:m.start(1)] + "order_tests: " + ", ".join(names) + raw[m.end(1):]


_ABOUT_FORMAT = re.compile(r"response_format|json_schema|guided|grammar|structured", re.I)


def translate(client: Any, model: str, reasoning: str, cat: dict[str, str], state: State) -> Entry:
    """One request to `model`: the reasoning in, category names out. Never raises.

    The Entry says how it was asked (`schema`) and how many requests it took. The restricted format is given up, for
    the rest of the process, only when the server refuses a request BECAUSE of the format (a 400 that names it): any
    other failure, a too long prompt for one, is an error of this answer and changes nothing. Call probe() before a
    run so that the format is settled before the first answer that counts."""
    global SCHEMA
    pairs = tuple(cat)
    started = time.time()
    asked_with, requests = bool(SCHEMA), 0

    def spent() -> float:
        return round(time.time() - started, 2)

    try:
        kw = dict(model=model, messages=[{"role": "user", "content": build_prompt(reasoning, cat, state)}],
                  temperature=0, max_tokens=int(MAX_TOKENS), timeout=TIMEOUT)
        try:
            requests += 1
            reply = client.chat.completions.create(**kw, **({"response_format": schema(pairs, state.cap)} if asked_with else {}))
        except Exception as exc:                                      # noqa: BLE001
            if not (asked_with and getattr(exc, "status_code", None) == 400 and _ABOUT_FORMAT.search(str(exc))):
                raise
            SCHEMA = asked_with = False
            print(f"order entry: the server refused the restricted answer format ({str(exc)[:160]}); asking without it from now on")
            requests += 1
            reply = client.chat.completions.create(**kw)
        answer = reply.choices[0].message.content or ""
        cats = parse_answer(answer)
        if cats is None:
            return Entry((), answer, spent(), "unreadable answer", asked_with, requests)
        listed = {p.lower() for p in pairs}
        unknown = tuple(c for c in cats if c.strip().lower() not in listed)
        return Entry(clean(cats, pairs, state), answer, spent(), None, asked_with, requests, unknown)
    except Exception as exc:                                          # noqa: BLE001
        return Entry((), "", spent(), f"{type(exc).__name__}: {exc}"[:400], asked_with, requests)


def probe(client: Any, model: str) -> dict:
    """One small request that settles, before a run, whether the server takes the restricted answer format."""
    cat = {"Physiologic/Cardiac rhythm testing": "12-lead electrocardiogram (ECG)", "Laboratory/Hematology": "Complete blood count (CBC)"}
    e = translate(client, model, "The rhythm is the open question. I will order an ECG now.", cat, State((), (), 2))
    return {**config(), "names": list(e.names), "answer": e.answer, "error": e.error, "seconds": e.seconds, "requests": e.requests}


# --- in the environment ---------------------------------------------------------------------------------------------
def is_order(raw: str) -> bool:
    """The environment reads this answer as an order of tests: `order_tests:` and every spelling it takes for it
    (staged_consult._order_payload). The one test the wrapper, replay.py and e2_report.py share."""
    return G._order_payload(raw or "") is not None


def _in_force(agent: Any, raw: str) -> bool:
    return bool(st._ST.get("ready")) and st._ST.get("order_level") == co.LEVEL \
        and getattr(agent, "name", None) == "doctor" and is_order(raw)


def reconcile(said: Sequence[dict], taped: Sequence[dict]) -> tuple[dict[int, dict], list[dict]]:
    """Which log row belongs to which taped answer: ({index into `taped`: its log row}, the log rows on no tape).

    A row and a taped answer belong together when the turn, the number of messages of the request (which answer of
    the turn it is) and the text handed on are the same. When several rows fit one answer, the LAST is its row: a
    run that stopped between writing the log and writing the tape asks that step again when it is started again, so
    an earlier row with the same key is an answer that was never used."""
    by_key: dict[tuple, list[dict]] = {}
    for x in said:
        by_key.setdefault((x.get("step"), x.get("n_messages"), x.get("out_sha256")), []).append(x)
    mine: dict[int, dict] = {}
    for i, r in enumerate(taped):
        key = (r.get("step"), r.get("n_messages"), hashlib.sha256((r.get("raw") or "").encode("utf-8")).hexdigest()[:12])
        if by_key.get(key):
            mine[i] = by_key[key].pop()
    return mine, [x for rows in by_key.values() for x in rows]


def wrap(complete: Callable, *, chooser: Chooser | None = None, log: Path | None = None, show: bool = False) -> Callable:
    """`complete` (the function every live model call goes through) with the order-entry step after it."""

    def order_entry(agent, messages, pmcid, phase, step=None):
        raw = complete(agent, messages, pmcid, phase, step)
        if not isinstance(raw, str) or not _in_force(agent, raw):
            return raw
        prompt = prompt_of(messages)
        cat = catalogue(prompt) if prompt else {}
        if not cat:
            return raw
        m = S.ACTION_RE.search(raw)
        row = {"pmcid": pmcid, "phase": phase, "step": step, "n_messages": len(messages),
               "doctor_action": " ".join(m.group(1).split()) if m else "",
               "names": [], "kept": "doctor", "used": [], "again": [], "answer": "", "seconds": 0.0, "error": None,
               "schema": None, "requests": 0, "unknown": []}
        out = raw
        try:
            state = state_of(prompt, tuple(cat), st._ST["caps"][0])
            row.update(used=list(state.used), again=list(state.again))
            reasoning = reasoning_of(raw)
            entry = chooser(reasoning, cat, state) if chooser else translate(agent.client, agent.model, reasoning, cat, state)
            names = clean(entry.names, tuple(cat), state)
            listed = {p.lower() for p in cat}
            row.update(names=list(names), answer=entry.answer, seconds=entry.seconds, error=entry.error,
                       schema=getattr(entry, "schema", None), requests=getattr(entry, "requests", 0),
                       unknown=list(getattr(entry, "unknown", ()))
                       or [str(n) for n in entry.names if str(n).strip().lower() not in listed])
            if names:
                out = rewrite(raw, names)
                row["kept"] = "entry"
        except Exception as exc:                                      # noqa: BLE001 — the workup goes on with the doctor's action
            row["error"] = f"{type(exc).__name__}: {exc}"[:400]
        # what goes on to the environment and onto the tape: a log row whose text is on no tape was never used (reconcile)
        row["out_sha256"] = hashlib.sha256(out.encode("utf-8")).hexdigest()[:12]
        LOG.append(row)
        if log is not None:
            with Path(log).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        if show:
            said = ", ".join(row["names"]) if row["kept"] == "entry" else f"the doctor's own ({row['error'] or 'nothing named'})"
            print(f"order entry | doctor wrote: {row['doctor_action'][:200]} | ordered: {said}")
        return out

    order_entry._order_entry_inner = complete
    return order_entry


def on(*, chooser: Chooser | None = None, log: Path | None = None, show: bool = False) -> None:
    """Put the step in force, in this process, until off() (a new co.setup does not take it out)."""
    if not st._ST.get("ready") or st._ST.get("order_level") != co.LEVEL:
        raise RuntimeError("run co.setup(case) first")
    off()
    st._REAL["complete"] = wrap(st._REAL["complete"], chooser=chooser, log=log, show=show)


def off() -> None:
    inner = getattr(st._REAL["complete"], "_order_entry_inner", None)
    if inner is None:
        return
    if S.LLMAgent.complete is st._REAL["complete"]:        # stepper.teardown() hands _REAL["complete"] back to the class
        S.LLMAgent.complete = inner
    st._REAL["complete"] = inner


def config() -> dict:
    """The setting in force, for the records: a result belongs to one of these."""
    return {"input": INPUT, "tail_chars": TAIL_CHARS, "schema": SCHEMA,
            "prompt_sha256": hashlib.sha256(ORDER_ENTRY_PROMPT.encode("utf-8")).hexdigest()[:12]}
