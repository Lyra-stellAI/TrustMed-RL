"""stepper.py — one episode of the staged environment, one turn at a time, on a tape.

The notebook beside this file (`doctor_turn_by_turn.ipynb`) drives it. Nothing under Eval/code is edited: the
frozen episode loop (`sp_consult.run_episode` behind `staged_consult`'s wrapper, built by `run_baseline`'s
contract exactly as `scripts/run_gigpo_luna.sh` builds it) runs as it is. What this module adds:

THE TAPE. Every answer of a model — doctor or patient — is appended to `<session>/tape.jsonl` the moment it
arrives, and a marker line follows each finished turn. The environment is deterministic given those answers, so

    resume    run the loop again and answer its calls from the tape (no model is called); go live where it ends
    re-run    set the tape's tail aside (`branches/`), go live from that turn
    try       the same on a copy of the tape that is not kept (the answers are saved under `trials/`)

A marker holds a hash of what the environment did with the turn's answers. A replay that asks for a different
call than the tape holds, or produces a different marker, stops and says so: the code or the settings changed
since that turn was recorded.

THE PROMPTS. `setup()` takes a snapshot of every prompt text the modules hold after the launcher's own install
("frozen"). `apply(ns)` puts a notebook's texts and functions in their place, in this process only:

    texts       module constants (sp_consult.WORKUP_MENU_C3, ...), under prompts.py's names
    pieces      AUX_TESTS_RULES / ORDER_TESTS_LINE / RESULT_RULE — the parts of the rules and of the menu that
                describe how a test is ordered, cut out of their templates so each has its own cell
    functions   render_test_menu (the category menu), render_test_lists (the lists a doctor is shown for the
                categories it named), rejection_message (what a refused answer is told)
    REWRITES    [(regex, replacement)] applied to every message sent to the doctor — for wording that sits
                inline in the frozen loop

THE ORDER OF A TEST. In the frozen code an order takes two answers inside one turn: the categories, then — after
ONE message that lists the tests of every category named — the tests. A prompt set that defines
TEST_CHOICE_PROMPT (a Jinja template) changes the second half, in this process only:

    one prompt per category   the turn's context first (the fields of WORKUP_TEMPLATE, as the frozen code filled
                them for this turn), then the tests of that one category
    asked at the same time    one request per category, each a conversation of its own; an answer the
                environment's rules refuse is asked again in its own conversation, up to the answers a call takes
    one order                 the answers are written into one `order_tests: L1/L2: test, test; L1/L2: test` action
                and handed to the frozen loop, which checks and runs it as it runs any order
    a test named at once      an answer that already writes a test with its category — `order_tests:
                Imaging/Radiography: Chest radiograph` — is run as it stands: the name is looked up on the list
                of that category (FIND_TESTS, `find_test`), the frozen loop is handed the order in the list's own
                words, and no test prompt is sent for that category. A category named alone, or with a name its
                list holds nothing for, gets its test prompt. A name in an answer to a test prompt is looked up
                the same way

Every per-category answer is a line of the tape (`sub`: category, attempt), so a turn resumes and replays in the
middle of an order too; what a lookup found is on the tape with the answer (`found`, `handed`), so a turn replays
as it was read when it was recorded, and a turn recorded before the lookup existed replays without it.
TEST_CHOICE_RECAP is what the turn's own conversation keeps in place of the lists. How many categories an order
takes and how many tests a category are the launcher's own settings (`setup(max_categories=, max_tests=)`).

SEARCH. Off unless `setup(search_url=...)` names a medical-search server; the environment then takes
`search: <question>` at a workup turn, as in the paper's runs (3 a case, each one of the turn budget). `search("up")`
starts one on this machine and returns its address (scripts/search_live.py, no rented box): PubMed and Wikipedia
live, StatPearls from the archive on this disk. CATEGORY_PROMPT is told how many searches are left and how many
were made (`searches_left`, `searches_done`). A search is the environment's own request, not a line of the tape:
a replay asks the server again, which answers a repeated question with the answer it kept. A turn's marker holds
the hash of the result, so a replay that gets another one says so; a search that brings nothing back (no server,
no source answering) stops the step and is not recorded.

A record made here carries `meta.notebook` (prompt-set hash, which texts differ from frozen, how the tests of an
order were asked, which test names were looked up). It is never a frozen-contract record once a text differs.

Needs: scripts/run_luna.py (the order audit), scripts/score_orders.py (the scores).
"""
from __future__ import annotations

import contextlib
import copy
import difflib
import hashlib
import inspect
import io
import json
import logging
import os
import re
import shutil
import string
import subprocess
import sys
import textwrap
import threading
import time
import types
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent                 # runs/staged_hospital_1023/notebooks
ROOT = HERE.parent                                     # runs/staged_hospital_1023
EVAL = ROOT.parents[1]                                 # Eval
CODE = EVAL / "code"
SCRIPTS = ROOT / "scripts"
BOX = ROOT / ".box"                                    # the rented box: vllm_key.txt, box_addr.txt, instance.txt
SESSIONS = HERE / "sessions"
ROOT_ENV = EVAL.parents[1] / ".env"                    # D:/Trustmed-RL/.env — OPENAI_API_KEY2 is the patient's key
_MTIME = os.path.getmtime(__file__)                    # this file as the kernel loaded it: stale()

sys.dont_write_bytecode = True
os.environ.setdefault("TRUSTMED_PANEL_DIR", str(EVAL.parent / "Image"))      # read by sp_consult at import
for _p in (str(SCRIPTS), str(CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sp_consult as S                      # noqa: E402
import staged_consult as G                  # noqa: E402
import sp_consult_baseline as B             # noqa: E402
import run_luna as L                        # noqa: E402  (audit, _slim; its main() is never called here)
import score_orders as SC                   # noqa: E402

DOCTOR_MODEL = "qwen3-vl-8b-gigpo-seed2-v7-nocov-s256"
DOCTOR_URL = "http://127.0.0.1:18000/v1"
SEARCH_URL = "http://127.0.0.1:8130"                     # search("up"): the medical-search server of this machine
PATIENT_MODEL = "gpt-6-luna"
SEED = 20260814
PROFILES = {"hospital": ROOT / "data" / "staged_profiles.jsonl",
            "pair": EVAL / "runs" / "staged_course_1023" / "data" / "staged_profiles.jsonl"}
COARSE = ROOT / "data" / "hospital_catalog_coarse.json"
PATIENT_NO_TEMPERATURE = re.compile(r"^gpt-6")          # see run_luna.py: gpt-6-luna takes the default only
TERMINAL = ("final_diagnosis", "defer_to_human")
REJECTED = re.compile(r"\ARejected: (?P<err>.*)\. Output your <reasoning> and one corrected <action> only\.\Z", re.S)
FROZEN_REJECTION = "Rejected: {err}. Output your <reasoning> and one corrected <action> only."
# what the doctor is told when a search brought nothing back: the frozen client when the server did not answer
# ("search failed: ..."), the server when none of its sources did ("Search failed (...); rely on your own knowledge.")
SEARCH_FAILED = re.compile(r"\A<information>\s*search failed", re.I)
KEPT = "(kept from the tape)"               # the model of an answer a trial took over from the tape (try_turn keep_order)

_REAL = {"create": S.LLMAgent._create, "complete": S.LLMAgent.complete, "env_init": G.StagedEnv.__init__,
         "make": G._make_run_episode, "listing": G.render_listing, "test_menu": S.test_menu,
         "workup_prompt": S.render_workup_prompt}
_ST: dict[str, Any] = {}                    # setup(): cfg, row, doctor, patient, args, frozen texts, ...
_ACTIVE: list[Any] = [None]                 # the session whose episode is running
_X = types.SimpleNamespace(listing=None, probed=0.0)       # the episode's own thread
_TL = threading.local()                     # the calling thread: sent / attempts / usage of the request under way
HOOKS: dict[str, Any] = {"rejection": None, "rewrites": []}

# notebook name -> (module, attribute, kind). "template": the frozen code calls .format on it, so its {fields}
# are fixed; "raw": sent as written.
TEXTS = (
    ("PATIENT_PROMPT", S, "PATIENT_PROMPT", "raw"),
    ("HISTORY_TEMPLATE", S, "HISTORY_TEMPLATE", "template"),
    ("HISTORY_MENU", S, "HISTORY_MENU_C3", "template"),
    ("HISTORY_ASK_LINE", S, "HISTORY_ASK_LINE_C3", "template"),
    ("FINAL_DX_LINE", S, "FINAL_DX_LINE_C3", "raw"),
    ("FINAL_DX_NOTE_HISTORY", S, "FINAL_DX_NOTE_HISTORY_C3", "raw"),
    ("BEGIN_WORKUP_LINE", S, "BEGIN_WORKUP_LINE_C3", "raw"),
    ("WORKUP_TEMPLATE", S, "WORKUP_TEMPLATE_V3", "template"),
    ("WORKUP_RULES_FULL", S, "WORKUP_RULES_FULL", "raw"),
    ("WORKUP_RULES_BRIEF", S, "WORKUP_RULES_BRIEF", "raw"),
    ("INTEGRITY_LINE", S, "INTEGRITY_LINE_V3", "raw"),
    ("WORKUP_MENU", S, "WORKUP_MENU_C3", "template"),
    ("ABSTENTION_LINES", S, "DEFER_LINE_C3", "raw"),
    ("BRACKET_NOTE", S, "BRACKET_NOTE_C3", "raw"),
    ("ABSTENTION_GUIDANCE", S, "DEFER_GUIDANCE_C3", "raw"),
    ("GATE_TEMPLATE", S, "GATE_TEMPLATE_C3", "template"),
    ("CONCLUDE_TEMPLATE", S, "CONCLUDE_TEMPLATE_V3", "template"),
    ("CONCLUDE_MENU", S, "CONCLUDE_MENU_C3", "template"),
)
PIECES = {"AUX_TESTS_RULES": ("WORKUP_RULES_FULL", "{aux_tests_rules}"),
          "ORDER_TESTS_LINE": ("WORKUP_MENU", "{order_tests_line}"),
          "RESULT_RULE": ("WORKUP_MENU", "{result_rule}")}
FUNCTIONS = ("render_test_menu", "render_test_lists", "rejection_message")
# step 2 of an order asked one category at a time (Jinja templates; the frozen wording has neither)
CHOICE_TEXTS = ("TEST_CHOICE_PROMPT", "TEST_CHOICE_RECAP")
# step 1 of an order, and every other workup turn: the whole workup prompt as ONE text (a Jinja template), sent in
# place of WORKUP_TEMPLATE and everything it holds. With it in force none of UNDER_CATEGORY reaches the model.
CATEGORY_TEXT = "CATEGORY_PROMPT"
UNDER_CATEGORY = ("WORKUP_TEMPLATE", "WORKUP_RULES_FULL", "WORKUP_RULES_BRIEF", "INTEGRITY_LINE", "WORKUP_MENU",
                  "AUX_TESTS_RULES", "ORDER_TESTS_LINE", "RESULT_RULE", "TOOLS", "render_test_menu")
# what the frozen code fills into WORKUP_TEMPLATE at every workup turn: the context a test-choice prompt can show
CONTEXT_FIELDS = ("rules_module", "action_menu", "history_facts", "workup_log", "used_line", "awaiting_line",
                  "remaining_workup_turns", "integrity_module")
_MARKED = "".join(f"\x1e{name}\x1f{{{name}}}" for name in CONTEXT_FIELDS) + "\x1e"
# the one refusal of a test-choice answer the environment has no sentence for: another action than an order
# (how the answer is written is the prompt's business: rejection_message ends with that shape, CHOICE_TAIL)
CHOICE_VERB_ERR = "this step chooses the tests of {category} only: answer with tests of its list, or none"
NONE_WORD = r"(?:none|no test|nothing)\.?"
# what the environment itself says — fixed wording, shown in the notebook for reference, not patched: code keys
# on these sentences (the refusal classes, the stage logic)
READ_ONLY = (("NO_LATER_LINE", G), ("ANSWERED_LINE", G), ("COURSE_LINE", G), ("RESPONSE_LINE", G),
             ("AFTER_COURSE", G), ("PRIOR_SECTION", G), ("ASK_SHAPE_ERR", S), ("SINGLE_DX_ERR", S),
             ("TERMINAL_BRACKET_ERR", S), ("ABSTENTION_PHASE_ERR", S), ("HISTORY_FINAL_PHASE_ERR", S),
             ("CHOICE_VERB_ERR", sys.modules[__name__]))


class _Signal(BaseException):               # BaseException: the frozen loop's `except Exception` never eats one
    pass


class _Captured(_Signal):
    pass


class _Pause(_Signal):
    pass


class _Diverged(_Signal):
    pass


class _LiveFailed(_Signal):
    pass


# --- helpers ----------------------------------------------------------------------------------------------------
def _sha(obj: Any, n: int = 12) -> str:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def _one(text: Any, limit: int = 0) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if limit <= 0 or len(text) <= limit else text[:limit] + "…"


def _fmt(label: str, text: Any, limit: int = 0, width: int = 118) -> str:
    lines = textwrap.wrap(_one(text, limit), width - 11) or [""]
    return "\n".join(f"  {label if i == 0 else '':<8} {ln}" for i, ln in enumerate(lines))


def _read_env(path: Path, name: str) -> str | None:
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(name + "="):
            return line.split("=", 1)[1].strip().strip("\"'") or None
    return None


def _fields(template: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(template) if f}


def _jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


# --- the seams ---------------------------------------------------------------------------------------------------
def _create(self, kwargs: dict):
    if self.name == "patient" and PATIENT_NO_TEMPERATURE.match(str(self.model)) and "temperature" in kwargs:
        kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
    _TL.sent = {k: v for k, v in kwargs.items() if k != "messages"}
    _TL.attempts = getattr(_TL, "attempts", 0) + 1
    return _REAL["create"](self, kwargs)


def _call(agent, sent: list[dict], pmcid: str, phase: str, step: int | None) -> dict:
    """One live request, on the calling thread: the answer, and what the seams saw of it."""
    _TL.sent, _TL.attempts, _TL.usage = None, 0, None
    started = time.time()
    raw = _REAL["complete"](agent, sent, pmcid, phase, step)
    return {"raw": raw, "seconds": round(time.time() - started, 2), "attempts": getattr(_TL, "attempts", 0),
            "request": getattr(_TL, "sent", None), "usage": getattr(_TL, "usage", None)}


def _call_together(agent, asks: list[list[dict]], pmcid: str, phase: str, step: int | None) -> list[dict]:
    """Several live requests at the same time, one thread each; the results in the order asked. All or nothing:
    the first failure is raised, and whatever the other requests answer is dropped."""
    if len(asks) == 1:
        return [_call(agent, asks[0], pmcid, phase, step)]
    pool = ThreadPoolExecutor(max_workers=len(asks), thread_name_prefix="test-choice")
    futures = [pool.submit(_call, agent, sent, pmcid, phase, step) for sent in asks]
    try:
        return [f.result() for f in futures]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def _complete(self, messages: list[dict], pmcid: str, phase: str, step: int | None = None) -> str:
    ses = _ACTIVE[0]
    if ses is None:
        return _REAL["complete"](self, messages, pmcid, phase, step)
    return ses._exchange(self, messages, pmcid, phase, step)


def _env_init(self, cfg, ep, swap_pool=()):
    _REAL["env_init"](self, cfg, ep, swap_pool)
    ses = _ACTIVE[0]
    if ses is not None:
        ses._env, ses._gsession = self, getattr(G._LOCAL, "session", None)


def _make(original):
    inner = _REAL["make"](original)

    def run_episode(cfg, row, doctor, patient, *args, **kwargs):
        if _ST.get("capturing"):            # setup(): take what the launcher built, run nothing
            _ST.update(cfg=cfg, row=row, doctor=doctor, patient=patient, args=args)
            raise _Captured()
        return inner(cfg, row, doctor, patient, *args, **kwargs)
    return run_episode


def _listing(catalog, pairs, notes=None, max_categories=G.MAX_CATEGORIES, max_tests=G.MAX_TESTS,
             unlisted=(), unknown=()):
    """What the frozen wrapper puts into the turn's conversation once the doctor has named categories: the lists
    (one message for all of them) — or, where the tests are asked one category at a time, the note that they were."""
    choice = _ST.get("choice")
    if choice:
        text = _fill(choice["recap"], "TEST_CHOICE_RECAP",
                     _recap_fields(catalog, pairs, max_categories, max_tests, unlisted, unknown))
    else:
        fn = _ST.get("list_fn") or _REAL["listing"]
        text = fn(catalog, pairs, notes, max_categories, max_tests, unlisted, unknown)
    _X.listing = {"text": text, "pairs": list(pairs), "unlisted": list(unlisted), "unknown": list(unknown),
                  "notes": dict(notes or {})}
    return text


def _test_menu(menu_version: int) -> str:
    fn = _ST.get("menu_fn")
    return fn(S.test_pairs(menu_version)) if fn else _REAL["test_menu"](menu_version)


def _usage(u: dict) -> None:
    _TL.usage = {"in": u.get("input_tokens"), "cached": u.get("cached_tokens"), "out": u.get("output_tokens")}


def _workup_prompt(*args, **kwargs) -> str:
    whole = _ST.get("category")             # CATEGORY_PROMPT in force: the workup prompt is that one text
    ses = _ACTIVE[0]
    marked = _marked_turn(*args, **kwargs) if whole or ses is not None else ""
    ctx = _fields_of(marked)
    if ses is not None:
        ses._ctx = ctx
    if not whole:
        return _REAL["workup_prompt"](*args, **kwargs)
    if ctx is None:
        raise RuntimeError(f"{CATEGORY_TEXT} is filled with what a prompt-version-3 workup turn holds, and this turn "
                           "holds none of it")
    turn = inspect.signature(_REAL["workup_prompt"]).bind(*args, **kwargs).arguments
    fields = _category_fields(ctx, first=not turn.get("wk_used", 0),
                              searches=_search_state(turn["cfg"], turn.get("searches_done", 0)))
    # what the frozen code writes after its template (the identity anchor, when that is on) stays after this text
    return _fill(whole["template"], CATEGORY_TEXT, _marked(fields) if _ST.get("marking") else fields) \
        + marked.rpartition("\x1e")[2]


def _search_state(cfg: Any, done: int = 0) -> tuple[int, int]:
    """(searches the doctor may still make, searches made) at a workup turn, by the frozen rule of the search line
    (sp_consult.search_module): none to make when no search server is set, or when the case's searches are used."""
    done = int(done or 0)
    return (max(0, int(cfg.max_searches) - done) if getattr(cfg, "search_url", None) else 0), done


def _category_fields(context: dict, first: bool, searches: tuple[int, int] = (0, 0)) -> dict:
    """Everything CATEGORY_PROMPT can show: what the frozen code fills in at this turn, whether it is the first
    workup turn (the frozen code sends the rules in full then, a short reminder afterwards), the two limits, and
    the searches — `searches_left`: how many the doctor may still make (0: the environment takes no search at this
    turn), `searches_done`: how many it has made."""
    mc, mt = _ST["caps"]
    return {**context, "first_workup_turn": bool(first), "max_categories": mc, "max_tests": mt,
            "searches_left": int(searches[0]), "searches_done": int(searches[1])}


def _marked_turn(*args, **kwargs) -> str:
    """The frozen workup prompt of this turn, made from a template that is nothing but markers: what the frozen
    code fills into each field of WORKUP_TEMPLATE, with no line of that code copied here."""
    keep = S.WORKUP_TEMPLATE_V3
    S.WORKUP_TEMPLATE_V3 = _MARKED
    try:
        return _REAL["workup_prompt"](*args, **kwargs)
    finally:
        S.WORKUP_TEMPLATE_V3 = keep


def _context(*args, **kwargs) -> dict | None:
    """What the frozen code fills into WORKUP_TEMPLATE for this turn, under the template's own field names."""
    return _fields_of(_marked_turn(*args, **kwargs))


def _fields_of(marked: str) -> dict | None:
    out = {}
    for chunk in marked.split("\x1e"):
        name, sep, value = chunk.partition("\x1f")
        if sep and name in CONTEXT_FIELDS:
            out[name] = value
    return out if len(out) == len(CONTEXT_FIELDS) else None


def _text_of(content: Any) -> str:
    return L._plain(content)[0]


def _takes_category(fn: Any) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "category" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


def _reject(fn: Any, err: str, category: str | None = None) -> str:
    """A refusal as the doctor reads it. `category`: the answer refused was the choice of that category's tests."""
    return str(fn(err, category=category) if _takes_category(fn) else fn(err))


def _transform(messages: list[dict], role: str, category: str | None = None) -> list[dict]:
    """What is sent: the frozen loop's messages with the notebook's wording put in. Never touches `messages`."""
    if role != "doctor" or not (HOOKS["rejection"] or HOOKS["rewrites"]):
        return messages

    def reword(text: str, first: bool) -> str:
        m = None if first else REJECTED.match(text)
        if m and HOOKS["rejection"]:
            text = _reject(HOOKS["rejection"], m.group("err"), category)
        for pattern, repl in HOOKS["rewrites"]:
            text = re.sub(pattern, repl, text)
        return text

    out = []
    for i, m in enumerate(messages):
        if m.get("role") != "user":
            out.append(m)
            continue
        c = m.get("content")
        if isinstance(c, str):
            c = reword(c, i == 0)
        else:
            c = [({**p, "text": reword(str(p.get("text", "")), i == 0)}
                  if isinstance(p, dict) and p.get("type") == "text" else p) for p in c or []]
        out.append({**m, "content": c})
    return out


def stale() -> list[str]:
    """The engine files that changed on disk after this kernel loaded them. A kernel keeps the code it imported, so
    after such a change it has to be restarted (the sessions are on disk: nothing is lost) and the cells run from
    the top. An empty list: the kernel runs what is on disk."""
    out = []
    for name in ("stepper", "prompt_page"):
        mod = sys.modules.get(name)
        path = getattr(mod, "__file__", None)
        with contextlib.suppress(OSError):
            if path and os.path.getmtime(path) > getattr(mod, "_MTIME", 0.0) + 1:
                out.append(Path(path).name)
    return out


def probe(timeout: float = 4.0) -> str:
    """Is the doctor's endpoint answering? Returns the served model names; raises RuntimeError if not."""
    url = str(_ST.get("doctor_url") or DOCTOR_URL).rstrip("/") + "/models"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ.get('DOCTOR_API_KEY', '')}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:                                                   # noqa: BLE001
        raise RuntimeError(f"doctor endpoint {url} is not answering ({type(e).__name__}: {str(e)[:120]}). "
                           'Is the box up and the tunnel open?  st.box("status"), then st.box("up") or '
                           'st.box("tunnel")') from None
    return ", ".join(m.get("id", "?") for m in data.get("data", []))


# --- setup --------------------------------------------------------------------------------------------------------
def setup(case: str, *, order_level: str = "hospital", catalog: Path | str | None = None,
          profiles: Path | str | None = None, doctor_model: str = DOCTOR_MODEL, doctor_url: str = DOCTOR_URL,
          doctor_key: str | None = None, patient_model: str = PATIENT_MODEL, seed: int = SEED,
          max_categories: int | None = None, max_tests: int | None = None, search_url: str | None = None,
          quiet: bool = False) -> dict:
    """Build the environment for one case exactly as scripts/run_gigpo_luna.sh does, and keep its parts.

    Runs the launcher's own path (staged_consult.main -> run_baseline.main -> sp_consult.main) up to the first
    episode and stops there: the Config, the case row and the two agents are the launcher's, not a copy. Search
    is off, as in the recorded runs, unless `search_url` names a medical-search server that answers — the
    launcher's own SEARCH_URL; `search("up")` starts one on this machine and returns its address. Call again to
    change the case, the level or the list (the earlier install is undone first)."""
    serves = None
    if search_url:
        search_url = str(search_url).rstrip("/")
        serves = _search_health(search_url)
        if serves is None:
            raise RuntimeError(f"no search server answers at {search_url}: st.search(\"up\") starts the one of this "
                               "machine and returns its address")
    if _ST.get("ready"):
        teardown()
    for name in ("OPENAI_API_KEY_POOL", "TRUSTMED_DOCTOR_BATCH"):
        if (os.environ.get(name) or "").strip():
            raise RuntimeError(f"{name} is set: it routes requests around the seam the tape sits on")
    if order_level not in PROFILES:
        raise ValueError(f"order_level must be one of {sorted(PROFILES)}, not {order_level!r}")
    key = _read_env(ROOT_ENV, "OPENAI_API_KEY2")
    if key:
        os.environ["OPENAI_API_KEY"] = key                       # the patient's key, as the launcher exports it
    elif not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(f"no OPENAI_API_KEY2 in {ROOT_ENV} and no OPENAI_API_KEY in the environment")
    box_key = BOX / "vllm_key.txt"
    doctor_key = doctor_key or (box_key.read_text().strip() if box_key.is_file() else None) \
        or os.environ.get("DOCTOR_API_KEY") or os.environ.get("VLLM_API_KEY")
    if not doctor_key:
        raise RuntimeError(f"no key for the doctor's endpoint: pass doctor_key=..., or put it in {box_key}")
    os.environ["DOCTOR_API_KEY"] = doctor_key
    profiles = Path(profiles or PROFILES[order_level])
    catalog = Path(catalog or COARSE) if order_level == "hospital" else None
    out = HERE / "_setup"
    for stale in ("trajectories.jsonl",):                        # sp_consult.main skips a case it finds there
        (out / stale).unlink(missing_ok=True)
    argv = ["stepper", "--order-level", order_level]
    if catalog is not None:
        argv += ["--test-catalog", str(catalog)]
    if max_categories:
        argv += ["--max-categories", str(int(max_categories))]
    if max_tests:
        argv += ["--max-tests", str(int(max_tests))]
    argv += ["--baseline", "--doctor-model", doctor_model, "--doctor-base-url", doctor_url,
             "--patient-model", patient_model, "--profiles", str(profiles), "--out", str(out), "--limit", "1",
             "--workers", "1", "--doctor-seed", str(int(seed)), "--patient-seed", str(int(seed)),
             *(["--search-url", search_url] if search_url else []),
             "--rule-violation", "noop", "--refusal-text", "terse", "--pmcids", case]
    S.LLMAgent._create, S.LLMAgent.complete = _create, _complete
    G.StagedEnv.__init__, G._make_run_episode = _env_init, _make
    _ST.update(capturing=True, installed=True)
    saved_argv, log = sys.argv, io.StringIO()
    sys.argv = list(argv)
    try:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            G.main()
    except _Captured:
        pass
    except SystemExit as e:
        teardown()
        raise RuntimeError(f"the launcher stopped before the first episode (exit {e.code}): case {case!r} not in "
                           f"{profiles.name}, or it refused to start:\n{log.getvalue()[-1500:]}") from None
    except BaseException:
        teardown()
        raise
    finally:
        sys.argv = saved_argv
        _ST["capturing"] = False
    if "cfg" not in _ST:
        teardown()
        raise RuntimeError(f"no episode was started for {case!r}:\n{log.getvalue()[-1500:]}")
    logging.getLogger().setLevel(logging.WARNING)
    for handler in logging.getLogger().handlers:
        if isinstance(handler, logging.StreamHandler) and handler.stream is log:
            handler.setStream(sys.stderr)
    G.render_listing, S.test_menu, S.render_workup_prompt = _listing, _test_menu, _workup_prompt
    _ST["doctor"].usage_log = _ST["patient"].usage_log = _usage
    cat = G._catalog()
    _ST.update(ready=True, case=case, order_level=order_level, seed=int(seed), doctor_url=doctor_url,
               doctor_model=doctor_model, patient_model=patient_model, argv=argv[1:], log=log.getvalue(),
               catalog=cat, catalog_sha=getattr(cat, "sha", None), caps=G.order_caps())
    _ST["frozen"] = _snapshot()
    _ST.pop("frozen_probes", None)
    _ST["frozen_sha"] = apply(None, quiet=True)
    info = {"case": case, "order_level": order_level, "catalog": f"{catalog.name} ({_ST['catalog_sha']})"
            if catalog else None, "categories": len(S.test_pairs(_ST["cfg"].menu)),
            "doctor": f"{doctor_model} @ {doctor_url}", "patient": patient_model, "seed": int(seed),
            "budgets": f"{_ST['cfg'].max_asks} questions, {_ST['cfg'].max_workup_turns} workup turns, "
                       f"{_ST['cfg'].policy_retries + 1} answers per call",
            "an order": (f"at most {_ST['caps'][0]} categories, at most {_ST['caps'][1]} tests in each"
                         if cat is not None else "categories only (no third level at this order level)"),
            "prompt contract": f"prompt {_ST['cfg'].prompt_version} / contract {_ST['cfg'].prompt_contract} / "
                               f"menu {_ST['cfg'].menu}",
            "search": (f"on — {_ST['cfg'].search_url} ({', '.join(serves.get('sources') or ['sources not named'])}), "
                       f"at most {_ST['cfg'].max_searches} a case, each one of the workup turns"
                       if _ST["cfg"].search_url else "off")}
    if bool(_ST["cfg"].search_url) != bool(search_url):
        teardown()
        raise RuntimeError(f"the launcher built the environment with search {'on' if not search_url else 'off'}, "
                           f"setup() asked for it {'on' if search_url else 'off'}: its own settings changed")
    if not quiet:
        for k, v in info.items():
            print(f"{k:>16}: {v}")
    return info


def teardown() -> None:
    """Undo setup(): frozen texts back, the installs undone, the four seams back."""
    if _ST.get("frozen"):
        with contextlib.suppress(Exception):
            apply(None, quiet=True)
    with contextlib.suppress(Exception):
        G.uninstall()
    with contextlib.suppress(Exception):
        B.uninstall()
    S.LLMAgent._create, S.LLMAgent.complete = _REAL["create"], _REAL["complete"]
    G.StagedEnv.__init__, G._make_run_episode = _REAL["env_init"], _REAL["make"]
    G.render_listing, S.test_menu = _REAL["listing"], _REAL["test_menu"]
    S.render_workup_prompt = _REAL["workup_prompt"]
    _ST.clear()


def _need() -> dict:
    if not _ST.get("ready"):
        raise RuntimeError("run setup(case=...) first")
    return _ST


# --- prompts ------------------------------------------------------------------------------------------------------
def _snapshot() -> dict:
    fz: dict[str, Any] = {name: getattr(mod, attr) for name, mod, attr, _ in TEXTS}
    fz["_installed"] = dict(fz)
    level = _ST["order_level"]
    rules, course = fz["WORKUP_RULES_FULL"], "\n\n" + G.COURSE_RULES_FULL
    i = rules.find("AUXILIARY TESTS")
    if i >= 0 and rules.endswith(course):
        fz["AUX_TESTS_RULES"] = rules[i:len(rules) - len(course)]
        fz["WORKUP_RULES_FULL"] = rules[:i] + "{aux_tests_rules}" + course
    menu = fz["WORKUP_MENU"]
    cat = _ST.get("catalog")
    mc, mt = _ST["caps"]
    line = G.order_line(mc, mt, cat.example_pairs) if level == "hospital" else \
        G.order_line(mc, mt) if level == "test" else G.FROZEN_ORDER_LINE
    rule = G.HOSPITAL_RECORD_RULE if level == "hospital" else G.RECORD_RULE
    for name, text, slot in (("ORDER_TESTS_LINE", line, "{order_tests_line}"), ("RESULT_RULE", rule, "{result_rule}")):
        if menu.count(text) == 1:
            fz[name], menu = text, menu.replace(text, slot)
    fz["WORKUP_MENU"] = menu
    fz["render_test_menu"] = lambda pairs: "\n".join(
        f"  {l1}: " + ", ".join(l2s) for l1, l2s in _by_l1(pairs).items())
    fz["render_test_lists"] = _REAL["listing"]
    fz["rejection_message"] = lambda err: FROZEN_REJECTION.format(err=err)
    assert _compose(fz, fz) == fz["_installed"], "the frozen texts do not reassemble from their pieces"
    pairs = S.test_pairs(_ST["cfg"].menu)
    assert fz["render_test_menu"](pairs) == _REAL["test_menu"](_ST["cfg"].menu), "the frozen category menu differs"
    return fz


def _by_l1(pairs) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for pair in pairs:
        l1, _, l2 = pair.partition("/")
        out.setdefault(l1, []).append(l2)
    return out


def _caps_filled(text: str) -> str:
    """A piece of the order's wording with its two fields filled in: {max_categories} and {max_tests}, the limits
    setup() was given — so the wording cannot say another number than the environment enforces."""
    mc, mt = _ST["caps"]
    return text.replace("{max_categories}", str(mc)).replace("{max_tests}", str(mt))


def _compose(ns: dict, fz: dict) -> dict:
    """{name: the text that goes into the module} for the texts of `ns` (frozen where it defines none)."""
    eff = {}
    for name, _, _, _ in TEXTS:
        val = ns.get(name, fz[name])
        if not isinstance(val, str):
            raise TypeError(f"{name} must be a string, not {type(val).__name__}")
        eff[name] = val
    for piece, (host, slot) in PIECES.items():
        if piece not in fz:
            continue
        val = ns.get(piece, fz[piece])
        if not isinstance(val, str):
            raise TypeError(f"{piece} must be a string, not {type(val).__name__}")
        if slot not in eff[host]:
            raise ValueError(f"{host} has lost its {slot} slot: {piece} would be dropped")
        eff[host] = eff[host].replace(slot, _caps_filled(val))
    for name, _, _, kind in TEXTS:
        if kind != "template":
            continue
        try:
            got = _fields(eff[name])
        except ValueError as e:
            raise ValueError(f"{name}: unbalanced brace ({e}); write a literal brace as {{{{ or }}}}") from None
        extra = got - _fields(fz["_installed"][name])
        if extra:
            raise ValueError(f"{name}: unknown field(s) {sorted(extra)}; the frozen code fills only "
                             f"{sorted(_fields(fz['_installed'][name]))}")
    return eff


SAMPLE_REFUSALS = (
    "missing <reasoning> </reasoning> block; it is mandatory before the action",
    "nothing to execute: Laboratory/Endocrinology: TSH: not on the list, skipped; Laboratory/Coagulation: no test "
    "chosen from its list, skipped; Imaging/Transesophageal echocardiography: not on the menu, skipped",
    "nothing to execute: skin: already examined, skipped; Laboratory/Hematology: Platelet count: already ordered, skipped",
    "no test chosen under Laboratory/Hematology; choose 1-3 tests of each category from its list, written as "
    "'L1/L2: test, test'",
    "at most 3 test categories per action",
)


def choice_refusals(category: str) -> tuple[str, ...]:
    """The refusals an answer to the test-choice prompt of `category` can get (what `rejection_message` receives as
    err, with category=...): the parser's, the environment's own notes on what it would leave out, and the one
    sentence of this module."""
    return ("missing <reasoning> </reasoning> block; it is mandatory before the action",
            f"nothing to execute: {category}{G.ITEM_SEP}CBC: not on the list, skipped",
            f"nothing to execute: {category}: no test chosen from its list, skipped",
            f"nothing to execute: {category}{G.ITEM_SEP}Platelet count: already ordered, skipped",
            f"nothing to execute: Laboratory/Coagulation{G.ITEM_SEP}D-dimer: not a test of {category}, skipped",
            CHOICE_VERB_ERR.format(category=category))


def _probe_fns(fns: dict) -> dict:
    """What the three functions print on fixed sample input (the menu; two lists with a note, an over-the-limit
    category and an unrecognised item; the sample refusals). A function that fails here fails before any model
    is called."""
    st = _ST
    pairs = list(S.test_pairs(st["cfg"].menu))
    cat, (mc, mt) = st.get("catalog"), st["caps"]
    out: dict[str, str] = {}
    try:
        out["render_test_menu"] = str(fns["render_test_menu"](pairs))
    except Exception as e:                                                   # noqa: BLE001
        raise RuntimeError(f"render_test_menu failed on the menu's categories: {type(e).__name__}: {e}") from e
    if cat is not None:
        try:
            note = {pairs[0]: {cat.tests(pairs[0])[0]: "already used"}}
            out["render_test_lists"] = "\n=====\n".join((
                str(fns["render_test_lists"](cat, pairs[:2], note, mc, mt, [pairs[2]], ["Not a category: x"])),
                str(fns["render_test_lists"](cat, pairs[:1], None, mc, mt, [], []))))
        except Exception as e:                                               # noqa: BLE001
            raise RuntimeError(f"render_test_lists failed on sample input: {type(e).__name__}: {e}") from e
    try:
        out["rejection_message"] = "\n".join(
            [_reject(fns["rejection_message"], r) for r in SAMPLE_REFUSALS]
            + ([_reject(fns["rejection_message"], r, pairs[0]) for r in choice_refusals(pairs[0])] if cat is not None else []))
    except Exception as e:                                                   # noqa: BLE001
        raise RuntimeError(f"rejection_message failed on a sample refusal: {type(e).__name__}: {e}") from e
    return out


def _probe_choice(ns: dict) -> dict | None:
    """The two texts of the one-category-at-a-time order, compiled — None when `ns` has no TEST_CHOICE_PROMPT (or
    the order level has no third level). Both are filled in here for every category of the menu, plain and with
    every conditional line on: a misspelt field or an unclosed tag stops apply() before any model is called."""
    cat = _ST.get("catalog")
    if cat is None or ns.get("TEST_CHOICE_PROMPT") is None:
        return None
    texts = {}
    for name in CHOICE_TEXTS:
        val = ns.get(name)
        if not isinstance(val, str) or not val.strip():
            raise TypeError(f"{name} must be a text, not {type(val).__name__}" + (
                ": TEST_CHOICE_PROMPT needs it — it is what the turn's conversation keeps in place of the lists"
                if name == "TEST_CHOICE_RECAP" else ""))
        texts[name] = val
    choice = {"prompt": _template(texts["TEST_CHOICE_PROMPT"], "TEST_CHOICE_PROMPT"),
              "recap": _template(texts["TEST_CHOICE_RECAP"], "TEST_CHOICE_RECAP"), "texts": texts}
    pairs = list(S.test_pairs(_ST["cfg"].menu))
    blank = {name: f"<{name.replace('_', ' ')}>" for name in CONTEXT_FIELDS}
    for i, pair in enumerate(pairs):
        tests = cat.tests(pair)
        other = [p for p in pairs if p != pair]
        _fill(choice["prompt"], "TEST_CHOICE_PROMPT", _choice_fields(cat, _ST["caps"], pair, blank))
        _fill(choice["prompt"], "TEST_CHOICE_PROMPT", _choice_fields(
            cat, _ST["caps"], pair, blank, reasoning="<reasoning>", named=[pair] + other[:1], over_limit=other[1:2],
            not_recognised=["Not a category"], typed=["not a listed name"], written=tests[:1],
            marks={tests[0]: "already used", tests[-1]: "a later result is on record"}))
        if i < 2:
            _fill(choice["recap"], "TEST_CHOICE_RECAP", _recap_fields(cat, [pair], *_ST["caps"], [], []))
            _fill(choice["recap"], "TEST_CHOICE_RECAP", _recap_fields(
                cat, [pair] + other[:1], *_ST["caps"], other[1:2], ["Not a category", f"{pair}{G.ITEM_SEP}x"]))
    return choice


def _probe_category(ns: dict) -> dict | None:
    """CATEGORY_PROMPT compiled — None when `ns` has none. Filled in here for a first and for a later workup turn:
    a misspelt field or an unclosed tag stops apply() before any model is called."""
    text = ns.get(CATEGORY_TEXT)
    if text is None:
        return None
    if not isinstance(text, str) or not text.strip():
        raise TypeError(f"{CATEGORY_TEXT} must be a text, not {type(text).__name__}")
    template = _template(text, CATEGORY_TEXT)
    blank = {name: f"<{name.replace('_', ' ')}>" for name in CONTEXT_FIELDS}
    for first in (True, False):
        for searches in ((0, 0), (3, 0), (2, 1)):       # no search action; before the first search; after it
            _fill(template, CATEGORY_TEXT, _category_fields(blank, first, searches))
    return {"template": template, "text": text}


def frozen() -> dict:
    """The frozen prompt set as a dict `apply()` takes: texts, pieces and the three functions."""
    fz = _need()["frozen"]
    return {k: v for k, v in fz.items() if k != "_installed"}


def _source(fn: Any) -> str:
    try:
        return inspect.getsource(fn)
    except Exception:                                                        # noqa: BLE001
        code = getattr(fn, "__code__", None)
        return repr((code.co_code, code.co_consts)) if code else repr(fn)


def apply(ns: dict | None = None, *, quiet: bool = False, brief: bool = False) -> str:
    """Put the prompt texts, pieces and functions of `ns` (a notebook's globals(), or a dict) in force; whatever
    `ns` does not define is frozen. `apply(None)` is the frozen set. Returns the hash of what is in force.
    brief=True prints the notes only (a field a text lost, a stale kernel), not what is in force."""
    st = _need() if _ST.get("ready") else _ST
    fz = st["frozen"]
    ns = dict(ns or {})
    eff = _compose(ns, fz)
    for name, mod, attr, _ in TEXTS:
        setattr(mod, attr, eff[name])
    fns = {name: ns.get(name) or fz[name] for name in FUNCTIONS}
    tools = ns.get("TOOLS")
    if tools is not None:                   # the categories as tools: one text, sent under order_tests as written
        if not isinstance(tools, str) or not tools.strip():
            raise TypeError("TOOLS must be a text: one line per tool, 'L1/L2 — what it holds'")
        fns["render_test_menu"] = lambda pairs, _shown=tools.strip("\n"): _shown
    for name, fn in fns.items():
        if not callable(fn):
            raise TypeError(f"{name} must be a function, not {type(fn).__name__}")
    probes = _probe_fns(fns)
    choice = _probe_choice(ns)
    category = _probe_category(ns)
    if "frozen_probes" not in st:
        st["frozen_probes"] = _probe_fns({name: fz[name] for name in FUNCTIONS})
    st["probes"] = probes
    st["choice"] = choice
    st["category"] = category
    st["menu_fn"] = fns["render_test_menu"] if fns["render_test_menu"] is not fz["render_test_menu"] else None
    st["list_fn"] = fns["render_test_lists"] if fns["render_test_lists"] is not fz["render_test_lists"] else None
    HOOKS["rejection"] = fns["rejection_message"] if fns["rejection_message"] is not fz["rejection_message"] else None
    HOOKS["rewrites"] = [(re.compile(p) if isinstance(p, str) else p, r) for p, r in (ns.get("REWRITES") or [])]
    lost = {n: sorted(_fields(fz["_installed"][n]) - _fields(eff[n])) for n, _, _, kind in TEXTS if kind == "template"}
    st["prompt_lost"] = {n: f for n, f in lost.items() if f}
    changed = [n for n, _, _, _ in TEXTS if n in ns and ns[n] != fz[n]]
    changed += [p for p in PIECES if p in fz and p in ns and _caps_filled(ns[p]) != fz[p]]
    changed += ["TOOLS" if f == "render_test_menu" and tools is not None else f
                for f in FUNCTIONS if probes.get(f) != st["frozen_probes"].get(f)]
    if category:                            # one text takes the place of the pieces: they are not what differs
        changed = [CATEGORY_TEXT] + [n for n in changed if n not in UNDER_CATEGORY]
    changed += list(CHOICE_TEXTS) if choice else []
    changed += ["REWRITES"] if HOOKS["rewrites"] else []
    parts = [eff[n] for n, _, _, _ in TEXTS] + [probes.get(f, "") for f in FUNCTIONS] \
        + [repr([(p.pattern, r) for p, r in HOOKS["rewrites"]])] \
        + ([choice["texts"][n] for n in CHOICE_TEXTS] if choice else []) \
        + ([category["text"]] if category else [])                           # frozen has none: its hash is as before
    st.update(prompt_sha=_sha("\n\x00".join(parts)), prompt_changed=changed, prompt_ns=ns)
    if not quiet:
        if brief:
            pass
        elif changed:
            print(f"prompt set {st['prompt_sha']}: {len(changed)} piece(s) differ from frozen — " + ", ".join(changed))
        else:
            print(f"prompt set {st['prompt_sha']}: frozen — the wording of the code under Eval/code, unedited")
        if category and not brief:
            print(f"the workup prompt is {CATEGORY_TEXT}: one text, sent as written, in place of WORKUP_TEMPLATE, "
                  "the rules, WORKUP_MENU and the category menu")
        for n, f in st["prompt_lost"].items():
            print(f"  note: {n} no longer holds {', '.join('{' + x + '}' for x in f)} — that part is not shown to the model")
        if st.get("catalog") is not None:
            mc, mt = st["caps"]
            if not brief:
                print(f"an order: at most {mc} categor{'y' if mc == 1 else 'ies'}, at most {mt} test(s) in each; the tests "
                      + ("are chosen one category at a time — one prompt per category (TEST_CHOICE_PROMPT), all asked at "
                         "the same time" if choice else "of all named categories are listed in one message"
                         + (" (render_test_lists)" if st["list_fn"] else " (the frozen list message)")))
            if choice and st["list_fn"]:
                print("  note: render_test_lists is defined too and is not used: TEST_CHOICE_PROMPT takes its place")
        if stale():
            print(f"  note: {', '.join(stale())} changed on disk after this kernel loaded it — restart the kernel "
                  "to run the new version (the sessions are on disk; run the cells from the top again)")
    return st["prompt_sha"]


def changed(ns: dict | None = None) -> list[str]:
    """The names of the texts, pieces and functions that differ from frozen in the set in force."""
    return list(_need().get("prompt_changed") or [])


def diff(name: str, ns: dict) -> None:
    """Print how `ns[name]` differs from the frozen text of that name (a function: how what it prints differs)."""
    st = _need()
    fz = st["frozen"]
    if name in FUNCTIONS:
        fns = {f: (ns.get(f) or fz[f]) if f == name else fz[f] for f in FUNCTIONS}
        a = st["frozen_probes"].get(name, "").splitlines()
        b = _probe_fns(fns).get(name, "").splitlines()
        out = list(difflib.unified_diff(a, b, "frozen (on sample input)", "notebook (on sample input)", lineterm="", n=1))
        print("\n".join(out) if out else f"{name}: prints the same as frozen")
        return
    if name == "REWRITES":
        print("REWRITES:", ns.get("REWRITES") or "none (frozen has none)")
        return
    if name == "TOOLS":
        print("TOOLS: not in the frozen wording, which shows the categories by name only, in five lines. "
              "Its text is its cell.")
        return
    if name == CATEGORY_TEXT:
        print(f"{CATEGORY_TEXT}: not in the frozen wording, which puts the workup prompt together from "
              f"{', '.join(UNDER_CATEGORY[:5])} at every turn. Its text is its cell.")
        return
    if name in CHOICE_TEXTS:
        print(f"{name}: not in the frozen wording, which has no such step — there the tests of every category named "
              'are listed in ONE message (FROZEN["render_test_lists"]) and chosen in one answer. Its text is its cell.')
        return
    mine = str(ns.get(name, fz[name]))
    a, b = fz[name].splitlines(), (_caps_filled(mine) if name in PIECES else mine).splitlines()
    out = list(difflib.unified_diff(a, b, "frozen", "notebook", lineterm="", n=1))
    print("\n".join(out) if out else f"{name}: same as frozen")


def load_notebook_prompts(path: Path | str) -> dict:
    """The prompt set a notebook's cells define (the cells tagged `prompt`), without opening the notebook."""
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    mc, mt = _need()["caps"]                       # the notebook's first cell sets them and hands them to setup()
    ns: dict[str, Any] = {"stepper": sys.modules[__name__], "FROZEN": frozen(), "MAX_CATEGORIES": mc, "MAX_TESTS": mt}
    for cell in nb["cells"]:
        if cell["cell_type"] == "code" and "prompt" in (cell.get("metadata", {}).get("tags") or []):
            src = cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])
            exec(compile(src, f"<{Path(path).name} prompt cell>", "exec"), ns)       # noqa: S102
    return ns


def use_prompts(category_prompt: str, test_prompt: str, *, rest: Path | str | None = None,
                quiet: bool = False) -> str:
    """Put the two prompts of an order in force, each one whole text: `category_prompt` is the workup prompt
    (CATEGORY_PROMPT: the doctor names categories in it), `test_prompt` the prompt for the tests of one category
    (TEST_CHOICE_PROMPT). The small print of an order — the note the turn's conversation keeps in place of the
    test lists, what a refused answer is told, one reworded line — is read from `rest`: order_wording.py beside
    this file, or a notebook (its prompt cells, every text they define). Every other prompt is the code's own."""
    path = Path(rest) if rest else HERE / "order_wording.py"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: the file the rest of the wording is read from is not there (rest=...)")
    if path.suffix == ".ipynb":
        more = load_notebook_prompts(path)
    else:
        import runpy
        more = runpy.run_path(str(path))
    ns = {**more, CATEGORY_TEXT: category_prompt, "TEST_CHOICE_PROMPT": test_prompt}
    sha = apply(ns, quiet=quiet, brief=True)
    bad = check_names(ns, quiet=True)
    if not quiet:
        print(f"prompts in force: {CATEGORY_TEXT} {len(category_prompt):,} chars, TEST_CHOICE_PROMPT "
              f"{len(test_prompt):,} chars (set {sha})")
        if bad:
            print("check these names — the model is shown them as written:\n  " + "\n  ".join(bad))
    return sha


class _Blank(dict):
    def __missing__(self, key: str) -> str:
        return f"<{key.replace('_', ' ')}>"


def preview(phase: str = "workup") -> str:
    """One prompt assembled from the texts in force, with <placeholders> where the case would be:
    "history", "workup" (first workup turn: the full rules), "workup_later" (brief rules), "gate", "conclude".
    For the real thing at a real turn use `ses.prompt_at(k)`."""
    cfg = _need()["cfg"]
    if phase == "history":
        template, given = S.HISTORY_TEMPLATE, {"speaker_role": "patient", "step_count": 0, "max_asks": cfg.max_asks,
                                               "action_menu": S.history_menu(cfg, "patient", 0)}
    elif phase == "conclude":
        template, given = S.CONCLUDE_TEMPLATE_V3, {"action_menu": S.conclude_menu(cfg)}
    elif phase == "gate":
        template, given = S.gate_template(cfg), {}
    elif phase in ("workup", "workup_later"):
        used = 0 if phase == "workup" else 1
        whole = _need().get("category")
        if whole:
            blank = {name: f"<{name.replace('_', ' ')}>" for name in CONTEXT_FIELDS}
            blank["remaining_workup_turns"] = cfg.max_workup_turns - used
            return _fill(whole["template"], CATEGORY_TEXT,
                         _category_fields(blank, first=not used, searches=_search_state(cfg)))
        template, given = S.WORKUP_TEMPLATE_V3, {
            "rules_module": S.workup_rules(cfg, used), "action_menu": S.workup_menu(cfg, 0, wk_used=used),
            "remaining_workup_turns": cfg.max_workup_turns - used, "integrity_module": ""}
    else:
        raise ValueError('preview("history" | "workup" | "workup_later" | "gate" | "conclude")')
    return string.Formatter().vformat(template, (), _Blank(given))


def preview_lists(pairs, unlisted=(), unknown=(), notes=None, fn=None) -> str:
    """The message a doctor is sent after naming `pairs` (step 2 of an order), under the wording in force — or,
    with `fn=render_test_lists`, as that function of the notebook prints it, before it is put in force.
    `notes` marks tests the way the environment does: {category: {test: "already used"}}."""
    cat, (mc, mt) = _need().get("catalog"), _need()["caps"]
    if cat is None:
        raise RuntimeError("no test lists at order level pair: the category is what is ordered")
    return (fn or G.render_listing)(cat, list(pairs), notes, mc, mt, list(unlisted), list(unknown))


def catalog() -> Any:
    """The order list in force: `.pairs` (the categories), `.tests(pair)` (the tests of one). None at level pair."""
    return _need().get("catalog")


def menu_pairs() -> tuple[str, ...]:
    """The categories of the order menu in force, as `L1/L2`."""
    return tuple(S.test_pairs(_need()["cfg"].menu))


def tool_lines(text: str) -> dict[str, int]:
    """{category: how many tool lines `text` holds for it}. A tool line is `L1/L2 — what its list holds`."""
    lines = [ln.strip() for ln in text.splitlines()]
    return {pair: sum(1 for ln in lines if re.match(re.escape(pair) + r"\s+[—–-]\s+\S", ln)) for pair in menu_pairs()}


def tool_gaps(text: str) -> list[str]:
    """What is wrong with a text as the list of the menu's categories as tools: every category has exactly one
    tool line. A category without one is still accepted in an order, but the model is never shown it."""
    return [f"{pair!r} has {n} tool lines (a tool is one line: 'L1/L2 — what its list holds')"
            for pair, n in tool_lines(text).items() if n != 1]


def check_names(ns: dict | None = None, quiet: bool = False) -> list[str]:
    """Every `L1/L2` written in the prompt texts in force (and in `ns["FILED_UNDER"]`, `ns["LIST_MESSAGE"]`) must
    be a category of the menu, spelled as the menu spells it and not broken across two lines — and the list of
    tools (TOOLS, or the tool lines of CATEGORY_PROMPT) must hold one line for every category. Returns what is not."""
    st = _need()
    src = ns or st.get("prompt_ns") or {}
    where = CATEGORY_TEXT if isinstance(src.get(CATEGORY_TEXT), str) else "TOOLS"
    tools = src.get(where)
    if where == CATEGORY_TEXT and not any(tool_lines(tools).values()):
        tools = None                        # a workup prompt that lists the categories another way
    gaps = [f"{where}: {gap}" for gap in tool_gaps(tools)] if isinstance(tools, str) else []
    pairs = sorted(menu_pairs(), key=len, reverse=True)
    heads = sorted({p.partition("/")[0] for p in pairs}, key=len, reverse=True)
    whole = where == CATEGORY_TEXT          # then the pieces of the workup prompt are not what the model reads
    texts = {name: getattr(mod, attr) for name, mod, attr, _ in TEXTS
             if name != "PATIENT_PROMPT" and not (whole and name in UNDER_CATEGORY)}
    if not whole:
        texts["the category menu"] = S.test_menu(st["cfg"].menu)
        for key in (src.get("FILED_UNDER") or {}):
            texts[f"FILED_UNDER[{key!r}]"] = key
    for name in CHOICE_TEXTS + ("LIST_MESSAGE", CATEGORY_TEXT):  # a category misspelt in a condition never shows its line
        message = src.get(name)
        if isinstance(message, str):
            texts[name] = message
    bad: list[str] = []
    for name, text in texts.items():
        for m in re.finditer("|".join(re.escape(h) + "/" for h in heads), text):
            if not any(text.startswith(pair, m.start()) for pair in pairs):
                bad.append(f"{name}: {text[m.start():m.start() + 60].splitlines()[0]!r}")
    if not quiet:
        print("every category named in the prompts is on the menu" if not bad else
              "NOT on the menu (the model will be told to order a category that does not exist):\n  " + "\n  ".join(bad))
        if isinstance(tools, str):
            print(f"{where}: one tool line for each of the {len(pairs)} categories" if not gaps else
                  "the tools are not the menu's categories, one line each:\n  " + "\n  ".join(gaps))
    return bad + gaps


# --- the tests of an order, one category at a time ----------------------------------------------------------------
def _template(text: str, name: str) -> Any:
    try:
        import jinja2
    except ImportError:
        raise RuntimeError(f"{name} is a Jinja template and this interpreter has no jinja2: pip install jinja2") from None
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True, undefined=jinja2.StrictUndefined)
    try:
        return env.from_string(text)
    except jinja2.TemplateSyntaxError as e:
        raise ValueError(f"{name}, line {e.lineno}: {e.message}") from None


def _fill(template: Any, name: str, fields: dict) -> str:
    import jinja2
    try:
        return template.render(**fields).rstrip("\n")       # a closing {% endif %} leaves its line's break behind
    except jinja2.TemplateError as e:
        raise ValueError(f"{name}: {type(e).__name__}: {e}") from None


def _other_line() -> str:
    return getattr(getattr(G, "H", None), "OTHER", "Other test in this category")


class _Mark(str):
    """A value a prompt is filled with that compares, tests and counts as the text it is, and prints with a pair of
    marker characters round it — so that a page can show which words of a filled-in prompt were filled in
    (prompt_page.py). Used only while `_ST["marking"]` is set; nothing marked is ever sent to a model."""

    def __new__(cls, value: Any, field: str):
        self = super().__new__(cls, value)
        self.field = field
        return self

    def __str__(self) -> str:
        return "".join(("f", self.field, "", self, "")) if len(self) else ""


def _marked(fields: dict) -> dict:
    def wrap(value: Any, field: str) -> Any:
        if isinstance(value, str):
            return _Mark(value, field)
        if isinstance(value, list):
            return [wrap(v, field) for v in value]
        if isinstance(value, types.SimpleNamespace):
            return types.SimpleNamespace(**{k: wrap(v, field) for k, v in vars(value).items()})
        return value
    return {k: wrap(v, k) for k, v in fields.items()}


def _choice_fields(cat: Any, caps: tuple[int, int], category: str, context: dict, *, reasoning: str = "",
                   named=(), over_limit=(), not_recognised=(), typed=(), written=(), marks: dict | None = None) -> dict:
    """Everything TEST_CHOICE_PROMPT can show: the turn's context, the order so far, the one category."""
    marks = marks or {}
    tests = [types.SimpleNamespace(name=t, mark=marks.get(t, "")) for t in cat.tests(category)]
    named = list(named) or [category]
    fields = {**context,
              "reasoning": reasoning, "named": named, "others": [p for p in named if p != category],
              "over_limit": list(over_limit), "not_recognised": list(not_recognised),
              "category": category, "tests": tests, "typed": list(typed), "written": list(written),
              "marks": any(t.mark for t in tests),
              "other_line": _other_line() if _other_line() in cat.tests(category) else "",
              "max_categories": caps[0], "max_tests": caps[1]}
    return _marked(fields) if _ST.get("marking") else fields


def _recap_fields(cat: Any, pairs, max_categories: int, max_tests: int, unlisted, unknown) -> dict:
    return {"categories": [types.SimpleNamespace(name=p, n_tests=len(cat.tests(p))) for p in pairs],
            "named": list(pairs), "over_limit": list(unlisted), "not_recognised": list(unknown),
            "max_categories": max_categories, "max_tests": max_tests}


# ---- a test written in the doctor's own words -> the test of the list it names --------------------------------
# The frozen parser takes a test as its category lists it, or as the ONE listed name that holds every word typed
# (hospital_catalog.Catalog.exact / resolve). Any other spelling it drops, and the doctor is asked to choose from
# the list. With FIND_TESTS on, under a prompt set that asks the tests one category at a time, a name it would
# drop is looked up first — in the category the doctor wrote it under, never in another:
#
#   the same words      the listed name made of the same words, whatever their order or form
#                       ("Chest radiograph" = "Radiography — Chest", "hs-Troponin I" = "High-sensitivity troponin I")
#   a word apart        the one listed name that adds only a word of NAME_GENERIC ("Hemoglobin" = "Hemoglobin
#                       measurement"), or that the typed name extends only by words of NAME_QUALIFIERS
#                       ("CT chest with contrast" = "CT — Chest")
#   the catalogue       a record name or an analyte the catalogue files under an order of this category ("TSH",
#                       "ECG", "Head CT"): the order it gives first for that name, when every other order it gives
#                       returns all that one does (a panel that holds the test, a wider region). Orders that stand
#                       side by side are two candidates: "Troponin" (I or T?), "CBC" (with or without
#                       differential?) stay unanswered — and so does a name that only says its category again
#                       ("CT" under Computed tomography). Also: such a name followed by the words that tell its
#                       orders apart ("CBC with differential")
#   the spelling        the listed name with the same words but one, that one a long word a letter or two off
#                       ("Lactate dehydrohydrogenase"); another word in its place is another test
#
# A name with a bracket is tried without it too ("Basic metabolic panel (BMP)"). Two candidates are no answer, the
# category's last line ("Other test in this category") is never a guess, and a test of ANOTHER category is not
# looked for: a name found nowhere on the list of the category it was written under is left as it is, and the
# doctor is sent that category's test prompt. What is found is written into the order in the list's own words
# before the frozen loop reads it, and is kept on the tape with the answer (`found`, and `handed` for the answer of
# a workup turn): a turn replays as it was read when it was recorded. `st.find_test(category, name)` tries a name.
FIND_TESTS = True
NAME_PHRASES = (("x ray", "radiograph"), ("xray", "radiograph"), ("cxr", "chest radiograph"),
                ("ecg", "electrocardiograph"), ("ekg", "electrocardiograph"), ("hs", "high sensitivity"),
                ("computed tomography", "ct"), ("magnetic resonance imaging", "mri"),
                ("ultrasonography", "ultrasound"), ("sonography", "ultrasound"))
NAME_STOP = frozenset("of the a an test level levels scan study serum plasma".split())
NAME_GENERIC = frozenset("measurement count panel total testing assay quantification quantitative screen screening "
                         "analysis profile".split())
NAME_QUALIFIERS = frozenset("with without contrast iv intravenous oral plain portable pa ap lateral view views stat "
                            "urgent repeat serial bedside noncontrast non enhanced unenhanced standard routine "
                            "baseline resting".split())
_NAME_ENDINGS = (("graphies", "graph"), ("graphy", "graph"), ("graphic", "graph"), ("graphs", "graph"),
                 ("grams", "graph"), ("gram", "graph"))


def _canon(text: Any) -> str:
    """A name as its words (hospital_catalog.canon): case, punctuation and spacing do not tell two names apart."""
    return " ".join(re.findall(r"[a-z0-9]+", str(text).lower()))


def _name_words(text: Any) -> frozenset:
    """The words a test name is compared by: NAME_PHRASES spelled out, NAME_STOP left out, an ending that only
    says noun or adjective, one or many, taken off ("radiography" and "radiographs" are "radiograph")."""
    def stem(w: str) -> str:
        for a, b in _NAME_ENDINGS:
            if w.endswith(a) and len(w) > len(a) + 2:
                return w[:-len(a)] + b
        if len(w) > 4 and w.endswith("ies"):
            return w[:-3] + "y"
        if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "is", "us")):
            return w[:-1]
        return w

    c = f" {_canon(text)} "
    for a, b in NAME_PHRASES:
        c = c.replace(f" {a} ", f" {b} ")
    return frozenset(stem(w) for w in c.split() if w not in NAME_STOP)


class NameIndex:
    """The names a catalogue knows its tests by: every category's list, and — where the catalogue holds them (order
    level "hospital") — the record names and analytes it files under each order."""

    def __init__(self, catalog: Any):
        self.cat = catalog
        self.other = _other_line()
        self.listed = {p: [(t, _name_words(t)) for t in catalog.tests(p) if t != self.other] for p in catalog.pairs}
        self.known: dict[str, list[list[str]]] = {}                      # a name as its words -> the orders it has
        self.reach: dict[str, set[str]] = {}                             # an order -> the entries it returns in full
        data = getattr(catalog, "data", None) or {}
        for key, entry in (data.get("records") or {}).items():
            for order in entry.get("cover") or []:
                self.reach.setdefault(order, set()).add("record|" + key)
            if "#" in key or not entry.get("cover"):                      # '#': ONE report, placed by what it states
                continue
            self.known.setdefault(_canon(key.split("|")[1]), []).append(list(entry["cover"]))
        for key, orders in (data.get("analytes") or {}).items():
            for order in orders or []:
                self.reach.setdefault(order, set()).add("analyte|" + key)
            if orders:
                self.known.setdefault(_canon(" ".join(key.split("|", 1))), []).append(list(orders))

    def _filed(self, pair: str, name: str) -> tuple[dict[str, int], list[str]]:
        """For a name the catalogue knows: ({the order of `pair` it gives first: in how many entries}, every order
        of `pair` it gives)."""
        head = pair + G.ITEM_SEP
        firsts: dict[str, int] = {}
        every: list[str] = []
        for orders in self.known.get(name, ()):
            here = [o[len(head):] for o in orders if o.startswith(head) and o[len(head):] != self.other]
            if here:
                firsts[here[0]] = firsts.get(here[0], 0) + 1
                every += [o for o in here if o not in every]
        return firsts, every

    def _smallest(self, pair: str, firsts: dict[str, int], every: list[str]) -> str | None:
        """The one order a known name stands for: the order the catalogue gives first for it, when every other
        order it gives returns all that the first one does (a panel that holds the test, a wider region). Orders
        that stand side by side ("Troponin I", "Troponin T" for "Troponin") are two candidates: no answer."""
        if len(firsts) != 1:
            return None
        best = next(iter(firsts))
        mine = self.reach.get(f"{pair}{G.ITEM_SEP}{best}", set())
        if all(mine <= self.reach.get(f"{pair}{G.ITEM_SEP}{o}", set()) for o in every if o != best):
            return best
        return None

    def by_words(self, pair: str, typed: str) -> tuple[str | None, str]:
        t = _name_words(typed)
        rows = self.listed.get(pair) or []
        if not t:
            return None, ""
        same = [n for n, s in rows if s == t]
        if same:
            return (same[0], "the same words") if len(same) == 1 else (None, "")
        more = [n for n, s in rows if t < s and s - t <= NAME_GENERIC]
        if more:
            return (more[0], "the listed name, a word shorter") if len(more) == 1 else (None, "")
        less = sorted(((len(s), n) for n, s in rows if s < t and len(s) >= 2 and t - s <= NAME_QUALIFIERS), reverse=True)
        if less and (len(less) == 1 or less[0][0] > less[1][0]):
            return less[0][1], "the listed name, with a qualifier"
        return None, ""

    def by_catalogue(self, pair: str, typed: str) -> tuple[str | None, str]:
        c = _canon(typed)
        if _name_words(typed) <= _name_words(pair.partition("/")[2]):     # "CT" under Computed tomography: the
            return None, ""                                               # category said again, and no test
        for name in dict.fromkeys((c, " ".join(w for w in c.split() if w not in NAME_STOP))):
            firsts, every = self._filed(pair, name)
            if firsts:
                hit = self._smallest(pair, firsts, every)
                return (hit, "a name the catalogue files under it") if hit else (None, "")
        words = c.split()
        for k in range(1, min(3, len(words) - 1) + 1):                    # a known name, then what tells its orders apart
            _, every = self._filed(pair, " ".join(words[:k]))
            rest = _name_words(" ".join(words[k:]))
            if every and rest:
                hits = [o for o in every if rest <= _name_words(o)]
                return (hits[0], "a name the catalogue files under it, and its qualifier") if len(hits) == 1 \
                    else (None, "")
        return None, ""

    def by_spelling(self, pair: str, typed: str) -> tuple[str | None, str]:
        """A listed name with the same words but ONE, and that one a long word a letter or two off
        ("dehydrohydrogenase"). Another word in its place ("Lower" for "Upper", "PCR" for "culture") is another
        test."""
        mine = _canon(typed).split()
        hits = []
        for name, _ in self.listed.get(pair) or []:
            theirs = _canon(name).split()
            off = [(a, b) for a, b in zip(mine, theirs) if a != b]
            if len(theirs) == len(mine) and len(off) == 1:
                a, b = off[0]
                if min(len(a), len(b)) >= 6 and a.isalpha() and b.isalpha() and a[0] == b[0] \
                        and difflib.SequenceMatcher(None, a, b).ratio() >= 0.8:
                    hits.append(name)
        return (hits[0], "the spelling, a letter or two away") if len(hits) == 1 else (None, "")

    def find(self, pair: str, typed: Any) -> tuple[str | None, str]:
        """(the listed test of `pair` that `typed` names, how it was found) — or (None, "")."""
        typed = " ".join(str(typed).split())
        texts = [x for x in dict.fromkeys((typed, re.sub(r"\s*\([^()]*\)", "", typed).strip())) if x]
        if pair not in self.listed or not texts:
            return None, ""
        for text in texts:
            hit = self.cat.exact(pair, text)
            if hit:
                return hit, "as listed"
        resolve = getattr(self.cat, "resolve", None)
        for text in texts:
            hit = resolve(pair, text) if resolve else None
            if hit and hit != self.other:
                return hit, "the one listed name with its words"
        for fn in (self.by_words, self.by_catalogue, self.by_spelling):
            for text in texts:
                hit, how = fn(pair, text)
                if hit:
                    return hit, how
        return None, ""


def _names(catalog: Any = None) -> NameIndex:
    catalog = catalog if catalog is not None else _need()["catalog"]
    held = _ST.get("names")
    if held is None or held.cat is not catalog:
        held = _ST["names"] = NameIndex(catalog)
    return held


def find_test(pair: str, typed: str, catalog: Any = None) -> tuple[str | None, str]:
    """The test of category `pair` that a name in the doctor's own words stands for, and how it was found —
    `st.find_test("Imaging/Radiography", "Chest radiograph")` -> ("Radiography — Chest", "the same words");
    (None, "") when the category's list holds nothing it names for sure. No model is called."""
    return _names(catalog).find(pair, typed)


def _finds() -> bool:
    """Is a test the frozen parser would drop looked up by its name? Only where the tests of an order are asked
    one category at a time (a notebook prompt set), never under the frozen wording."""
    cat = _ST.get("catalog")
    return bool(FIND_TESTS and _ST.get("choice") and cat is not None and getattr(cat, "pairs", None))


def read_names(raw: str, cfg: Any, catalog: Any) -> tuple[str, dict[str, str]]:
    """An order as the doctor wrote it -> (the order to hand the frozen loop, {"L1/L2: test as typed": "as listed"}).
    Each test the frozen parser would drop — written under a category of the menu in words that category's list
    does not hold — is looked up (`find_test`) and, when found, written in the list's own words. Nothing found, or
    a rewriting the frozen parser does not read back as meant: the answer as it stands, and {}."""
    m = S.ACTION_RE.search(raw)
    pa = S.parse_doctor_ex(raw, cfg.prompt_contract, menu=cfg.menu)
    if not m or pa.error is not None or pa.verb != "order_tests" or not pa.dropped:
        return raw, {}
    menu = set(S.test_pairs(cfg.menu))
    body = re.sub(r"\s+", " ", m.group(1)).strip()
    found: dict[str, str] = {}
    at = 0                                     # the dropped names stand in the order they were written: read on from here
    for d in pa.dropped:
        pair, typed = G.split_item(str(d))
        words = (typed or pair).strip()
        spot = re.compile(r"(?<=[:,;])(\s*)" + re.escape(words) + r"(?=\s*(?:[,;]|$))").search(body, at) if words else None
        if not spot:
            continue
        at = spot.end()
        if not typed or pair not in menu or re.fullmatch(NONE_WORD, words, re.I):
            continue
        hit, _ = find_test(pair, typed, catalog)
        if hit:
            body = body[:spot.start()] + spot.group(1) + hit + body[spot.end():]
            at = spot.start() + len(spot.group(1)) + len(hit)
            found[str(d)] = hit
    if not found:
        return raw, {}
    handed = raw[:m.start(1)] + body + raw[m.end(1):]
    again = S.parse_doctor_ex(handed, cfg.prompt_contract, menu=cfg.menu)
    items = {f"{G.split_item(d)[0]}{G.ITEM_SEP}{hit}" for d, hit in found.items()}
    if again.error is not None or again.verb != "order_tests" or not items <= set(again.payload or []) \
            or set(again.dropped) != set(pa.dropped) - set(found):
        return raw, {}
    return handed, found


def judge_choice(raw: str, category: str, env: Any, cfg: Any, catalog: Any, *, found: dict | None = None,
                 search: bool = False) -> dict:
    """What one answer to the test-choice prompt of `category` comes to, by the environment's own rules for an
    order (its parser, then `prepare_list`: what it would run and what it would leave out).

        {"ok": True,  "none": False, "tests": [what the environment will run], "names": [what is written into the order]}
        {"ok": True,  "none": True}                    the doctor wants no test of this category
        {"ok": False, "err": the reason, "names": [...]}      nothing of the answer can be run: it is asked again

    Tests written without their category are read as tests of `category` — the prompt asks about no other. So are
    tests written with no verb at all (`<action>Complete blood count, Hemoglobin</action>`, `<action>none</action>`):
    a test-choice prompt may ask for the names alone.

    A name the list does not hold: with search=True it is looked up (`find_test`) and what was found comes back
    under "found" ({"L1/L2: as typed": "as listed"}); with `found` given, that reading is applied and nothing is
    looked up (an answer from the tape, read as it was when recorded)."""
    m = S.ACTION_RE.search(raw)
    if m and m.group(1).strip() and not re.match(r"\s*[a-z_]+\s*:", m.group(1)):
        body = m.group(1).strip()
        if not body.lower().startswith(category.lower()):
            body = f"{category}{G.ITEM_SEP}{body}"
        raw = raw[:m.start(1)] + f"order_tests: {body}" + raw[m.end(1):]
    pa = S.parse_doctor_ex(raw, cfg.prompt_contract, menu=cfg.menu)
    out: dict[str, Any] = {"ok": False, "none": False, "tests": [], "names": [], "notes": [], "found": {},
                           "think": (pa.think or "").strip()}
    if pa.error is not None:
        return {**out, "err": pa.error}
    if pa.verb != "order_tests":
        return {**out, "err": CHOICE_VERB_ERR.format(category=category)}
    typed = (G._order_payload(raw) or "").strip()
    if re.fullmatch(rf"(?:{re.escape(category)}\s*:\s*)?{NONE_WORD}", typed, re.I):
        return {**out, "ok": True, "none": True}
    if typed and G.split_tests(typed, cfg.menu, catalog) is None:
        m = S.ACTION_RE.search(raw)
        again = S.parse_doctor_ex(raw[:m.start(1)] + f"order_tests: {category}{G.ITEM_SEP}{typed}" + raw[m.end(1):],
                                  cfg.prompt_contract, menu=cfg.menu)
        if again.error is None and again.verb == "order_tests":
            pa = again
    own, other, junk, bare = [], [], [], False
    for x in pa.payload or []:
        pair, test = G.split_item(x)
        if pair != category:
            other.append(x)
        elif test is None:
            bare = True
        else:
            own.append(x)
    for d in pa.dropped:
        pair, test = G.split_item(d)
        if pair != category or test is None:
            other.append(d)
        elif not re.fullmatch(NONE_WORD, test.strip(), re.I):
            junk.append(d)
    hits: dict[str, str] = {}
    for d in list(junk):                           # a name its list does not hold, read as the listed test it names
        hit = find_test(category, G.split_item(d)[1], catalog)[0] if search else (found or {}).get(d)
        if hit and hit in catalog.tests(category):
            hits[d] = hit
            junk.remove(d)
            if f"{category}{G.ITEM_SEP}{hit}" not in own:
                own.append(f"{category}{G.ITEM_SEP}{hit}")
    kept, notes = env.prepare_list("order_tests", own + ([category] if bare and not own and not junk else []),
                                   tuple(junk))
    notes = list(notes) + [f"{x}: not a test of {category}, skipped" for x in other]
    names = list(dict.fromkeys([G.split_item(x)[1] for x in own] + [G.split_item(d)[1] for d in junk if ";" not in d]))
    out.update(names=names, notes=notes, found=hits)
    if kept:
        return {**out, "ok": True, "tests": [G.split_item(x)[1] for x in kept]}
    return {**out, "err": "nothing to execute: " + "; ".join(
        notes or [f"{category}: no test chosen from its list, skipped"])}


def write_order(pairs: list[str], verdicts: dict[str, dict], first: Any, cfg: Any, catalog: Any) -> str:
    """The order the per-category answers add up to, written as the doctor would have written it in ONE answer —
    `<reasoning>...</reasoning><action>order_tests: L1/L2: test, test; L1/L2: test</action>` — for the frozen loop
    to check and run. `first` is the parsed answer that named the categories: a test it already wrote with its
    category stays, and the categories keep the order they were named in. A category answered `none` is left out;
    a name its list does not hold is written as typed, so that the environment says it left it out (if such a name
    would change how the listed ones are read, it is dropped instead). No test at all: the categories alone, which
    the environment refuses as it refuses any order that names no test."""
    groups: dict[str, list[str]] = {}
    if first.error is None and first.verb == "order_tests":
        for x in first.payload or []:
            pair, test = G.split_item(str(x))
            if test is not None:
                groups.setdefault(pair, []).append(test)
            elif pair in pairs:
                groups.setdefault(pair, [])
    for p in pairs:
        names = groups.setdefault(p, [])
        names += [n for n in (verdicts.get(p) or {}).get("names", []) if n not in names]
    silent = {p for p in pairs if (verdicts.get(p) or {}).get("none") and not groups[p]}
    thinks = [f"[{p}] " + re.sub(r"\s+", " ", re.sub(r"(?i)</?\s*(?:reasoning|action)\s*>", " ", v["think"])).strip()
              for p in pairs if (v := verdicts.get(p)) and v.get("think")]
    think = " ".join(thinks) or "The tests were chosen one category at a time."
    for strict in (False, True):                   # strict: only names their category lists
        parts, want = [], []
        for p, names in groups.items():
            if p in silent:
                continue
            listed = [n for n in names if n in catalog.tests(p)]
            names = listed if strict else names
            parts.append(f"{p}{G.ITEM_SEP}{', '.join(names)}" if names else p)
            want += [f"{p}{G.ITEM_SEP}{n}" for n in listed] if names else [p]
        if not parts:
            parts = want = list(pairs)
        raw = f"<reasoning>{think}</reasoning>\n<action>order_tests: {'; '.join(parts) if any(G.ITEM_SEP in x for x in parts) else ', '.join(parts)}</action>"
        pa = S.parse_doctor_ex(raw, cfg.prompt_contract, menu=cfg.menu)
        if pa.error is None and pa.verb == "order_tests" and list(pa.payload or []) == want:
            return raw
    raise _LiveFailed("the answers of this order could not be written as one order_tests action the environment "
                      f"reads back unchanged: {parts!r} (a fault of stepper.write_order, not of the model)")


def preview_choice(category: str, *, named=None, reasoning: str = "<your reasoning for the order>", over_limit=(),
                   not_recognised=(), typed=(), written=(), marks: dict | None = None, context: dict | None = None,
                   template: str | None = None) -> str:
    """The prompt a doctor is sent to choose the tests of `category` — step 2 of an order, one such prompt per
    category named — with <placeholders> where the turn's context would be. Under the wording in force; or, with
    `template=TEST_CHOICE_PROMPT`, as that text of the notebook reads before it is put in force.

    named: every category of the order (default: this one alone) · over_limit: named beyond the limit ·
    not_recognised: named, and no category of the menu · typed: what the order wrote under this category that its
    list does not hold · written: tests of its list the order already names · marks: {test: "already used"}.
    For a real turn of a session: `ses.choice_prompts(k)`."""
    st = _need()
    cat = st.get("catalog")
    if cat is None:
        raise RuntimeError("no test lists at order level pair: the category is what is ordered")
    if template is None and not st.get("choice"):
        raise RuntimeError("the wording in force has no TEST_CHOICE_PROMPT (frozen: one list message for all categories, "
                           "see preview_lists); pass template=TEST_CHOICE_PROMPT, or apply the notebook's prompts")
    tpl = _template(template, "TEST_CHOICE_PROMPT") if template is not None else st["choice"]["prompt"]
    blank = {name: f"<{name.replace('_', ' ')}>" for name in CONTEXT_FIELDS}
    return _fill(tpl, "TEST_CHOICE_PROMPT", _choice_fields(
        cat, st["caps"], category, {**blank, **(context or {})}, reasoning=reasoning, named=named or [category],
        over_limit=over_limit, not_recognised=not_recognised, typed=typed, written=written, marks=marks))


def preview_order(pairs, over_limit=(), not_recognised=()) -> str:
    """Step 2 of an order that named `pairs`, as the doctor gets it under the wording in force (<placeholders> for
    the turn's context): one prompt per category where the tests are asked one category at a time — each a
    conversation of its own, all sent at the same time — and the one list message otherwise."""
    st = _need()
    pairs = list(pairs)
    if not st.get("choice"):
        return preview_lists(pairs, unlisted=over_limit, unknown=not_recognised)
    if len(pairs) == 1:
        return preview_choice(pairs[0], named=pairs, over_limit=over_limit, not_recognised=not_recognised)
    rule = "━" * 100
    return "\n".join(
        f"{rule}\nprompt {k} of {len(pairs)} — the tests of {p} — sent at the same time as the "
        f"other{'s' if len(pairs) > 2 else ''}, each a conversation of its own\n{rule}\n"
        + preview_choice(p, named=pairs, over_limit=over_limit, not_recognised=not_recognised)
        for k, p in enumerate(pairs, 1))


def preview_recap(pairs, unlisted=(), unknown=(), template: str | None = None) -> str:
    """What the turn's own conversation keeps once the tests of `pairs` have been asked one category at a time
    (TEST_CHOICE_RECAP) — read by the doctor only if the environment then refuses the order."""
    st = _need()
    cat = st.get("catalog")
    if cat is None:
        raise RuntimeError("no test lists at order level pair")
    if template is None and not st.get("choice"):
        raise RuntimeError("the wording in force has no TEST_CHOICE_RECAP; pass template=TEST_CHOICE_RECAP")
    tpl = _template(template, "TEST_CHOICE_RECAP") if template is not None else st["choice"]["recap"]
    return _fill(tpl, "TEST_CHOICE_RECAP", _recap_fields(cat, list(pairs), *st["caps"], list(unlisted), list(unknown)))


def box(cmd: str = "status", confirm: str = "") -> int:
    """scripts/box.sh from the notebook.

        box("status")          the instance, its price, the account credit, whether the model answers here
        box("up")              start the stopped box and its model, open the tunnel (3-5 min, billed per hour)
        box("tunnel")          open the tunnel again
        box("stop")            stop the box: GPU billing ends, its disk keeps billing
        box("offer")           what a new box would cost right now; rents nothing
        box("rent", "yes")     rent that offer (seconds). Without "yes" it shows the offer and rents nothing
        box("setup")           set the rented box up from nothing and open the tunnel (~15 min; safe to run again)
        box("new", "yes")      rent, then setup

    Deleting a box asks for its id on the keyboard: in a terminal, `python scripts/box.py destroy`."""
    if cmd not in ("status", "up", "tunnel", "stop", "offer", "rent", "setup", "new"):
        raise ValueError('box("status" | "up" | "tunnel" | "stop" | "offer" | "setup"), box("rent" | "new", "yes"); '
                         "to delete a box, in a terminal: python scripts/box.py destroy")
    if confirm not in ("", "yes"):
        raise ValueError('the second word is "yes" or nothing')
    bash = next((b for b in (r"C:\Program Files\Git\bin\bash.exe", r"C:\Program Files\Git\usr\bin\bash.exe")
                 if Path(b).is_file()), None) or shutil.which("bash")
    if not bash:
        raise RuntimeError("no bash found (Git for Windows): run `python scripts/box.py " + cmd + "` in a terminal")
    # a notebook kernel is started without activating its environment: the folders a command line installed there
    # (vastai) lives in are added after PATH, so that box.sh finds it from the kernel as it does from a terminal
    exe = Path(sys.executable).resolve().parent
    more = [p for p in (Path.home() / "miniconda3" / "Scripts", exe / "Scripts", exe) if p.is_dir()]
    env = {**os.environ, "PATH": os.pathsep.join([os.environ.get("PATH", "")] + [str(p) for p in more])}
    proc = subprocess.Popen([bash, str(SCRIPTS / "box.sh"), cmd, *([confirm] if confirm and cmd in ("rent", "new") else [])],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                            stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
    _X.probed = 0.0
    return proc.wait()


def _search_health(url: str, timeout: float = 4.0) -> dict | None:
    """What the search server at `url` says of itself (`/health`), or None when none answers there."""
    try:
        with urllib.request.urlopen(str(url).rstrip("/") + "/health", timeout=timeout) as r:
            said = json.loads(r.read().decode("utf-8", "replace"))
        return said if isinstance(said, dict) and said.get("status") == "ok" else None
    except Exception:                                                        # noqa: BLE001
        return None


def search(cmd: str = "status", url: str = SEARCH_URL, *, ncbi_key: bool = False) -> str | None:
    """The medical-search server on this machine (scripts/search_live.py): the package of Eval/code/search with
    PubMed (NCBI E-utilities) and Wikipedia live, and StatPearls from the archive on this disk (its corpus under
    .search; the live StatPearls pages are closed to a program, see that file). No rented box: a search goes out
    to the two sites (a first question takes some seconds). The server keeps every answer: the same question
    again — a replayed turn — gets the first answer back, word for word.

        search("up")       start it unless it answers already, wait until it does; returns its address
        search("status")   its address when it answers, None when not
        search("stop")     stop the one that was started from here

    The address is what setup takes: `st.setup(case, search_url=st.search("up"))`. The server is a process of its
    own: it outlives the kernel, and one is enough for every notebook of this machine. Its requests carry no key
    and no e-mail address; search("up", ncbi_key=True) starts it with the NCBI_API_KEY of this kernel's
    environment (NCBI then allows 10 requests a second, not 3)."""
    if cmd not in ("up", "status", "stop"):
        raise ValueError('search("up" | "status" | "stop")')
    url = str(url).rstrip("/")
    pid_file, log = BOX / "search.pid", BOX / "search.log"

    def answers() -> dict | None:
        said = _search_health(url)
        if said:
            print(f"search server answers at {url}: {', '.join(said.get('sources') or [])} "
                  f"(questions rewritten by {said.get('rewriter')}, reranker {said.get('reranker')})")
        return said

    if cmd == "status":
        if answers():
            return url
        print(f"no search server answers at {url} — st.search(\"up\") starts it")
        return None
    if cmd == "stop":
        pid = pid_file.read_text(encoding="utf-8").strip() if pid_file.is_file() else ""
        if not pid.isdigit():
            print("no search server was started from here" + (f" (one answers at {url}: started elsewhere, left "
                                                              "running)" if _search_health(url) else ""))
            return None
        if os.name == "nt":       # the id may have gone to another program since: only a python process is stopped
            listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], capture_output=True,
                                    text=True).stdout.lower()
            if "python" in listed:
                subprocess.run(["taskkill", "/PID", pid, "/T", "/F"], capture_output=True, text=True)
        else:
            with contextlib.suppress(OSError):
                os.kill(int(pid), 15)
        pid_file.unlink(missing_ok=True)
        time.sleep(1.0)
        print("search server stopped" if _search_health(url, 2.0) is None else
              f"a search server still answers at {url}: it is not the one started from here")
        return None
    if answers():
        return url
    host, _, port = url.rpartition("//")[2].partition(":")
    if host not in ("127.0.0.1", "localhost") or not port.isdigit():
        raise RuntimeError(f"{url} is not an address of this machine: nothing to start; pass it to setup() as it is")
    import importlib.util
    missing = [m for m in ("fastapi", "uvicorn") if importlib.util.find_spec(m) is None]
    if missing:
        raise RuntimeError(f"this kernel's Python has no {' / '.join(missing)}: in a terminal, "
                           f"`\"{sys.executable}\" -m pip install {' '.join(missing)}`, then search(\"up\") again")
    BOX.mkdir(parents=True, exist_ok=True)
    how: dict[str, Any] = {"start_new_session": True}
    if os.name == "nt":           # no console window, and not ended with the kernel
        how = {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
               | subprocess.CREATE_NO_WINDOW | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)}
    command = [sys.executable, "-B", str(SCRIPTS / "search_live.py"), "--port", port,
               *(["--ncbi-key"] if ncbi_key else [])]
    with open(log, "ab") as out:
        try:
            proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **how)
        except OSError:           # Windows: a kernel inside a job that lets nothing leave it
            if os.name != "nt":
                raise
            how["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
            proc = subprocess.Popen(command, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **how)
    pid_file.write_text(str(proc.pid), encoding="utf-8")
    for _ in range(90):
        if proc.poll() is not None:
            break
        if answers():
            return url
        time.sleep(1.0)
    tail = log.read_text(encoding="utf-8", errors="replace")[-1500:] if log.is_file() else ""
    raise RuntimeError(f"the search server did not come up at {url} — the end of {log}:\n{tail}")


# --- a session ----------------------------------------------------------------------------------------------------
def page(ses: "Session | None" = None, turn: int | None = None, *, path: Path | str | None = None,
         show: bool = True) -> Path:
    """The prompts as one page to read (HTML), in the order the doctor gets them — and opened in the browser.

        st.page(ses)        the latest order on the tape: the category prompt (the workup turn's prompt), the
                            doctor's answer, the test-choice prompt of each category named, their answers, what was
                            run and what came back; then the other prompts of the consult, from the patient's
                            opening to the conclusion
        st.page(ses, 12)    the order of turn 12
        st.page()           no session: the same prompts with <placeholders> where a turn would fill them in

    Every message is whole, as it is sent under the wording NOW in force (the turns come from the tape; no model
    is called), and every part of it carries the name of the notebook cell it comes from. The answers shown are
    the ones on the tape. Returns the file: `pages/<session>_T<turn>.html` beside this module, or `path`.
    show=False writes the file and opens nothing."""
    import prompt_page
    return prompt_page.build(ses, turn, path=path, show=show)


def _digest(t: dict) -> str:
    """What the environment did with a turn's answers — structure only, no wording."""
    return _sha({"turn": t.get("turn"), "phase": t.get("phase"), "verb": t.get("verb"), "payload": t.get("payload"),
                 "staged": t.get("staged"), "noop": bool(t.get("noop")), "fallback": bool(t.get("fallback")),
                 "gate": (t.get("gate") or {}).get("verdict"), "error": bool(t.get("error")),
                 "facts": (t.get("patient") or {}).get("used_fact_ids")})


def _why_action(raw: str) -> tuple[str, str]:
    think = S.THINK_RE.search(raw or "")
    action = S.ACTION_RE.search(raw or "")
    return (think.group(1).strip() if think else ""), (action.group(1).strip() if action else "")


class Session:
    """One episode of one case, kept as a tape in `sessions/<name>/`.

        ses = Session.open("my_run")      a new session, or the one already on disk
        ses.step()                         the next step, live: a turn — or, of a turn that orders tests by category,
                                           the answer naming the categories; the next step sends the test prompts
        ses.step(3)                        the next three turns, each played whole (one whole turn: split=False)
        ses.run()                          on to the end (stop the cell any time: nothing recorded is lost)
        ses.rerun(12)                      turn 12 again, live; the old turns 12.. go to branches/
        ses.try_turn(12, n=3)              turn 12 three more times, tape untouched (answers kept in trials/)
        ses.say(12, "<reasoning>..</reasoning><action>..</action>")   your own answer for turn 12
        ses.show(12, prompt=True)          everything of turn 12 as sent and as answered
        ses.status(), ses.score()
    """

    def __init__(self, name: str, folder: Path, meta: dict, tape: list[dict], keep: bool = True):
        self.name, self.dir, self.meta, self.tape, self._keep = name, folder, meta, tape, keep
        self._turns: list[dict] = []
        self._cur = 0
        self._pending: list[dict] = []
        self._drift: set[int] = set()
        self._search_drift: set[int] = set()
        self._live_turns: set[int] = set()
        self._env = self._gsession = None
        self._ctx: dict | None = None
        self._peek_choice: int | None = None
        self._split = False                        # this play stops between the two halves of an order (`step`) ...
        self._stage: str | None = None             # ... and in this turn has asked for this half: "category", "tests"
        self._last: dict = {}
        self._log: list[dict] | None = None        # a list: every message of the tape as it is sent now (prompt_page)
        self.record: dict | None = None
        self.audit: dict | None = None
        self.next_messages: list[dict] | None = None

    # ---- opening
    @classmethod
    def open(cls, name: str, *, quiet: bool = False) -> "Session":
        st = _need()
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name):
            raise ValueError("a session name is letters, digits, _ . - only")
        folder = SESSIONS / name
        want = {"case": st["case"], "order_level": st["order_level"], "catalog_sha": st["catalog_sha"]}
        caps = list(st["caps"])
        if (folder / "meta.json").is_file():
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            for k, v in want.items():
                if meta.get(k) != v:
                    raise RuntimeError(f"session {name!r} was recorded with {k}={meta.get(k)!r}; setup() is for "
                                       f"{k}={v!r}. Call setup() to match, or open another session.")
            had = list(meta.get("caps") or (G.MAX_CATEGORIES, G.MAX_TESTS))
            if had != caps and st.get("catalog") is not None:
                raise RuntimeError(
                    f"session {name!r} was recorded with at most {had[0]} categories per order and {had[1]} tests per "
                    f"category; setup() is for {caps[0]} and {caps[1]}. To continue it: st.setup(..., max_categories="
                    f"{had[0]}, max_tests={had[1]}); or open another session.")
            ses = cls(name, folder, meta, _jsonl(folder / "tape.jsonl"))
        else:
            folder.mkdir(parents=True, exist_ok=True)
            meta = {**want, "caps": caps, "name": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "seed": st["seed"], "doctor_model": st["doctor_model"], "patient_model": st["patient_model"],
                    "markers": True, "argv": st["argv"]}
            (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            ses = cls(name, folder, meta, [])
        if ses.tape:
            ses._play(None, live=False, show=None, quiet=True)
        if not quiet:
            ses._say_where()
        return ses

    @classmethod
    def from_run(cls, out_dir: Path | str, name: str, *, interview_only: bool = False,
                 quiet: bool = False) -> "Session":
        """A session made from a run that scripts/run_luna.py recorded (`<out dir>/dialogue.jsonl`): its turns
        can then be shown, re-run and tried like any other. The run's own files are not touched.

        interview_only=True takes the interview alone — every answer before the first workup turn, the patient's
        included. The session then goes live at the first workup turn, under the limits and the wording now in
        force: no patient model is called, and the limits the run was recorded under do not matter (an interview
        names no test)."""
        st = _need()
        folder = SESSIONS / name
        if (folder / "meta.json").is_file():
            return cls.open(name, quiet=quiet)
        src = [e for e in _jsonl(Path(out_dir) / "dialogue.jsonl") if e.get("pmcid") == st["case"] and "raw" in e]
        if not src:
            raise RuntimeError(f"{out_dir}/dialogue.jsonl holds no exchange of {st['case']}")
        if interview_only:
            src = src[:next((i for i, e in enumerate(src) if e.get("phase") != "history"), len(src))]
            if not any(e.get("agent") == "doctor" for e in src):
                raise RuntimeError(f"{out_dir}/dialogue.jsonl holds no interview turn of {st['case']}")
        recs = [r for r in _jsonl(Path(out_dir) / "trajectories.jsonl") if r.get("meta", {}).get("pmcid") == st["case"]] \
            if (Path(out_dir) / "trajectories.jsonl").is_file() else []
        theirs = recs[-1] if recs else None                 # the episode as the run itself recorded it
        if theirs is not None and st.get("catalog") is not None and not interview_only:
            b = theirs.get("budgets") or {}
            had = [b.get("max_test_categories", G.MAX_CATEGORIES), b.get("max_tests_per_category", G.MAX_TESTS)]
            if had != list(st["caps"]):
                raise RuntimeError(
                    f"{Path(out_dir).name} was recorded with at most {had[0]} categories per order and {had[1]} tests "
                    f"per category; setup() is for {st['caps'][0]} and {st['caps'][1]}, and under other limits its "
                    f"answers would be read differently. To step through it: st.setup(..., max_categories={had[0]}, "
                    f"max_tests={had[1]}), then from_run again.")
        folder.mkdir(parents=True, exist_ok=True)
        seed = st["seed"] if interview_only else next(      # what is drawn from here on is this notebook's own
            (e["request"]["seed"] for e in src if e["agent"] == "doctor"
             and (e.get("request") or {}).get("seed") is not None), st["seed"])
        meta = {"case": st["case"], "order_level": st["order_level"], "catalog_sha": st["catalog_sha"],
                "caps": list(st["caps"]), "name": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": seed,
                "doctor_model": src[1].get("model") if len(src) > 1 else None, "patient_model": src[0].get("model"),
                "markers": False, "imported_from": str(Path(out_dir).resolve()), "argv": st["argv"],
                **({"imported": "the interview only"} if interview_only else {})}
        ses = cls(name, folder, meta, [{**e, "kind": "x", "msg_sha": _sha(e.get("messages"))} for e in src])
        out = ses._play(None, live=False, show=None, quiet=True, marking=True)
        if out["status"] not in ("finished", "paused"):
            shutil.rmtree(folder, ignore_errors=True)
            if interview_only:
                raise RuntimeError(f"the recorded interview does not replay here: {out['status']} — {out.get('why')}. "
                                   "The code under Eval/code or the settings have changed since it was made.")
            raise RuntimeError(
                f"the recorded run does not replay here: {out['status']} — {out.get('why')}. setup() is for at most "
                f"{st['caps'][0]} categories per order and {st['caps'][1]} tests per category: a run recorded under "
                "other limits (the launcher's own are 3 and 3) replays only after st.setup(..., max_categories=, "
                "max_tests=) with the limits it was recorded under.")
        mine = ses._turns if interview_only else (ses.record or {}).get("turns") if ses.record is not None else None
        if theirs is not None and mine is not None:         # the same answers must come to the same turns
            a, b = [_digest(t) for t in mine], [_digest(t) for t in theirs.get("turns") or []]
            b = b[:len(a)] if interview_only else b
            if a != b or not a:
                k = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
                shutil.rmtree(folder, ignore_errors=True)
                raise RuntimeError(
                    f"the recorded run does not replay here as it was recorded: turn {k + 1} comes out differently "
                    f"({len(a)} turns here, {len(theirs.get('turns') or [])} recorded). The code under Eval/code, "
                    "the order list or the settings have changed since it was made.")
        ses.meta["markers"] = True
        (folder / "meta.json").write_text(json.dumps(ses.meta, indent=1), encoding="utf-8")
        _write_jsonl(folder / "tape.jsonl", ses.tape)
        if not quiet:
            ses._say_where()
        return ses

    def fork(self, name: str, turn: int | None = None, *, quiet: bool = False) -> "Session":
        """A copy of this session under another name: all of it, or only the turns before `turn`. Whatever is
        re-run, written by hand or cut in the copy leaves this session as it is."""
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", name):
            raise ValueError("a session name is letters, digits, _ . - only")
        folder = SESSIONS / name
        if (folder / "meta.json").is_file():
            raise RuntimeError(f"session {name!r} exists already: Session.open({name!r}) continues it; "
                               "for a new copy pick another name")
        folder.mkdir(parents=True, exist_ok=True)
        tape = copy.deepcopy(self.tape if turn is None else self.tape[:self._cut_index(turn)])
        meta = {**copy.deepcopy(self.meta), "name": name, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "forked_from": self.name + (f", turns before T{turn}" if turn is not None else "")}
        (folder / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        _write_jsonl(folder / "tape.jsonl", tape)
        return Session.open(name, quiet=quiet)

    # ---- facts about the tape
    @property
    def last_turn(self) -> int:
        return max((m["turn"] for m in self.tape if m["kind"] == "turn"), default=0)

    @property
    def finished(self) -> bool:
        marks = [m for m in self.tape if m["kind"] == "turn"]
        return bool(marks) and marks[-1].get("verb") in TERMINAL

    @property
    def turns(self) -> list[dict]:
        """The turns on the tape as the environment recorded them (verb, payload, observation, staged, notes...)."""
        if not self._turns and self.tape:
            self._play(None, live=False, show=None, quiet=True)
        return [{k: v for k, v in t.items() if k != "_x"} for t in self._turns]

    def exchanges(self, turn: int | None = None) -> list[dict]:
        return [e for e in self.tape if e["kind"] == "x" and (turn is None or e.get("turn") == turn)]

    def _cut_index(self, turn: int) -> int:
        for i, e in enumerate(self.tape):
            if e["kind"] == "x" and e.get("turn") is not None and e["turn"] >= turn:
                return i
            if e["kind"] == "turn" and e["turn"] >= turn:
                return i
        return len(self.tape)

    def _append(self, line: dict) -> None:
        self.tape.append(line)
        self._cur = len(self.tape)                 # a live answer is the end of the tape: nothing is left to replay
        if self._keep:
            with (self.dir / "tape.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(line, ensure_ascii=False) + "\n")

    # ---- the two callbacks the running episode reaches
    def _exchange(self, agent, messages: list[dict], pmcid: str, phase: str, step: int | None) -> str:
        role = agent.name
        turn = step if role == "doctor" else (0 if not self._doctor_seen else len(self._turns) + 1)
        self._doctor_seen = self._doctor_seen or role == "doctor"
        last_raw = _text_of(messages[-1].get("content")) if messages else ""
        note: dict[str, Any] = {}
        if role == "doctor" and len(messages) > 1:
            m = REJECTED.match(last_raw)
            if m:
                note["rejected"] = m.group("err")
            elif _X.listing and last_raw == _X.listing["text"]:
                note["listing"] = {k: v for k, v in _X.listing.items() if k not in ("text", "notes")}
                if self._per_category(turn):
                    return self._choose(agent, messages, pmcid, phase, step, turn)
        sent = _transform(messages, role)
        slim = L._slim(sent)
        if self._cur < len(self.tape):                                        # replay
            e = self.tape[self._cur]
            if e["kind"] != "x" or (e["agent"], e["phase"], e["step"]) != (role, phase, step):
                held = f"{e.get('agent')} {e.get('phase')} step {e.get('step')}" if e["kind"] == "x" \
                    else f"the end of turn {e.get('turn')}"
                raise _Diverged(f"at line {self._cur + 1} the tape holds {held}; the environment now asks for "
                                f"{role} {phase} step {step}")
            self._cur += 1
            if e.get("turn") is None:
                e["turn"] = turn
            for k, v in note.items():
                e.setdefault(k, v)
            if _sha(slim) != e.get("msg_sha"):
                self._drift.add(turn)
            if self._log is not None:
                self._log.append({"e": e, "messages": slim})
            self._pending.append(e)
            return e.get("handed") or e["raw"]                                 # as it was read when recorded
        if self._peek:
            self.next_messages = slim
            raise _Pause("peek")
        if not self._live or (self._stop_after is not None and turn > self._stop_after):
            self.next_messages = slim
            raise _Pause(f"the tape ends before turn {turn}")
        if role == "doctor":
            self._half("category", slim)
        entry = {"kind": "x", "ts": round(time.time(), 1), "pmcid": pmcid, "agent": role, "model": agent.model,
                 "phase": phase, "step": step, "turn": turn, "n_messages": len(messages), "messages": slim,
                 "msg_sha": _sha(slim), "prompt_set": _ST.get("prompt_sha"), **note}
        if role == "doctor" and not self._scripted and not self._doctor_live:
            self.next_messages = slim
            raise _Pause(f"turn {turn} needs another answer from the doctor")
        if role == "doctor" and self._scripted:
            raw = self._scripted.pop(0)
            entry.update(model="(hand-written)", raw=raw, seconds=0.0, attempts=0, request=None)
        else:
            if role == "doctor" and time.time() - _X.probed > 30:
                try:
                    probe()
                except RuntimeError as e:
                    raise _LiveFailed(str(e)) from None
                _X.probed = time.time()
            try:
                entry.update(_call(agent, sent, pmcid, phase, step))
            except Exception as e:                                           # noqa: BLE001
                raise _LiveFailed(f"the {role}'s call failed: {str(e)[:300]}") from None
            raw = entry["raw"]
        if role == "doctor" and phase == "workup" and _finds():
            # an order that names a test in the doctor's own words: the test is looked up, and the frozen loop is
            # handed the order in the list's words — it then runs it at once, with no test prompt for that category
            handed, found = read_names(raw, _ST["cfg"], _ST["catalog"])
            if found:
                entry["handed"], entry["found"] = handed, found
                raw = handed
        self._keep_entry(entry, turn)
        return raw

    def _keep_entry(self, entry: dict, turn: int) -> None:
        """A new answer: onto the tape, and into the turn under way."""
        sha = entry["prompt_set"]
        if self._keep and sha and sha not in self.meta.setdefault("wordings", {}):
            self.meta["wordings"][sha] = list(_ST.get("prompt_changed") or [])      # [] = the frozen wording
            (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1), encoding="utf-8")
        self._append(entry)
        self._pending.append(entry)
        self._new += 1
        self._live_turns.add(turn)

    def _half(self, kind: str, waiting: list[dict]) -> None:
        """Called where the doctor is about to be asked for an answer the tape does not hold. A play that stops
        between the two halves of an order (`split`) asks for answers of one half only: "category" — the answers
        to the turn's prompt and to the environment's refusal of such an answer — or "tests" — the answers to the
        test-choice prompts. Where an answer of the other half is due it stops: the message(s) that would go out
        are left in `next_messages`, and nothing is sent."""
        if not self._split:
            return
        if self._stage not in (None, kind):
            self.next_messages = waiting
            raise _Pause("split")
        self._stage = kind

    # ---- step 2 of an order, one category at a time
    def _per_category(self, turn: int) -> bool:
        """Are the tests of the order at hand asked one category at a time? For a turn the tape already holds, what
        the tape holds decides (a turn replays the way it was recorded); where the tape ends, the wording in force."""
        if self._peek_choice == turn:
            return bool(_ST.get("choice"))
        if self._cur < len(self.tape):
            e = self.tape[self._cur]
            return e["kind"] == "x" and bool(e.get("sub"))
        return bool(_ST.get("choice"))

    def _choice_opening(self, pair: str, pairs: list[str], first: Any, pictures: list) -> list[dict] | None:
        """The conversation the test-choice prompt of `pair` opens: one user message — the turn's context, then
        that category's tests. None when the wording in force has no such prompt."""
        choice, listing = _ST.get("choice"), _X.listing
        if not choice:
            return None
        if not self._ctx:
            raise _LiveFailed("the context of this turn was not captured (prompt version below 3?): the test-choice "
                              "prompt cannot be filled in")
        unknown = [str(d) for d in listing.get("unknown") or []]
        beyond = set(listing.get("unlisted") or [])
        ordered = first.error is None and first.verb == "order_tests"
        text = _fill(choice["prompt"], "TEST_CHOICE_PROMPT", _choice_fields(
            _ST["catalog"], (self._env.max_categories, self._env.max_tests), pair, self._ctx,
            reasoning=(first.think or "").strip(), named=pairs, over_limit=listing.get("unlisted") or [],
            not_recognised=[d for d in unknown if G.split_item(d)[1] is None
                            or (G.split_item(d)[0] not in pairs and G.split_item(d)[0] not in beyond)],
            typed=[G.split_item(d)[1] for d in unknown if G.split_item(d)[0] == pair and G.split_item(d)[1]],
            written=[G.split_item(str(x))[1] for x in (first.payload or []) if G.split_item(str(x))[0] == pair
                     and G.split_item(str(x))[1]] if ordered else [],
            marks=(listing.get("notes") or {}).get(pair)))
        return [{"role": "user", "content": [{"type": "text", "text": text}] + pictures if pictures else text}]

    def _choose(self, agent, messages: list[dict], pmcid: str, phase: str, step: int | None, turn: int) -> str:
        """The tests of the categories just named, chosen one category at a time.

        Every category gets a conversation of its own: its prompt (the context, then its tests), the answer, and
        — when the environment's rules would run nothing of that answer — the refusal and another answer, up to
        the number of answers a call takes. The asks of a round go out together, one request each. Each answer is
        a line of the tape (`sub`: the category, which answer), in the order the categories were named, so the
        step replays, and resumes after an interruption, like any other. What is returned to the frozen loop is
        the order those answers add up to (`write_order`)."""
        st, env, listing = _ST, self._env, _X.listing
        cfg, cat = st["cfg"], st["catalog"]
        pairs = list(listing["pairs"])
        said = next((_text_of(m.get("content")) for m in reversed(messages[:-1]) if m.get("role") == "assistant"), "")
        first = S.parse_doctor_ex(said, cfg.prompt_contract, menu=cfg.menu)
        content = messages[0].get("content")
        pictures = [p for p in content if not (isinstance(p, dict) and p.get("type") == "text")] \
            if isinstance(content, list) else []
        state = {p: {"convo": self._choice_opening(p, pairs, first, pictures), "n": 0, "verdict": None} for p in pairs}

        def waiting(asks) -> list[dict]:
            return [{**m, "label": f"the tests of {p}"} for p, _, slim in asks for m in slim]

        def looked_up(entry: dict) -> dict:
            """A new answer: a name its category's list does not hold is looked up once, here, and what was found
            goes onto the tape with the answer — a replay reads the answer as it was read now."""
            hits = judge_choice(entry["raw"], entry["sub"]["category"], env, cfg, cat, search=True)["found"] \
                if _finds() else {}
            if hits:
                entry["found"] = hits
            return entry

        if self._peek_choice == turn:
            self.next_messages = waiting([(p, None, L._slim(_transform(state[p]["convo"], "doctor", p))) for p in pairs])
            raise _Pause("peek")
        budget = cfg.policy_retries + 1
        while True:
            todo = [p for p in pairs if state[p]["n"] < budget and not (state[p]["verdict"] or {}).get("ok")]
            if not todo:
                break
            got: dict[str, dict] = {}                                             # category -> its answer's tape line
            asks: list[tuple[str, list[dict] | None, list[dict] | None]] = []     # what the tape does not hold
            for p in todo:
                s = state[p]
                sent = _transform(s["convo"], "doctor", p) if s["convo"] else None
                slim = L._slim(sent) if sent else None
                if self._cur >= len(self.tape):
                    asks.append((p, sent, slim))
                    continue
                e = self.tape[self._cur]
                sub = (e.get("sub") or {}) if e["kind"] == "x" else {}
                if e["kind"] != "x" or (e["agent"], e["phase"], e["step"]) != ("doctor", phase, step) \
                        or (sub.get("category"), sub.get("attempt")) != (p, s["n"] + 1):
                    held = "the end of turn " + str(e.get("turn")) if e["kind"] != "x" else \
                        (f"answer {sub.get('attempt')} on the tests of {sub.get('category')}" if sub else
                         f"{e.get('agent')} {e.get('phase')} step {e.get('step')}")
                    raise _Diverged(f"at line {self._cur + 1} the tape holds {held}; the environment now asks for "
                                    f"answer {s['n'] + 1} on the tests of {p} (step {step})")
                self._cur += 1
                if e.get("turn") is None:
                    e["turn"] = turn
                if slim is None or _sha(slim) != e.get("msg_sha"):
                    self._drift.add(turn)
                if self._log is not None and slim is not None:
                    self._log.append({"e": e, "messages": slim})
                self._pending.append(e)
                got[p] = e
            if asks:
                if any(sent is None for _, sent, _ in asks):
                    raise _LiveFailed(f"turn {turn} was begun with one prompt per category, and the wording in force "
                                      "has no TEST_CHOICE_PROMPT to go on with: apply the notebook's prompts "
                                      f"(section 2) and run again, or ses.rerun({turn})")
                if self._peek:
                    self.next_messages = waiting(asks)
                    raise _Pause("peek")
                if not self._live or (self._stop_after is not None and turn > self._stop_after):
                    self.next_messages = waiting(asks)
                    raise _Pause(f"the tape ends before turn {turn}")
                self._half("tests", waiting(asks))
                written, calls = [], []
                for p, sent, slim in asks:
                    s = state[p]
                    entry = {"kind": "x", "ts": round(time.time(), 1), "pmcid": pmcid, "agent": "doctor",
                             "model": agent.model, "phase": phase, "step": step, "turn": turn, "n_messages": len(sent),
                             "messages": slim, "msg_sha": _sha(slim), "prompt_set": st.get("prompt_sha"),
                             "sub": {"category": p, "k": pairs.index(p) + 1, "of": len(pairs), "attempt": s["n"] + 1}}
                    if s["n"]:
                        entry["rejected"] = s["verdict"]["err"]
                    elif p == pairs[0]:
                        entry["listing"] = {k: v for k, v in listing.items() if k not in ("text", "notes")}
                    if self._scripted:
                        entry.update(model="(hand-written)", raw=self._scripted.pop(0), seconds=0.0, attempts=0,
                                     request=None)
                        written.append(entry)
                    elif self._doctor_live:
                        calls.append((entry, sent))
                    else:
                        break
                for entry in written:                                          # yours: on the tape before any call is made
                    self._keep_entry(looked_up(entry), turn)
                    got[entry["sub"]["category"]] = entry
                if len(written) + len(calls) < len(asks):
                    self.next_messages = waiting(asks[len(written):])
                    raise _Pause(f"turn {turn} needs another answer from the doctor")
                if calls:
                    if time.time() - _X.probed > 30:
                        try:
                            probe()
                        except RuntimeError as e:
                            raise _LiveFailed(str(e)) from None
                        _X.probed = time.time()
                    try:
                        results = _call_together(agent, [sent for _, sent in calls], pmcid, phase, step)
                    except Exception as e:                                   # noqa: BLE001
                        raise _LiveFailed(f"the doctor's call failed: {str(e)[:300]}") from None
                    for (entry, _), result in zip(calls, results):         # all of the round, or none of it
                        entry.update(result)
                        self._keep_entry(looked_up(entry), turn)
                        got[entry["sub"]["category"]] = entry
            for p in todo:
                s = state[p]
                s["n"] += 1
                s["verdict"] = verdict = judge_choice(got[p]["raw"], p, env, cfg, cat, found=got[p].get("found"))
                if not verdict["ok"] and s["convo"] is not None:
                    s["convo"] = s["convo"] + [{"role": "assistant", "content": got[p]["raw"]},
                                               {"role": "user", "content": FROZEN_REJECTION.format(err=verdict["err"])}]
        verdicts = {p: state[p]["verdict"] for p in pairs}
        order = write_order(pairs, verdicts, first, cfg, cat)
        shown = (self._gsession.listings.get(step) or []) if self._gsession is not None else []
        if shown:                                   # into the record, beside what the frozen wrapper notes of the lists
            shown[-1].update(asked="one prompt per category, at the same time", order=_why_action(order)[1], choices=[
                {"category": p, "answers": state[p]["n"], **({"none": True} if verdicts[p].get("none") else {}),
                 "tests": list(verdicts[p].get("tests") or []),
                 **({"left_out": verdicts[p]["notes"]} if verdicts[p].get("ok") and verdicts[p].get("notes") else {}),
                 **({} if verdicts[p].get("ok") else {"refused": verdicts[p].get("err")})} for p in pairs])
        return order

    def _on_turn(self, turn: dict) -> None:
        t = copy.deepcopy(turn)
        if "test_listing" not in t and self._gsession is not None and t.get("turn") in self._gsession.listings:
            t["test_listing"] = copy.deepcopy(self._gsession.listings[t["turn"]])   # the record gets it at its end only
        digest = _digest(t)
        m = self.tape[self._cur] if self._cur < len(self.tape) and self.tape[self._cur]["kind"] == "turn" else None
        # a search result is the one thing of a turn that comes from outside and is not a model's answer: its hash
        # goes into the turn's marker (the digest above is structure only)
        result = _sha(str(t.get("observation") or "")) if t.get("verb") == "search" else None
        if result and SEARCH_FAILED.match(str(t.get("observation") or "")) and (m is None or m.get("result") != result):
            # no answer came back: the turn is not recorded — nor replayed — as a failed search. The doctor's answer
            # stays on the tape, so the next step asks the search again and goes on from there
            said = "; ".join(str(e) for e in t.get("search_errors") or []) or str(t["observation"])[:200]
            raise _LiveFailed(f"turn {t['turn']}: the search did not come back from {_ST['cfg'].search_url} ({said}). "
                              "st.search(\"status\") says whether the server answers, st.search(\"up\") starts it; "
                              "then run the step again — the doctor's answer is kept, only the search is asked again")
        if m is not None:
            if m["turn"] != t["turn"] or m["sha"] != digest:
                raise _Diverged(f"turn {t['turn']} replays differently from how it was recorded "
                                f"({m.get('verb')} then, {t.get('verb')} now): the code or the settings changed")
            if result and m.get("result") not in (None, result):
                self._search_drift.add(t["turn"])
            self._cur += 1
        elif self._cur < len(self.tape) and not self._marking:
            raise _Diverged(f"turn {t['turn']} ended, but the tape holds more answers for it")
        else:
            mark = {"kind": "turn", "turn": t["turn"], "phase": t["phase"], "verb": t["verb"], "sha": digest,
                    **({"result": result} if result else {})}
            if self._marking:
                self.tape.insert(self._cur, mark)
                self._cur += 1
            else:
                self._append(mark)
        t["_x"], self._pending = self._pending, []
        self._stage = None                          # the two halves are those of one turn: the next turn starts afresh
        self._turns.append(t)
        if self._show == "all" or (self._show == "new" and t["turn"] in self._live_turns):
            print(self.render(t, **self._opts))
            if t.get("verb") == "search" and t.get("search_errors"):
                print(f"  NOTE     one source or more did not answer this search ({'; '.join(map(str, t['search_errors']))[:300]}): "
                      "the result holds what the others returned")
        if self._stop_after is not None and t["turn"] >= self._stop_after and t["verb"] not in TERMINAL:
            raise _Pause("")

    # ---- running
    def _play(self, stop_after: int | None, *, live: bool = True, seed: int | None = None, scripted=(),
              show: str | None = "new", quiet: bool = False, marking: bool = False, peek: bool = False,
              doctor_live: bool = True, peek_choice: int | None = None, split: bool = False, **opts) -> dict:
        st = _need()
        self._cur, self._turns, self._pending, self._new = 0, [], [], 0
        self._live_turns, self._drift, self._search_drift = set(), set(), set()
        self._doctor_seen = False
        self._stop_after, self._live, self._scripted = stop_after, live, list(scripted)
        self._show, self._opts, self._marking, self._peek = show, opts, marking, peek
        self._doctor_live, self._peek_choice = doctor_live, peek_choice
        self._split, self._stage = split, None
        self._env = self._gsession = self._ctx = None
        self.next_messages = None
        old_seeds = (B.SETTINGS.get("doctor_seed"), B.SETTINGS.get("patient_seed"))
        base = self.meta.get("seed")
        B.SETTINGS["doctor_seed"] = int(seed) if seed is not None else (base if base is not None else old_seeds[0])
        B.SETTINGS["patient_seed"] = base if base is not None else old_seeds[1]
        _ACTIVE[0] = self
        out: dict = {"status": "finished", "why": ""}
        started = time.time()
        try:
            rec = S.run_episode(st["cfg"], copy.deepcopy(st["row"]), st["doctor"], st["patient"], *st["args"],
                                on_turn=self._on_turn)
            self._finish(rec)
        except _Pause as e:
            out = {"status": "paused", "why": str(e)}
        except _Diverged as e:
            out = {"status": "diverged", "why": str(e)}
        except _LiveFailed as e:
            out = {"status": "failed", "why": str(e)}
        except KeyboardInterrupt:
            out = {"status": "interrupted", "why": "stopped by you"}
        finally:
            _ACTIVE[0] = None
            B.SETTINGS["doctor_seed"], B.SETTINGS["patient_seed"] = old_seeds
        out.update(turns=len(self._turns), live_calls=self._new, seconds=round(time.time() - started, 1))
        self._last = out
        if self._keep:
            (self.dir / "turns.json").write_text(json.dumps(
                [{k: v for k, v in t.items() if k != "_x"} for t in self._turns], ensure_ascii=False, indent=1),
                encoding="utf-8")
        if out["why"] == "split" and show is not None:
            print(self._under_way(**opts))              # the turn is not over: no _on_turn has printed its answers
        if not quiet:
            self._say_where()
        return out

    def _finish(self, rec: dict) -> None:
        st = _ST
        rec.setdefault("meta", {})["rollout_idx"] = 0
        known = self.meta.get("wordings") or {}
        on_tape = sorted({str(e.get("prompt_set")) for e in self.exchanges()})     # "None": copied from a recorded run
        pieces: set[str] = set()
        for sha in on_tape:
            if sha not in ("None", st.get("frozen_sha")):
                pieces |= set(known.get(sha, ["(pieces not recorded)"]))
        by_hand = sorted({int(e["turn"]) for e in self.exchanges() if e.get("model") == "(hand-written)"})
        per_category = sorted({int(e["turn"]) for e in self.exchanges() if e.get("sub")})
        by_name = [{"turn": int(e["turn"]), "category": G.split_item(str(d))[0], "typed": G.split_item(str(d))[1],
                    "listed": hit} for e in self.exchanges() for d, hit in (e.get("found") or {}).items()]
        rec["meta"]["notebook"] = {"session": self.name, "prompt_sets_on_tape": on_tape,
                                   "differs_from_frozen": sorted(pieces), "frozen_set": st.get("frozen_sha"),
                                   "imported_from": self.meta.get("imported_from"),
                                   "forked_from": self.meta.get("forked_from"),
                                   "turns_answered_by_hand": by_hand,
                                   # in these turns the order the environment ran was written by stepper.write_order
                                   # from one answer per category (turns[].test_listing[].choices), not by the model
                                   "orders_asked_per_category": per_category,
                                   # tests the doctor wrote in its own words and stepper.find_test read as a listed
                                   # test (the frozen parser drops such a name): the environment ran the listed one
                                   "tests_found_by_name": by_name}
        rec.setdefault("metrics", {})["model_seconds"] = round(sum(float(e.get("seconds") or 0) for e in self.exchanges()), 1)
        self.record = rec
        if not self._keep:
            return
        audit = L.audit(self._env, rec) if self._env is not None else None
        self.audit = audit
        (self.dir / "trajectories.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
        _write_jsonl(self.dir / "dialogue.jsonl", self.exchanges())
        if audit:
            (self.dir / "order_audit.jsonl").write_text(json.dumps(audit, ensure_ascii=False) + "\n", encoding="utf-8")

    def _say_where(self) -> None:
        o, n = self._last, self.last_turn
        new = f" · {o.get('live_calls', 0)} new model call(s)" if o.get("live_calls") else ""
        if o.get("status") in ("diverged", "failed"):
            print(f"[{self.name}] {o['status'].upper()}: {o['why']}")
            if o["status"] == "diverged":
                print(f"           the turns before it are intact. To go on from there: ses.cut({len(self._turns) + 1})")
            return
        if self.finished and o.get("status") == "finished":
            f = (self.record or {}).get("final") or {}
            print(f"[{self.name}] finished at T{n}{new}: {f.get('kind', 'final')}: "
                  f"{f.get('diagnosis') or f.get('reason') or ''}")
        else:
            inside = len(self._pending)
            more = f", and {inside} answer(s) of T{n + 1}" if inside else ""
            then = f"T{n + 1}"
            if o.get("why") == "split":                 # a step that stopped between the two halves of an order
                then = (f"the test prompt(s) of T{n + 1} — the next ses.step() sends them"
                        if any(m.get("label") for m in self.next_messages or [])
                        else f"the doctor's next answer in T{n + 1} — the next ses.step() asks for it") \
                    + " (ses.prompt_at() prints what goes out, no call)"
            print(f"[{self.name}] {n} turn(s) on tape{more}{new} — next: {then}"
                  + (" (stopped by you)" if o.get("status") == "interrupted" else ""))
        if self._drift:
            print(f"           note: {len(self._drift)} turn(s) on the tape were recorded under other prompt wording "
                  f"than is in force now ({_spans(self._drift)}); their answers stand — only a re-run uses the new wording")
        if self._search_drift:
            first = min(self._search_drift)
            print(f"           note: the search of {_spans(self._search_drift)} came back with another answer than when "
                  "it was recorded (another search server, or its kept answers were removed). The doctor's answers "
                  f"after it were given with the first one — ses.cut({first}) sets them aside and asks again")

    def step(self, n: int = 1, *, split: bool | None = None, **opts) -> dict:
        """The next step, live. A step is a turn — except that a turn which orders tests by category, with the tests
        chosen in a prompt per category (TEST_CHOICE_PROMPT), takes two: the first step sends the turn's prompt and
        stops when the doctor has named the categories — the answer is printed, the test-choice prompts are filled in
        and NOT sent; the next step sends those and runs the order they add up to. A step asks for answers of one of
        the two halves only, so where the environment refuses what the tests added up to and asks the doctor again,
        that question too waits for the next step.

        `n` above 1: the next `n` turns, each played whole (the rest of a turn left between its two steps included).
        split=False: one whole turn in one step. split=True with `n` above 1: on over the turns that take one step,
        stopping inside the first that takes two.
        Stop the cell at any time: every answer already received is on the tape."""
        if self.finished:
            print(f"[{self.name}] already finished at T{self.last_turn}; ses.rerun(k) re-runs from turn k")
            return self._last
        return self._play(self.last_turn + n, split=(n == 1) if split is None else split, **opts)

    def run(self, until: int | None = None, **opts) -> dict:
        """On to the end of the episode (or to the end of turn `until`). Run it again to resume."""
        if self.finished:
            print(f"[{self.name}] already finished at T{self.last_turn}; ses.rerun(k) re-runs from turn k")
            return self._last
        return self._play(until, **opts)

    def cut(self, turn: int) -> int:
        """Set turn `turn` and everything after it aside (into branches/). Returns how many lines were moved."""
        i = self._cut_index(turn)
        tail = self.tape[i:]
        if not tail:
            return 0
        stamp = time.strftime("%Y%m%d_%H%M%S")
        dest = self.dir / "branches" / f"{stamp}_from_T{turn}"
        dest.mkdir(parents=True, exist_ok=True)
        _write_jsonl(dest / "tail.jsonl", tail)
        for derived in ("trajectories.jsonl", "dialogue.jsonl", "order_audit.jsonl"):
            if (self.dir / derived).is_file():
                shutil.move(str(self.dir / derived), str(dest / derived))
        self.tape = self.tape[:i]
        _write_jsonl(self.dir / "tape.jsonl", self.tape)
        self.record = None
        print(f"[{self.name}] T{turn}.. set aside: {len(tail)} line(s) -> {dest.relative_to(HERE)}")
        return len(tail)

    def rerun(self, turn: int, *, seed: int | None = None, then_run: bool = False, **opts) -> dict:
        """Turn `turn` again, live, under the prompts now in force. The turns from `turn` on are set aside first
        (branches/). Every request carries the same seed, but the seed does not pin the answer: an unchanged
        prompt can come back differently when it is sent for the first time or together with another request
        (measured 2026-12-01). One re-run therefore does not show what a prompt edit did: use try_turn(turn, n)
        or compare() for several samples. seed=... draws under another seed. `turn=0` starts over from the
        patient's opening statement."""
        if not 0 <= turn <= self.last_turn + 1:
            raise ValueError(f"turn must be 0..{self.last_turn + 1}")
        old = next((e for e in self.exchanges(turn) if e["agent"] == "doctor"), None)
        self.cut(turn)
        out = self._play(None if then_run else turn, seed=seed, **opts)
        new = next((e for e in self.exchanges(turn) if e["agent"] == "doctor"), None)
        if old and new and old.get("msg_sha") == new.get("msg_sha") and old.get("raw") == new.get("raw"):
            if seed is None:
                print(f"[{self.name}] T{turn}: same prompt, same seed, and this time the same first answer as before — "
                      "for another sample pass seed=<another number>")
            else:
                print(f"[{self.name}] T{turn}: the doctor's first answer is word for word the one before, also with seed {seed}")
        return out

    def say(self, turn: int, *answers: str, live: bool = True, **opts) -> dict:
        """Turn `turn` with YOUR answer(s) in place of the doctor's first answer(s) — to see what the environment
        does with them. An order takes the answer that names the categories and then, where the tests are asked one
        category at a time, one answer per category in the order named (`order_tests: L1/L2: test, test`, or
        `order_tests: L1/L2: none`); under the frozen wording, one answer with the tests of all of them. If the
        turn asks for more answers than you gave, the model writes the rest; with live=False it stops there
        instead, and no doctor model is needed at all (a question still goes to the patient model)."""
        if not 1 <= turn <= self.last_turn + 1:
            raise ValueError(f"turn must be 1..{self.last_turn + 1}")
        if not answers:
            raise ValueError("give at least one answer")
        self.cut(turn)
        return self._play(turn, scripted=answers, doctor_live=live, **opts)

    # ---- trying without keeping
    def _trial(self, turn: int, seed: int, kept: tuple = ()) -> dict:
        """Turn `turn` once more on a copy of the tape. `kept`: answers of the doctor the turn starts with instead
        of asking for them (the turn's own first answer, when only what follows it is to be drawn again)."""
        twin = Session(self.name, self.dir, self.meta, list(self.tape[:self._cut_index(turn)]), keep=False)
        out = twin._play(turn, seed=seed, scripted=kept, show=None, quiet=True)
        t = next((x for x in twin._turns if x["turn"] == turn), None)
        xs = [e for e in twin.tape if e["kind"] == "x" and e.get("turn") == turn]
        for e in [e for e in xs if e["agent"] == "doctor"][:len(kept)]:
            if e.get("model") == "(hand-written)":
                e["model"] = KEPT
        if t is not None and "test_listing" not in t and twin._gsession is not None and turn in twin._gsession.listings:
            t["test_listing"] = copy.deepcopy(twin._gsession.listings[turn])       # the record gets it at its end only
        return {"turn": turn, "seed": seed, "prompt_set": _ST.get("prompt_sha"), "status": out["status"],
                "why": out.get("why"), "result": {k: v for k, v in (t or {}).items() if k != "_x"} or None,
                "exchanges": xs, "summary": _summary(t, xs), **({"kept_order": True} if kept else {})}

    def _kept_order(self, turn: int) -> tuple | None:
        """The answer of turn `turn` that names the test categories, as it stands on the tape — () when the turn
        is not on the tape, None when it names no category (there is then nothing to ask again)."""
        doc = [e for e in self.exchanges(turn) if e["agent"] == "doctor"]
        if not doc:
            return ()
        cut = next((i for i, e in enumerate(doc) if e.get("listing") or e.get("sub")), None)
        if not cut:                                     # no list of tests was ever shown in this turn
            return None
        return tuple(e["raw"] for e in doc[:cut])       # with the answers refused before it: the same conversation

    def try_turn(self, turn: int, n: int = 3, *, seed: int | None = None, show: bool = True,
                 keep_order: bool = False, **opts) -> list[dict]:
        """Turn `turn` `n` more times under the prompts now in force — each with its own seed — without changing
        the tape. Every answer is saved in trials/. Returns one dict per sample.

        keep_order=True is for the wording of the test choice: the answer in which the doctor named the categories
        is kept as it stands on the tape, and only what follows it — the tests of each category — is asked again.
        Every sample then chooses from the same categories."""
        if not 1 <= turn <= self.last_turn + 1:
            raise ValueError(f"turn must be 1..{self.last_turn + 1}")
        kept: tuple = ()
        if keep_order:
            got = self._kept_order(turn)
            if got == ():
                raise ValueError(f"keep_order: turn {turn} is not on the tape yet — play it first (ses.step())")
            if got is None:
                print(f"T{turn} names no test category, so there is no test choice to ask again: "
                      f"ses.try_turn({turn}, n={n}) draws the whole turn again")
                return []
            kept = got
        base = (self.meta.get("seed") or SEED) + 1000 if seed is None else int(seed)
        out = []
        for i in range(n):
            tr = self._trial(turn, base + i, kept)
            out.append(tr)
            self._save_trial(tr)
            if show:
                print(f"── T{turn} · sample {i + 1}/{n} · seed {base + i} · {_summary_line(tr['summary'])}")
                if tr["result"]:
                    print(self.render({**tr["result"], "_x": tr["exchanges"]}, head=False, **opts))
                else:
                    print(f"  {tr['status']}: {tr['why']}")
        return out

    def _save_trial(self, tr: dict) -> None:
        folder = self.dir / "trials"
        folder.mkdir(exist_ok=True)
        with (folder / f"T{tr['turn']:02d}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({**tr, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}, ensure_ascii=False) + "\n")

    def compare(self, turns, sets: dict[str, dict | None], n: int = 2, *, seed: int | None = None,
                show: bool = True, keep_order: bool = False) -> dict:
        """The same turns under several prompt sets: `sets` is {name: a dict as for apply()} (None = frozen).
        Each turn is tried `n` times per set, with the same seeds. The tape is untouched; the answers are saved in
        trials/; the prompt set in force before the call is put back. Returns {set: [trial summaries]}.
        keep_order=True: as in try_turn — the categories each turn named stay as they are on the tape, only the
        tests are chosen again (a turn that names none is drawn whole)."""
        st = _need()
        before = st.get("prompt_ns")
        base = (self.meta.get("seed") or SEED) + 1000 if seed is None else int(seed)
        turns = [turns] if isinstance(turns, int) else list(turns)
        kept = {turn: (self._kept_order(turn) or ()) if keep_order else () for turn in turns}
        out: dict[str, list[dict]] = {}
        try:
            for name, ns in sets.items():
                apply(ns, quiet=True)
                rows = []
                for turn in turns:
                    for i in range(n):
                        tr = self._trial(turn, base + i, kept[turn])
                        tr["set"] = name
                        self._save_trial(tr)
                        rows.append({"turn": turn, "seed": base + i, **tr["summary"]})
                        if show:
                            print(f"{name:<12} T{turn:<3} seed {base + i}: {_summary_line(tr['summary'])}")
                out[name] = rows
        finally:
            apply(before, quiet=True)
        if show:
            print()
            print(compare_table(out))
        return out

    # ---- looking
    def render(self, t: dict, *, why: int = 500, result: int = 600, full: bool = False, head: bool = True,
               prompt: bool = False) -> str:
        """One turn as text: each answer of the doctor (WHY its reasoning, ACTION its action), what the environment
        did with it (ENV: a refusal as the doctor was told it, or the categories it then asked about), the order
        the answers per category add up to (ORDER), and what came back (RESULT, COUNT)."""
        if full:
            why = result = 0
        xs = t.get("_x") or []
        doc = [e for e in xs if e["agent"] == "doctor"]
        secs = sum(float(e.get("seconds") or 0) for e in xs)
        live = any(e.get("turn") in getattr(self, "_live_turns", ()) for e in xs)
        out = []
        if head:
            out.append(f"━━ T{t['turn']} · {t['phase']} · {len(doc)} doctor call(s) · {secs:.1f} s · "
                       f"{'live' if live else 'from the tape'} " + "━" * 30)
        ordered = _reading_order(doc)
        # the order this module writes from the answers per category: one per list of categories asked, in turn order
        orders = [x.get("order") for x in (t.get("test_listing") or [])]
        asked = 0
        for i, e in enumerate(ordered, 1):
            sub = e.get("sub")
            if e.get("rejected"):
                # what the environment told the doctor, as sent (with prompt=True that message is printed below)
                told = "" if prompt else next((m.get("text") or "" for m in reversed(e.get("messages") or [])
                                               if m.get("role") == "user"), "")
                out.append(_fmt("ENV", told if told.startswith("Rejected") else "Rejected: " + e["rejected"], result))
            elif e.get("listing") and sub:
                out.append(_fmt("ENV", _asked_next(e["listing"], _ST.get("catalog")), result))
            elif e.get("listing"):
                li = e["listing"]
                cat = _ST.get("catalog")
                shown = ", ".join(f"{p} ({len(cat.tests(p))})" if cat else p for p in li["pairs"])
                extra = (f" · over the limit, not listed: {', '.join(li['unlisted'])}" if li.get("unlisted") else "") \
                    + (f" · not recognised: {', '.join(li['unknown'])}" if li.get("unknown") else "")
                out.append(_fmt("ENV", f"lists shown: {shown}{extra}", result))
            elif e.get("n_messages", 1) > 1:
                out.append(_fmt("ENV", e["messages"][-1]["text"], result))
            if prompt:
                shown = e["messages"] if i == 1 or (sub and sub.get("attempt") == 1) else e["messages"][-1:]
                for m in shown:
                    if m["role"] == "user":
                        out.append(f"  ┌─ sent to the doctor" + (f" — the tests of {sub['category']}" if sub else "")
                                   + f" ({len(m['text'])} chars"
                                   + (f", {m['pictures']} picture(s)" if m.get("pictures") else "") + ")")
                        out += ["  │ " + ln for ln in m["text"].splitlines()]
                        out.append("  └─")
            think, action = _why_action(e.get("raw") or "")
            tag = f"[{i}/{len(doc)}]" if len(doc) > 1 else ""
            what = (f"the tests of {sub['category']} · " + (f"answer {sub['attempt']} · " if sub.get("attempt", 1) > 1 else "")) \
                if sub else ""
            out.append(f"  {tag:<8} {what}" + ("kept from the tape" if e.get("model") == KEPT else f"{e.get('seconds')} s")
                       + (" · hand-written" if e.get("model") == "(hand-written)" else ""))
            if think:
                out.append(_fmt("WHY", think, why))
            out.append(_fmt("ACTION", action, 0) if action else _fmt("NO ACTION", e.get("raw"), 400))
            if e.get("found"):                           # a test written in the doctor's own words, looked up by its name
                out.append(_fmt("ENV", _found_line(e), 0))
            if sub and (i == len(ordered) or not ordered[i].get("sub")):     # the last answer on this list of categories
                if asked < len(orders) and orders[asked]:
                    out.append(_fmt("ORDER", orders[asked] + "   (the per-category answers as one order)", 0))
                    orders[asked] = None
                asked += 1
        for order in orders:                                                 # any not placed above
            if order:
                out.append(_fmt("ORDER", order + "   (the per-category answers as one order)", 0))
        verb = t.get("verb")
        if prompt:
            for e in (x for x in xs if x["agent"] == "patient"):
                out.append("  ── sent to the patient model:")
                out += ["  " + ln for ln in _boxed(e["messages"]).splitlines()]
                out.append(_fmt("RAW", e.get("raw"), 0))
        if verb == "ask":
            p = t.get("patient") or {}
            note = " (the environment gave the earlier answer back: the question repeats one already asked)" \
                if t.get("rule_noop") else ""
            out.append(_fmt("PATIENT", str(p.get("answer")) + note, result))
        elif verb == "invalid":
            out.append(_fmt("LOST", f"turn lost — {t.get('error')}", result))
        elif verb == "gate_verdict":
            out.append(_fmt("RESULT", f"integrity check: {(t.get('gate') or {}).get('verdict')}", result))
        elif verb in TERMINAL:
            out.append(_fmt("FINAL", f"{verb}: {t.get('payload')}", 0))
        elif t.get("observation"):
            lines = [ln for ln in str(t["observation"]).splitlines()
                     if ln.strip() and not ln.startswith("Results for patient")]
            for j, ln in enumerate(lines):
                out.append(_fmt("RESULT" if j == 0 else "", ln, result))
        if t.get("staged"):
            c = _count(t)
            out.append(f"  {'COUNT':<8} {c['executed']} executed: {c['hit']} returned something, "
                       f"{c['unavailable']} not in the record"
                       + (f", {c['nothing_new']} nothing new" if c["nothing_new"] else "")
                       + (f" · {c['left_out']} left out" if c["left_out"] else ""))
        return "\n".join(out)

    def _under_way(self, **opts) -> str:
        """The turn a step stopped inside of (`step`): the answers it holds so far, as `render` prints a turn, and
        under them what the doctor would be sent next — marked NOT SENT."""
        xs = list(self._pending)
        out = [self.render({"turn": xs[0].get("turn"), "phase": xs[0].get("phase"), "_x": xs}, **opts)] if xs else []
        waiting = self.next_messages or []
        if any(m.get("label") for m in waiting) and _X.listing:               # test-choice prompts, one per category
            out.append(_fmt("ENV", _asked_next(_X.listing, _ST.get("catalog")) + " — NOT SENT", 0))
        elif waiting:                                                         # the environment's word on that answer
            told = next((m.get("text") or "" for m in reversed(waiting) if m.get("role") == "user"), "")
            out.append(_fmt("ENV", told + " — NOT SENT", 0 if opts.get("full") else opts.get("result", 600)))
        return "\n".join(out)

    def show(self, turn: int | None = None, **opts) -> None:
        """Print one turn (default: the last), every answer of the doctor in it. prompt=True adds each message
        as it was sent; full=True cuts nothing."""
        if not self._turns and self.tape:
            self._play(None, live=False, show=None, quiet=True)
        turn = turn or (self._turns[-1]["turn"] if self._turns else 0)
        t = next((x for x in self._turns if x["turn"] == turn), None)
        if t is None:
            print(f"no turn {turn} on the tape (it holds T1..T{self.last_turn})")
            return
        if turn == 1:
            opening = [e for e in self.exchanges(0)]
            if opening:
                with contextlib.suppress(Exception):
                    print(_fmt("PATIENT", "(opening) " + json.loads(opening[-1]["raw"]).get("answer", ""), 0))
        print(self.render(t, **opts))

    def status(self) -> None:
        """One line per turn on the tape."""
        if not self._turns and self.tape:
            self._play(None, live=False, show=None, quiet=True)
        print(f"{'T':>3} {'phase':<8} {'calls':>5} {'s':>6}  action -> what came back")
        for t in self._turns:
            xs = t.get("_x") or []
            calls = sum(1 for e in xs if e["agent"] == "doctor")
            secs = sum(float(e.get("seconds") or 0) for e in xs)
            p = t.get("payload")
            action = f"{t['verb']}: " + ("; ".join(p) if isinstance(p, list) else str(p or ""))
            if t.get("staged"):
                c = _count(t)
                back = f"{c['hit']} returned, {c['unavailable']} not in record" + \
                    (f", {c['left_out']} left out" if c["left_out"] else "")
            elif t["verb"] == "invalid":
                back = "TURN LOST: " + _one(t.get("error"), 70)
            elif t["verb"] == "ask":
                back = _one((t.get("patient") or {}).get("answer"), 70)
            else:
                back = _one(t.get("observation") or "", 70)
            print(f"{t['turn']:>3} {t['phase']:<8} {calls:>5} {secs:>6.1f}  {_one(action, 110)}  ->  {back}")
        self._say_where()

    def prompt_at(self, turn: int | None = None, show: bool = True) -> list[dict] | None:
        """The messages the model is sent at the start of turn `turn` under the prompts NOW in force — the turns
        before it come from the tape, no model is called. Without a turn: what is sent next, which inside a turn
        under way is the next message of that turn (the test-choice prompts still waiting are labelled with their
        category). Turn 0 is the patient's opening (the patient model's own prompt)."""
        whole = turn is None
        turn = self.last_turn + 1 if turn is None else turn
        if not 0 <= turn <= self.last_turn + 1:
            raise ValueError(f"turn must be 0..{self.last_turn + 1}")
        if turn == self.last_turn + 1 and self.finished:
            print("the episode is finished: there is no next turn")
            return None
        twin = Session(self.name, self.dir, self.meta,
                       list(self.tape if whole else self.tape[:self._cut_index(turn)]), keep=False)
        got = twin._play(None, live=False, show=None, quiet=True, peek=True)
        if got.get("status") in ("failed", "diverged"):      # e.g. a search of the tape with no search server up
            print(f"[{self.name}] {got['status'].upper()}: {got['why']}")
        if show and twin.next_messages:
            print(_boxed(twin.next_messages))
        return twin.next_messages

    def sees(self, turn: int | None = None, show: bool = True) -> str | None:
        """The prompt of turn `turn` — without one: of the turn that comes next — exactly as the doctor model is
        sent it under the prompts NOW in force: the text alone, whole. No model is called."""
        got = self.prompt_at(turn, show=False)
        text = got[-1]["text"] if got else None
        if show and text is not None:
            print(text)
        return text

    def choice_prompts(self, turn: int, show: bool = True) -> dict[str, str] | None:
        """The test-choice prompts of turn `turn` — one per category its order named — as they are sent under the
        prompts NOW in force: the turn's context and the answer that named the categories come from the tape, no
        model is called. For a turn recorded under any wording. None when the turn names no category."""
        if not 1 <= turn <= self.last_turn + 1:
            raise ValueError(f"turn must be 1..{self.last_turn + 1}")
        if not _need().get("choice"):
            print("the wording in force lists the tests of all named categories in one message (no TEST_CHOICE_PROMPT): "
                  "apply the notebook's prompts first")
            return None
        twin = Session(self.name, self.dir, self.meta, list(self.tape[:self._cut_index(turn + 1)]), keep=False)
        out = twin._play(None, live=False, show=None, quiet=True, peek_choice=turn)
        got = twin.next_messages if out.get("why") == "peek" else None
        if not got:
            print(f"turn {turn} names no test category on the tape: there is no test-choice prompt for it")
            return None
        if show:
            print(_boxed(got))
        return {m["label"].removeprefix("the tests of "): m["text"] for m in got}

    def page(self, turn: int | None = None, **opts) -> Path:
        """Every prompt of one order of this session as one page to read, opened in the browser: `stepper.page`."""
        return page(self, turn, **opts)

    def usage(self, show: bool = True) -> dict:
        """Model calls, seconds and tokens on the tape, per agent."""
        out: dict[str, dict] = {}
        for e in self.exchanges():
            a = out.setdefault(e["agent"], {"calls": 0, "seconds": 0.0, "tokens_in": 0, "tokens_out": 0, "counted": 0})
            u = e.get("usage") or {}
            a["calls"] += 1
            a["seconds"] = round(a["seconds"] + float(e.get("seconds") or 0), 1)
            a["tokens_in"] += int(u.get("in") or 0)
            a["tokens_out"] += int(u.get("out") or 0)
            a["counted"] += bool(u)
        if show:
            for agent, a in out.items():
                tokens = (f"{a['tokens_in']:,} tokens in, {a['tokens_out']:,} out" if a["counted"] == a["calls"] else
                          f"tokens recorded for {a['counted']} of them" + (f": {a['tokens_in']:,} in, {a['tokens_out']:,} out"
                                                                           if a["counted"] else ""))
                print(f"  {agent:<8} {a['calls']:>3} call(s), {a['seconds']:>6.1f} s, {tokens}")
        return out

    def score(self, show: bool = True) -> dict:
        """What was ordered against what the case record holds — so far, or for the whole episode."""
        if not self._turns and self.tape:
            self._play(None, live=False, show=None, quiet=True)
        level = _ST["order_level"]
        rec = self.record or {"meta": {"pmcid": _ST["case"]}, "metrics": {}, "budgets": {"order_level": level},
                              "turns": [{k: v for k, v in t.items() if k != "_x"} for t in self._turns]}
        if self.record is None and self._gsession is not None:
            for t in rec["turns"]:
                if t.get("turn") in self._gsession.listings:
                    t["test_listing"] = self._gsession.listings[t["turn"]]
        audit = L.audit(self._env, rec) if self._env is not None else None
        s = SC.score_episode(rec, audit)
        if show:
            te, ex = s["test_items"], s["exam_items"]
            print(f"[{self.name}] {'whole episode' if self.record else f'so far (T1..T{self.last_turn})'}")
            print(f"  tests ordered      {s['test_items_total']:>3}: {te.get('hit', 0)} returned something, "
                  f"{te.get('unavailable', 0)} not in the record, {te.get('nothing_new', 0)} nothing new")
            print(f"  examination items  {s['exam_items_total']:>3}: {ex.get('hit', 0)} returned something, "
                  f"{ex.get('unavailable', 0)} not in the record")
            print(f"  left out (never executed) {sum(s['left_out'].values())}: {s['left_out']}")
            print(f"  turns lost {sum(s['refused_actions'].values())} · test lists shown {s['test_lists_shown']}")
            c = s["categories"]
            if c.get("named"):
                print(f"  categories named {c['named']}, of which hold something for this case: {c.get('right', 0)}")
            r = s.get("recall")
            if r:
                print(f"  case record: {r['units_returned']} of {r['units']} orderable results returned")
                for m in s.get("not_returned", []):
                    print(f"     not returned: {m['name']} ({m['category']}) — by: {', '.join(m['orders'][:3])}")
        return s


def _spans(turns) -> str:
    """{1, 2, 3, 7} -> "T1-T3, T7"."""
    out, run = [], []
    for t in sorted(turns):
        if run and t == run[-1] + 1:
            run.append(t)
        else:
            if run:
                out.append(run)
            run = [t]
    if run:
        out.append(run)
    return ", ".join(f"T{r[0]}" if len(r) == 1 else f"T{r[0]}-T{r[-1]}" for r in out)


def _asked_next(li: dict, cat: Any) -> str:
    """The line under an answer that named categories, where the tests are asked one category at a time: which test
    prompts go out next, and what of the answer was not taken into them."""
    pairs = list(li.get("pairs") or [])
    shown = ", ".join(f"{p} ({len(cat.tests(p))} tests)" if cat else p for p in pairs)
    head = f"next: the test prompt of {shown}" if len(pairs) == 1 else \
        f"next: {len(pairs)} test prompts, one per category, sent in parallel: {shown}"
    menu = set(getattr(cat, "pairs", None) or pairs)
    typed, other = [], []
    for d in li.get("unknown") or []:
        pair, test = G.split_item(str(d))
        (typed if test and pair in menu else other).append(str(d))
    return head + (f" · test name not found on the list of its category: {', '.join(typed)}" if typed else "") \
        + (f" · over the limit, not asked: {', '.join(li['unlisted'])}" if li.get("unlisted") else "") \
        + (f" · not a category of the menu: {', '.join(other)}" if other else "")


def _found_line(e: dict) -> str:
    """The line under an answer whose test names were looked up: each name as typed and the listed test it was read
    as; for the answer of a workup turn, the action the environment was then handed."""
    sub = e.get("sub")
    rows = [f"{d if not sub else G.split_item(str(d))[1]} = {hit}" for d, hit in (e.get("found") or {}).items()]
    read_as = _why_action(e.get("handed") or "")[1]
    return "test name looked up: " + "; ".join(rows) + (f" · read as: {read_as}" if read_as else "")


def _reading_order(doc: list[dict]) -> list[dict]:
    """The doctor's answers of one turn in the order to read them. The categories of an order are asked at the same
    time, so on the tape the second answer on one category can follow the first answer on another: here the
    answers on the tests of one category stay together (answer, refusal, next answer), category by category."""
    out: list[dict] = []
    run: list[dict] = []
    for e in [*doc, None]:
        if e is not None and e.get("sub"):
            run.append(e)
            continue
        out += sorted(run, key=lambda x: (x["sub"].get("k", 0), x["sub"].get("attempt", 1)))
        run = []
        if e is not None:
            out.append(e)
    return out


def _boxed(messages: list[dict]) -> str:
    out = []
    for m in messages:
        out.append(f"┌─ {m['role']}" + (f" — {m['label']}" if m.get("label") else "") + f" ({len(m['text'])} chars"
                   + (f", {m['pictures']} picture(s)" if m.get("pictures") else "") + ")")
        out += ["│ " + ln for ln in m["text"].splitlines()]
        out.append("└─")
    return "\n".join(out)


def _count(t: dict) -> dict:
    c = {"hit": 0, "unavailable": 0, "nothing_new": 0}
    for item in t.get("payload") or []:
        o = SC.outcome((t.get("staged") or {}).get(item))
        if o in c:
            c[o] += 1
    return {**c, "executed": len(t.get("payload") or []), "left_out": len(t.get("notes") or [])}


def _summary(t: dict | None, xs: list[dict]) -> dict:
    """One tried turn in numbers."""
    doc = [e for e in xs if e["agent"] == "doctor"]
    rej = [e["rejected"] for e in doc if e.get("rejected")]
    s = {"calls": len(doc), "lists": sum(1 for e in doc if e.get("listing")),
         "choice_asks": sum(1 for e in doc if e.get("sub")), "rejections": len(rej),
         "no_reasoning": sum("missing <reasoning>" in r for r in rej),
         "no_test_chosen": sum("no test chosen" in r for r in rej),
         "not_on_list": sum("not on the list" in r or "unknown test" in r for r in rej),
         "not_on_menu": sum("not on the menu" in r or "unknown category" in r for r in rej),
         "seconds": round(sum(float(e.get("seconds") or 0) for e in doc), 1),
         "tokens_in": sum(int((e.get("usage") or {}).get("in") or 0) for e in doc),
         "lost": int(bool(t) and t.get("verb") == "invalid"), "verb": (t or {}).get("verb"),
         "executed": 0, "hit": 0, "unavailable": 0, "nothing_new": 0, "left_out": 0, "items": []}
    if t and t.get("staged"):
        s.update(_count(t))
        s["items"] = [f"{item} [{SC.outcome(t['staged'].get(item))}]" for item in t.get("payload") or []]
    elif t and t.get("verb") not in ("invalid", None):
        s["items"] = [f"{t['verb']}: {_one(t.get('payload'), 80)}"]
    s["notes"] = list((t or {}).get("notes") or [])
    return s


def _summary_line(s: dict) -> str:
    head = "TURN LOST" if s["lost"] else (f"{s['executed']} executed ({s['hit']} returned, {s['unavailable']} not in "
                                          f"record)" if s["executed"] else str(s["verb"]))
    return (f"{head} · {s['calls']} call(s), {s['rejections']} rejected"
            + (f", {s['left_out']} left out" if s["left_out"] else "") + (" · " + "; ".join(s["items"]) if s["items"] else ""))


def compare_table(out: dict[str, list[dict]]) -> str:
    """{set: [trial summaries]} as one row per set."""
    cols = (("tries", lambda r: len(r)), ("calls/turn", lambda r: sum(x["calls"] for x in r) / max(1, len(r))),
            ("per category", lambda r: sum(x.get("choice_asks", 0) for x in r)),
            ("turns lost", lambda r: sum(x["lost"] for x in r)), ("rejected", lambda r: sum(x["rejections"] for x in r)),
            ("no reasoning", lambda r: sum(x["no_reasoning"] for x in r)),
            ("no test chosen", lambda r: sum(x["no_test_chosen"] for x in r)),
            ("not on list", lambda r: sum(x["not_on_list"] for x in r)),
            ("not on menu", lambda r: sum(x["not_on_menu"] for x in r)),
            ("left out", lambda r: sum(x["left_out"] for x in r)), ("executed", lambda r: sum(x["executed"] for x in r)),
            ("returned", lambda r: sum(x["hit"] for x in r)), ("not in record", lambda r: sum(x["unavailable"] for x in r)),
            ("tokens in", lambda r: sum(x["tokens_in"] for x in r)))
    width = max([len(n) for n in out] + [10])
    lines = [f"{'prompt set':<{width}} " + " ".join(f"{name:>14}" for name, _ in cols)]
    for name, rows in out.items():
        vals = [f(rows) for _, f in cols]
        lines.append(f"{name:<{width}} " + " ".join(f"{v:>14.2f}" if isinstance(v, float) else f"{v:>14}" for v in vals))
    return "\n".join(lines)


def sessions() -> list[str]:
    """The sessions on disk."""
    return sorted(p.parent.name for p in SESSIONS.glob("*/meta.json"))


def _refusal(e: dict) -> str | None:
    """Why the answer before this exchange was refused, when this exchange is the doctor answering a refusal."""
    if e.get("rejected"):
        return str(e["rejected"])
    msgs = e.get("messages") or []
    m = REJECTED.match(str(msgs[-1].get("text") or "")) if len(msgs) > 1 else None
    return m.group("err") if m else None


def _episode_row(folder: Path, case: str, level: str) -> dict | None:
    """One finished episode of `case` in `folder` (trajectories.jsonl, order_audit.jsonl, dialogue.jsonl) in numbers."""
    recs = [r for r in _jsonl(folder / "trajectories.jsonl") if r.get("meta", {}).get("pmcid") == case
            and r.get("budgets", {}).get("order_level", "pair") == level] if (folder / "trajectories.jsonl").is_file() else []
    if not recs:
        return None
    rec = recs[-1]
    audits = [a for a in _jsonl(folder / "order_audit.jsonl") if a.get("pmcid") == case and "records" in a] \
        if (folder / "order_audit.jsonl").is_file() else []
    s = SC.score_episode(rec, audits[-1] if audits else None)
    talk = [e for e in _jsonl(folder / "dialogue.jsonl") if e.get("pmcid") == case and e.get("agent") == "doctor"
            and "raw" in e] if (folder / "dialogue.jsonl").is_file() else []
    refusals = [r for r in map(_refusal, talk) if r]
    missed: set[str] = set()                # categories that have answered "Not available" in an earlier turn
    again = again_hit = 0
    for t in rec["turns"]:
        if t.get("verb") != "order_tests":
            continue
        now = set()
        for item in t.get("payload") or []:
            pair, what = SC.split_item(item)[0], SC.outcome((t.get("staged") or {}).get(item))
            if pair in missed:
                again += what == "unavailable"
                again_hit += what == "hit"
            if what == "unavailable":
                now.add(pair)
        missed |= now
    nb = rec.get("meta", {}).get("notebook") or {}
    te, c, r = s["test_items"], s["categories"], s.get("recall") or {}
    on_tape = nb.get("prompt_sets_on_tape") or []
    if not nb.get("differs_from_frozen"):
        wording = "frozen"
    elif len(on_tape) == 1:
        wording = f"edited {on_tape[0]}: {len(nb['differs_from_frozen'])} piece(s)"
    else:
        wording = f"mixed: {len(on_tape)} wordings on the tape"
    if nb.get("turns_answered_by_hand"):
        wording += "; " + _spans(nb["turns_answered_by_hand"]) + " written by hand"
    try:
        where = folder.resolve().relative_to(HERE if HERE in folder.resolve().parents else ROOT).as_posix()
    except ValueError:
        where = str(folder)
    b = rec.get("budgets") or {}
    asked = sum(1 for e in talk if e.get("sub"))
    return {"where": where, "wording": wording,
            "an order: categories, tests in each (at most)":
                f"{b.get('max_test_categories', '?')}, {b.get('max_tests_per_category', '?')}",
            "tests of an order asked": ("one prompt per category" if nb.get("orders_asked_per_category") else
                                        "one message for all categories") if talk else "?",
            "turns (of them workup)": f"{len(rec['turns'])} ({rec['metrics'].get('workup_turns', '?')})",
            "doctor answers": len(talk) if talk else "?",
            "  of those: on the tests of one category": asked if talk else "?",
            "  refused, asked again": len(refusals) if talk else "?",
            "  of those: no <reasoning>": sum("missing <reasoning>" in x for x in refusals) if talk else "?",
            "turns lost": sum(s["refused_actions"].values()),
            "items left out": sum(s["left_out"].values()),
            "tests run": s["test_items_total"],
            "  returned something": te.get("hit", 0),
            "  nothing new": te.get("nothing_new", 0),
            "  not in the record": te.get("unavailable", 0),
            "  of those: category had said so before": again,
            "  same, but it returned something": again_hit,
            "categories named (hold something)": f"{c.get('named', 0)} ({c.get('right', 0)})",
            "results of the record returned": f"{r.get('units_returned', '?')} of {r.get('units', '?')}",
            "final answer": _one(rec["metrics"].get("final_answer") or rec["metrics"].get("outcome"), 44)}


def _plain_copy(folder: Path) -> bool:
    """A session that is a recorded run brought in by Session.from_run and not re-run since: its run is listed already."""
    recs = _jsonl(folder / "trajectories.jsonl") if (folder / "trajectories.jsonl").is_file() else []
    nb = (recs[-1].get("meta", {}).get("notebook") or {}) if recs else {}
    return bool(nb.get("imported_from")) and nb.get("prompt_sets_on_tape") == ["None"]


def measured(*more: Path | str, show: bool = True) -> list[dict]:
    """Every finished episode of this case that is on disk, in numbers — no model is called. Read are the runs
    scripts/run_luna.py recorded under this run root (the frozen wording), this notebook's finished sessions, and
    any other run folder passed in `more`. A session still under way is not listed: `ses.score()` covers it."""
    st = _need()
    folders = sorted(p.parent for p in ROOT.glob("*/*/trajectories.jsonl") if HERE not in p.parents) \
        + sorted(p.parent for p in SESSIONS.glob("*/trajectories.jsonl")) + [Path(m) for m in more]
    rows = [r for r in (_episode_row(f, st["case"], st["order_level"]) for f in dict.fromkeys(folders)
                        if not _plain_copy(f)) if r]
    if show:
        if not rows:
            print(f"no finished episode of {st['case']} at order level {st['order_level']} on disk yet")
            return rows
        width = max(len(k) for k in rows[0]) + 2
        cols = [max(len(str(v)) for v in r.values()) + 2 for r in rows]
        for k in rows[0]:
            print(f"{k:<{width}}" + "".join(f"{str(r[k]):<{w}}" for r, w in zip(rows, cols)))
    return rows
