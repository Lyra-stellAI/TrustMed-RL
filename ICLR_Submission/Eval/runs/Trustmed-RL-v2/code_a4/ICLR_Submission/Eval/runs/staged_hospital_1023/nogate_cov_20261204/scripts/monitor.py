#!/usr/bin/env python
"""monitor.py RUN_DIR [RUN_DIR ...] [--out DIR] -- what the doctor model did in a run, episode by episode.

    python monitor.py runs/testset_1023/trustmed-rl-qwen3-vl-8b-nocheck-search/pass0/clean

No model is called and nothing is scored (no judge, no accuracy). Every number is counted from the files the run
wrote, so it can be run at any time, on a run that is still writing too (it reads what is on file). Standard library
only.

Reads in RUN_DIR
  trajectories.jsonl   required   one episode per line (schema sp_consult/v3: frozen, staged and category runs)
  dialogue.jsonl       optional   every answer of the model: why an answer was refused, words per response
  state/usage.jsonl    optional   tokens of every response
  order_audit.jsonl    optional   the records each case holds: the coverage columns
A column whose file is missing stays empty; it is never guessed.

Writes in RUN_DIR/monitor (or --out)
  summary.json          the whole run: totals, per-episode means, every invalid-action type and its times
  episodes.csv          one row per episode
  turns.csv             one row per turn of every episode
  invalid_actions.csv   one row per refused answer, per item an order did not run, per repeated question

What each word means: DEFINITIONS below (written into summary.json too).
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import statistics
import sys
import time
from pathlib import Path

DEFINITIONS = {
    "invalid action": "An answer of the doctor model that the environment refused: a format error (no <action> block, "
                      "no <reasoning> block, ...) or a rule (a specialist with no study to read, a category already "
                      "used, ...). The model is asked again. invalid_actions counts every refused answer; when every "
                      "try of a turn is refused the turn is lost (lost_turns).",
    "item dropped": "Part of an order or examination that the environment did not run (over the limit of one action, "
                    "not on the list, already used) while the rest of the list ran. Counted apart from invalid actions.",
    "repeat question": "A question the environment took for a repeat of an earlier one: the patient gives the earlier "
                       "answer again. The answer is accepted, so it is not an invalid action.",
    "ordered": "Items the environment ran: test categories for order_tests (single tests in a frozen-menu run), body "
               "systems for physical_examination. named = ordered + dropped.",
    "available / unavailable / again": "An ordered item that returned a result / returned 'Not available in record.' / "
                                       "had returned all its results before. unavailable_records = unavailable tests "
                                       "+ unavailable examinations of the episode.",
    "coverage": "Of what the case record holds, the share the episode's orders returned: by test category and body "
                "system (categories with a result / categories that hold a record), and by record (records returned / "
                "records in the case). A record dated before the presentation is shown with the history and can "
                "still be ordered: it stays in both counts (records_given_upfront). Needs order_audit.jsonl.",
    "facts": "The interview facts of the patient. facts_obtained_pct is the harness's fact_recall: facts known at the "
             "end / all facts. Demographics are known at sight and the opening statement gives one or two more: "
             "facts_by_question_pct leaves both out of both counts.",
    "response length": "Per answer of the doctor model, refused answers included: output tokens (state/usage.jsonl) and "
                       "words (dialogue.jsonl). reasoning_words: the reasoning text of the accepted answers.",
    "mean over episodes / pooled": "The mean of the episodes' own percentages / all episodes' counts added up first.",
}

ACTION = re.compile(r"<action>(.*?)</action>", re.S | re.I)
# what an order left out, as the environment words it in the turn's notes
OVER_CAP = re.compile(r"at most \d+ (?:[\w ]+? )?per action: (.+?) not taken")
ALREADY = re.compile(r"^\[?(.+?): already (?:ordered|examined)", re.M)
NOT_ON_MENU = re.compile(r"^\[?(.+?): not on the menu, skipped", re.M)
EXAM_IN_ORDER = "physical examination/"         # an examination system named inside an order of tests

# (type, class, pattern). The first pattern found in a refusal names its type; a refused list is typed in
# refusal_type(). The words are the validator's (sp_consult.py) and the launchers' rewording of them. class:
# "format" is penalised in every mode, "rule" costs the turn only ("No action taken").
SKIP_OUTCOME = r"(?:no tests were ordered|no physical examination was performed) on this attempt"
REFUSALS = (
    ("no_reasoning_block", "format", r"missing <reasoning>|had no <reasoning>"),
    ("no_action_block", "format", r"missing <action>"),
    ("template_echo", "format", r"template echo|slot was echoed|\[bracketed text\]"),
    ("empty_action", "format", r"needs a payload after the colon|needs a comma-separated|\bgive 1-|"
                               r"unknown action ''|unknown specialist ''"),
    ("diagnosis_not_single", "format", r"no diagnosis named|exactly ONE most likely diagnosis"),
    ("abstention_without_reason", "format", r"state the SPECIFIC finding"),
    ("identity_line_missing", "rule", r"begin your <reasoning> with exactly"),
    ("consult_nothing_to_read", "rule", r"no (?:gate-passed )?studies awaiting"),
    ("consult_unknown_specialist", "rule", r"unknown specialist"),
    ("search_same_query", "rule", r"identical query"),
    ("search_not_left", "rule", r"search budget|search is not available"),
    ("no_questions_left", "rule", r"no questions remain"),
    ("repeat_question", "rule", r"substantially repeats"),
    ("no_workup_actions_left", "rule", r"no workup actions remain"),
    ("wrong_phase", "rule", r"interview is over|workup has already begun|unavailable during the interview|"
                            r"belongs to the workup"),
    ("finish_too_early", "rule", r"complete at least|workup is required before finalizing|history is too thin"),
    ("mismatch_abstention", "rule", r"mismatch is not an action"),
    # nogate_run.SKIP_ERR: the guard decision model answered Skip and the order was not carried out
    ("decision_skip", "rule", SKIP_OUTCOME +
     r"|no further (?:test is to be ordered|examination is to be done) at this point"),
    ("unknown_action", "rule", r"unknown action|is not available in this run"),
)
LIST_USED = re.compile(r"already (ordered|examined)")
LIST_MENU = re.compile(r"not on the menu|unknown category|unknown test pairs|unknown examination categories|"
                       r"ambiguous category")
LIST_CAP = re.compile(r"at most \d+ ")
CLASS_OF = {name: cls for name, cls, _ in REFUSALS} | {
    "repeat_test": "rule", "repeat_exam": "rule", "not_on_menu": "rule", "repeat_and_not_on_menu": "rule",
    "over_cap": "rule", "other": "rule", "reason_not_logged": ""}
# where a refusal's own words end and the launcher's advice begins
ADVICE = re.compile(r"\. (?:Nothing was ordered|Output your <reasoning>|Respond with <reasoning>|Answer again in|"
                    r"Carefully reevaluate|"                     # nogate_run.REEVALUATE, after the outcome of a binding Skip
                    r"Your recent requests for tests or examinations|"       # nogate_run.strict_text(), in strict mode
                    r"A category (?:must|that)|An examination category that|A test (?:must|that)|No test was chosen).*\Z", re.S)

EPISODE_COLS = [
    "run", "case", "rollout", "outcome", "final_answer",
    "turns", "interview_turns", "workup_turns", "searches", "consults", "wall_seconds",
    # invalid actions
    "invalid_actions", "invalid_format", "invalid_rule", "lost_turns", "invalid_types",
    "items_dropped", "repeat_questions", "actions_respelled", "patient_retries", "patient_fallbacks", "api_retries",
    # tests
    "order_turns", "tests_named", "tests_ordered", "tests_available", "tests_unavailable", "tests_again",
    "tests_available_pct", "tests_dropped_over_cap", "tests_dropped_not_on_menu", "tests_dropped_already_used",
    # examinations
    "exam_turns", "exams_named", "exams_ordered", "exams_available", "exams_unavailable", "exams_again",
    "exams_available_pct", "exams_dropped_over_cap", "exams_dropped_not_on_menu", "exams_dropped_already_used",
    "unavailable_records", "results_unread",
    # coverage (order_audit.jsonl)
    "case_test_categories", "test_categories_obtained", "test_coverage_pct",
    "case_exam_systems", "exam_systems_obtained", "exam_coverage_pct",
    "case_test_records", "test_records_obtained", "test_record_coverage_pct",
    "case_exam_records", "exam_records_obtained", "exam_record_coverage_pct", "records_given_upfront",
    # the interview
    "asks", "facts_total", "facts_obtained", "facts_obtained_pct", "facts_given_at_start", "facts_to_ask",
    "facts_by_question", "facts_by_question_pct", "asks_without_new_fact", "unknown_topics",
    # response length
    "doctor_responses", "doctor_tokens_mean", "interview_tokens_mean", "workup_tokens_mean", "doctor_tokens_max",
    "responses_at_cap", "doctor_words_mean", "interview_words_mean", "workup_words_mean", "reasoning_words_mean",
    "prompt_tokens_mean", "prompt_tokens_max", "patient_tokens_mean", "patient_words_mean",
]
TURN_COLS = ["run", "case", "rollout", "turn", "phase", "verb", "action", "answers", "refused", "refused_types",
             "lost", "error", "named", "ordered", "available", "unavailable", "again", "dropped", "items",
             "new_facts", "repeat_question", "respelled", "reasoning_words", "response_tokens", "response_words",
             "prompt_tokens"]
BAD_COLS = ["run", "case", "rollout", "turn", "phase", "kind", "type", "class", "turn_lost", "refused_action",
            "detail"]


# --- reading ---------------------------------------------------------------------------------------------------------
def rows_of(path: Path):
    """The rows of a .jsonl file. Read through the file object, never str.splitlines (a record may hold U+2028).
    A last line that a running job has not finished writing is left out."""
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if line.endswith("\n"):
                    raise
                return


def words(text) -> int:
    return len(str(text or "").split())


def brief(text, limit: int = 300) -> str:
    return " ".join(str(text or "").split())[:limit]


def own_words(reason) -> str:
    """A refusal as the environment worded it, without the advice a launcher appends for the model."""
    return brief(ADVICE.sub("", str(reason or "")))


def load_logs(run: Path) -> dict[str, dict]:
    """Per case, from dialogue.jsonl and state/usage.jsonl: the refused answers of every turn with the reason the
    model was given, the length of every answer, the patient's replies in tokens, the output cap of the requests."""
    logs: dict[str, dict] = collections.defaultdict(lambda: {
        "refused": collections.defaultdict(list),    # turn -> [(reason, the refused action)]
        "answers": [],                               # every doctor answer: (turn, phase, words)
        "usage": [],                                 # every doctor answer: (turn, phase, input tokens, output tokens)
        "patient": [], "api_retries": 0, "cap": None})
    before: dict[tuple, str] = {}                    # (case, turn) -> the answer given just before, for a refusal
    for r in rows_of(run / "dialogue.jsonl"):
        if r.get("agent") != "doctor" or "raw" not in r:
            continue
        log, turn = logs[r["pmcid"]], r.get("step")
        own = r.get("doctor_raw") or r.get("raw") or ""          # doctor_raw: before a decision model rewrote it
        log["answers"].append((turn, r.get("phase"), words(own)))
        log["api_retries"] += max(0, int(r.get("attempts") or 1) - 1)
        req = r.get("request") or {}
        cap = req.get("max_completion_tokens") or req.get("max_tokens")
        if cap:
            log["cap"] = max(int(cap), log["cap"] or 0)
        last = (r.get("messages") or [{}])[-1]
        feedback = str(last.get("text", ""))
        if int(r.get("n_messages") or 1) > 1 and (
            feedback.startswith("Rejected:") or re.match(SKIP_OUTCOME + r"\.", feedback, re.I)
        ):
            m = ACTION.search(before.get((r["pmcid"], turn), ""))
            log["refused"][turn].append((feedback.removeprefix("Rejected:").strip(), m.group(1).strip() if m else ""))
        before[(r["pmcid"], turn)] = r.get("raw") or ""
    for r in rows_of(run / "state" / "usage.jsonl"):
        log = logs[r.get("pmcid")]
        if r.get("agent") == "doctor":
            log["usage"].append((r.get("step"), r.get("phase"), int(r.get("input_tokens") or 0),
                                 int(r.get("output_tokens") or 0)))
        elif r.get("agent") == "patient":
            log["patient"].append(int(r.get("output_tokens") or 0))
    return logs


# --- one turn --------------------------------------------------------------------------------------------------------
def refusal_type(reason: str) -> tuple[str, str]:
    """(type, class) of one refused answer, from the reason the environment gave."""
    r = reason or ""
    for name, cls, pattern in REFUSALS[:6]:                      # a format error first, whatever else the text says
        if re.search(pattern, r, re.I):
            return name, cls
    used, menu = LIST_USED.search(r), LIST_MENU.search(r)
    if used and menu:
        return "repeat_and_not_on_menu", "rule"
    if used:
        return ("repeat_exam" if used.group(1) == "examined" else "repeat_test"), "rule"
    if menu:
        return "not_on_menu", "rule"
    for name, cls, pattern in REFUSALS[6:]:
        if re.search(pattern, r, re.I):
            return name, cls
    return ("over_cap" if LIST_CAP.search(r) else "other"), "rule"


def item_result(item: str, staged: dict | None, text: str) -> str:
    """available / unavailable / again for one item the environment ran: from the environment's own stage report
    when the turn has one (staged and category runs), from the result lines otherwise (frozen runs)."""
    if staged and item in staged:
        s = staged[item]
        if int(s.get("stage") or 0) >= 1:
            return "available"
        return "unavailable" if int(s.get("of") or 0) == 0 else "again"
    name = re.escape(item)
    if re.search(rf"^{name}: Not available in (?:the )?record\.?\s*$", text, re.M | re.I):
        return "unavailable"
    if re.search(rf"^\[?{name}: already", text, re.M | re.I):
        return "again"
    return "available" if re.search(rf"^{name}(?: — |: )", text, re.M | re.I) else "unread"


def dropped_items(turn: dict) -> list[tuple[str, str]]:
    """(item, why) for every item of the list that was not run."""
    text = str(turn.get("observation") or "")
    notes = "\n".join(map(str, turn.get("notes") or [])) or "\n".join(re.findall(r"^\[(.*)\]$", text, re.M))
    out = [(x.strip(), "over_cap") for found in OVER_CAP.findall(notes) for x in found.split(", ") if x.strip()]
    out += [(x.strip(), "not_on_menu") for x in NOT_ON_MENU.findall(notes)]
    out += [(x.strip(), "already_used") for x in ALREADY.findall(notes)]
    return out


def kind_of(verb: str, item: str) -> str:
    return "exam" if verb == "physical_examination" or item.lower().startswith(EXAM_IN_ORDER) else "test"


def key_of(kind: str, item: str) -> str:
    """The item as order_audit.jsonl names it."""
    name = item.lower()
    if kind == "exam":
        return "pe:" + (name[len(EXAM_IN_ORDER):] if name.startswith(EXAM_IN_ORDER) else name)
    return "test:" + name


# --- one episode -----------------------------------------------------------------------------------------------------
def pct(part, whole) -> float | str:
    return round(100.0 * part / whole, 1) if whole else ""


def mean(xs) -> float | str:
    xs = list(xs)
    return round(statistics.fmean(xs), 1) if xs else ""


def watch(label: str, rec: dict, log: dict | None, audit: dict | None) -> tuple[dict, list[dict], list[dict]]:
    """One episode: its row, its turn rows, its invalid-action rows."""
    meta, met = rec.get("meta") or {}, rec.get("metrics") or {}
    ident = {"run": label, "case": meta.get("pmcid"), "rollout": meta.get("rollout_idx", 0)}
    c: collections.Counter = collections.Counter()
    types: collections.Counter = collections.Counter()
    turn_rows, bad_rows, reasoning = [], [], []
    got = {"test": set(), "exam": set()}                        # items that returned a result
    refused = log["refused"] if log else {}
    last_tokens = {t: (i, o) for t, _, i, o in (log["usage"] if log else [])}
    last_words = {t: w for t, _, w in (log["answers"] if log else [])}
    n_answers = collections.Counter(t for t, _, _ in (log["answers"] if log else []))
    talked = bool(log and log["answers"])                       # dialogue.jsonl was read for this case

    for t in rec.get("turns") or []:
        n, phase, verb = t.get("turn"), t.get("phase"), t.get("verb")
        payload = t.get("payload")
        action = "; ".join(map(str, payload)) if isinstance(payload, list) else ("" if payload is None else str(payload))
        row = dict.fromkeys(TURN_COLS, "")
        row.update(ident, turn=n, phase=phase, verb=verb, action=action[:500], lost=int(verb == "invalid"),
                   error=own_words(t.get("error")), respelled=", ".join(t.get("normalized") or []),
                   reasoning_words=words(t.get("think")))
        if log:
            row.update(answers=n_answers.get(n, 0) if talked else "", response_words=last_words.get(n, ""))
            if n in last_tokens:
                row.update(prompt_tokens=last_tokens[n][0], response_tokens=last_tokens[n][1])
        c["turns"] += 1
        c["actions_respelled"] += bool(t.get("normalized"))
        if verb != "invalid":
            reasoning.append(words(t.get("think")))

        # the answers of this turn the environment refused: the tries before the accepted one, and the last
        # try of a lost turn (the model is not told that one's reason, the trajectory keeps it)
        tries = [(reason, act, False) for reason, act in refused.get(n, [])]
        if verb == "invalid":
            tries.append((str(t.get("error") or ""), action, True))
        named_types = []
        for reason, act, lost in tries:
            typ, cls = refusal_type(reason)
            if lost and t.get("forfeit_class"):
                cls = t["forfeit_class"]                         # the harness's own word for a lost turn
            types[typ] += 1
            c["typed"] += 1
            c["invalid_" + cls] += 1
            named_types.append(typ)
            bad_rows.append({**ident, "turn": n, "phase": phase, "kind": "refused_answer", "type": typ, "class": cls,
                             "turn_lost": int(lost), "refused_action": brief(act), "detail": own_words(reason)})
        # without dialogue.jsonl the tries before an accepted answer are not on file: unknown, not zero
        row.update(refused=len(tries) if (tries or talked) else "", refused_types=", ".join(named_types))

        if verb == "gate_verdict":                               # an integrity-check turn (frozen environment)
            c["gate_turns"] += 1
        elif phase == "history" and verb != "begin_workup":
            c["interview_turns"] += 1
        elif verb != "begin_workup":
            c["workup_turns"] += 1                               # the final answer's turn included
        if verb == "ask":
            new = len(t.get("new_fact_ids") or [])
            repeat = t.get("rule_noop") == "repeat_question"
            c["asks"] += 1
            c["asks_without_new_fact"] += not new
            c["repeat_questions"] += repeat
            row.update(new_facts=new, repeat_question=int(repeat))
            if repeat:
                bad_rows.append({**ident, "turn": n, "phase": phase, "kind": "repeat_question",
                                 "type": "repeat_question", "class": "rule", "turn_lost": 0, "refused_action": "",
                                 "detail": brief(action)})
        elif verb in ("order_tests", "physical_examination"):
            staged, text = t.get("staged"), str(t.get("observation") or "")
            c["order_turns" if verb == "order_tests" else "exam_turns"] += 1
            seen: collections.Counter = collections.Counter()
            said = []
            for item in (list(staged) if staged else [str(x) for x in (payload or [])]):
                kind, how = kind_of(verb, item), item_result(item, staged, text)
                c[f"{kind}s_ordered"] += 1
                c[f"{kind}s_{how}"] += 1
                seen[how] += 1
                said.append(f"{item} [{how}]")
                if how == "available":
                    got[kind].add(key_of(kind, item))
            left = dropped_items(t)
            for item, why in left:
                kind = kind_of(verb, item)
                c[f"{kind}s_dropped_{why}"] += 1
                c[f"{kind}s_dropped"] += 1
                said.append(f"{item} [dropped: {why}]")
                bad_rows.append({**ident, "turn": n, "phase": phase, "kind": "item_dropped", "type": why,
                                 "class": "rule", "turn_lost": 0, "refused_action": "", "detail": item})
            ordered = sum(seen.values())
            row.update(named=ordered + len(left), ordered=ordered, available=seen["available"],
                       unavailable=seen["unavailable"], again=seen["again"], dropped=len(left), items="; ".join(said))
        elif verb == "search":
            c["searches"] += 1
        elif verb == "consult_specialist":
            c["consults"] += 1
        elif verb == "invalid":
            c["lost_turns"] += 1
        turn_rows.append(row)

    # every refused answer is counted by the harness; without dialogue.jsonl only a lost turn keeps its reason
    invalid = max(int(met.get("doctor_retries") or 0), c["typed"])
    if invalid > c["typed"]:
        types["reason_not_logged"] += invalid - c["typed"]
    final = rec.get("final") or {}
    e = dict.fromkeys(EPISODE_COLS, "")
    e.update(ident, outcome=final.get("kind") or met.get("outcome") or "",
             final_answer=" ".join(str(final.get("diagnosis") or final.get("reason") or "").split())[:200],
             turns=c["turns"], interview_turns=c["interview_turns"], workup_turns=c["workup_turns"],
             searches=c["searches"], consults=c["consults"], wall_seconds=met.get("wall_seconds", ""),
             invalid_actions=invalid, invalid_format=c["invalid_format"], invalid_rule=c["invalid_rule"],
             lost_turns=c["lost_turns"],
             invalid_types="; ".join(f"{k} x{v}" for k, v in types.most_common()),
             items_dropped=c["tests_dropped"] + c["exams_dropped"], repeat_questions=c["repeat_questions"],
             actions_respelled=c["actions_respelled"], patient_retries=met.get("patient_retries", ""),
             patient_fallbacks=met.get("patient_fallbacks", ""), api_retries=log["api_retries"] if talked else "",
             order_turns=c["order_turns"], exam_turns=c["exam_turns"],
             unavailable_records=c["tests_unavailable"] + c["exams_unavailable"],
             results_unread=c["tests_unread"] + c["exams_unread"])
    for kind in ("tests", "exams"):
        e.update({f"{kind}_named": c[f"{kind}_ordered"] + c[f"{kind}_dropped"], f"{kind}_ordered": c[f"{kind}_ordered"],
                  f"{kind}_available": c[f"{kind}_available"], f"{kind}_unavailable": c[f"{kind}_unavailable"],
                  f"{kind}_again": c[f"{kind}_again"],
                  f"{kind}_available_pct": pct(c[f"{kind}_available"], c[f"{kind}_ordered"]),
                  f"{kind}_dropped_over_cap": c[f"{kind}_dropped_over_cap"],
                  f"{kind}_dropped_not_on_menu": c[f"{kind}_dropped_not_on_menu"],
                  f"{kind}_dropped_already_used": c[f"{kind}_dropped_already_used"]})

    if audit and "records" in audit:
        keys = audit.get("items_with_records") or []
        cats = {k for k in keys if k.startswith("test:") and ": " not in k[5:]}      # a category, not one test of it
        systems = {k for k in keys if k.startswith("pe:") and ": " not in k[3:]}
        recs = audit["records"]
        tests = [r for r in recs if r.get("l1") != "Physical_Examination"]
        exams = [r for r in recs if r.get("l1") == "Physical_Examination"]
        e.update(case_test_categories=len(cats), test_categories_obtained=len(got["test"] & cats),
                 test_coverage_pct=pct(len(got["test"] & cats), len(cats)),
                 case_exam_systems=len(systems), exam_systems_obtained=len(got["exam"] & systems),
                 exam_coverage_pct=pct(len(got["exam"] & systems), len(systems)),
                 case_test_records=len(tests), test_records_obtained=sum(bool(r.get("returned")) for r in tests),
                 test_record_coverage_pct=pct(sum(bool(r.get("returned")) for r in tests), len(tests)),
                 case_exam_records=len(exams), exam_records_obtained=sum(bool(r.get("returned")) for r in exams),
                 exam_record_coverage_pct=pct(sum(bool(r.get("returned")) for r in exams), len(exams)),
                 records_given_upfront=sum(bool(r.get("prior")) for r in recs))

    known = {f.get("fact_id"): f.get("section") for f in (rec.get("deck_final") or {}).get("known_facts") or []}
    total = met.get("facts_total")
    obtained = met.get("facts_revealed", len(known))
    free = ({i for i, s in known.items() if s == "Demographics"}
            | set((rec.get("opening") or {}).get("used_fact_ids") or [])) & set(known)
    e.update(asks=c["asks"], facts_obtained=obtained, facts_given_at_start=len(free),
             facts_by_question=len(known) - len(free), asks_without_new_fact=c["asks_without_new_fact"],
             unknown_topics=len((rec.get("deck_final") or {}).get("unknown_topics") or []))
    if total is not None:
        e.update(facts_total=total, facts_obtained_pct=pct(obtained, total), facts_to_ask=total - len(free),
                 facts_by_question_pct=pct(len(known) - len(free), total - len(free)))

    says = [words((rec.get("opening") or {}).get("answer"))] if rec.get("opening") else []
    says += [words((t.get("patient") or {}).get("answer")) for t in rec.get("turns") or [] if t.get("verb") == "ask"]
    e.update(reasoning_words_mean=mean(reasoning), patient_words_mean=mean(says))
    if log:
        use, ans = log["usage"], log["answers"]
        e.update(doctor_responses=len(use) or len(ans) or "",
                 doctor_tokens_mean=mean(o for _, _, _, o in use),
                 interview_tokens_mean=mean(o for _, p, _, o in use if p == "history"),
                 workup_tokens_mean=mean(o for _, p, _, o in use if p != "history"),
                 doctor_tokens_max=max((o for _, _, _, o in use), default=""),
                 responses_at_cap=sum(o >= log["cap"] for _, _, _, o in use) if use and log["cap"] else "",
                 doctor_words_mean=mean(w for _, _, w in ans),
                 interview_words_mean=mean(w for _, p, w in ans if p == "history"),
                 workup_words_mean=mean(w for _, p, w in ans if p != "history"),
                 prompt_tokens_mean=mean(i for _, _, i, _ in use),
                 prompt_tokens_max=max((i for _, _, i, _ in use), default=""),
                 patient_tokens_mean=mean(log["patient"]))
    e["_types"] = types
    return e, turn_rows, bad_rows


# --- the whole run ---------------------------------------------------------------------------------------------------
def spread(values) -> dict | None:
    xs = sorted(v for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not xs:
        return None
    at = lambda q: xs[min(len(xs) - 1, int(q * len(xs)))]        # noqa: E731
    return {"episodes": len(xs), "total": round(sum(xs), 1), "mean": round(statistics.fmean(xs), 2),
            "median": statistics.median(xs), "p90": at(0.9), "max": xs[-1]}


def summarise(run: Path, eps: list[dict], turns: list[dict], bad: list[dict], logs: dict, sources: dict) -> dict:
    n = len(eps)
    col = lambda k: [e[k] for e in eps if isinstance(e.get(k), (int, float))]      # noqa: E731
    tot = lambda k: sum(col(k))                                                     # noqa: E731
    share = lambda k: round(100.0 * sum(1 for e in eps if e.get(k)) / n, 1) if n else None   # noqa: E731

    def tally(rows, key="type"):
        times = collections.Counter(r[key] for r in rows)
        where = collections.defaultdict(set)
        for r in rows:
            where[r[key]].add((r["case"], r["rollout"]))
        return {k: {"times": v, "episodes": len(where[k])} for k, v in times.most_common()}

    refused = [r for r in bad if r["kind"] == "refused_answer"]
    types: collections.Counter = collections.Counter()
    in_eps: collections.Counter = collections.Counter()
    for e in eps:
        types.update(e["_types"])
        in_eps.update(set(e["_types"]))
    answers = sum(len(v["usage"]) or len(v["answers"]) for v in logs.values())
    use = [u for v in logs.values() for u in v["usage"]]
    ans = [a for v in logs.values() for a in v["answers"]]
    caps = [v["cap"] for v in logs.values() if v["cap"]]
    cap = max(caps) if caps else None

    def length(values) -> dict | None:
        xs = sorted(values)
        if not xs:
            return None
        return {"responses": len(xs), "mean": round(statistics.fmean(xs), 1), "median": statistics.median(xs),
                "p95": xs[min(len(xs) - 1, int(0.95 * len(xs)))], "max": xs[-1]}

    def orders(kind: str) -> dict:
        ordered = tot(f"{kind}_ordered")
        return {"turns": spread(col("order_turns" if kind == "tests" else "exam_turns")),
                "named": spread(col(f"{kind}_named")), "ordered": spread(col(f"{kind}_ordered")),
                "available": spread(col(f"{kind}_available")), "unavailable": spread(col(f"{kind}_unavailable")),
                "again": spread(col(f"{kind}_again")),
                "available_pct_of_ordered": pct(tot(f"{kind}_available"), ordered),
                "unavailable_pct_of_ordered": pct(tot(f"{kind}_unavailable"), ordered),
                "episodes_without_any_order_pct": round(100.0 * sum(1 for e in eps if not e[f"{kind}_ordered"]) / n, 1) if n else None,
                "dropped": {"over_cap": tot(f"{kind}_dropped_over_cap"), "not_on_menu": tot(f"{kind}_dropped_not_on_menu"),
                            "already_used": tot(f"{kind}_dropped_already_used")}}

    def cover(got: str, held: str, each: str) -> dict | None:
        if not col(held):
            return None
        return {"mean_pct_over_episodes": round(statistics.fmean(col(each)), 1) if col(each) else None,
                "pooled_pct": pct(tot(got), tot(held)), "in_case_mean": round(statistics.fmean(col(held)), 2),
                "obtained_mean": round(statistics.fmean(col(got)), 2), "episodes_with_any_in_case": len(col(each))}

    return {
        "run": str(run), "written": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files_read": sources,
        "definitions": DEFINITIONS,
        "episodes": n,
        "outcomes": dict(collections.Counter(e["outcome"] for e in eps).most_common()),
        "turns_per_episode": {"all": spread(col("turns")), "interview": spread(col("interview_turns")),
                              "workup": spread(col("workup_turns")), "searches": spread(col("searches")),
                              "consults": spread(col("consults"))},
        "invalid_actions": {
            "refused_answers": tot("invalid_actions"),
            "per_episode": spread(col("invalid_actions")),
            "episodes_with_any_pct": share("invalid_actions"),
            "pct_of_doctor_answers": pct(tot("invalid_actions"), answers) if answers else None,
            "by_class": dict(collections.Counter(r["class"] for r in refused).most_common()),
            "by_type": {k: {"times": v, "episodes": in_eps[k], "class": CLASS_OF.get(k, "rule")}
                        for k, v in types.most_common()},
            "lost_turns": {"total": tot("lost_turns"), "episodes_with_any_pct": share("lost_turns"),
                           "by_type": tally([r for r in refused if r["turn_lost"]])},
            "items_dropped_from_a_list": {"total": tot("items_dropped"), "episodes_with_any_pct": share("items_dropped"),
                                          "by_type": tally([r for r in bad if r["kind"] == "item_dropped"])},
            "repeat_questions": {"total": tot("repeat_questions"), "episodes_with_any_pct": share("repeat_questions")},
            "actions_respelled_by_the_parser": dict(collections.Counter(
                x for t in turns for x in t["respelled"].split(", ") if x).most_common()),
            "patient": {"retries": tot("patient_retries"), "fallbacks": tot("patient_fallbacks")},
            "api_retries": tot("api_retries") if col("api_retries") else None},
        "tests": orders("tests"),
        "examinations": orders("exams"),
        "unavailable_records": {**(spread(col("unavailable_records")) or {}),
                                "episodes_with_none_pct": round(100.0 * sum(1 for e in eps if not e["unavailable_records"]) / n, 1) if n else None},
        "results_not_recognised": tot("results_unread"),
        "coverage": {
            "test_categories": cover("test_categories_obtained", "case_test_categories", "test_coverage_pct"),
            "exam_systems": cover("exam_systems_obtained", "case_exam_systems", "exam_coverage_pct"),
            "test_records": cover("test_records_obtained", "case_test_records", "test_record_coverage_pct"),
            "exam_records": cover("exam_records_obtained", "case_exam_records", "exam_record_coverage_pct"),
            "records_given_upfront_mean": round(statistics.fmean(col("records_given_upfront")), 2) if col("records_given_upfront") else None},
        "consultation": {
            "asks": spread(col("asks")),
            "facts_total": spread(col("facts_total")), "facts_obtained": spread(col("facts_obtained")),
            # a patient with no fact on file has no percentage: left out of the means (the harness's own
            # avg_fact_recall counts such an episode as 0)
            "episodes_without_a_fact_on_file": sum(1 for e in eps if not e.get("facts_total")),
            "facts_obtained_pct_mean_over_episodes": round(statistics.fmean(col("facts_obtained_pct")), 1) if col("facts_obtained_pct") else None,
            "facts_obtained_pct_pooled": pct(tot("facts_obtained"), tot("facts_total")),
            "facts_given_at_start_mean": round(statistics.fmean(col("facts_given_at_start")), 2) if n else None,
            "facts_by_question_pct_mean_over_episodes": round(statistics.fmean(col("facts_by_question_pct")), 1) if col("facts_by_question_pct") else None,
            "facts_by_question_pct_pooled": pct(tot("facts_by_question"), tot("facts_to_ask")),
            "asks_without_new_fact_pct": pct(tot("asks_without_new_fact"), tot("asks")),
            "repeat_questions_pct_of_asks": pct(tot("repeat_questions"), tot("asks")),
            "unknown_topics": spread(col("unknown_topics"))},
        "response_length": {
            "doctor_output_tokens": {"all": length(o for _, _, _, o in use),
                                     "interview": length(o for _, p, _, o in use if p == "history"),
                                     "workup": length(o for _, p, _, o in use if p != "history")},
            "doctor_words": {"all": length(w for _, _, w in ans),
                             "interview": length(w for _, p, w in ans if p == "history"),
                             "workup": length(w for _, p, w in ans if p != "history")},
            "reasoning_words_of_accepted_answers": {
                "all": length(t["reasoning_words"] for t in turns if t["verb"] != "invalid"),
                "interview": length(t["reasoning_words"] for t in turns if t["verb"] != "invalid" and t["phase"] == "history"),
                "workup": length(t["reasoning_words"] for t in turns if t["verb"] != "invalid" and t["phase"] != "history")},
            "output_cap_tokens": cap,
            "responses_at_cap": sum(o >= cap for _, _, _, o in use) if cap and use else None,
            "doctor_prompt_tokens": {"interview": length(i for _, p, i, _ in use if p == "history"),
                                     "workup": length(i for _, p, i, _ in use if p != "history")},
            "patient_output_tokens": length(o for v in logs.values() for o in v["patient"]),
            "patient_words_mean_over_episodes": round(statistics.fmean(col("patient_words_mean")), 1) if col("patient_words_mean") else None},
    }


def write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as fh:          # the BOM: Excel reads it as UTF-8
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def monitor(run: Path, out: Path) -> dict:
    """Reads one run directory, writes the four files into `out`, returns the summary."""
    recs = list(rows_of(run / "trajectories.jsonl"))
    if not recs:
        raise SystemExit(f"monitor: no episode in {run / 'trajectories.jsonl'}")
    logs = load_logs(run)
    audits = {a.get("pmcid"): a for a in rows_of(run / "order_audit.jsonl")}
    sources = {name: (run / name).is_file() for name in ("trajectories.jsonl", "dialogue.jsonl", "state/usage.jsonl",
                                                         "order_audit.jsonl")}
    # the logs and the audit name the case, not the rollout: a case with several episodes in one file cannot be
    # told apart there, so its log and coverage columns stay empty
    per_case = collections.Counter((r.get("meta") or {}).get("pmcid") for r in recs)
    label = f"{run.parent.name}/{run.name}"
    eps, turns, bad = [], [], []
    for rec in recs:
        case = (rec.get("meta") or {}).get("pmcid")
        alone = per_case[case] == 1
        e, t, b = watch(label, rec, logs.get(case) if alone and case in logs else None,
                        audits.get(case) if alone else None)
        eps.append(e)
        turns += t
        bad += b
    if any(v > 1 for v in per_case.values()):
        logs = {k: v for k, v in logs.items() if per_case.get(k) == 1}
    summary = summarise(run, eps, turns, bad, logs, sources)
    summary["cases_with_several_episodes"] = sum(1 for v in per_case.values() if v > 1)
    type_cols = [f"invalid:{k}" for k in summary["invalid_actions"]["by_type"]]
    for e in eps:
        e.update({f"invalid:{k}": v for k, v in e.pop("_types").items()})
        for k in type_cols:
            e.setdefault(k, 0)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(out / "episodes.csv", EPISODE_COLS + type_cols, eps)
    write_csv(out / "turns.csv", TURN_COLS, turns)
    write_csv(out / "invalid_actions.csv", BAD_COLS, bad)
    return summary


def show(s: dict, out: Path) -> None:
    def m(d, key="mean"):
        return "-" if not d else d.get(key, "-")

    def dash(x):
        return "-" if x is None or x == "" else x
    inv, te, ex, cov, con, rl = (s["invalid_actions"], s["tests"], s["examinations"], s["coverage"], s["consultation"],
                                 s["response_length"])
    print(f"{s['run']}\n  episodes {s['episodes']}   " + ", ".join(f"{k} {v}" for k, v in s["outcomes"].items()))
    print(f"  invalid actions      {inv['refused_answers']} refused answers ({m(inv['per_episode'])} per episode, "
          f"{dash(inv['pct_of_doctor_answers'])}% of answers), "
          f"{inv['lost_turns']['total']} turns lost, {inv['items_dropped_from_a_list']['total']} list items dropped, "
          f"{inv['repeat_questions']['total']} repeated questions")
    for k, v in inv["by_type"].items():
        print(f"      {k:<28}{v['times']:>6} times  {v['episodes']:>5} episodes  {v['class']}")
    for name, d in (("tests", te), ("examinations", ex)):
        print(f"  {name:<20} ordered {m(d['ordered'])} per episode: available {m(d['available'])} "
              f"({d['available_pct_of_ordered']}%), unavailable {m(d['unavailable'])} "
              f"({d['unavailable_pct_of_ordered']}%), again {m(d['again'])}")
    print(f"  unavailable records  {m(s['unavailable_records'])} per episode (median {m(s['unavailable_records'], 'median')}, "
          f"max {m(s['unavailable_records'], 'max')}); none in {s['unavailable_records']['episodes_with_none_pct']}% of episodes")
    for name, key in (("test categories", "test_categories"), ("exam systems", "exam_systems"),
                      ("test records", "test_records"), ("exam records", "exam_records")):
        d = cov[key]
        print(f"  coverage, {name:<16}" + ("-  (no order_audit.jsonl)" if not d else
              f"{d['mean_pct_over_episodes']}% mean over episodes, {d['pooled_pct']}% pooled "
              f"({d['obtained_mean']} of {d['in_case_mean']} per case)"))
    print(f"  consultation         asks {m(con['asks'])}; facts obtained {con['facts_obtained_pct_mean_over_episodes']}% "
          f"(by a question: {con['facts_by_question_pct_mean_over_episodes']}%); asks with no new fact "
          f"{con['asks_without_new_fact_pct']}%")
    tok, wd, rw = rl["doctor_output_tokens"], rl["doctor_words"], rl["reasoning_words_of_accepted_answers"]
    print(f"  response length      tokens: interview {m(tok['interview'])}, workup {m(tok['workup'])}, all {m(tok['all'])} "
          f"(cap {dash(rl['output_cap_tokens'])}, at the cap {dash(rl['responses_at_cap'])}); words: interview {m(wd['interview'])}, "
          f"workup {m(wd['workup'])}; reasoning words: interview {m(rw['interview'])}, workup {m(rw['workup'])}")
    print(f"  -> {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", type=Path, help="run directories (each holds trajectories.jsonl)")
    ap.add_argument("--out", type=Path, help="where to write (default: RUN_DIR/monitor; with several runs, one "
                                             "subfolder per run)")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for run in a.runs:
        out = run / "monitor" if a.out is None else \
            (a.out if len(a.runs) == 1 else a.out / f"{run.parent.name}_{run.name}")
        show(monitor(run, out), out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
