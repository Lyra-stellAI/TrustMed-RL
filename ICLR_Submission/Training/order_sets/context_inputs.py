"""Project a simulator trajectory to the text visible immediately before an order decision."""
import re
from functools import lru_cache

from reasoning_text import ReasoningText


PATIENT = re.compile(r"\bPT-\d+\b", re.I)
IMAGE_NOTICE = re.compile(r"\[(?:image IMG-\d+ attached|same image as IMG-\d+)[^\]]*\]", re.I)
PENDING_IMAGE = re.compile(r"\[image pending[^\]]*\]", re.I)
RESULT_HEADER = re.compile(r"^Results for patient\s*(?:\((.*)\))?\s*:\s*$", re.I)
UNAVAILABLE = re.compile(r"^.{0,100}:\s*Not available in (?:the )?record\.?$", re.I)
SOURCE_PREFIX = re.compile(r"^(?:Imaging|Laboratory|Pathology|Physiologic|Procedure|Physical examination)\s*/[^:\n—]+(?:\s*—\s*|:\s*)", re.I)
WORKUP = {"order_tests", "physical_examination", "consult_specialist", "deliver", "continue_results"}


class ClinicalText:
    def __init__(self, actions, legacy=None):
        self.reasoning = ReasoningText(actions, legacy)
        self.exam_systems = {a.split("/", 1)[1].casefold() for a in actions if a.startswith("Physical examination/")}

    @lru_cache(maxsize=16384)
    def clean(self, value):
        return self.reasoning(PATIENT.sub("", value)).strip()

    @lru_cache(maxsize=16384)
    def result(self, value):
        lines = []
        value = PENDING_IMAGE.sub("Image pending.", IMAGE_NOTICE.sub("Image acquired.", PATIENT.sub("", value)))
        for line in value.splitlines():
            line = line.strip()
            if line.startswith("[") and re.search(r"already (?:ordered|requested|examined)|skipped|not taken|at most \d+ per action|not on the menu", line, re.I):
                continue
            header = RESULT_HEADER.fullmatch(line)
            if header:
                line = (header[1] or "").strip()
            elif UNAVAILABLE.fullmatch(line):
                line = "Result unavailable."
            else:
                # The simulator prefixes findings with the requested legacy category or exam system.
                # Only the actual named finding and result are part of the patient evidence.
                prefix, delim, finding = line.partition(" — ")
                if delim and (prefix.casefold() in self.exam_systems or self.reasoning.qualified.fullmatch(prefix)):
                    line = finding
                line = SOURCE_PREFIX.sub("", line)
                line = re.sub(r"\s*\(patient\s*\)", "", line, flags=re.I)
            if line and (line != "Result unavailable." or not lines or lines[-1] != line):
                lines.append(line)
        return self.clean("\n".join(lines))


def snapshots(episode, wanted, clinical):
    """Yield a snapshot before consuming the action, patient response, or observation of that turn."""
    history, workup = [], []
    opening = clinical.clean((episode.get("opening") or {}).get("answer") or "")
    if opening:
        history.append({"turn": 0, "answer": opening})
    last = 0
    for step in episode["turns"]:
        turn = step["turn"]
        if turn <= last:
            raise ValueError(f"Non-increasing trajectory turn {turn} after {last}")
        last = turn
        if turn in wanted:
            yield turn, clinical.reasoning(step["think"]), history.copy(), workup.copy()
        if turn >= max(wanted):
            break
        if step["verb"] == "ask":
            q = step.get("payload")
            answer = (step.get("patient") or {}).get("answer")
            q = clinical.clean(q) if isinstance(q, str) else ""
            answer = clinical.clean(answer) if isinstance(answer, str) else ""
            if q or answer:
                history.append({"turn": turn, "question": q, "answer": answer})
        elif step["verb"] in WORKUP and isinstance(step.get("observation"), str):
            result = clinical.result(step["observation"])
            if result:
                workup.append({"turn": turn, "result": result})


def state_events(row, clinical):
    """The training and serving whitelist. Sort prior events, then append the current reasoning."""
    reasoning = clinical.reasoning(row["reasoning"]).strip()
    history = row.get("prior_history", row.get("history", [])) or []
    workup = row.get("prior_workup", []) or []
    if isinstance(history, str):
        history = [{"turn": 0, "answer": history}]
    if isinstance(workup, str):
        workup = [{"turn": 0, "result": workup}]
    current_turn = row.get("turn")
    events = []
    for kind, records in enumerate((history, workup)):
        for i, item in enumerate(records):
            turn = item.get("turn", i)
            if current_turn is not None and turn >= current_turn:
                continue
            if kind == 0:
                q = clinical.clean(item.get("question") or "")
                a = clinical.clean(item.get("answer") or "")
                value = "\n".join(x for x in (q, a) if x)
            else:
                value = clinical.result(item.get("result") or "")
            if value:
                events.append((turn, kind, value))
    events.sort(key=lambda x: (x[0], x[1]))
    return reasoning, [(kind, text) for _, kind, text in events]
