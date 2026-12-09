"""One case walked through order level "hospital", offline and at no cost.

No model is called. The history phase is that of a saved episode of the same case (the doctor's questions and the
simulated patient's answers, as recorded); the workup is a list of orders WRITTEN BY HAND in a plan file — typed
from the hospital order list the way a doctor would type them. Every message the doctor is sent is captured, so
the output shows what the environment shows and returns at this order level, not what a model would do with it.
Sockets are disabled for the whole process.

    python walk_through.py <arm dir of the saved episode> <plan.json> <out prefix>

plan.json: {"case": "PMC…", "workup": [step, …]}; a step is an action ("physical_examination: …",
"final_diagnosis: …"), a pair [the categories named, the order then typed] for the two-level order, or
"consult: <specialty>" — a consult made only when a picture has passed the integrity check since the last one.

Writes <out prefix>_full.md (every prompt in full, workup onwards), <out prefix>.md (the first workup prompt in
full, then per turn only the prompt lines that are new or changed) and <out prefix>.record.json (the episode).
"""
import difflib
import json
import os
import socket
import sys
import tempfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2] / "code"
PROFILES = HERE.parent / "data" / "staged_profiles.jsonl"
ARM, PLAN, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), str(Path(sys.argv[3]).resolve())
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))
os.chdir(CODE)                                    # the modules resolve their data files beside themselves


def _no_network(*_a, **_k):
    raise RuntimeError("walk_through: network access attempted")


socket.socket.connect = _no_network               # a hard guarantee: nothing leaves this process
socket.create_connection = _no_network
urllib.request.urlopen = _no_network

import hospital_catalog as H    # noqa: E402
import sp_consult as S          # noqa: E402
import staged_consult as G      # noqa: E402

plan = json.loads(PLAN.read_text(encoding="utf-8"))
CASE = plan["case"]
saved = None
for line in (ARM / "trajectories.jsonl").open(encoding="utf-8"):
    r = json.loads(line)
    if r["meta"]["pmcid"] == CASE:
        saved = r
        break
if saved is None:
    sys.exit(f"{CASE} is not in {ARM / 'trajectories.jsonl'}")


def tagged(think: str, action: str) -> str:
    return f"<reasoning>{think}</reasoning>\n<action>{action}</action>"


ANSWER = ("answer", "used_fact_ids", "unknown_topics")
history: list[str] = []
patient_script: list[str] = [json.dumps({k: saved["opening"][k] for k in ANSWER}, ensure_ascii=False)]
for t in saved["turns"]:
    if t["phase"] != "history":
        break
    if t["verb"] == "ask":
        history.append(tagged(t.get("think") or "", f"ask: {t['payload']}"))
        if t.get("rule_noop") != "repeat_question":
            patient_script.append(json.dumps({k: t["patient"][k] for k in ANSWER}, ensure_ascii=False))
    elif t["verb"] == "begin_workup":
        history.append(tagged(t.get("think") or "", "begin_workup"))
    else:
        sys.exit(f"history turn {t['turn']} is a {t['verb']}: not replayed")

SCRIPTED = "(scripted order — no model is reasoning here)"
workup = list(plan["workup"])
calls: list[dict] = []                             # every message list the doctor was sent, with its answer
state = {"typed": None, "gated": False}


def plain(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] if part.get("type") == "text" else "[picture attached]" for part in content)


def next_action(last: str, phase: str) -> str:
    if last.startswith("EVIDENCE INTEGRITY CHECK"):
        state["gated"] = True
        return tagged(SCRIPTED, "gate_verdict: pass")
    if last.startswith("Tests that can be ordered"):
        if state["typed"] is None:
            sys.exit("a test list was shown that the plan did not ask for")
        typed, state["typed"] = state["typed"], None
        return tagged(SCRIPTED, typed)
    if state["typed"] is not None:
        sys.exit(f"the plan expected the test list before typing {state['typed']!r}; it was sent:\n{last[:600]}")
    if phase == "history":
        return history.pop(0)
    while workup:
        step = workup.pop(0)
        if isinstance(step, str) and step.startswith("consult: "):
            if not state["gated"]:
                continue                            # no picture awaits a written interpretation
            state["gated"] = False
            return tagged(SCRIPTED, "consult_specialist: " + step[len("consult: "):])
        if isinstance(step, str):
            return tagged(SCRIPTED, step)
        named, state["typed"] = step
        return tagged(SCRIPTED, named)
    sys.exit("the plan ran out before a final diagnosis")


class ScriptedAgent:
    def __init__(self, cfg, name, model, base_url, temperature, usage_log, system=None, json_mode=False,
                 transport=None):
        self.cfg, self.name, self.model = cfg, name, model
        self.temperature, self.usage_log, self.system, self.json_mode = temperature, usage_log, system, json_mode
        self.transport, self.client = transport, None

    def complete(self, messages, pmcid, phase, step=None) -> str:
        if self.name == "patient":
            return patient_script.pop(0)
        raw = next_action(plain(messages[-1]["content"]), phase)
        calls.append({"step": step, "phase": phase, "raw": raw,
                      "messages": [{"role": m["role"], "text": plain(m["content"])} for m in messages]})
        return raw


S.LLMAgent = ScriptedAgent

# --- the saved run's own command line, at the hospital level, pointed at a scratch directory ---------------------
argv = list(json.loads((ARM / "arm.json").read_text(encoding="utf-8"))["argv"])
tmp = Path(tempfile.mkdtemp(prefix="walk_"))


def setarg(flag: str, value: str) -> None:
    argv[argv.index(flag) + 1] = value


setarg("--profiles", str(PROFILES))
setarg("--out", str(tmp))
setarg("--workers", "1")
argv += ["--pmcids", CASE]
G.install(later_hint=True, order_level="hospital")
catalog = H.load()
sys.argv = ["sp_consult.py"] + argv
S.main()

rec = json.loads((tmp / "trajectories.jsonl").read_text(encoding="utf-8").splitlines()[0])
left = (len(history), len(patient_script), len(workup))
print(f"{CASE}: {len(rec['turns'])} turns, {len(calls)} doctor calls; unused scripted (history, patient, workup): {left}")
print("final:", json.dumps({k: rec["final"].get(k) for k in ("kind", "diagnosis", "reason") if rec["final"].get(k)},
                           ensure_ascii=False))
print("metrics:", json.dumps({k: rec["metrics"].get(k) for k in ("test_listings", "unlinked_records")}))
Path(OUT + ".record.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")

# --- write the dialogue ----------------------------------------------------------------------------------------
by_turn = {t["turn"]: t for t in rec["turns"]}
first_workup = next(c["step"] for c in calls if c["phase"] != "history")
head = [f"# {CASE} — workup dialogue at order level `hospital` (scripted, no model)",
        "",
        f"Harness `{rec['meta']['harness']}`, order level `{rec['budgets']['order_level']}`, hospital catalogue "
        f"`{catalog.sha}` ({len(catalog.pairs)} categories). Built offline by `walk_through.py`: nothing was sent to "
        "any model or service.",
        "",
        f"- History phase: the questions and the simulated patient's answers of the saved episode in `{ARM}`.",
        f"- Workup: orders written by hand in `{PLAN}`, typed from the hospital order list. The doctor's "
        "\"reasoning\" is a placeholder; what is shown is what the environment sends and returns.",
        ""]


def block(text: str) -> list[str]:
    return ["````text", text.rstrip("\n"), "````", ""]


def write(path: str, brief: bool) -> None:
    out = list(head)
    seen: dict[int, int] = {}                      # turn -> messages of that turn already printed
    previous: list[str] | None = None              # the previous workup prompt, by line
    for n, c in enumerate(calls):
        step = c["step"]
        if step < first_workup:
            continue
        msgs = c["messages"]
        done = seen.get(step, 0)
        if done == 0:
            out += [f"## Turn {step} · {c['phase']}", ""]
        for i, m in enumerate(msgs[done:], start=done):
            if m["role"] != "user":
                continue                            # the doctor's own earlier answer, printed when it was given
            if i == 0 and c["phase"] in ("workup", "conclude"):
                lines = m["text"].splitlines()
                if brief and previous is not None:
                    diff = list(difflib.ndiff(previous, lines))
                    new = [d[2:] for d in diff if d.startswith("+ ")]
                    gone = sum(1 for d in diff if d.startswith("- "))
                    out += [f"**Environment → doctor** — prompt of {len(lines)} lines; the lines new or changed since "
                            f"the previous workup prompt ({gone} lines of that one are gone or replaced):", ""]
                    out += block("\n".join(new))
                else:
                    out += ["**Environment → doctor** — the full prompt:", ""] + block(m["text"])
                previous = lines
            elif i == 0:
                out += ["**Environment → doctor** — the integrity-check prompt, with the picture(s):", ""] + block(m["text"])
            else:
                out += ["**Environment → doctor** — same turn, in reply to the answer above:", ""] + block(m["text"])
        seen[step] = len(msgs) + 1
        out += ["**Doctor → environment:**", ""] + block(c["raw"])
        if not any(o["step"] == step for o in calls[n + 1:]):
            t = by_turn.get(step)
            if t is not None and t.get("observation") is not None:
                out += ["**Environment's return for this action** (it enters the workup log of every later prompt):", ""]
                out += block(str(t["observation"]))
            if t is not None and step == rec["turns"][-1]["turn"]:
                out += ["**Episode ends.** " + json.dumps({k: rec["final"].get(k) for k in ("kind", "diagnosis", "reason")
                                                           if rec["final"].get(k)}, ensure_ascii=False), ""]
    Path(path).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"{path}: {len(out)} lines, {sum(len(x) + 1 for x in out)} chars")


write(OUT + "_full.md", brief=False)
write(OUT + ".md", brief=True)
