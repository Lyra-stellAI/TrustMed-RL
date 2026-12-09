"""Compare the first accepted test order in each original-prompt run on the same public prefix."""
import argparse
import json
import re
import sys
from pathlib import Path

from order_agent import OrderAgent
from train import Menu, REPO

EXPERIMENT = REPO / "Eval/runs/staged_hospital_1023/cat_workup_20261202"
sys.path.insert(0, str(EXPERIMENT))
from intent import TAIL, WANT


def first_order(episode, agent, menu, rhythm_regex, rhythm_category):
    history = [episode["opening"]["answer"]]
    workup = []
    for turn in episode["turns"]:
        verb = turn["verb"]
        if verb == "ask":
            history.extend((turn["payload"], (turn.get("patient") or {}).get("answer", "")))
        elif verb == "physical_examination":
            workup.append(menu.release(turn))
        elif verb == "order_tests":
            state = {"history": "\n".join(history), "reasoning": turn["think"], "workup": workup}
            prediction = agent.choose(state, category_only=True)
            tail = " ".join(turn["think"].split())[-TAIL:]
            return {"turn": turn["turn"], "rhythm_mentioned_in_closing_reasoning": bool(re.search(rhythm_regex, tail, re.I)),
                    "doctor": turn["payload"], "selector": prediction,
                    "doctor_selected_rhythm": rhythm_category in turn["payload"],
                    "selector_selected_rhythm": rhythm_category in prediction["payload"]}
        elif turn.get("observation") and turn["phase"] == "workup":
            workup.append({"result": turn["observation"]})
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    menu, agent = Menu(), OrderAgent(args.checkpoint)
    _, regex, category = next(entry for entry in WANT if entry[0] == "ECG")
    rows, patients = [], set()
    paths = sorted((EXPERIMENT / "sessions").glob("user_s*/trajectories.jsonl"))
    for path in paths:
        episode = json.loads(path.read_text(encoding="utf-8").strip())
        row = first_order(episode, agent, menu, regex, category)
        patients.add(episode["meta"]["pmcid"])
        if row:
            rows.append({"session": path.parent.name, **row})
    if not paths or not rows:
        raise ValueError("No original-prompt workups with an accepted test order")
    mentioned = [r for r in rows if r["rhythm_mentioned_in_closing_reasoning"]]
    report = {"patients": sorted(patients), "runs": len(paths), "first_accepted_test_turns": len(rows),
              "rhythm_mentioned": len(mentioned),
              "doctor_selected_rhythm_when_mentioned": sum(r["doctor_selected_rhythm"] for r in mentioned),
              "selector_selected_rhythm_when_mentioned": sum(r["selector_selected_rhythm"] for r in mentioned)}
    args.out.write_text(json.dumps({**report, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
