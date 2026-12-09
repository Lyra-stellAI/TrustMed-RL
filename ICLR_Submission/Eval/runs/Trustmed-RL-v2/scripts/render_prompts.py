"""render_prompts.py RUN_DIR OUT_DIR [PMCID] -- the whole texts the doctor model is sent, one file each, the text
alone, taken from what a run wrote (RUN_DIR holds launcher.json and dialogue.jsonl: a shard of a run, or the merged
folder): the first workup prompt, a later one outside strict mode, one in strict mode, and what the doctor is told
after a Skip of the decision model, outside and inside strict mode."""
import collections
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
dry, dst = Path(sys.argv[1]), Path(sys.argv[2])
want_case = sys.argv[3] if len(sys.argv) > 3 else None
L = json.load(open(dry / "launcher.json", encoding="utf-8"))
lead = (L.get("strict_text") or "").split("\n\n")[0]
plain = (L.get("decision_skip_then") or {}).get("text") or ""
dst.mkdir(parents=True, exist_ok=True)


def text_of(m):
    t = m.get("text")
    return t if isinstance(t, str) else str(m.get("content") or "")


by = collections.defaultdict(list)
with (dry / "dialogue.jsonl").open(encoding="utf-8") as f:
    for line in f:
        if line.strip():
            r = json.loads(line)
            if r.get("agent") == "doctor" and r.get("phase") == "workup" and r.get("messages"):
                by[r["pmcid"]].append(r)
picked = {}
for case, rows in by.items():
    if want_case and case != want_case:
        continue
    rows.sort(key=lambda r: (int(r["step"]), r["n_messages"]))
    first_step = rows[0]["step"]
    for r in rows:
        msgs = [text_of(m) for m in r["messages"]]
        prompt = msgs[0]
        if r["n_messages"] == 1:
            if r["step"] == first_step:
                picked.setdefault("01_first_workup_turn", (case, r["step"], prompt))
            elif lead and lead in prompt:
                picked.setdefault("03_later_turn_in_strict_mode", (case, r["step"], prompt))
            elif "No action taken" not in prompt and r["step"] >= first_step + 2:
                picked.setdefault("02_later_turn_not_strict", (case, r["step"], prompt))
        for m in msgs[1:]:
            if m.startswith("Skip. ") or m.startswith("No tests were ordered") or m.startswith("No physical examination"):
                if lead and lead in m:
                    picked.setdefault("05_after_a_skip_in_strict_mode", (case, r["step"], m))
                elif plain and m.endswith(plain):
                    picked.setdefault("04_after_a_single_skip", (case, r["step"], m))
    if len(picked) >= 5 and not want_case:
        break
for name in sorted(picked):
    case, step, text = picked[name]
    (dst / f"{name}.txt").write_text(text, encoding="utf-8")
    print(f"{name}.txt  {len(text):>6} characters  ({case}, turn {step})")
missing = {"01_first_workup_turn", "02_later_turn_not_strict", "03_later_turn_in_strict_mode", "04_after_a_single_skip",
           "05_after_a_skip_in_strict_mode"} - set(picked)
print("not found:", sorted(missing) or "none")
