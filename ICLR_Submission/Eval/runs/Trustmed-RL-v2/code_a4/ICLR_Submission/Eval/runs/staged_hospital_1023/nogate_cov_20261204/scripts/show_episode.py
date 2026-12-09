"""show_episode.py <run dir> [case id] [--out FILE.md] [--prompts] -- one episode of a nogate run, whole, as text.

The interview (question, answer), then every workup turn: the doctor's reasoning, the action it wrote, the action
that was run when the decision model rewrote it, and what came back. --prompts adds, for each workup turn, the
prompt exactly as the doctor was sent it (from dialogue.jsonl). Reads the run's files only.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ACTION = re.compile(r"<action>(.*?)</action>", re.S | re.I)


def rows(path: Path) -> list[dict]:
    out = []
    if path.is_file():
        with path.open(encoding="utf-8") as fh:
            for line in fh:                      # the file object: never splitlines (U+2028 inside JSON strings)
                if line.strip():
                    out.append(json.loads(line))
    return out


def action_of(raw: str) -> str:
    m = ACTION.search(raw or "")
    return " ".join(m.group(1).split()) if m else "(no action)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("case", nargs="?")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--prompts", action="store_true")
    a = ap.parse_args()
    recs = rows(a.run / "trajectories.jsonl")
    rec = next((r for r in recs if not a.case or r["meta"]["pmcid"] == a.case), None)
    if rec is None:
        sys.exit(f"no episode {a.case or ''} in {a.run}")
    case = rec["meta"]["pmcid"]
    talk = [r for r in rows(a.run / "dialogue.jsonl") if r["pmcid"] == case and r["agent"] == "doctor"]
    entry = {(r["step"]): r for r in rows(a.run / "order_entry.jsonl") if r["pmcid"] == case}
    by_step: dict[int, list[dict]] = {}
    for r in talk:
        if r.get("step") is not None:
            by_step.setdefault(r["step"], []).append(r)
    b = rec["budgets"]
    out: list[str] = []
    w = out.append
    w(f"# {case} — {a.run.name}")
    w("")
    w(f"doctor `{rec['models']['doctor']}` · patient `{rec['models']['patient']}` · order written by: "
      f"{'decision model' if b.get('order_arm') == 'decision' else 'the doctor'} · integrity gate: "
      f"{'on' if b.get('integrity_gate', True) else 'off'} · at most {b.get('max_test_categories')} categories per order "
      f"· search: {'on' if (rec.get('meta') or {}).get('search_enabled', b.get('max_searches')) else 'off'}")
    w("")
    w("## Interview")
    w("")
    w(f"**Patient (opening):** {(rec.get('opening') or {}).get('answer')}")
    w("")
    for t in rec["turns"]:
        if t["verb"] == "ask":
            w(f"**Q{t['turn']}.** {t['payload']}")
            w("")
            w(f"**A.** {(t.get('patient') or {}).get('answer')}")
            w("")
    w("## Workup")
    w("")
    n = 0
    for t in rec["turns"]:
        if t.get("phase") == "history" and t["verb"] != "begin_workup":
            continue
        if t["verb"] == "begin_workup":
            w(f"*(turn {t['turn']}: begin_workup)*")
            w("")
            continue
        n += 1
        payload = t.get("payload")
        shown = ", ".join(map(str, payload)) if isinstance(payload, list) else str(payload)
        w(f"### Workup turn {n} (turn {t['turn']}): `{t['verb']}: {shown}`")
        w("")
        calls = by_step.get(t["turn"], [])
        e = entry.get(t["turn"])
        if calls and calls[-1].get("doctor_raw"):
            w(f"- doctor wrote: `{action_of(calls[-1]['doctor_raw'])}`")
            w(f"- decision model: `{action_of(calls[-1]['raw'])}`  (scores: {e.get('selected') if e else '?'})")
        elif e and e.get("kept") == "entry":
            w(f"- order-set model ordered exactly what the doctor wrote (scores: {e.get('selected')})")
        elif e:
            w(f"- order-set model ordered nothing of this kind that could be run (above its threshold: "
              f"{e.get('selected') or 'none'}; top: {e.get('top')}; closed: {e.get('closed')}); "
              f"the doctor's own action was run")
        if len(calls) > 1:
            w(f"- {len(calls) - 1} answer(s) refused before this one: " +
              "; ".join(f"`{action_of(c.get('doctor_raw') or c.get('raw') or '')}`" for c in calls[:-1]))
        if t.get("notes"):
            w(f"- environment notes: {t['notes']}")
        if t.get("staged"):
            said = {0: "nothing on record", 1: "returned"}
            w("- per item: " + "; ".join(
                f"{k}: " + ("not available in record" if v["stage"] == 0 and v["of"] == 0 else
                            "repeat, nothing new" if v["stage"] == 0 else f"result {v['stage']} of {v['of']}")
                for k, v in t["staged"].items()))
        if t.get("images"):
            w(f"- pictures attached to the next prompt: {t['images']}")
        w("")
        w("**Reasoning:** " + " ".join((t.get("think") or "").split()))
        w("")
        if t.get("observation"):
            w("**Returned:**")
            w("")
            w("```")
            w(str(t["observation"]).replace(" ", "\n"))
            w("```")
            w("")
        if a.prompts and calls:
            w("<details><summary>prompt as sent</summary>")
            w("")
            w("```")
            for m in calls[-1].get("messages") or []:
                w(f"[{m.get('role')}]" + (f" (+{m['pictures']} picture(s))" if m.get("pictures") else ""))
                w(str(m.get("text")))
            w("```")
            w("</details>")
            w("")
    f = rec.get("final") or {}
    w(f"## Final: {f.get('kind')} — {f.get('diagnosis') or f.get('reason') or ''}")
    text = "\n".join(out) + "\n"
    if a.out:
        a.out.write_text(text, encoding="utf-8")
        print(f"{a.out}  ({len(text):,} chars)")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
