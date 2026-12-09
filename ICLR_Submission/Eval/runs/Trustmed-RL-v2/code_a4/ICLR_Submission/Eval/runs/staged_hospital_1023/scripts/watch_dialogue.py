"""watch_dialogue.py — follow a run_luna.py run while it runs: every answer of the doctor model as it lands.

    python watch_dialogue.py <out dir> [--log RUN.log] [--every 20] [--why 320] [--result 420] [--full]

Reads `<out dir>/dialogue.jsonl` as the launcher appends to it and prints, for each new exchange:

    T<turn> <phase> | <seconds> s | ACTION <the action the doctor emitted, verbatim>
        WHY     <its reasoning>                       (cut to --why characters; --full prints all of it)
        RESULT  <what the environment answered>       (taken from the next prompt's log, so it arrives one
                                                       exchange later; a rejection or a test list arrives at once)
        PATIENT <the simulated patient's answer>

New exchanges are printed together every --every seconds (one block per flush). The watch ends when the run's
log (--log) says `exit rc=`, or when nothing new has arrived for 10 minutes. Read-only; safe to run in a second
terminal beside any run:   python watch_dialogue.py <out dir> --every 2 --full
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

STEP = re.compile(r"^\d+\. ", re.M)


def one_line(text: str, limit: int) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if limit <= 0 or len(text) <= limit else text[:limit] + "…"


def last_result(prompt: str) -> str:
    """The last numbered step of a workup prompt's log: the action just taken and what came back."""
    i = prompt.find("Workup so far")
    if i < 0:
        return ""
    body = prompt[i:].split("\n\n", 1)[0]
    starts = [m.start() for m in STEP.finditer(body)]
    if not starts:
        return ""
    block = body[starts[-1]:]
    lines = block.split("\n")[1:]                      # drop the action line itself: it was shown already
    return " / ".join(ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("Results for patient"))


def render(entry: dict, why: int, result: int) -> list[str]:
    out = []
    if entry["agent"] == "patient":
        try:
            answer = json.loads(entry.get("raw") or "{}").get("answer")
        except Exception:                                                 # noqa: BLE001
            answer = entry.get("raw")
        return [f"    PATIENT {one_line(str(answer), result)}"]
    raw = entry.get("raw") or ""
    prompt = entry["messages"][-1]["text"] if entry.get("messages") else ""
    if entry.get("n_messages", 1) > 1:                 # inside a turn: a rejection, or the lists asked for
        out.append(f"    ENV     {one_line(prompt, result)}")
    elif entry.get("phase") in ("workup", "conclude"):
        got = last_result(prompt)
        if got:
            out.append(f"    RESULT  {one_line(got, result)}")
    think = re.search(r"<reasoning>(.*?)</reasoning>", raw, re.S | re.I)
    action = re.search(r"<action>(.*?)</action>", raw, re.S | re.I)
    head = f"T{entry.get('step')} {entry.get('phase')} | {entry.get('seconds')} s | "
    if entry.get("error"):
        out.append(head + f"REQUEST FAILED {one_line(entry['error'], 300)}")
        return out
    out.append(head + ("ACTION " + one_line(action.group(1), 900) if action else "NO ACTION — " + one_line(raw, 400)))
    if think:
        out.append(f"    WHY     {one_line(think.group(1), why)}")
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dir", type=Path)
    p.add_argument("--log", type=Path, help="the run's log; the watch ends when it says 'exit rc='")
    p.add_argument("--every", type=float, default=20.0)
    p.add_argument("--why", type=int, default=320)
    p.add_argument("--result", type=int, default=420)
    p.add_argument("--full", action="store_true", help="no cutting")
    p.add_argument("--skip", type=int, default=0, help="exchanges already seen: do not print the first N")
    a = p.parse_args()
    why, result = (0, 0) if a.full else (a.why, a.result)
    path = a.out_dir / "dialogue.jsonl"
    pos, buf, quiet_since, n = 0, "", time.time(), 0
    skip = a.skip
    while True:
        block: list[str] = []
        if path.is_file():
            with path.open("r", encoding="utf-8") as f:
                f.seek(pos)
                chunk = f.read()
                pos = f.tell()
            buf += chunk
            while "\n" in buf:
                line, buf = buf.split("\n", 1)
                if line.strip():
                    if skip > 0:
                        skip -= 1
                        n += 1
                        continue
                    try:
                        block += render(json.loads(line), why, result)
                        n += 1
                    except Exception as e:                                # noqa: BLE001 — a torn or odd line
                        block.append(f"    (unreadable line: {e!r})")
        done = None
        if a.log and a.log.is_file():
            text = a.log.read_text(encoding="utf-8", errors="replace")
            m = re.search(r"exit rc=(\d+)", text)
            if m:
                final = re.findall(r"(PMC\S+ (?:done|failed)[^\n]*)", text)
                done = f"RUN ENDED rc={m.group(1)} after {n} exchanges" + (" | " + final[-1][:300] if final else "")
            elif "Traceback" in text and not block:
                last = [ln for ln in text.splitlines() if ln.strip()][-1]
                block.append(f"    (the run's log shows a Traceback; last line: {last[:240]})")
        if block:
            quiet_since = time.time()
            print("\n".join(block), flush=True)
        if done and not buf.strip():
            print(done, flush=True)
            return
        if time.time() - quiet_since > 600:
            print(f"WATCH ENDED: nothing new for 10 minutes ({n} exchanges seen)", flush=True)
            return
        time.sleep(a.every)


if __name__ == "__main__":
    main()
