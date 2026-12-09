#!/usr/bin/env python
"""strict_answers.py RUN_CLEAN_DIR [--json FILE] -- the doctor's workup answers of a run under the strict rule
(nogate_run.py --strict-after N), split by whether the request was made in strict mode.

Strict mode (the launcher's rule 12): after N orders or examinations in a row that the decision model answered with
Skip or that came back with no result, the doctor gets the stricter prompt and a larger token limit until an order or
examination returns a result. A dialogue.jsonl row carries `strict` = the state when that request was sent.

Per group (plain / strict, and within each: the first answer of a turn / an answer after a refusal in the same turn):
how many answers, their length in words (whole answer, and the text inside <reasoning>), and which action they chose.
Reads dialogue.jsonl line by line (several GB for the whole test set); no model is called. Frozen test cases:
counting only.

    python -B scripts/strict_answers.py runs/testset_2706/<arm>/pass0/clean --json runs/testset_2706/reports/strict_answers.json
"""
import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

ACTION = re.compile(r"<action>\s*(.*?)\s*</action>", re.S)
REASONING = re.compile(r"<reasoning>(.*?)</reasoning>", re.S | re.I)
KINDS = ("order_tests", "physical_examination", "search", "consult_specialist", "final_diagnosis", "abstention")


def kind(raw: str) -> str:
    m = ACTION.search(raw or "")
    head = re.split(r"[:：]", (m.group(1) if m else "").strip(), maxsplit=1)[0].strip().lower().replace(" ", "_")
    if not m:
        return "(no action block)"
    return head if head in KINDS else "(other text)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("clean", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    seen: collections.Counter = collections.Counter()              # (case, step) -> doctor requests so far
    g: dict = collections.defaultdict(lambda: {"words": [], "reasoning": [], "kinds": collections.Counter(), "limits": collections.Counter()})
    keys = None
    with (a.clean / "dialogue.jsonl").open(encoding="utf-8") as f:   # the file object: never splitlines (U+2028)
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("agent") != "doctor" or r.get("phase") != "workup":
                continue
            raw = r.get("doctor_raw") or r.get("raw")
            if not isinstance(raw, str):
                continue
            if keys is None:
                keys = sorted(k for k in r if k != "messages")
            at = (r.get("pmcid"), r.get("step"))
            first = seen[at] == 0
            seen[at] += 1
            for name in ("strict" if r.get("strict") else "plain",
                         ("strict" if r.get("strict") else "plain") + (", first answer of the turn" if first else ", after a refusal in the turn")):
                d = g[name]
                d["words"].append(len(raw.split()))
                m = REASONING.search(raw)
                d["reasoning"].append(len(m.group(1).split()) if m else 0)
                d["kinds"][kind(raw)] += 1
                sent = r.get("request") or {}
                d["limits"][next((sent[x] for x in ("max_completion_tokens", "max_tokens") if x in sent), None)] += 1
    print("row keys (without messages):", keys)
    out = {}
    order = ["plain", "plain, first answer of the turn", "plain, after a refusal in the turn",
             "strict", "strict, first answer of the turn", "strict, after a refusal in the turn"]
    print(f"{'group':<40} {'answers':>8} {'words mean':>10} {'median':>7} {'p90':>6} {'reasoning mean':>14} {'median':>7}   action chosen, %")
    for name in order:
        d = g.get(name)
        if not d or not d["words"]:
            continue
        w, rw = sorted(d["words"]), sorted(d["reasoning"])
        n = len(w)
        shares = {k: round(100 * v / n, 1) for k, v in d["kinds"].most_common()}
        out[name] = {"answers": n, "words_mean": round(statistics.fmean(w), 1), "words_median": w[n // 2], "words_p90": w[int(0.9 * (n - 1))],
                     "reasoning_words_mean": round(statistics.fmean(rw), 1), "reasoning_words_median": rw[n // 2],
                     "action_share_pct": shares, "token_limit_of_the_request": {str(k): v for k, v in d["limits"].items()}}
        o = out[name]
        print(f"{name:<40} {n:>8} {o['words_mean']:>10} {o['words_median']:>7} {o['words_p90']:>6} {o['reasoning_words_mean']:>14} {o['reasoning_words_median']:>7}   "
              + ", ".join(f"{k} {v}" for k, v in shares.items()))
    for name in ("plain", "strict"):
        if name in out:
            print(f"token limit of the {name} requests: {out[name]['token_limit_of_the_request']}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print("written:", a.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
