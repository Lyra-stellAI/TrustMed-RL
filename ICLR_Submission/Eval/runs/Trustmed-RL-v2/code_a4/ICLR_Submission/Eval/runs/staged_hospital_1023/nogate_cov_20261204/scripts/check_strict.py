"""check_strict.py OUT_DIR [--show [PMCID]] — strict mode of a run of nogate_run.py (point 12 of its head), checked from
the run's own files against the rule, with nothing taken from the launcher's counters:

    the doctor is in strict mode once `strict_after` of its orders or examinations IN A ROW were answered Skip by the
    decision model (the order was not carried out) or were carried out with no item returning a result; an order or
    examination that returns a result ends it.

The count is rebuilt per episode from trajectories.jsonl (what each turn's order returned: `staged`; a turn lost to a
Skip: `error`) and from the Skip refusals inside the requests of dialogue.jsonl. Checked for every doctor request of
the workup: (1) the prompt carries the strict text and her sections exactly when the count says so, (2) every Skip
refusal in it ends with the strict text or the plain line as the count at that refusal says, (3) the token limit of
the request is the strict one exactly then, (4) the `strict` mark of the row, (5) the record's metrics. Also: the
decision model was asked for no other action than order_tests / physical_examination. Reads files only; exit 1 on
a failed check. --show: one episode's turns (the first with a strict prompt, or PMCID).
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
out = Path(args[0])
show = "--show" in sys.argv
show_case = args[1] if show and len(args) > 1 else None
LIST_VERBS = ("order_tests", "physical_examination")
SECTIONS = ("CHOOSING THE NEXT ACTION", "WHEN TO FINISH")
ACTION = re.compile(r"<action>\s*(.*?)\s*</action>", re.S)


def rows(name):
    p = out / name
    if not p.exists():
        return
    with p.open(encoding="utf-8") as f:                     # the file object: never splitlines (U+2028)
        for line in f:
            if line.strip():
                yield json.loads(line)


def text_of(message) -> str:
    t = message.get("text")
    if isinstance(t, str):
        return t
    c = message.get("content")
    if isinstance(c, str):
        return c
    return "\n".join(str(p.get("text", "")) for p in c or [] if isinstance(p, dict))


def kind(raw) -> str:
    m = ACTION.search(raw or "")
    head = re.split(r"[:：]", (m.group(1) if m else "").strip(), maxsplit=1)[0].strip().lower().replace(" ", "_")
    return head or "(no action)"


L = json.load(open(out / "launcher.json", encoding="utf-8"))
rule, after = L.get("adaptive_rule"), int(L.get("strict_after") or 0)
strict_text = L.get("strict_text") or ""
lead = strict_text.split("\n\n")[0] if strict_text else ""
then = L.get("decision_skip_then") or {}
plain = then.get("text") or ""
refusals = {v.capitalize() + "." for v in (L.get("decision_skip_refusal") or {}).values()}
skip_errors = set((L.get("decision_skip_refusal") or {}).values())
limit_strict, limit_all = L.get("strict_max_tokens"), L.get("doctor_max_tokens")
readers = L.get("strict_read_by") or []
sticky = bool(L.get("strict_sticky"))
print(f"launcher.json: adaptive_rule {rule}; strict_after {after}; sticky {sticky}; strict / strict_text read by {readers}; "
      f"token limits: strict {limit_strict}, every answer {limit_all}; decision_skip {L.get('decision_skip')}; "
      f"max categories {dict(zip(L['argv'], L['argv'][1:])).get('--max-categories')}; exam_cap {L.get('exam_cap')}")
if rule != "strict":
    print("this run is not under the strict rule: nothing to check")
    sys.exit(0)
print("strict text:", json.dumps(strict_text[:230] + " ...", ensure_ascii=False))

traj = {}
for r in rows("trajectories.jsonl"):
    meta = r.get("meta") or {}
    traj[meta.get("pmcid") or r.get("pmcid")] = r
requests = collections.defaultdict(lambda: collections.defaultdict(list))        # case -> step -> its requests, in order
answers = collections.Counter()
for r in rows("dialogue.jsonl"):
    if r.get("agent") != "doctor" or r.get("phase") != "workup" or not r.get("messages"):
        continue
    requests[r["pmcid"]][int(r["step"])].append(r)
    raw = r.get("doctor_raw") or r.get("raw")
    answers[kind(raw) if isinstance(raw, str) else "(error, no answer)"] += 1
asked = collections.Counter(e["verb"] for e in rows("order_entry.jsonl"))

fails, c = [], collections.Counter()
shown = None


def is_skip_refusal(t: str) -> str | None:
    """The refusal sentence when this user message is the answer to a Skip ("Skip. No tests were ordered ...")."""
    body = t[len("Skip. "):] if t.startswith("Skip. ") else t
    return next((s for s in refusals if body.startswith(s)), None)


def on(run: int, seen: bool) -> bool:
    return run >= after or (sticky and seen)


for case, rec in traj.items():
    turns = {int(t["turn"]): t for t in rec.get("turns") or []}
    run, seen, peak, strict_prompts, strict_from, strict_skips, wk = 0, False, 0, 0, None, 0, 0
    lines = []
    for step in sorted(turns):
        t = turns[step]
        if t.get("phase") != "workup":
            continue
        wk += 1
        reqs = requests.get(case, {}).get(step, [])
        want_prompt = on(run, seen)
        n_skips = 0
        for j, r in enumerate(reqs):
            msgs = [text_of(m) for m in r["messages"]]
            roles = [m.get("role") for m in r["messages"]]
            prompt = msgs[0]
            c["doctor workup requests"] += 1
            has_text, has_sections = bool(lead) and lead in prompt, all(s in prompt for s in SECTIONS)
            if j == 0:
                c["workup prompts"] += 1
                c["workup prompts in strict mode (expected)"] += want_prompt
                if readers:
                    if has_text != want_prompt or has_sections != want_prompt:
                        fails.append(f"{case} step {step}: prompt strict text {has_text} / sections {has_sections}, expected {want_prompt} (run {run})")
                    c["workup prompts with the strict text"] += has_text
            k = 0
            for role, m in zip(roles[1:], msgs[1:]):
                if role != "user":
                    continue
                said = is_skip_refusal(m)
                if not said:
                    continue
                k += 1
                tail = m[m.index(said) + len(said):].strip()
                want = strict_text if on(run + k, seen) else plain
                c["Skip refusals seen in requests"] += j == len(reqs) - 1
                if tail != want:
                    fails.append(f"{case} step {step} request {j + 1}: Skip refusal {k} ends {tail[:50]!r}, expected "
                                 f"{'the strict text' if want == strict_text else 'the plain line'} (run {run + k})")
                elif j == len(reqs) - 1:
                    c["  ... worded with the strict text" if want == strict_text else "  ... worded with the plain line"] += 1
            n_skips = k
            want_now = on(run + k, seen)
            if bool(r.get("strict")) != want_now:
                fails.append(f"{case} step {step} request {j + 1}: row strict={r.get('strict')}, expected {want_now}")
            sent = r.get("request") or {}
            limit = next((sent[x] for x in ("max_completion_tokens", "max_tokens") if x in sent), None)
            if limit is not None and not L.get("standin_doctor"):
                want_limit = max(int(limit_strict or 0) if want_now else 0, int(limit_all or 0)) or None
                if want_limit and int(limit) != want_limit:
                    fails.append(f"{case} step {step} request {j + 1}: token limit {limit}, expected {want_limit}")
                c[f"requests with token limit {limit}"] += 1
            c["requests in strict mode"] += want_now
        # how the turn ended
        lost_to_skip = t.get("verb") == "invalid" and t.get("error") in skip_errors
        total_skips = n_skips + (1 if lost_to_skip else 0)
        for i in range(1, total_skips + 1):
            strict_skips += on(run + i, seen)
        strict_prompts += want_prompt
        if want_prompt and strict_from is None:
            strict_from = wk
        before = run
        run += total_skips
        peak = max(peak, run)
        seen = seen or run >= after
        staged = t.get("staged")
        outcome = ""
        if t.get("verb") in LIST_VERBS and isinstance(staged, dict) and staged:
            empty = not any(isinstance(v, dict) and v.get("stage") for v in staged.values())
            run = run + 1 if empty else 0
            peak = max(peak, run)
            seen = seen or run >= after
            outcome = "no result" if empty else "RESULT"
            c["orders or examinations carried out"] += 1
            c["  ... with no result"] += empty
        lines.append(f"   wk {wk:>2} step {step:>2}  run before {before}  prompt {'STRICT' if want_prompt else 'plain '}  "
                     f"Skips {total_skips}  {t.get('verb'):<22} {outcome:<9} run after {run}   "
                     f"{str(t.get('payload'))[:70]}")
    m = rec.get("metrics") or {}
    got = (m.get("empty_attempts_in_a_row_max"), m.get("strict_prompts"), m.get("strict_prompt_from"), m.get("strict_skip_messages"))
    want = (peak, strict_prompts, strict_from, strict_skips)
    if got != want:
        fails.append(f"{case}: metrics (longest run, strict prompts, first, strict Skips) {got}, rebuilt {want}")
    c["episodes"] += 1
    c["episodes with a strict prompt"] += bool(strict_prompts)
    c["longest run of empty attempts, summed"] += peak
    if show and shown is None and (case == show_case or (show_case is None and strict_prompts and any("RESULT" in x for x in lines))):
        shown = (case, lines)

print()
for k, v in c.items():
    print(f"   {k:<48} {v:>7}")
print("\ndoctor workup answers by action kind, and how often the decision model was asked for that kind:")
for k, n in answers.most_common():
    print(f"   {k:<26} answers {n:>6}   decision model asked {asked.get(k, 0):>6}")
other = {k: n for k, n in asked.items() if k not in LIST_VERBS}
if other:
    fails.append(f"the decision model was asked for other actions than an order or an examination: {other}")
starts = list(rows("launcher_starts.jsonl"))
if starts:
    marks = collections.Counter((s.get("fingerprint"), s.get("prompt_sha256"), s.get("prompt_later_sha256"),
                                 s.get("decision_checkpoint_sha256"), s.get("decision_catalog_sha256")) for s in starts)
    print(f"\nlauncher starts: {len(starts)} ({starts[0]['started']} .. {starts[-1]['started']}); "
          f"distinct code + prompt + decision-model fingerprints: {len(marks)}")
    if len(marks) > 1:
        first = starts[0]
        for s in starts[1:]:
            changed = sorted(k for k in set(first["files"]) | set(s["files"]) if first["files"].get(k) != s["files"].get(k))
            if changed or any(first.get(k) != s.get(k) for k in ("prompt_sha256", "prompt_later_sha256",
                                                                 "decision_checkpoint_sha256", "decision_catalog_sha256")):
                print(f"   start of {s['started']} differs from the first: files {changed[:8]}; prompt "
                      f"{first.get('prompt_sha256') != s.get('prompt_sha256')}, later prompt "
                      f"{first.get('prompt_later_sha256') != s.get('prompt_later_sha256')}, decision model "
                      f"{first.get('decision_checkpoint_sha256') != s.get('decision_checkpoint_sha256')}")
        fails.append(f"the run was made by {len(marks)} different states of the code, the prompts or the decision model")
if shown:
    print(f"\n{shown[0]}:")
    print("\n".join(shown[1]))
print()
if fails:
    print(f"FAILED: {len(fails)} check(s)")
    for f in fails[:25]:
        print("   ", f)
    sys.exit(1)
print("all checks passed")
