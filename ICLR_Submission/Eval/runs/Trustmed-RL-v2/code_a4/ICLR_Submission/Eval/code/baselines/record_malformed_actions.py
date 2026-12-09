"""Record doctor-output QUALITY: every malformed / invalid action across a run.

A baseline arm's episodes are only as trustworthy as the doctor's ability to
emit a well-formed action. This scans the trajectories a run wrote and reports,
per arm/segment:

  * the INVALID-turn rate (turns the validator rejected and forfeited),
  * split into FORMAT malformations (the model broke the <reasoning>/<action>
    contract -- a model-quality failure) vs SEMANTIC rejections (well-formed
    but a repeated question, an exhausted budget, an unavailable verb -- the
    model followed the format and chose a rejected action),
  * an error taxonomy (which failure, how often),
  * a per-phase breakdown (history vs workup),
  * and, when the trajectory carried it, the RAW doctor text of each malformed
    turn (sp_consult persists `turn["raw"]` on invalid turns; older runs have
    only the parse error).

    python baselines/record_malformed_actions.py --runs ../runs/baselines
    python baselines/record_malformed_actions.py --trajectories path/to/trajectories.jsonl --arm huatuo

Writes, beside each scanned run root: `malformed_actions.jsonl` (one row per
malformed turn) and `quality_summary.json` (the aggregates), and prints a table.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402

SCHEMA = "trustmed-baselines/malformed_actions/v1"

# error string (validator's own words) -> (category, kind) where kind is
# "format" (broke the action contract) or "semantic" (valid shape, rejected act)
_TAXONOMY = (
    (re.compile(r"missing <reasoning>", re.I), "missing_reasoning", "format"),
    (re.compile(r"missing <action>", re.I), "missing_action", "format"),
    (re.compile(r"could not parse|unparse|malformed|not valid JSON|expected", re.I),
     "unparseable_payload", "format"),
    (re.compile(r"not a (valid|known) (verb|action)|unknown (verb|action)", re.I),
     "unknown_verb", "format"),
    (re.compile(r"substantially repeats|identical query already|already asked|duplicate", re.I),
     "duplicate_ask", "semantic"),
    (re.compile(r"already ordered|never repeat a pair", re.I),
     "duplicate_order", "semantic"),
    (re.compile(r"ask ONE focused bundle|at most two sentences|two question marks", re.I),
     "over_asking", "semantic"),
    (re.compile(r"unknown category|use exact names from the action menu", re.I),
     "unknown_category", "format"),
    (re.compile(r"at most \d+ categories", re.I),
     "too_many_categories", "semantic"),
    (re.compile(r"budget.*(exhausted|is exhausted)|no .* remaining", re.I),
     "budget_exhausted", "semantic"),
    (re.compile(r"not available|is not available|cannot .* in this run", re.I),
     "unavailable", "semantic"),
    (re.compile(r"must (end|conclude|now)|final .* required", re.I),
     "must_end", "semantic"),
    (re.compile(r"empty|no content|blank", re.I), "empty_reply", "format"),
)


def classify_error(error: str) -> tuple[str, str]:
    for rx, cat, kind in _TAXONOMY:
        if rx.search(error or ""):
            return cat, kind
    return "other", "format" if not error else "semantic"


def _turns(ep: dict) -> list[dict]:
    t = ep.get("turns") or ep.get("wk_steps") or []
    return [x for x in t if isinstance(x, dict)]


def _is_invalid(t: dict) -> bool:
    return t.get("verb") == "invalid" or str(t.get("fallback")).lower() == "true"


def scan_file(path: Path, arm: str, segment: str) -> tuple[list[dict], dict]:
    """(malformed rows, per-file aggregate) for one trajectories.jsonl."""
    rows: list[dict] = []
    n_ep = n_turns = n_invalid = 0
    n_noop = n_partial = 0         # 2026-09-11: rule_violation=noop turns (uncharged) and partial list executions
    cats: Counter = Counter()
    kinds: Counter = Counter()
    by_phase: Counter = Counter()
    by_phase_invalid: Counter = Counter()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            ep = json.loads(line)
        except json.JSONDecodeError:
            continue
        n_ep += 1
        pmcid = (ep.get("meta") or {}).get("pmcid") or ep.get("pmcid")
        n_partial += int((ep.get("metrics") or {}).get("partial_lists") or 0)
        for t in _turns(ep):
            n_turns += 1
            phase = t.get("phase") or "?"
            by_phase[phase] += 1
            if not _is_invalid(t):
                continue
            n_invalid += 1
            by_phase_invalid[phase] += 1
            noop = bool(t.get("noop"))
            n_noop += int(noop)
            error = t.get("error") or ""
            cat, kind = classify_error(error)
            cats[cat] += 1
            kinds[kind] += 1
            rows.append({
                "arm": arm, "segment": segment, "pmcid": pmcid,
                "turn": t.get("turn"), "phase": phase,
                "attempted_verb": t.get("verb"), "category": cat, "kind": kind,
                "error": error[:300],
                # 2026-09-11: a no-op turn (rule_violation=noop) cost the turn but no penalty
                "charged": not noop, "noop": noop,
                # sp_consult persists the doctor's raw text on invalid turns;
                # absent in older exports -> null, and category/error still stand
                "raw": (t.get("raw") or None) and str(t.get("raw"))[:1200],
            })
    agg = {
        "arm": arm, "segment": segment, "episodes": n_ep, "turns": n_turns,
        "invalid_turns": n_invalid,
        "invalid_rate": round(n_invalid / n_turns, 4) if n_turns else 0.0,
        "charged_forfeits": n_invalid - n_noop, "rule_noops": n_noop, "partial_lists": n_partial,
        "format_malformed": int(kinds.get("format", 0)),
        "semantic_invalid": int(kinds.get("semantic", 0)),
        "format_rate": round(kinds.get("format", 0) / n_turns, 4) if n_turns else 0.0,
        "by_category": dict(cats.most_common()),
        "by_phase_invalid_rate": {
            ph: round(by_phase_invalid.get(ph, 0) / by_phase[ph], 4)
            for ph in sorted(by_phase) if by_phase[ph]
        },
    }
    return rows, agg


def scan_runs(runs: Path) -> tuple[list[dict], list[dict]]:
    """Every trajectories.jsonl under a runs root, arm/segment inferred from the
    path (<arm>/pass<k>/<segment>/trajectories.jsonl or <arm>/<segment>/...)."""
    all_rows: list[dict] = []
    aggs: list[dict] = []
    for tj in sorted(runs.rglob("trajectories.jsonl")):
        rel = tj.relative_to(runs).parts
        arm = rel[0] if len(rel) >= 2 else runs.name
        segment = tj.parent.name
        rows, agg = scan_file(tj, arm, segment)
        if agg["turns"]:
            all_rows.extend(rows)
            aggs.append(agg)
    return all_rows, aggs


def summarize(aggs: list[dict]) -> dict:
    tot_turns = sum(a["turns"] for a in aggs)
    tot_inv = sum(a["invalid_turns"] for a in aggs)
    tot_fmt = sum(a["format_malformed"] for a in aggs)
    cats: Counter = Counter()
    for a in aggs:
        cats.update(a["by_category"])
    return {
        "schema": SCHEMA, "computed": C.utc_now(),
        "totals": {
            "segments": len(aggs), "turns": tot_turns, "invalid_turns": tot_inv,
            "invalid_rate": round(tot_inv / tot_turns, 4) if tot_turns else 0.0,
            "format_malformed": tot_fmt,
            "format_malformed_rate": round(tot_fmt / tot_turns, 4) if tot_turns else 0.0,
            "semantic_invalid": tot_inv - tot_fmt,
        },
        "by_category": dict(cats.most_common()),
        "by_segment": aggs,
    }


def table(summary: dict) -> str:
    lines = ["arm/segment            episodes  turns  invalid%  format%  top error",
             "-" * 78]
    for a in summary["by_segment"]:
        top = next(iter(a["by_category"]), "-")
        lines.append(f"{(a['arm']+'/'+a['segment'])[:22]:22s} {a['episodes']:>8} "
                     f"{a['turns']:>6} {a['invalid_rate']*100:>7.1f} "
                     f"{a['format_rate']*100:>7.1f}  {top}")
    t = summary["totals"]
    lines.append("-" * 78)
    lines.append(f"{'TOTAL':22s} {'':>8} {t['turns']:>6} {t['invalid_rate']*100:>7.1f} "
                 f"{t['format_malformed_rate']*100:>7.1f}  "
                 f"format={t['format_malformed']} semantic={t['semantic_invalid']}")
    lines.append("error taxonomy: " + ", ".join(f"{k}={v}" for k, v in summary["by_category"].items()))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, default=None,
                    help="a runs root to scan recursively for trajectories.jsonl")
    ap.add_argument("--trajectories", type=Path, default=None,
                    help="a single trajectories.jsonl (with --arm/--segment)")
    ap.add_argument("--arm", default="arm")
    ap.add_argument("--segment", default="clean")
    ap.add_argument("--out", type=Path, default=None,
                    help="output dir (default: the runs root, or the trajectory's parent)")
    a = ap.parse_args(argv)
    if a.trajectories:
        rows, agg = scan_file(a.trajectories, a.arm, a.segment)
        aggs = [agg] if agg["turns"] else []
        out = a.out or a.trajectories.parent
    elif a.runs:
        rows, aggs = scan_runs(a.runs)
        out = a.out or a.runs
    else:
        ap.error("pass --runs or --trajectories")
    summary = summarize(aggs)
    out.mkdir(parents=True, exist_ok=True)
    C.write_jsonl_atomic(out / "malformed_actions.jsonl", rows)
    C.write_json(out / "quality_summary.json", summary)
    print(table(summary))
    print(f"\n-> {out / 'malformed_actions.jsonl'} ({len(rows)} malformed turns)")
    print(f"-> {out / 'quality_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
