"""Audit the online judge's paid diagnoses against the D-v2 ontology verdict.

    python tools/judge_leniency_audit.py --cache <run>/panel_cache.jsonl [--bar 0.85] \
        [--csv out.csv]

Reads every panel_live_v1 cache row the judge PAID (dx_score >= bar) and re-scores
the (gold, pred) pair with score_records.ontology_outcome_detail (the same D-v2
scorer the fallback path uses). Buckets:

  agree               D-v2 also pays (exact / FULL-high / CORE depth<=2)
  related_partial     ontology sees a relationship but below the D-v2 pay bar
                      (PARTIAL, FULL-low, CORE-deep, hedge)
  confident_disjoint  both terms resolve and the verdict is NONE/DIFFERENT at
                      high confidence -- the judge paid a wrong-family answer;
                      these are the veto candidates
  unresolvable        the prediction never resolved (generic / non-diagnosis /
                      low-confidence NONE) -- a veto here would be unsafe

The confident_disjoint share is the leniency-leak rate the 256-step run would
amplify; the unresolvable share bounds the false-veto risk of a symmetric cap.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "core"))

import score_records as sr  # noqa: E402


def classify(d: dict, veto: bool) -> str:
    if d["score"] >= 1.0:
        return "agree"
    reason = str(d.get("reason") or "")
    verdict = str(d.get("verdict") or "").upper()
    if veto:
        return "confident_disjoint"          # the v2 veto rule (strong-resolution both sides)
    if reason in ("hedge", "core_deep", "full_low") or verdict in ("PARTIAL", "CORE", "FULL"):
        return "related_partial"
    if verdict in ("NONE", "DIFFERENT", "UNRELATED"):
        return "weak_disjoint"               # disjoint verdict but fuzzy resolution: no veto
    return "unresolvable"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--bar", type=float, default=0.85)
    ap.add_argument("--csv", type=Path)
    ap.add_argument("--examples", type=int, default=5)
    a = ap.parse_args()

    import panel_judge  # noqa: F401  -- wires EVAL_DIR onto sys.path
    import ontology_local
    check = ontology_local.check_pair

    rows = [json.loads(l) for l in open(a.cache, encoding="utf-8")]
    paid = [r for r in rows if str(r.get("dx_scorer") or "").startswith("panel_live_v")
            and float(r.get("dx_score") or 0.0) >= a.bar]
    out_rows, buckets = [], Counter()
    for r in paid:
        veto, d = sr.ontology_veto(r["gold"], r["pred"], check=check)
        b = classify(d, veto)
        buckets[b] += 1
        out_rows.append({"bucket": b, "gold": r["gold"], "pred": r["pred"],
                         "verdict": d.get("verdict"), "confidence": d.get("confidence"),
                         "reason": d.get("reason"),
                         "prefusion": r.get("prefusion_t_reward")})
    n = len(out_rows) or 1
    print(f"paid rows (judge dx_score >= {a.bar}): {len(out_rows)}")
    for b in ("agree", "related_partial", "confident_disjoint", "weak_disjoint", "unresolvable"):
        print(f"  {b:18s} {buckets.get(b, 0):4d}  ({100 * buckets.get(b, 0) / n:.1f}%)")
    for b in ("confident_disjoint", "related_partial"):
        ex = [r for r in out_rows if r["bucket"] == b][: a.examples]
        if ex:
            print(f"\n{b} examples:")
            for r in ex:
                print(f"  gold={r['gold'][:40]!r}  pred={r['pred'][:60]!r}  "
                      f"({r['verdict']}/{r['confidence']}, {r['reason']})")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)
        print(f"\nwrote {a.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
