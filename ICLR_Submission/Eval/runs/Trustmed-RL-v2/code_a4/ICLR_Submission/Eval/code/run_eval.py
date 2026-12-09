"""Complete eval — score, judge with the 3-model panel, report.

    python run_eval.py --records runs/gpt-5-chat/trajectories.jsonl \
        --profiles profiles.parquet \
        --medgemma-url http://127.0.0.1:8001/v1 --mode live

Three stages, in this order, because each needs the one before it:

  1. score_records  — deterministic. Reads the transcript and decides HOW the
     episode ended (`outcome_kind`: dx / defer_ook / defer_mismatch /
     format_failure) plus a lexical `outcome_reward`. No model is called.
  2. panel_judge    — paid. The frozen 3-judge panel scores the (predicted
     diagnosis, gold diagnosis) pair only — never the transcript — and the
     ontology floor is applied per judge before fusion. Writes
     `metrics.panel` + `metrics.fused_t_reward` back into the records.
  3. summary        — this file. Per-arm table from env metrics + fusion.

THE PANEL (frozen; `panel_judge.PANEL`):
    gpt-4.1-mini     OpenAI API          OPENAI_API_KEY
    claude-sonnet-5  Anthropic API       ANTHROPIC_API_KEY
    medgemma-27b     local vLLM          --medgemma-url  (OpenAI-compatible)

Fusion is the MEDIAN of the three ontology-floored per-judge t_rewards
(Tversky alpha=0.3 beta=0.7 over FULL/CORE/PARTIAL matches). The ontology
leg is a floor and never a ceiling: it can only raise a judge that missed a
true synonym, never lower one. Pass bar for the diagnostic table: 0.85.

JUDGE CONFLICT. No leave-own-judge-out (2026-08-24): claude-sonnet-5 is never
an evaluated arm, and the MedGemma-27B arm is graded by the full panel with
its own vote included — one of three under the median and the ontology floor
(`panel_judge.SELF_GRADED_ARMS`). Any other panel member as generator is
refused by `panel_judge.assert_judge_not_generator`.

COST. Judging is per UNIQUE (prediction, gold) pair. Dedupe across arms and
passes before paying: the same pair recurring in another arm is free.
`--mode batch` uses the OpenAI/Anthropic batch APIs (~50% cheaper, 24 h
window); `--mode live` is immediate and is the only mode for MedGemma.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:            # so it also works when invoked by path
    sys.path.insert(0, str(HERE))

PASS_BAR = 0.85


def ontology_backend() -> str:
    """'local' | 'missing' — whether the ontology leg can run at all.

    There is no network fallback (`ontology_check.default_check_pair` raises
    without the local database), so 'missing' means the panel would run
    WITHOUT the ontology floor — which this harness refuses (2026-08-24: the
    floor is mandatory; a panel without it is a different scorer)."""
    db = Path(os.environ.get("TRUSTMED_ONTOLOGY_DB",
                             str(HERE / "ontology_local.db")))
    return "local" if db.exists() else "missing"


def read_records(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def summarize(records: list[dict]) -> dict:
    n = len(records)
    if not n:
        return {"episodes": 0}
    mt = [r.get("metrics", {}) for r in records]
    fused = [m["fused_t_reward"] for m in mt if m.get("fused_t_reward") is not None]
    out = {
        "episodes": n,
        "outcome_kind": dict(Counter(m.get("outcome_kind", "?")
                                     for m in mt).most_common()),
        "judged": len(fused),
        "mean_fused_t_reward": round(statistics.fmean(fused), 4) if fused else None,
        "pass_at_0.85": round(sum(1 for f in fused if f >= PASS_BAR) / len(fused), 4)
        if fused else None,
        "mean_asks": round(statistics.fmean(m.get("asks_used", 0) for m in mt), 2),
        "mean_workup_turns": round(
            statistics.fmean(m.get("workup_turns", 0) for m in mt), 2),
        "mean_searches": round(statistics.fmean(
            (m.get("actions_by_verb") or {}).get("search", 0) for m in mt), 2),
        "invalid_turns": sum(m.get("invalid_turns", 0) for m in mt),
        "gate_turns": sum(m.get("gate_turns", 0) for m in mt),
        "defer_rate": round(sum(1 for m in mt if str(
            m.get("outcome_kind", "")).startswith("defer")) / n, 4),
    }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--records", type=Path, required=True,
                   help="trajectories.jsonl from run_baseline.py")
    p.add_argument("--profiles", type=Path, required=True)
    p.add_argument("--judges", default=None,
                   help="default: the frozen panel (panel_judge.PANEL)")
    p.add_argument("--mode", choices=("batch", "live"), default="batch")
    p.add_argument("--medgemma-url", default=None,
                   help="OpenAI-compatible vLLM endpoint serving MedGemma-27B")
    p.add_argument("--medgemma-model", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--skip-score", action="store_true",
                   help="records already carry outcome_kind")
    p.add_argument("--skip-judge", action="store_true",
                   help="summarize only (free; no API calls)")
    p.add_argument("--out", type=Path, default=None,
                   help="summary json (default: <records>.summary.json)")
    a = p.parse_args()

    backend = ontology_backend()
    print("ontology backend:", backend)
    if backend != "local" and not a.skip_judge:
        raise SystemExit(
            "ontology_local.db is missing and the panel refuses to run "
            "without the ontology floor; build it with "
            "`python build_ontology_db.py --download` or set "
            "TRUSTMED_ONTOLOGY_DB")

    if not a.skip_score:
        print("\n[1/3] score_records — deterministic outcome classification")
        import score_records
        sys.argv = ["score_records.py", "--records", str(a.records),
                    "--profiles", str(a.profiles), "--mode", "lexical"]
        # STOP on a nonzero status. Stage 2 costs money, and judging records
        # whose outcome classification failed would pay for numbers that
        # cannot be interpreted afterwards.
        rc = score_records.main()
        if rc:
            print(f"score_records failed (exit {rc}); not judging.",
                  file=sys.stderr)
            return rc

    if not a.skip_judge:
        print("\n[2/3] panel_judge — 3-judge panel + ontology floor")
        import panel_judge
        argv = ["panel_judge.py", "--records", str(a.records),
                "--profiles", str(a.profiles), "--mode", a.mode]
        if a.judges:
            argv += ["--judges", a.judges]
        for flag, val in (("--medgemma-url", a.medgemma_url),
                          ("--medgemma-model", a.medgemma_model),
                          ("--limit", a.limit)):
            if val is not None:
                argv += [flag, str(val)]
        sys.argv = argv
        rc = panel_judge.main()
        if rc:
            # summarize anyway: a partial panel still tells you what landed,
            # and the summary reports `judged` separately from `episodes`
            print(f"panel_judge exited {rc}; summarizing what landed.",
                  file=sys.stderr)

    print("\n[3/3] summary")
    summary = summarize(read_records(a.records))
    out = a.out or a.records.with_suffix(".summary.json")
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nsummary -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
