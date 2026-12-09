#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Residual gate for plan 2026-09-09 section E (no-diagnosis final = ordinary forfeit).

Two classifiers over the STORED model finals (non-synthesized `final.kind == final_diagnosis`) of
one or more trajectories.jsonl files:

  * detector -- `core.sp_consult.no_diagnosis_final`, the rule the live validator applies. Its share
    of episodes should be ~0 in a run trained under the rule (finals that name no disease never
    reach the record); anything above the gate means finals bypass the validator.
  * screen   -- an INDEPENDENT, deliberately wider suspect test (the census HEDGE_FIRST regex of
    docs/reports/2026-09-10-unknown-final-census/hedge_census.py, plus a hedge word among the first
    three words). It does not share code with the detector, so `gap` = screen-positive finals the
    detector accepts is where detector false negatives show up (codex review 6 finding 2). The gap
    is reported as a share and DUMPED in full (every distinct text with its count) for review.

Also: `--baseline <sp_consult.py>` compares an older detector (newly flagged / lost, dumped in full,
finding 3), `--gold profiles.parquet` and `--sft sft_train.jsonl` re-run the false-positive guards.

    python tools/no_dx_residual_scan.py --traj first32=D:/.../trajectories.jsonl --out /tmp/resid
    python tools/no_dx_residual_scan.py --traj a=... --traj b=... --baseline old_sp_consult.py \\
        --gold data/profiles.parquet --sft split/sft_v1/sft_train.jsonl --out /tmp/resid

Exit status: 0 (a report, not a gate); the plan's acceptance reads the printed shares."""
from __future__ import annotations

import argparse
import collections
import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "core"))
import sp_consult as detector_mod  # noqa: E402

# --- the independent screen (no code shared with core.sp_consult) -----------------------------
HEDGE_FIRST = re.compile(
    r"^(?:the |a |an )?(?:definitive |specific |final |precise |exact |single |confident |clear )?(?:diagnosis |dx )?"
    r"(?:cannot|can not|could not|can't|unable|insufficient|not enough|no definitive|no specific|no single|no clear|not possible|"
    r"undetermined|unclear|uncertain|indeterminate|inconclusive|pending|requires|further|more information|difficult to|"
    r"not yet|not established|not determinable|impossible|unknown)")
SCREEN_WORDS = ("uncertain", "unclear", "undetermined", "indeterminate", "inconclusive", "unknown", "cannot", "can't",
                "unable", "insufficient", "not", "none", "n/a", "tbd", "pending", "incomplete", "limited", "difficult",
                "impossible", "further", "requires", "awaiting", "defer", "deferred", "unsure", "lack", "lacking",
                "without", "workup", "work-up", "undiagnosed", "unspecified", "nondiagnostic", "non-diagnostic")


def screen(text: str) -> bool:
    raw = str(text or "").split("|", 1)[0].strip().lower()
    raw = re.sub(r"^\W+", "", raw)
    if HEDGE_FIRST.match(raw):
        return True
    words = re.findall(r"[a-z'/-]+", raw)[:3]
    return any(w in SCREEN_WORDS for w in words)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def iter_finals(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            fin = r.get("final") or {}
            yield fin.get("kind") == "final_diagnosis" and fin.get("source") != "synthesized", fin.get("diagnosis") or ""


def key(text: str) -> str:
    return str(text).split("|", 1)[0].strip()[:160]


def dump(path: Path, counter: collections.Counter, title: str) -> None:
    with path.open("w", encoding="utf-8") as fh:
        fh.write(f"# {title}: {sum(counter.values())} finals, {len(counter)} distinct (count\\ttext)\n")
        for k, c in counter.most_common():
            fh.write(f"{c}\t{k}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", action="append", required=True, metavar="NAME=PATH",
                    help="trajectories.jsonl to scan (repeatable)")
    ap.add_argument("--baseline", type=Path, help="an older core/sp_consult.py to diff the detector against")
    ap.add_argument("--gold", type=Path, help="profiles.parquet: gold 'diagnosis' labels must stay unflagged")
    ap.add_argument("--sft", type=Path, help="sft_train.jsonl: teacher finals must stay unflagged")
    ap.add_argument("--out", type=Path, required=True, help="directory for the full dumps + summary.json")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    det = detector_mod.no_diagnosis_final
    base = load_module(a.baseline, "sp_consult_baseline").no_diagnosis_final if a.baseline else None

    rows = []
    gap_all, newly_all, lost_all, flagged_all = (collections.Counter() for _ in range(4))
    print(f"{'run':14s} {'episodes':>9s} {'finals':>7s} {'detector':>9s} {'det/eps':>8s} {'screen':>7s} "
          f"{'gap':>6s} {'gap/eps':>8s}" + (f" {'base':>6s} {'new':>5s} {'lost':>5s}" if base else ""))
    for spec in a.traj:
        name, _, path = spec.partition("=")
        path = Path(path or name)
        if not path.exists():
            print(f"{name:14s} missing: {path}"); continue
        eps = fins = n_det = n_scr = n_gap = n_base = n_new = n_lost = 0
        for is_final, dx in iter_finals(path):
            eps += 1
            if not is_final:
                continue
            fins += 1
            d, s = det(dx), screen(dx)
            n_det += d; n_scr += s
            if d:
                flagged_all[key(dx)] += 1
            if s and not d:
                n_gap += 1; gap_all[key(dx)] += 1
            if base is not None:
                b = base(dx); n_base += b
                if d and not b:
                    n_new += 1; newly_all[key(dx)] += 1
                if b and not d:
                    n_lost += 1; lost_all[key(dx)] += 1
        row = {"run": name, "episodes": eps, "finals": fins, "detector": n_det, "detector_share": n_det / max(eps, 1),
               "screen": n_scr, "gap": n_gap, "gap_share": n_gap / max(eps, 1)}
        if base is not None:
            row.update({"baseline": n_base, "newly_flagged": n_new, "lost": n_lost})
        rows.append(row)
        print(f"{name:14s} {eps:9d} {fins:7d} {n_det:9d} {row['detector_share']:8.4f} {n_scr:7d} {n_gap:6d} "
              f"{row['gap_share']:8.4f}" + (f" {n_base:6d} {n_new:5d} {n_lost:5d}" if base else ""))

    dump(a.out / "gap.txt", gap_all, "screen-positive, detector-negative (review these)")
    dump(a.out / "flagged.txt", flagged_all, "detector-positive")
    if base is not None:
        dump(a.out / "newly_flagged.txt", newly_all, "flagged by the current detector, not by the baseline")
        dump(a.out / "lost.txt", lost_all, "flagged by the baseline, not by the current detector")
    summary = {"runs": rows, "gap_distinct": len(gap_all), "gap_total": sum(gap_all.values()),
               "newly_flagged_total": sum(newly_all.values()), "lost_total": sum(lost_all.values())}

    if a.gold:
        import pandas as pd  # noqa: WPS433
        gold = pd.read_parquet(a.gold)["diagnosis"].dropna().astype(str)
        bad = sorted({v for v in gold for part in re.split(r"\s*\|\s*", v) if det(part)})
        summary["gold"] = {"labels": int(len(gold)), "flagged": bad}
        print(f"gold: {len(gold)} labels, {len(bad)} flagged {bad[:10]}")
    if a.sft:
        act = re.compile(r"<action>\s*final_diagnosis\s*:\s*(.*?)</action>", re.S | re.I)
        n = 0; bad = []
        with a.sft.open(encoding="utf-8") as fh:
            for line in fh:
                mm = act.search(json.loads(line).get("response") or "")
                if mm:
                    n += 1
                    if det(mm.group(1)):
                        bad.append(mm.group(1)[:120])
        summary["sft"] = {"finals": n, "flagged": bad}
        print(f"sft: {n} finals, {len(bad)} flagged {bad[:5]}")
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"dumps + summary.json in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
