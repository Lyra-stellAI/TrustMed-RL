"""Fixed-budget checkpoint pick with a pre-registered collapse fallback (no early stopping).

    python launch/pick_checkpoint.py --run-dir <run> --val-pool data/tasks_val_full640.jsonl [--json out.json]

Rule (plan docs/2026-08-29-full-run-640-data-and-early-stop.plan.md rev 4; RAGEN / Search-R1
practice): the run ships its FINAL checkpoint (the last retained step). Validation and the trainer's
internal metrics are diagnostics; they override the default only when a COLLAPSE is flagged, in which
case the last retained step BEFORE the onset is recommended and a human confirms. Flags (any two of
them at the same eval window = collapse onset):
  entropy   actor/entropy_loss median over the window < 0.5 x the median of the first 40 steps
  kl        actor/kl_loss median over the window > 5 x the median of the first 40 steps
  length    response_length/mean median over the window > 1.5 x the median of the first 40 steps
  val_drop  val composite (per-episode, tools/val_metrics.py) < running max - 0.05
  forfeit   val forfeit rate > 0.5
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import val_metrics as vm  # noqa: E402

RULE = {"entropy_ratio_lt": 0.5, "kl_ratio_gt": 5.0, "length_ratio_gt": 1.5, "val_drop_gt": 0.05,
        "forfeit_gt": 0.5, "warmup_steps": 40, "flags_needed": 2}


def read_metrics(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.open(encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("step") is not None:
            rows.append(r)
    return rows


def med(rows, key):
    xs = [float(r[key]) for r in rows if r.get(key) is not None]
    return statistics.median(xs) if xs else None


def pool_keys(val_pool: Path) -> set[tuple[str, str]]:
    keys = set()
    for line in val_pool.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            keys.add((r["pmcid"], str(r.get("task_kind") or "answer")))
    return keys


def val_by_step(val_path: Path, expected: set) -> dict[int, dict]:
    if not val_path.exists():
        return {}
    out = {}
    for step, rows in vm.load_groups(val_path, None).items():
        if step < 0:
            continue
        by_key = {((r.get("meta") or {}).get("pmcid"), str((r.get("meta") or {}).get("task_kind") or "answer")): r for r in rows}
        if set(by_key) == expected:
            out[step] = vm.summarize(list(by_key.values()))
    return out


def assess(metrics: list[dict], val: dict[int, dict], eval_steps: list[int], retained: list[int], rule=RULE) -> dict:
    """-> {windows: [...], collapse_onset: step|None, recommended: step}"""
    warm = [r for r in metrics if 0 < int(r["step"]) <= rule["warmup_steps"]]
    base = {k: med(warm, k) for k in ("actor/entropy_loss", "actor/kl_loss", "response_length/mean")}
    windows, onset, run_max = [], None, None
    prev = 0
    for s in eval_steps:
        win = [r for r in metrics if prev < int(r["step"]) <= s]
        flags = []
        e, k, l = med(win, "actor/entropy_loss"), med(win, "actor/kl_loss"), med(win, "response_length/mean")
        if base["actor/entropy_loss"] and e is not None and e < rule["entropy_ratio_lt"] * base["actor/entropy_loss"]:
            flags.append("entropy")
        if base["actor/kl_loss"] and k is not None and k > rule["kl_ratio_gt"] * base["actor/kl_loss"]:
            flags.append("kl")
        if base["response_length/mean"] and l is not None and l > rule["length_ratio_gt"] * base["response_length/mean"]:
            flags.append("length")
        v = val.get(s)
        comp = v["composite"] if v else None
        if comp is not None:
            if run_max is not None and comp < run_max - rule["val_drop_gt"]:
                flags.append("val_drop")
            run_max = comp if run_max is None else max(run_max, comp)
            if v.get("forfeit", 0.0) > rule["forfeit_gt"]:
                flags.append("forfeit")
        windows.append({"step": s, "entropy": e, "kl": k, "resp_len": l, "val_composite": comp,
                        "val_se": v["composite_se_cluster"] if v else None, "flags": flags})
        if onset is None and len(flags) >= rule["flags_needed"]:
            onset = s
        prev = s
    final = max(retained) if retained else (eval_steps[-1] if eval_steps else None)
    if onset is None:
        rec = final
    else:
        before = [r for r in retained if r < onset]
        rec = max(before) if before else None
    return {"rule": rule, "baseline": base, "windows": windows, "collapse_onset": onset,
            "recommended": rec, "default_final": final}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--val-pool", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    metrics = read_metrics(a.run_dir / "ckpt" / "metrics.jsonl")
    val = val_by_step(a.run_dir / "episodes" / "trajectories_val.jsonl", pool_keys(a.val_pool))
    idx = a.run_dir / "retained" / "retained.json"
    retained = sorted(int(k) for k in json.loads(idx.read_text(encoding="utf-8")).get("steps", {})) if idx.exists() else []
    eval_steps = sorted(s for s in val if s > 0) or retained
    out = assess(metrics, val, eval_steps, retained)
    for w in out["windows"]:
        print(f"step {w['step']:>4}: val={w['val_composite']!s:>8} ±{w['val_se']!s:<8} entropy={w['entropy']} kl={w['kl']} len={w['resp_len']} flags={w['flags']}")
    print(f"collapse onset: {out['collapse_onset']}  -> recommended checkpoint: {out['recommended']} (default final {out['default_final']})")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
