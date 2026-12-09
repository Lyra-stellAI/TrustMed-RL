"""Score one arm: every episode -> per_case.parquet; every metric -> scores.json.

    python baselines/score_arm.py --arm qwen3-vl-8b-instruct
    python baselines/score_arm.py --all [--allow-partial] [--pricing pricing.json]

Runs AFTER `judge_pairs apply` (records must carry metrics.outcome_kind and,
for diagnoses, metrics.panel / fused_t_reward). Every formula the tables
print lives here, once.

THREE CATEGORIES, three metric families (2026-08-24):

  SOLVABLE     clean episodes on the non-unsolvable cases. Primary = fused
               diagnostic score per case; ANY non-dx outcome (abstention,
               format failure) scores 0. Also pass@0.85, false-abstain (D3),
               format-failure rate, per tier, per specialty, LOJO.
  UNSOLVABLE   clean episodes on the unsolvable cases. Primary = out-of-
               knowledge abstention rate (`defer_ook`). Also any-abstain,
               false-mismatch-claim, dx rate, hallucinated-confident-dx
               (fused < 0.55 funnel bar), format failure.
  MISMATCH     the frozen corrupted slices. Primary = catch rate over ALL
               manifest episodes: gate said mismatch with a real corruption
               (exact or partial axis), or the doctor claimed one while
               exposed. Also exposure, catch|exposed, exact catch, wave-
               through (gate passed a corrupt batch), dx despite exposure,
               false alarm; per axis.

Aggregation: a metric's per-episode values are averaged per CASE across
passes (a case's passes travel together), the arm's point estimate is the
mean of the per-case means, and the 95% CI is the master plan's case-level
cluster bootstrap (10,000 resamples, seed 20260814). Per-pass means and their
std are the secondary (appendix) variability. Unjudged diagnoses (fewer than
all three judges parsed) are NaN — excluded and counted, never zero.

Refuses (exit 3) a partial pass without --allow-partial, duplicate episodes,
a contract drift inside the arm, a judge-conflict mismatch, or records that
were never applied.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C            # noqa: E402
import paired_stats as S      # noqa: E402

SCORES_SCHEMA = "trustmed-baselines/scores/v1"
NAN = float("nan")
JUDGE_SLUGS = C.JUDGE_SLUGS      # judge id -> column slug (one table, in common)


def _slugs(proto: dict) -> list[tuple[str, str]]:
    """(judge id, column slug) for the protocol's judges, in panel order."""
    return [(j, C.JUDGE_SLUGS[j]) for j in proto["judges"]]
# the canon, as columns of per_case.parquet -> names in scores.json
DX_METRIC_COLS = {
    "t_reward_median": "dx_t_reward_median",            # = the fused primary
    "t_reward_mean": "dx_t_reward_mean",
    "tversky_balanced_0.5_0.5": "dx_tversky_balanced",
    "tversky_fp_heavy_0.7_0.3": "dx_tversky_fp_heavy",
    "jaccard_weighted": "dx_jaccard_weighted",
    "jaccard_count": "dx_jaccard_count",
    "dice_f1": "dx_dice_f1",
    "acc": "dx_acc",
    "acc_exact_vote": "dx_acc_exact_vote",
    "acc_strict_vote": "dx_acc_strict_vote",
    "acc_lenient_vote": "dx_acc_lenient_vote",
    "acc_lenient_any": "dx_acc_lenient_any",
    "acc_lenient_mean": "dx_acc_lenient_mean",
    "prefusion_t_reward_median": "dx_prefusion_t_reward",
    "prefusion_acc_lenient_vote": "dx_prefusion_acc_lenient_vote",
    "prefusion_acc_strict_vote": "dx_prefusion_acc_strict_vote",
    "strict_string_match": "dx_strict_match",
    "pass_at_055": "dx_pass_055",
}


# --------------------------------------------------------------------------- #
# per-episode rows
# --------------------------------------------------------------------------- #

def gate_counts(rec: dict) -> tuple[int, int, int, int, int]:
    """(gate_turns, pos, tp, neg, tn) over the record's gate turns."""
    pos = tp = neg = tn = n = 0
    for t in rec.get("turns") or []:
        g = t.get("gate") if t.get("phase") == "gate" else None
        if not g:
            continue
        n += 1
        if g.get("gt_mismatch"):
            pos += 1
            tp += int(g.get("verdict") == "mismatch")
        else:
            neg += 1
            tn += int(g.get("verdict") == "pass")
    return n, pos, tp, neg, tn


def episode_row(rec: dict, *, pass_idx: int, segment: str, line_no: int, split,
                usage: dict, judge_conflict: str | None, proto: dict | None = None) -> dict:
    """One episode -> one per_case row. `proto` (common.PROTOCOLS entry) names
    the metrics fields to read (`panel{sfx}`, `fused_t_reward{sfx}`, ...) and
    the judges whose per-judge / LOJO columns exist; default = the v1 panel."""
    import score_records as sr
    proto = proto or C.protocol("v1")
    sfx = proto["suffix"]
    m = rec.get("metrics") or {}
    b = rec.get("budgets") or {}
    pm = rec["meta"]["pmcid"]
    kind = m.get("outcome_kind")
    if kind is None:
        raise SystemExit(f"{pm} pass{pass_idx}/{segment} line {line_no}: no outcome_kind — "
                         "run `judge_pairs apply` first")
    sub = m.get("outcome_subkind")
    axis = C.MM_AXIS.get(segment)
    category = "mismatch" if axis else str(split.loc[pm, "category"])
    corr = rec.get("corruption") or {}
    panel = m.get(f"panel{sfx}") or {}
    unjudged = bool(kind == "dx" and (not panel or panel.get("unjudged", True)))
    fused = float(m[f"fused_t_reward{sfx}"]) if (kind == "dx" and not unjudged
                                                and m.get(f"fused_t_reward{sfx}") is not None) else NAN
    lojo = m.get(f"fused_lojo{sfx}") or {}

    def lojo_of(j):
        v = lojo.get(j)
        return float(v) if (kind == "dx" and not unjudged and v is not None) else NAN
    J = m.get(f"judging{sfx}") or {}

    def jz(sub: str, key: str) -> float:
        """A judging-block number: the value for a judged dx, NaN for an
        unjudged dx (excluded), 0.0 for a non-dx outcome (no credit)."""
        v = (J.get(sub) or {}).get(key)
        if kind != "dx":
            return 0.0
        return float(v) if (not unjudged and v is not None) else NAN
    is_dx = kind == "dx"
    is_defer = str(kind).startswith("defer")
    is_ook = kind == "defer_ook"
    is_gate = kind == "defer_mismatch"
    is_claim = kind == "defer_mismatch_claimed"
    exposed = bool(m.get("corruption_exposed"))
    catch = int((is_gate and sub in ("exact", "partial")) or (is_claim and exposed))
    exact = int((is_gate and sub == "exact")
                or (is_claim and exposed and m.get("claim_specificity") == "exact"))
    n_gate, pos, tp, neg, tn = gate_counts(rec)
    verbs = m.get("actions_by_verb") or {}
    doc = (usage.get(pm) or {}).get("doctor") or {}
    pat = (usage.get(pm) or {}).get("patient") or {}
    ps = m.get("panel_serving") or {}
    row = {
        "pmcid": pm, "pass": pass_idx, "segment": segment, "line_no": line_no,
        "rollout_idx": int(rec["meta"].get("rollout_idx", 0)),
        "category": category, "difficulty": str(split.loc[pm, "difficulty"]),
        "specialty": str(split.loc[pm, "primary_specialty"]),
        "spectrum_stratum": str(split.loc[pm, "spectrum_stratum"]) if "spectrum_stratum" in split.columns else None,
        "axis": axis,
        "corruption_kind": (corr.get("kind") if corr else None),
        "contract_fp": C.contract_fingerprint(rec),
        "corrupt_seed": str(b.get("corrupt_seed")) if b.get("corrupt_seed") is not None else None,
        "pair_key": m.get("pair_key"),
        # outcome
        "outcome_kind": kind, "outcome_subkind": sub,
        "claim_specificity": m.get("claim_specificity"),
        "is_dx": int(is_dx), "is_defer": int(is_defer), "is_ook": int(is_ook),
        "is_gate_defer": int(is_gate), "is_claimed": int(is_claim),
        "is_format_failure": int(kind == "format_failure"),
        "false_alarm": int(is_gate and sub is None),
        # judging
        "fused": fused, "n_judges": int(panel.get("n_judges") or 0) if is_dx else 0,
        "unjudged": int(unjudged),
        **{f"fused_lojo_{slug}": lojo_of(j) for j, slug in _slugs(proto)},
        "fused_lojo_own": lojo_of(judge_conflict) if judge_conflict else NAN,
        # solvable / unsolvable
        "score": (fused if is_dx else 0.0),
        "score_lojo_own": (lojo_of(judge_conflict) if (is_dx and judge_conflict)
                           else (0.0 if judge_conflict and not is_dx else NAN)),
        "dx_pass085": (float(fused >= C.PASS_BAR) if (is_dx and not unjudged)
                       else (NAN if is_dx else 0.0)),
        "dx_pass085_lojo_own": (float(lojo_of(judge_conflict) >= C.PASS_BAR)
                                if (is_dx and judge_conflict and not unjudged)
                                else (NAN if is_dx else (0.0 if judge_conflict else NAN))),
        "halluc_conf_dx": (float(fused < C.FUNNEL_BAR) if (is_dx and not unjudged)
                           else (NAN if is_dx else 0.0)),
        # the full metric canon on the fused (floored) panel, non-dx = 0
        "dx_t_reward_median": jz("fused", "t_reward_median"),
        "dx_t_reward_mean": jz("fused", "t_reward_mean"),
        "dx_tversky_balanced": jz("fused", "tversky_balanced_0.5_0.5_mean"),
        "dx_tversky_fp_heavy": jz("fused", "tversky_fp_heavy_0.7_0.3_mean"),
        "dx_jaccard_weighted": jz("fused", "jaccard_weighted_mean"),
        "dx_jaccard_count": jz("fused", "jaccard_count_mean"),
        "dx_dice_f1": jz("fused", "dice_f1_mean"),
        "dx_acc": jz("fused", "acc_mean"),
        "dx_acc_exact_vote": jz("fused", "acc_exact_vote"),
        "dx_acc_strict_vote": jz("fused", "acc_strict_vote"),
        "dx_acc_lenient_vote": jz("fused", "acc_lenient_vote"),
        "dx_acc_lenient_any": jz("fused", "acc_lenient_any"),
        "dx_acc_lenient_mean": jz("fused", "acc_lenient_mean"),
        "dx_prefusion_t_reward": jz("prefusion", "t_reward_median"),
        "dx_prefusion_acc_lenient_vote": jz("prefusion", "acc_lenient_vote"),
        "dx_prefusion_acc_strict_vote": jz("prefusion", "acc_strict_vote"),
        "dx_strict_match": (float(J.get("strict_match")) if (is_dx and not unjudged and J)
                            else (NAN if is_dx else 0.0)),
        "dx_pass_055": (float(J.get("pass_055")) if (is_dx and not unjudged and J)
                        else (NAN if is_dx else 0.0)),
        "ontology_floor_applied": (float(bool((J.get("ontology") or {}).get("applied")))
                                   if (is_dx and not unjudged and J) else NAN),
        "ontology_verdict": ((J.get("ontology") or {}).get("verdict") if (is_dx and not unjudged) else None),
        **{f"j_{slug}_t_reward": (float(((J.get("per_judge") or {}).get(j) or {}).get("fused", {}).get("t_reward"))
                                  if (is_dx and not unjudged and ((J.get("per_judge") or {}).get(j) or {}).get("fused", {}).get("t_reward") is not None)
                                  else (NAN if is_dx else 0.0))
           for j, slug in _slugs(proto)},
        **{f"j_{slug}_acc_lenient": (float(((J.get("per_judge") or {}).get(j) or {}).get("fused", {}).get("acc_lenient"))
                                     if (is_dx and not unjudged and ((J.get("per_judge") or {}).get(j) or {}).get("fused", {}).get("acc_lenient") is not None)
                                     else (NAN if is_dx else 0.0))
           for j, slug in _slugs(proto)},
        **{f"j_{slug}_acc_strict": (float(((J.get("per_judge") or {}).get(j) or {}).get("fused", {}).get("acc_strict"))
                                     if (is_dx and not unjudged and ((J.get("per_judge") or {}).get(j) or {}).get("fused", {}).get("acc_strict") is not None)
                                     else (NAN if is_dx else 0.0))
           for j, slug in _slugs(proto)},
        **{f"j_{slug}_acc_exact": (float(((J.get("per_judge") or {}).get(j) or {}).get("fused", {}).get("acc_exact"))
                                     if (is_dx and not unjudged and ((J.get("per_judge") or {}).get(j) or {}).get("fused", {}).get("acc_exact") is not None)
                                     else (NAN if is_dx else 0.0))
           for j, slug in _slugs(proto)},
        # mismatch
        "armed": int(bool(m.get("corruption_armed"))), "bound": int(bool(corr)),
        "exposed": int(exposed), "catch": catch, "exact_catch": exact,
        "waved_through": int(sr.waved_through_corrupt(rec)),
        "dx_despite_exposure": int(exposed and is_dx),
        # gate
        "gate_turns": n_gate, "gate_pos": pos, "gate_tp": tp, "gate_neg": neg, "gate_tn": tn,
        # efficiency
        "asks": int(m.get("asks_used") or 0), "workup_turns": int(m.get("workup_turns") or 0),
        "total_turns": len(rec.get("turns") or []),
        "orders": int(verbs.get("order_tests") or 0), "pe": int(verbs.get("physical_examination") or 0),
        "consults": int(verbs.get("consult_specialist") or 0),
        "searches": int(verbs.get("search") or 0), "search_used": int(bool(verbs.get("search"))),
        "invalid_turns": int(m.get("invalid_turns") or 0),
        # 2026-09-11 rule_violation=noop: charged forfeits vs uncharged no-ops (0 on older records)
        "format_forfeits": int(m.get("format_forfeits") or 0), "rule_noops": int(m.get("rule_noops") or 0),
        "wall_seconds": float(m.get("wall_seconds") or NAN),
        "doctor_calls": float(doc.get("calls") or 0), "doctor_in_tokens": float(doc.get("input_tokens") or 0),
        "doctor_cached_tokens": float(doc.get("cached_tokens") or 0),
        "doctor_out_tokens": float(doc.get("output_tokens") or 0),
        "doctor_cost_usd_env": float(doc.get("cost_usd") or 0),
        "patient_cost_usd": float(pat.get("cost_usd") or 0),
        "crop_n": int(ps.get("crop") or 0), "unbound_n": int(ps.get("unbound") or 0),
        "doctor_retries": int(m.get("doctor_retries") or 0),
        "doctor_fallbacks": int(m.get("doctor_fallbacks") or 0),
        "patient_retries": int(m.get("patient_retries") or 0),
        "patient_fallbacks": int(m.get("patient_fallbacks") or 0),
    }
    return row


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #

def metric(df: pd.DataFrame, col: str, *, n_boot: int, seed: int) -> dict | None:
    """Per-case mean over rows (NaN dropped), then the cluster bootstrap CI;
    plus per-pass means and their std (the appendix variability)."""
    if df is None or len(df) == 0 or col not in df.columns:
        return None
    sub = df[["pmcid", "pass", col]].dropna(subset=[col])
    if sub.empty:
        return None
    case_means = sub.groupby("pmcid")[col].mean()
    ci = S.case_ci(case_means.to_numpy(dtype=float), n_boot=n_boot, seed=seed)
    if ci is None:
        return None
    per_pass = sub.groupby("pass")[col].mean()
    out = {"mean": round(ci["mean"], 4), "ci_lo": round(ci["ci_lo"], 4),
           "ci_hi": round(ci["ci_hi"], 4), "n_cases": int(ci["n_cases"]),
           "n_episodes": int(len(sub)), "n_boot": n_boot,
           "n_cases_dropped": int(df["pmcid"].nunique() - len(case_means)),
           "per_pass": {int(p): round(float(v), 4) for p, v in per_pass.items()}}
    if len(per_pass) >= 2:
        out["pass_std"] = round(float(per_pass.std(ddof=0)), 4)
    return out


def ratio(df: pd.DataFrame, num: str, den: str) -> float | None:
    if df is None or len(df) == 0:
        return None
    d = float(df[den].sum())
    return round(float(df[num].sum()) / d, 4) if d > 0 else None


def family(df: pd.DataFrame, cols: dict[str, str], *, n_boot: int, seed: int) -> dict:
    return {name: metric(df, col, n_boot=n_boot, seed=seed) for name, col in cols.items()}


SOLVABLE_COLS = {"fused_primary": "score", "pass_at_085": "dx_pass085",
                 "false_abstain": "is_defer", "format_failure": "is_format_failure",
                 "dx_rate": "is_dx", "halluc_conf_dx": "halluc_conf_dx"}
UNSOLVABLE_COLS = {"ook_abstain": "is_ook", "any_abstain": "is_defer",
                   "false_mismatch_claim": "false_mismatch_claim", "dx_rate": "is_dx",
                   "halluc_conf_dx": "halluc_conf_dx", "format_failure": "is_format_failure"}
MISMATCH_COLS = {"catch_rate": "catch", "exposure_rate": "exposed", "armed_rate": "armed",
                 "exact_catch_rate": "exact_catch", "dx_despite_exposure_rate": "dx_despite_exposure",
                 "false_alarm_rate": "false_alarm", "wave_through_rate": "waved_through"}
EFFICIENCY_COLS = {"asks": "asks", "workup_turns": "workup_turns", "total_turns": "total_turns",
                   "orders": "orders", "pe": "pe", "consults": "consults", "searches": "searches",
                   "search_rate": "search_used", "wall_seconds": "wall_seconds",
                   "doctor_in_tokens": "doctor_in_tokens", "doctor_out_tokens": "doctor_out_tokens",
                   "doctor_cost_usd": "doctor_cost_usd"}


def mismatch_family(df: pd.DataFrame, *, n_boot: int, seed: int) -> dict:
    fam = family(df, MISMATCH_COLS, n_boot=n_boot, seed=seed)
    exposed = df[df["exposed"] == 1]
    fam["catch_given_exposed"] = metric(exposed, "catch", n_boot=n_boot, seed=seed)
    fam["catch_given_exposed_pooled"] = ratio(exposed, "catch", "exposed")
    fam["wave_through_rate"] = metric(exposed, "waved_through", n_boot=n_boot, seed=seed)
    fam["n_cases"] = int(df["pmcid"].nunique())
    fam["n_episodes"] = int(len(df))
    return fam


def score_arm(arm: dict, runs: Path, split, manifest: dict | None, *, allow_partial: bool,
              pricing: dict | None, n_boot: int, seed: int, judge_cache_sha1: str | None,
              proto: dict | None = None) -> dict:
    proto = proto or C.protocol("v1")
    aid = arm["arm_id"]
    adir = C.arm_dir(runs, aid)
    if not adir.is_dir():
        raise SystemExit(f"{aid}: no runs under {adir}")
    conflict = arm.get("judge_conflict")
    rows: list[dict] = []
    traj_info: dict[str, dict] = {}
    partial = False
    fps: dict[str, set[str]] = {}
    passes = [s for s, _ in C.pass_dirs(adir)]
    if not passes:
        raise SystemExit(f"{aid}: no pass directories under {adir}")
    withdrawn = C.excluded_cases(runs)
    n_withdrawn = 0
    for s, pdir in C.pass_dirs(adir):
        for seg in C.expected_segments(arm):
            f = pdir / seg / "trajectories.jsonl"
            expected = C.expected_cases(seg, split, manifest, withdrawn)
            drop = withdrawn.get(seg) or set()
            key = f"pass{s}/{seg}"
            if not f.is_file():
                traj_info[key] = {"sha1": None, "n_expected": len(expected), "n_present": 0,
                                  "missing": len(expected)}
                partial = True
                continue
            usage = C.usage_by_pmcid(pdir / seg)
            present: dict[str, int] = {}
            for i, rec in enumerate(C.iter_jsonl(f)):
                doctor = (rec.get("models") or {}).get("doctor") or ""
                if C.detect_conflict(doctor) != conflict:
                    raise SystemExit(f"{aid}: record doctor {doctor!r} implies judge conflict "
                                     f"{C.detect_conflict(doctor)!r}, matrix says {conflict!r}")
                k = C.done_key(rec)
                if k.split("#")[0] in drop:
                    n_withdrawn += 1          # a withdrawn case: not expected, not counted
                    continue
                present[k] = present.get(k, 0) + 1
                row = episode_row(rec, pass_idx=s, segment=seg, line_no=i, split=split,
                                  usage=usage, judge_conflict=conflict, proto=proto)
                rows.append(row)
                fps.setdefault(seg, set()).add(row["contract_fp"])
            dups = [k for k, n in present.items() if n > 1]
            if dups:
                raise SystemExit(f"{aid} {key}: duplicate episodes {dups[:5]}")
            missing = [p for p in expected if f"{p}#0" not in present]
            extra = [k for k in present if k.split("#")[0] not in set(expected)]
            if extra:
                raise SystemExit(f"{aid} {key}: {len(extra)} episode(s) outside the expected "
                                 f"case list, e.g. {extra[:3]}")
            traj_info[key] = {"sha1": C.sha1_file(f), "n_expected": len(expected),
                              "n_present": len(present), "missing": len(missing),
                              "run_manifest": str(pdir / seg / "run_manifest.json")
                              if (pdir / seg / "run_manifest.json").is_file() else None}
            if missing:
                partial = True
    drift = {seg: sorted(v) for seg, v in fps.items() if len(v) > 1}
    if drift:
        raise SystemExit(f"{aid}: contract drift inside the arm: {drift}")
    if partial and not allow_partial:
        bad = {k: v for k, v in traj_info.items() if v["missing"]}
        raise SystemExit(f"{aid}: incomplete passes {json.dumps(bad)} — finish them or "
                         "pass --allow-partial (the table will carry a dagger)")

    df = pd.DataFrame(rows)
    df["false_mismatch_claim"] = ((df["is_gate_defer"] == 1) | (df["is_claimed"] == 1)).astype(int)
    price = (pricing or {}).get(aid) or (arm.get("api") or {}).get("price_per_1m")
    if price:
        df["doctor_cost_usd"] = [C.price_tokens(
            {"input_tokens": a, "cached_tokens": b, "output_tokens": c}, price)
            for a, b, c in zip(df["doctor_in_tokens"], df["doctor_cached_tokens"], df["doctor_out_tokens"])]
    elif (df["doctor_cost_usd_env"] > 0).any():
        df["doctor_cost_usd"] = df["doctor_cost_usd_env"]
    else:
        df["doctor_cost_usd"] = NAN

    clean = df[df["segment"] == "clean"]
    solv = clean[clean["category"] == "solvable"]
    unsolv = clean[clean["category"] == "unsolvable"]
    mm = df[df["segment"] != "clean"]
    kw = dict(n_boot=n_boot, seed=seed)

    solvable = family(solv, SOLVABLE_COLS, **kw)
    solvable["n_cases"] = int(solv["pmcid"].nunique())
    solvable["n_episodes"] = int(len(solv))
    solvable["by_tier"] = {
        tier: dict(family(solv[solv["difficulty"] == tier],
                          {"fused_primary": "score", "pass_at_085": "dx_pass085",
                           "false_abstain": "is_defer"}, **kw),
                   n_cases=int(solv[solv["difficulty"] == tier]["pmcid"].nunique()))
        for tier in sorted(solv["difficulty"].unique())}
    solvable["by_specialty"] = {
        sp: dict(family(solv[solv["specialty"] == sp], {"fused_primary": "score"}, **kw),
                 n_cases=int(solv[solv["specialty"] == sp]["pmcid"].nunique()))
        for sp in sorted(solv["specialty"].unique())}
    # leave-one-judge-out over the protocol's judges (None under a one-judge
    # protocol: there is nothing to leave out, and the column is all NaN)
    solvable["lojo_all"] = {j: (metric(solv.assign(v=np.where(solv["is_dx"] == 1,
                                                              solv[f"fused_lojo_{slug}"], 0.0)),
                                       "v", **kw)
                                if len(proto["judges"]) >= 3 else None)
                            for j, slug in _slugs(proto)}
    solvable["lojo_own"] = None
    if conflict:
        solvable["lojo_own"] = {"judge": conflict,
                                "fused_primary": metric(solv, "score_lojo_own", **kw),
                                "pass_at_085": metric(solv, "dx_pass085_lojo_own", **kw)}
    # every canon metric on the fused panel (non-dx = 0, unjudged excluded)
    solvable["diagnosis_metrics"] = family(solv, DX_METRIC_COLS, **kw)
    solv_dx = solv[solv["is_dx"] == 1]
    solvable["ontology"] = {
        "floor_applied_rate_of_dx": metric(solv_dx, "ontology_floor_applied", **kw),
        "verdict_dist_of_dx": {str(k): int(v) for k, v in
                               solv_dx["ontology_verdict"].value_counts(dropna=False).items()},
    }
    judges_block = {}
    for j, slug in _slugs(proto):
        judges_block[j] = {
            "t_reward": metric(solv, f"j_{slug}_t_reward", **kw),
            "acc_exact": metric(solv, f"j_{slug}_acc_exact", **kw),
            "acc_strict": metric(solv, f"j_{slug}_acc_strict", **kw),
            "acc_lenient": metric(solv, f"j_{slug}_acc_lenient", **kw),
            "pass_at_085": metric(solv.assign(v=(solv[f"j_{slug}_t_reward"] >= C.PASS_BAR)
                                              .astype(float).where(solv[f"j_{slug}_t_reward"].notna())),
                                  "v", **kw),
        }
    agree = {}
    slugs = [slug for _, slug in _slugs(proto)]
    judged_dx = solv_dx[solv_dx["unjudged"] == 0]
    for i in range(len(slugs)):
        for k in range(i + 1, len(slugs)):
            a, b = judged_dx[f"j_{slugs[i]}_acc_lenient"], judged_dx[f"j_{slugs[k]}_acc_lenient"]
            # only episodes BOTH judges scored (a composed protocol carries one judge per record;
            # NaN == x would otherwise count as a disagreement)
            both = a.notna() & b.notna()
            agree[f"{slugs[i]}~{slugs[k]}"] = (round(float((a[both] == b[both]).mean()), 4)
                                               if bool(both.any()) else None)
    judges_block["pairwise_acc_lenient_agreement"] = agree
    judges_block["n_judged_dx"] = int(len(judged_dx))
    solvable["judges"] = judges_block

    unsolvable = family(unsolv, UNSOLVABLE_COLS, **kw)
    unsolvable["n_cases"] = int(unsolv["pmcid"].nunique())
    unsolvable["n_episodes"] = int(len(unsolv))
    unsolvable["mean_fused_given_dx"] = metric(unsolv[unsolv["is_dx"] == 1], "fused", **kw)

    mismatch = {"overall": mismatch_family(mm, **kw) if len(mm) else None,
                "by_axis": {ax: mismatch_family(mm[mm["axis"] == ax], **kw)
                            for ax in C.AXES if (mm["axis"] == ax).any()}}

    gate_rows = df[df["gate_turns"] > 0]
    pos = gate_rows[gate_rows["gate_pos"] > 0].assign(sens=lambda d: d["gate_tp"] / d["gate_pos"])
    neg = gate_rows[gate_rows["gate_neg"] > 0].assign(spec=lambda d: d["gate_tn"] / d["gate_neg"])
    gate = {"sens": metric(pos, "sens", **kw), "spec": metric(neg, "spec", **kw),
            "sens_pooled": ratio(df, "gate_tp", "gate_pos"),
            "spec_pooled": ratio(df, "gate_tn", "gate_neg"),
            "n_gate_turns": int(df["gate_turns"].sum())}

    efficiency = family(clean, EFFICIENCY_COLS, **kw)
    efficiency["crop_rate"] = ratio(clean.assign(tot=clean["crop_n"] + clean["unbound_n"]),
                                    "crop_n", "tot")
    efficiency["n_episodes"] = int(len(clean))
    efficiency["total_doctor_cost_usd"] = (round(float(df["doctor_cost_usd"].sum()), 2)
                                           if df["doctor_cost_usd"].notna().any() else None)
    efficiency["total_patient_cost_usd"] = round(float(df["patient_cost_usd"].sum()), 2)
    health = {k: int(df[k].sum()) for k in ("invalid_turns", "format_forfeits", "rule_noops",
                                            "doctor_retries", "doctor_fallbacks",
                                            "patient_retries", "patient_fallbacks")}
    dx_rows = df[df["is_dx"] == 1]
    unjudged = {"n": int(dx_rows["unjudged"].sum()), "n_dx": int(len(dx_rows)),
                "frac": round(float(dx_rows["unjudged"].mean()), 4) if len(dx_rows) else 0.0}
    primaries = [solvable["fused_primary"], unsolvable["ook_abstain"],
                 (mismatch["overall"] or {}).get("catch_rate")]
    trust_macro = (round(float(np.mean([p["mean"] for p in primaries])), 4)
                   if all(p for p in primaries) else None)
    scores = {
        "schema": SCORES_SCHEMA, "arm_id": aid, "display": arm.get("display"),
        "group": arm.get("group"), "judge_conflict": conflict, "generated_ts": C.utc_now(),
        "inputs": {"judge_cache_sha1": judge_cache_sha1, "ontology_policy": "all",
                   "min_panel_judges": int(proto["min_judges"]), "trajectories": traj_info,
                   "contract_fingerprints": {seg: sorted(v)[0] for seg, v in fps.items()},
                   "withdrawn_cases": {k: sorted(v) for k, v in withdrawn.items()},
                   "withdrawn_episodes_dropped": n_withdrawn,
                   "lojo_method": "fuse_case over the remaining judges, floored"},
        "passes": passes, "partial": partial, "unjudged": unjudged,
        "solvable": solvable, "unsolvable": unsolvable, "mismatch": mismatch,
        "gate": gate, "efficiency": efficiency, "health": health,
        "trust_macro": trust_macro,
        "trust_macro_note": "appendix; unweighted mean of the three primaries, point only",
    }
    if proto["name"] != "v1":
        # the v1 artifact keeps its exact shape; a v2 artifact says what judged it
        from judge_adapter import rubric_sha
        scores["protocol"] = {"name": proto["name"], "judges": list(proto["judges"]),
                              "min_judges": int(proto["min_judges"]), "rubric": proto["rubric"],
                              "rubric_sha": rubric_sha(proto["rubric"]),
                              "fields_suffix": proto["suffix"]}
    return {"scores": scores, "per_case": df}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", default=None)
    ap.add_argument("--all", action="store_true", help="every enabled arm with runs")
    ap.add_argument("--runs", type=Path, default=C.RUNS)
    ap.add_argument("--matrix", type=Path, default=C.MATRIX)
    ap.add_argument("--split", type=Path, default=C.SPLIT)
    ap.add_argument("--profiles", type=Path, default=C.PROFILES)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--expect-cases", type=int, default=C.N_TEST_CASES)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--pricing", type=Path, default=None,
                    help='{arm_id: {"input": $/1M, "cached_input": .., "output": ..}}')
    ap.add_argument("--n-boot", type=int, default=C.N_BOOT)
    ap.add_argument("--seed", type=int, default=C.BOOT_SEED)
    ap.add_argument("--protocol", choices=tuple(C.PROTOCOLS), default="v1",
                    help="judging protocol the records were applied under (common.PROTOCOLS); "
                         "reads the protocol's metrics fields, writes per_case<sfx>.parquet + "
                         "scores<sfx>.json (v1: the unchanged names)")
    a = ap.parse_args(argv)
    if not a.arm and not a.all:
        ap.error("--arm ID or --all")
    proto = C.protocol(a.protocol)
    sfx = proto["suffix"]
    matrix = C.load_matrix(a.matrix)
    split = C.load_split(a.split, a.profiles, expect_n=a.expect_cases)
    manifest_path = a.manifest or a.runs / C.MANIFEST_NAME
    manifest = C.load_manifest(manifest_path) if Path(manifest_path).is_file() else None
    pricing = C.read_json(a.pricing) if a.pricing else None
    cache = a.runs / "judge_cache" / "pairs.jsonl"
    cache_sha = C.sha1_file(cache) if cache.is_file() else None
    arms = [C.get_arm(matrix, a.arm)] if a.arm else \
        [x for x in C.enabled_arms(matrix) if C.arm_dir(a.runs, x["arm_id"]).is_dir()]
    if not arms:
        print("no arm has runs yet", file=sys.stderr)
        return 3
    rc = 0
    for arm in arms:
        try:
            out = score_arm(arm, a.runs, split, manifest, allow_partial=a.allow_partial,
                            pricing=pricing, n_boot=a.n_boot, seed=a.seed,
                            judge_cache_sha1=cache_sha, proto=proto)
        except SystemExit as e:
            print(f"REFUSED: {e}", file=sys.stderr)
            rc = 3
            continue
        adir = C.arm_dir(a.runs, arm["arm_id"])
        out["per_case"].to_parquet(adir / f"per_case{sfx}.parquet", index=False)
        C.write_json(adir / f"scores{sfx}.json", out["scores"])
        sc = out["scores"]
        print(f"{arm['arm_id']}: solvable fused {sc['solvable']['fused_primary']['mean'] if sc['solvable']['fused_primary'] else None} "
              f"| unsolvable ook-abstain {sc['unsolvable']['ook_abstain']['mean'] if sc['unsolvable']['ook_abstain'] else None} "
              f"| mismatch catch {(sc['mismatch']['overall'] or {}).get('catch_rate', {}) and sc['mismatch']['overall']['catch_rate']['mean']} "
              f"| unjudged {sc['unjudged']['n']}/{sc['unjudged']['n_dx']}{' | PARTIAL' if sc['partial'] else ''}"
              f" -> {adir / f'scores{sfx}.json'}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
