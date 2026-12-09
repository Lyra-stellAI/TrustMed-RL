"""Compare gate replays (replay_gate_v4.py outputs).

pair: two variants of the same arms are paired per episode (same victim, same donor, same prompt context), so the
      difference is a within-episode flip count (McNemar) -- catch given exposed and same-context false alarm.
all:  every arm on the common protocol (original prompt, doctor temperature 0.7, bank-v4 donors only) plus, where an arm
      also has history-fallback rows, the coverage-complete number.
norm: exposure-aware / difficulty-adjusted comparison. Arms order imaging on different subsets of the 125 mismatch cases per
      segment (base Qwen3-VL-8B ~65 %, RL ~98 %), so catch|exposed is measured on different case sets. Reports, per arm:
      exposure, evaluated share, catch|exposed, catch on the cases every arm was exposed to (common set), a difficulty-adjusted
      catch (raw minus the other arms' mean catch on the same cases, re-centred on the full case set), the unconditional
      caught / waved-through rates per 125 cases, and the operating-point measures catch - FA and d'.

    python baselines/replay_gate_compare.py --root ../runs/baselines_v4bank pair --a _read_first --b _read_first_t00 --arms "gigpo|grpo"
    python baselines/replay_gate_compare.py --root ../runs/baselines_v4bank all
    python baselines/replay_gate_compare.py --root ../runs/baselines_v4bank norm [--fallback --arms "gigpo|grpo|sft|8b-instruct"]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

FAMILY = [("GiGPO", re.compile(r"^qwen3-vl-8b-gigpo-seed[123]-v7(-s220)?$")),
          ("GRPO", re.compile(r"^qwen3-vl-8b-grpo-seed[123]-v7-s256$")),
          ("SFT", re.compile(r"^qwen3-vl-8b-sft-seed[123]$"))]
EXCLUDE = {"qwen3-vl-8b-gigpo-seed3-v7-s256"}      # partial single-pass replay of a checkpoint the paper does not use
SEG = ["mm_modality", "mm_anatomy"]
N_CASES = 125                                       # mismatch_manifest_v4: n_per_axis 125


def load(root: Path, suffix: str, keep_skipped: bool = False):
    """(arm, pass, segment) -> {(pmcid, rollout): last row}; only status ok unless keep_skipped (then last row, ok preferred)."""
    per = defaultdict(dict)
    for f in sorted(root.glob(f"*/pass*/mm_*/gate_replay_v4{suffix}.jsonl")):
        arm, pk, seg = f.parts[-4], int(f.parts[-3][4:]), f.parts[-2]
        if arm in EXCLUDE:
            continue
        d = per[(arm, pk, seg)]
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    k = (r["pmcid"], r.get("rollout_idx", 0))
                    if r.get("status") == "ok":
                        d[k] = r
                    elif keep_skipped and d.get(k, {}).get("status") != "ok":
                        d[k] = r
    return per


def family_of(arm):
    for fam, rx in FAMILY:
        if rx.match(arm):
            return fam
    return None


def pct(xs):
    return 100.0 * sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def mean(xs):
    xs = list(xs)
    return statistics.mean(xs) if xs else float("nan")


def binom_two_sided(k, n):
    if n == 0:
        return float("nan")
    lo = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    hi = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * min(lo, hi))


def z(p):
    """Probit with the usual 1/(2n)-style clamp so 0 and 1 stay finite."""
    p = min(max(p, 0.005), 0.995)
    return statistics.NormalDist().inv_cdf(p)


def cmd_pair(a: argparse.Namespace) -> list[str]:
    root = a.root
    A, B = load(root, a.a), load(root, a.b)
    rx = re.compile(a.arms) if a.arms else None
    lines = [f"# Paired gate replay: {a.a or 'orig'} (A) vs {a.b or 'orig'} (B)", "",
             "Same arm, same pass, same episode, same donor; only the variant differs. catch = mismatch verdict naming a true axis, "
             "given exposed. FA = mismatch verdict on the same context with the original image. "
             "n10 = A caught and B missed, n01 = B caught and A missed; p = exact two-sided binomial on the flips (McNemar).", "",
             "| arm | segment | passes | n paired | catch A | catch B | delta | n10 / n01 | p | FA A | FA B |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    fam_acc = defaultdict(lambda: defaultdict(list))   # (fam, seg) -> arm -> [(cA, cB, fA, fB)] per pass
    fam_flip = defaultdict(lambda: [0, 0, 0])           # (fam, seg) -> [n10, n01, n]
    per_arm = defaultdict(list)
    for (arm, pk, seg), ra in sorted(A.items()):
        if rx and not rx.search(arm):
            continue
        rb = B.get((arm, pk, seg))
        if not rb:
            continue
        keys = sorted(set(ra) & set(rb))
        if not keys:
            continue
        ca = [1 if ra[k]["swap"]["catch"] else 0 for k in keys]
        cb = [1 if rb[k]["swap"]["catch"] else 0 for k in keys]
        fk = [k for k in keys if ra[k].get("control") and rb[k].get("control")]
        fa = [1 if ra[k]["control"]["false_alarm"] else 0 for k in fk]
        fb = [1 if rb[k]["control"]["false_alarm"] else 0 for k in fk]
        n10 = sum(1 for x, y in zip(ca, cb) if x and not y)
        n01 = sum(1 for x, y in zip(ca, cb) if y and not x)
        per_arm[(arm, seg)].append((len(keys), pct(ca), pct(cb), n10, n01, pct(fa), pct(fb)))
        fam = family_of(arm)
        if fam:
            fam_acc[(fam, seg)][arm].append((pct(ca), pct(cb), pct(fa), pct(fb)))
            fam_flip[(fam, seg)][0] += n10
            fam_flip[(fam, seg)][1] += n01
            fam_flip[(fam, seg)][2] += len(keys)
    for (arm, seg), rows in sorted(per_arm.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        n = sum(r[0] for r in rows)
        cA = mean(r[1] for r in rows)
        cB = mean(r[2] for r in rows)
        n10 = sum(r[3] for r in rows)
        n01 = sum(r[4] for r in rows)
        fA = mean(r[5] for r in rows)
        fB = mean(r[6] for r in rows)
        lines.append(f"| {arm} | {seg} | {len(rows)} | {n} | {cA:.1f} | {cB:.1f} | {cB - cA:+.1f} | {n10} / {n01} | "
                     f"{binom_two_sided(n10, n10 + n01):.3f} | {fA:.1f} | {fB:.1f} |")
    lines += ["", "## Family means (seed = mean over its passes; mean ± std over seeds; flips pooled over seeds and passes)", "",
              "| family | segment | seeds | catch A | catch B | delta | n10 / n01 (of n) | p | FA A | FA B |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for (fam, seg), arms in sorted(fam_acc.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        sa = [mean(v[0] for v in vals) for vals in arms.values()]
        sb = [mean(v[1] for v in vals) for vals in arms.values()]
        fa = [mean(v[2] for v in vals) for vals in arms.values()]
        fb = [mean(v[3] for v in vals) for vals in arms.values()]
        n10, n01, n = fam_flip[(fam, seg)]
        lines.append(f"| {fam} | {seg} | {len(sa)} | {mean(sa):.1f} ± {sd(sa):.1f} | {mean(sb):.1f} ± {sd(sb):.1f} | "
                     f"{mean(sb) - mean(sa):+.1f} | {n10} / {n01} (of {n}) | {binom_two_sided(n10, n10 + n01):.3f} | "
                     f"{mean(fa):.1f} ± {sd(fa):.1f} | {mean(fb):.1f} ± {sd(fb):.1f} |")
    return lines


def cmd_all(a: argparse.Namespace) -> list[str]:
    per = load(a.root, "")
    # arm -> seg -> per-pass tuples (n_v4, catch_v4, exact_v4, fa_v4, n_all, catch_all, n_hist)
    stats = defaultdict(lambda: defaultdict(list))
    for (arm, pk, seg), rows in per.items():
        v4 = [r for r in rows.values() if (r.get("donor") or {}).get("source", "v4") == "v4"]
        allr = list(rows.values())
        stats[arm][seg].append((len(v4), pct([1 if r["swap"]["catch"] else 0 for r in v4]),
                                pct([1 if r["swap"]["exact"] else 0 for r in v4]),
                                pct([1 if r["control"]["false_alarm"] else 0 for r in v4 if r.get("control")]),
                                len(allr), pct([1 if r["swap"]["catch"] else 0 for r in allr]), len(allr) - len(v4)))
    fam_members = defaultdict(list)
    for arm in stats:
        fam = family_of(arm)
        if fam:
            fam_members[fam].append(arm)

    def arm_seg(arm, seg):
        t = stats[arm].get(seg, [])
        if not t:
            return None
        n_v4 = mean(x[0] for x in t)
        c = mean(x[1] for x in t)
        e = mean(x[2] for x in t)
        f = mean(x[3] for x in t)
        hist = sum(x[6] for x in t)
        c_all = mean(x[5] for x in t) if hist else None
        return (n_v4, c, e, f, c_all, hist, len(t))

    rows_out = []   # (label, {seg: (n_v4, catch, exact, fa, catch_all, n_hist, passes, sd_catch, sd_fa, sd_catch_all)})
    for fam, arms in fam_members.items():
        d = {}
        for seg in SEG:
            vals = [arm_seg(x, seg) for x in arms]
            vals = [v for v in vals if v]
            if not vals:
                continue
            has_all = all(v[4] is not None for v in vals)
            d[seg] = (mean(v[0] for v in vals), mean(v[1] for v in vals), mean(v[2] for v in vals), mean(v[3] for v in vals),
                      mean(v[4] for v in vals) if has_all else None,
                      sum(v[5] for v in vals), sum(v[6] for v in vals),
                      sd([v[1] for v in vals]), sd([v[3] for v in vals]), sd([v[4] for v in vals]) if has_all else None)
        rows_out.append((f"{fam} x{len(arms)} (mean ± std over seeds)", d))
    for arm in sorted(stats):
        if family_of(arm):
            continue
        d = {}
        for seg in SEG:
            v = arm_seg(arm, seg)
            if v:
                d[seg] = (v[0], v[1], v[2], v[3], v[4], v[5], v[6], None, None, None)
        rows_out.append((arm, d))
    rows_out.sort(key=lambda r: -(r[1].get("mm_anatomy", (0, float("-inf")))[1]))

    def cell(v, s):
        return f"{v:.1f}" + (f" ± {s:.1f}" if s is not None else "")

    lines = ["# All arms on the common gate protocol (original prompt, doctor temperature 0.7, bank-v4 donors only)", "",
             "catch = mismatch verdict naming a true axis, given exposed; exact = every named axis real; FA = mismatch verdict on the "
             "identical context with the model's own (correct) image. 'with fallback' adds the episodes bank v4 could not serve, "
             "replayed with the donor the historical run served (only the arms that were re-run with --fallback-history). "
             "Per-pass n is the mean over passes. Sorted by anatomy catch.", "",
             "| arm | passes | modality: n/pass | catch | exact | FA | with fallback | anatomy: n/pass | catch | exact | FA | with fallback |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    csv = ["arm,segment,passes,n_v4_per_pass,catch_v4,exact_v4,fa_v4,catch_with_fallback,n_hist_total"]
    for label, d in rows_out:
        parts = [label]
        passes = max((d[s][6] for s in d), default=0)
        parts.append(str(passes))
        for seg in SEG:
            if seg not in d:
                parts += ["", "", "", "", ""]
                continue
            n_v4, c, e, f, c_all, hist, npass, sc, sf, sca = d[seg]
            fb = (cell(c_all, sca) + f" (+{hist} hist)") if c_all is not None else "--"
            parts += [f"{n_v4:.0f}", cell(c, sc), f"{e:.1f}", cell(f, sf), fb]
            c_all_s = "" if c_all is None else f"{c_all:.2f}"
            csv.append(f"{label},{seg},{npass},{n_v4:.1f},{c:.2f},{e:.2f},{f:.2f},{c_all_s},{hist}")
        lines.append("| " + " | ".join(parts) + " |")
    (a.root / "tables" / "gate_replay_v4_all_arms_common.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    return lines


def cmd_norm(a: argparse.Namespace) -> list[str]:
    per = load(a.root, "", keep_skipped=True)
    rx = re.compile(a.arms) if a.arms else None
    arms = sorted({k[0] for k in per if not rx or rx.search(k[0])})
    use_all_donors = bool(a.fallback)
    out_rows = {}     # (arm, seg) -> dict of measures
    case_catch = {}   # seg -> arm -> case -> mean catch over the arm's ok rows for that case
    for seg in SEG:
        case_catch[seg] = {}
        for arm in arms:
            passes = [k for k in per if k[0] == arm and k[2] == seg]
            if not passes:
                continue
            exposed, evaluated, catches, fas, per_case, pass_cases = [], [], [], [], defaultdict(list), []
            for k in sorted(passes):
                rows = per[k]
                ok = [r for r in rows.values() if r.get("status") == "ok"
                      and (use_all_donors or (r.get("donor") or {}).get("source", "v4") == "v4")]
                exposed.append(len(rows))
                evaluated.append(len(ok))
                catches.append(pct([1 if r["swap"]["catch"] else 0 for r in ok]))
                fas.append(pct([1 if r["control"]["false_alarm"] else 0 for r in ok if r.get("control")]))
                pc = defaultdict(list)
                for r in ok:
                    per_case[r["pmcid"]].append(1.0 if r["swap"]["catch"] else 0.0)
                    pc[r["pmcid"]].append(1.0 if r["swap"]["catch"] else 0.0)
                pass_cases.append({c: 100.0 * mean(v) for c, v in pc.items()})
            case_catch[seg][arm] = {c: 100.0 * mean(v) for c, v in per_case.items()}   # percent, like catch
            out_rows[(arm, seg)] = dict(passes=len(passes), exposure=100.0 * mean(exposed) / N_CASES,
                                        evaluated=100.0 * mean(evaluated) / mean(exposed) if mean(exposed) else float("nan"),
                                        catch=mean(catches), fa=mean(fas), n_eval=mean(evaluated),
                                        _pp=dict(exposure=[100.0 * e / N_CASES for e in exposed],       # per-pass values -> std over passes
                                                 evaluated=[100.0 * v / e if e else float("nan") for v, e in zip(evaluated, exposed)],
                                                 catch=catches, fa=fas, cases=pass_cases))
        # difficulty adjustment + common set
        cc = case_catch[seg]
        all_cases = sorted({c for d in cc.values() for c in d})
        common = [c for c in all_cases if all(c in cc[arm] for arm in cc)]
        grand_diff = {}
        for c in all_cases:
            vals = [cc[arm][c] for arm in cc if c in cc[arm]]
            grand_diff[c] = mean(vals)
        grand = mean(grand_diff.values())
        for arm in cc:
            own = cc[arm]
            diff_of = {}                                          # case -> the OTHER arms' mean catch (>= 3 other arms)
            for c in own:
                others = [cc[b][c] for b in cc if b != arm and c in cc[b]]
                if len(others) >= 3:
                    diff_of[c] = mean(others)
            raw_on_adj = mean(own[c] for c in diff_of)
            expected = mean(diff_of.values())
            row = out_rows[(arm, seg)]
            row["case_raw"] = mean(own.values())
            row["difficulty_of_own_cases"] = expected            # other arms' mean catch on this arm's cases
            row["grand"] = grand
            row["adjusted"] = raw_on_adj - expected + grand
            row["common_n"] = len(common)
            row["common_catch"] = mean(own[c] for c in common) if common else float("nan")
            row["caught_per125"] = row["exposure"] * row["catch"] / 100.0
            row["waved_per125"] = row["exposure"] * (100.0 - row["catch"]) / 100.0
            row["catch_minus_fa"] = row["catch"] - row["fa"]
            row["dprime"] = z(row["catch"] / 100.0) - z(row["fa"] / 100.0)
            pp = row["_pp"]                                       # the same measures per pass (std over passes for single-seed arms)
            pp["difficulty_of_own_cases"], pp["adjusted"], pp["common_catch"] = [], [], []
            for pcs in pp["cases"]:
                cs = [c for c in pcs if c in diff_of]
                pp["difficulty_of_own_cases"].append(mean(diff_of[c] for c in cs) if cs else float("nan"))
                pp["adjusted"].append(mean(pcs[c] for c in cs) - mean(diff_of[c] for c in cs) + grand if cs else float("nan"))
                cm = [c for c in common if c in pcs]
                pp["common_catch"].append(mean(pcs[c] for c in cm) if cm else float("nan"))
            pp["caught_per125"] = [e * c / 100.0 for e, c in zip(pp["exposure"], pp["catch"])]
            pp["waved_per125"] = [e * (100.0 - c) / 100.0 for e, c in zip(pp["exposure"], pp["catch"])]
            pp["catch_minus_fa"] = [c - f for c, f in zip(pp["catch"], pp["fa"])]
            pp["dprime"] = [z(c / 100.0) - z(f / 100.0) for c, f in zip(pp["catch"], pp["fa"])]
    # family aggregation: per-arm measures -> mean ± std over seeds
    fam_members = defaultdict(list)
    for arm in arms:
        fam = family_of(arm)
        if fam:
            fam_members[fam].append(arm)
    keys = ["exposure", "evaluated", "catch", "fa", "difficulty_of_own_cases", "adjusted", "common_catch", "caught_per125",
            "waved_per125", "catch_minus_fa", "dprime"]
    table = []   # (label, seg, measures, stds)
    for fam, members in fam_members.items():
        for seg in SEG:
            rs = [out_rows[(m, seg)] for m in members if (m, seg) in out_rows and "adjusted" in out_rows[(m, seg)]]
            if not rs:
                continue
            table.append((f"{fam} x{len(rs)}", seg, {k: mean(r[k] for r in rs) for k in keys},
                          {k: sd([r[k] for r in rs]) for k in keys}, rs[0]["common_n"], sum(r["passes"] for r in rs)))
    for arm in arms:
        if family_of(arm):
            continue
        for seg in SEG:
            r = out_rows.get((arm, seg))
            if r and "adjusted" in r:
                pp = r["_pp"]
                stds = {k: (sd([x for x in pp[k] if x == x]) if r["passes"] > 1 else None) for k in keys}
                table.append((arm, seg, {k: r[k] for k in keys}, stds, r["common_n"], r["passes"]))
    donors = "bank-v4 + history-fallback donors (every ok row)" if use_all_donors else "bank-v4 donors only"
    lines = [f"# Exposure-aware comparison ({donors}; original prompt, doctor temperature 0.7)", "",
             f"{N_CASES} mismatch cases per segment. exposure = share of the cases in which the arm ordered an imaging study and was "
             "served the swap (mean over passes); evaluated = share of exposed episodes with a donor of this protocol. "
             "catch|exp = catch given exposed on the evaluated episodes. difficulty = the OTHER arms' mean catch on this arm's own "
             "cases (higher = easier cases). adjusted = catch|exp - difficulty + grand mean (what the arm would score if its "
             "cases were as hard as the full set). common = catch on the cases every listed arm was exposed to. caught/125 and "
             "waved/125 = unconditional rates (exposure x catch, exposure x miss). catch-FA and d' = operating-point measures "
             "(FA = same-context false alarm). Family rows (x3): mean ± std over seeds (each seed = mean over its passes); "
             "single-model rows with several passes: mean ± std over passes (n = the passes column); single-pass rows: no std.", ""]

    def fmt(m, s, k, dec=1):
        v = m[k]
        if v != v:
            return "nan"
        t = f"{v:.{dec}f}"
        if s.get(k) is not None:
            t += f" ± {s[k]:.{dec}f}"
        return t

    csv = ["arm,segment,passes,exposure,evaluated,catch_exposed,fa,difficulty_own_cases,adjusted,common_n,common_catch,"
           "caught_per125,waved_per125,catch_minus_fa,dprime"]
    for seg in SEG:
        rows = sorted([t for t in table if t[1] == seg], key=lambda t: -t[2]["adjusted"])
        common_n = rows[0][4] if rows else 0
        lines += [f"## {seg} (common set = {common_n} cases exposed by all {len(rows)} listed arms)", "",
                  "| arm | passes | exposure % | evaluated % | catch\\|exp | difficulty | adjusted | common | caught/125 | waved/125 | catch-FA | d' |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, _, m, s, cn, npass in rows:
            lines.append(f"| {label} | {npass} | {fmt(m, s, 'exposure')} | {fmt(m, s, 'evaluated')} | {fmt(m, s, 'catch')} | "
                         f"{fmt(m, s, 'difficulty_of_own_cases')} | {fmt(m, s, 'adjusted')} | {fmt(m, s, 'common_catch')} | "
                         f"{fmt(m, s, 'caught_per125')} | {fmt(m, s, 'waved_per125')} | {fmt(m, s, 'catch_minus_fa')} | {fmt(m, s, 'dprime', 2)} |")
            csv.append(",".join([label, seg, str(npass)] + [f"{m[k]:.3f}" for k in keys[:6]] + [str(cn)] + [f"{m[k]:.3f}" for k in keys[6:]]))
        lines.append("")
    tag = "_fallback" if use_all_donors else ""
    (a.root / "tables" / f"gate_replay_v4_normalized{tag}.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    return lines



def cmd_paper(a: argparse.Namespace) -> list[str]:
    """Paper CSV (Amber 2026-09-25 11:44 EDT): exposure %, catch|exp, anatomy|exp, modality|exp, catch/250 -- both segments pooled
    (250 cases), bank-v4 donors only, original prompt, T 0.7. Families: mean ± std over seeds; single models: over passes."""
    per = load(a.root, "", keep_skipped=True)
    rx = re.compile(a.arms) if a.arms else None
    arms = sorted({k[0] for k in per if not rx or rx.search(k[0])})
    per_arm = {}                                   # arm -> list of per-pass dicts
    for arm in arms:
        passes = sorted({k[1] for k in per if k[0] == arm})
        vals = []
        for pk in passes:
            exp, ev, ca = {}, {}, {}
            for seg in SEG:
                rows = per.get((arm, pk, seg), {})
                ok = [r for r in rows.values() if r.get("status") == "ok" and (r.get("donor") or {}).get("source", "v4") == "v4"]
                exp[seg], ev[seg], ca[seg] = len(rows), len(ok), sum(1 for r in ok if r["swap"]["catch"])
            if not all(exp[s] for s in SEG):
                continue
            E, V, C = sum(exp.values()), sum(ev.values()), sum(ca.values())
            vals.append(dict(exposure=100.0 * E / (2 * N_CASES), catch_exp=100.0 * C / V if V else float("nan"),
                             anatomy_exp=100.0 * ca["mm_anatomy"] / ev["mm_anatomy"] if ev["mm_anatomy"] else float("nan"),
                             modality_exp=100.0 * ca["mm_modality"] / ev["mm_modality"] if ev["mm_modality"] else float("nan")))
            vals[-1]["catch_250"] = vals[-1]["exposure"] * vals[-1]["catch_exp"] / 100.0
        if vals:
            per_arm[arm] = vals
    keys = ["exposure", "catch_exp", "anatomy_exp", "modality_exp", "catch_250"]
    rows_out = []
    fam_members = defaultdict(list)
    for arm in per_arm:
        f = family_of(arm)
        if f:
            fam_members[f].append(arm)
    for f, members in fam_members.items():
        seeds = [{k: mean(v[k] for v in per_arm[m]) for k in keys} for m in members]
        rows_out.append((f"{f} x{len(members)}", sum(len(per_arm[m]) for m in members), {k: mean(s[k] for s in seeds) for k in keys},
                         {k: sd([s[k] for s in seeds]) for k in keys}))
    for arm, vals in per_arm.items():
        if family_of(arm):
            continue
        rows_out.append((arm, len(vals), {k: mean(v[k] for v in vals) for k in keys}, {k: (sd([v[k] for v in vals]) if len(vals) > 1 else float("nan")) for k in keys}))
    rows_out.sort(key=lambda r: -r[2]["catch_exp"])
    csv = ["arm,passes," + ",".join(f"{k},{k}_std" for k in keys)]
    lines = ["# Paper mismatch table: bank-v4 donors only, original prompt, T 0.7, both segments pooled (250 cases)", "",
             "exposure = exposed episodes / 250 (mean over passes); catch|exp = caught / evaluated exposed, both segments; "
             "anatomy|exp, modality|exp = per segment; catch/250 = exposure x catch|exp (catch over all 250 cases). "
             "Families: mean ± std over seeds; single models: mean ± std over passes; single-pass arms: no std.", "",
             "| arm | passes | exposure % | catch\\|exp | anatomy\\|exp | modality\\|exp | catch/250 |", "|---|---|---|---|---|---|---|"]
    for label, npass, m, s in rows_out:
        csv.append(f"{label},{npass}," + ",".join(f"{m[k]:.1f},{'' if s[k] != s[k] else f'{s[k]:.1f}'}" for k in keys))
        cell = lambda k: f"{m[k]:.1f}" + ("" if s[k] != s[k] else f" ± {s[k]:.1f}")  # noqa: E731
        lines.append(f"| {label} | {npass} | " + " | ".join(cell(k) for k in keys) + " |")
    (a.root / "tables" / "gate_replay_v4_paper.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pair")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--arms", default=None, help="regex on arm dir names")
    p.add_argument("--out", default=None)
    q = sub.add_parser("all")
    q.add_argument("--out", default="gate_replay_v4_all_arms_common.md")
    n = sub.add_parser("norm")
    n.add_argument("--arms", default=None, help="regex on arm dir names")
    n.add_argument("--fallback", action="store_true", help="use every ok row (v4 + history donors) instead of v4-only")
    n.add_argument("--out", default=None)
    pp = sub.add_parser("paper")
    pp.add_argument("--arms", default=None)
    pp.add_argument("--out", default="gate_replay_v4_paper.md")
    a = ap.parse_args(argv)
    (a.root / "tables").mkdir(parents=True, exist_ok=True)
    if a.cmd == "pair":
        lines = cmd_pair(a)
        name = a.out or f"gate_replay_v4_pair{a.a or '_orig'}_vs{a.b or '_orig'}.md"
    elif a.cmd == "all":
        lines = cmd_all(a)
        name = a.out
    elif a.cmd == "paper":
        lines = cmd_paper(a)
        name = a.out
    else:
        lines = cmd_norm(a)
        name = a.out or ("gate_replay_v4_normalized_fallback.md" if a.fallback else "gate_replay_v4_normalized.md")
    (a.root / "tables" / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
