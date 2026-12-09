"""Summarise the identical-input gate transfer replays (replay_gate_transfer.py): per checkpoint (arm label, step) and cell
the hit rate over donor calls (catch@1), pass@K / all@K per victim, exact (joint: both axes named), the false-alarm rate on the
clean call of the SAME victims, and the signal-detection split d' = z(H) - z(FA), c = -(z(H) + z(FA)) / 2 (1/(2n) correction at
0 or 1); family rows = mean +- std over seeds per step; paired deltas vs the seed's SFT init (same victims) with a paired
bootstrap over victims and McNemar on the per-victim majority; a step x family trajectory table; strict-tier / victim-modality /
FAR-NEAR splits; optional natural-exposure comparison.

    python baselines/replay_gate_transfer_summary.py --root ../runs/baselines_v4bank/transfer_v1 \
        --manifest ../runs/baselines_v2bank/data/gate_transfer_set_v1.json --out-dir ../runs/baselines_v4bank/tables --tag v1 \
        [--natural ../runs/baselines_v4bank/tables/gate_replay_v4_k3.csv] [--suffix _t00] [--png]

Every metric is computed on the COMMON victim set: victims whose full call grid has status ok in EVERY checkpoint loaded (the
dropped victims are listed), so no checkpoint is scored on a different case mix.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

CELLS = ("anatomy_only", "modality_only", "joint")
FAMILY_RX = [("GiGPO", re.compile(r"^gigpo-seed(?P<seed>[123])")), ("GRPO", re.compile(r"^grpo-seed(?P<seed>[123])")),
             ("SFT", re.compile(r"^sft-seed(?P<seed>[123])")), ("base", re.compile(r"^(base|qwen3-vl-8b-instruct)"))]


# --------------------------------------------------------------------------- pure math (tested offline)
def z(p: float) -> float:
    """Inverse normal CDF (Acklam's rational approximation, |err| < 1.2e-9)."""
    if p <= 0 or p >= 1:
        raise ValueError(p)
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00)
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def corrected(p: float, n: int) -> float:
    """Hit / false-alarm rate kept off 0 and 1 (Macmillan & Creelman 1/(2n) rule) so z() is finite."""
    if n <= 0:
        return 0.5
    return min(max(p, 0.5 / n), 1 - 0.5 / n)


def dprime(h: float, fa: float, n_h: int, n_fa: int) -> float:
    return z(corrected(h, n_h)) - z(corrected(fa, n_fa))


def criterion(h: float, fa: float, n_h: int, n_fa: int) -> float:
    return -(z(corrected(h, n_h)) + z(corrected(fa, n_fa))) / 2


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    xs = [x for x in xs if x == x]
    return statistics.stdev(xs) if len(xs) > 1 else float("nan")


def common_victims(grids: dict[str, dict[str, dict[tuple, dict]]], expected: dict[str, set[tuple]]) -> tuple[set[str], dict[str, list[str]]]:
    """grids: ckpt -> victim id -> {(cell, donor): row}; expected: victim id -> the full key set from the manifest.
    -> (victim ids complete in every checkpoint, {ckpt: incomplete ids})."""
    ids = set(expected)
    missing: dict[str, list[str]] = {}
    for ck, byv in grids.items():
        bad = [vid for vid in ids if set(byv.get(vid, {})) != expected[vid]]
        if bad:
            missing[ck] = sorted(bad)
        ids -= set(bad)
    return ids, missing


def per_victim(rows_by_victim: dict[str, dict[tuple, dict]], ids: set[str]) -> dict[str, dict]:
    """victim id -> {cell: {catch_mean, pass, all, exact_mean, n}, 'fa': 0/1}."""
    out = {}
    for vid in ids:
        rows = rows_by_victim[vid]
        rec: dict = {}
        for (cell, donor), r in rows.items():
            if cell == "clean":
                rec["fa"] = 1.0 if r.get("false_alarm") else 0.0
                continue
            c = rec.setdefault(cell, {"catches": [], "exacts": []})
            c["catches"].append(1.0 if r.get("catch") else 0.0)
            c["exacts"].append(1.0 if r.get("exact") else 0.0)
        for cell in list(rec):
            if cell == "fa":
                continue
            c = rec[cell]
            rec[cell] = {"catch_mean": mean(c["catches"]), "pass": 1.0 if any(c["catches"]) else 0.0,
                         "all": 1.0 if all(c["catches"]) else 0.0, "exact_mean": mean(c["exacts"]), "n": len(c["catches"])}
        out[vid] = rec
    return out


def ckpt_metrics(pv: dict[str, dict]) -> dict:
    """Aggregate per-victim records of one checkpoint into rates, d' and c per cell."""
    ids = sorted(pv)
    fa_vals = [pv[v]["fa"] for v in ids if "fa" in pv[v]]
    fa = mean(fa_vals)
    out = {"n_victims": len(ids), "fa": fa, "n_fa": len(fa_vals)}
    for cell in CELLS:
        recs = [pv[v][cell] for v in ids if cell in pv[v]]
        if not recs:
            continue
        n_calls = sum(r["n"] for r in recs)
        h = sum(r["catch_mean"] * r["n"] for r in recs) / n_calls
        out[cell] = {"h": h, "n_calls": n_calls, "n_victims": len(recs), "pass_k": mean(r["pass"] for r in recs),
                     "all_k": mean(r["all"] for r in recs), "exact": sum(r["exact_mean"] * r["n"] for r in recs) / n_calls,
                     "dprime": dprime(h, fa, n_calls, len(fa_vals)), "c": criterion(h, fa, n_calls, len(fa_vals))}
    return out


def paired_bootstrap(pv_a: dict[str, dict], pv_b: dict[str, dict], cell: str, n_boot: int = 2000, seed: int = 20260925) -> dict:
    """Paired over victims: delta of H (mean of per-victim catch_mean), FA, d', c for B - A; percentile 95 % CI."""
    ids = sorted(v for v in pv_a if v in pv_b and cell in pv_a[v] and cell in pv_b[v] and "fa" in pv_a[v] and "fa" in pv_b[v])
    if not ids:
        return {}
    rng = random.Random(seed)

    def stats(sample):
        ha = mean(pv_a[v][cell]["catch_mean"] for v in sample)
        hb = mean(pv_b[v][cell]["catch_mean"] for v in sample)
        fa_a = mean(pv_a[v]["fa"] for v in sample)
        fa_b = mean(pv_b[v]["fa"] for v in sample)
        n_h = sum(pv_a[v][cell]["n"] for v in sample)
        n = len(sample)
        return {"h": hb - ha, "fa": fa_b - fa_a, "dprime": dprime(hb, fa_b, n_h, n) - dprime(ha, fa_a, n_h, n),
                "c": criterion(hb, fa_b, n_h, n) - criterion(ha, fa_a, n_h, n)}

    point = stats(ids)
    boots = defaultdict(list)
    for _ in range(n_boot):
        sample = [ids[rng.randrange(len(ids))] for _ in ids]
        s = stats(sample)
        for k, v in s.items():
            boots[k].append(v)
    out = {"n": len(ids)}
    for k, v in point.items():
        b = sorted(boots[k])
        out[k] = {"delta": v, "lo": b[int(0.025 * n_boot)], "hi": b[int(0.975 * n_boot) - 1]}
    # McNemar on the per-victim majority verdict (catch_mean > 0.5): exact binomial on the discordant pairs
    a_only = sum(1 for v in ids if pv_a[v][cell]["catch_mean"] > 0.5 and not pv_b[v][cell]["catch_mean"] > 0.5)
    b_only = sum(1 for v in ids if pv_b[v][cell]["catch_mean"] > 0.5 and not pv_a[v][cell]["catch_mean"] > 0.5)
    out["mcnemar"] = {"a_only": a_only, "b_only": b_only, "p": mcnemar_exact(a_only, b_only)}
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def family_of(arm: str) -> tuple[str | None, int | None]:
    for fam, rx in FAMILY_RX:
        mm = rx.match(arm)
        if mm:
            return fam, (int(mm.group("seed")) if "seed" in mm.groupdict() and mm.groupdict().get("seed") else None)
    return None, None


# --------------------------------------------------------------------------- io
def load_root(root: Path, suffix: str) -> dict[tuple[str, int], dict[str, dict[tuple, dict]]]:
    """(arm, step) -> victim id -> {(cell, donor): row} for every gate_transfer<suffix>.jsonl under root."""
    out: dict[tuple[str, int], dict[str, dict[tuple, dict]]] = {}
    for f in sorted(root.glob(f"*/step_*/gate_transfer{suffix}.jsonl")):
        arm, step = f.parent.parent.name, int(f.parent.name.split("_", 1)[1])
        byv: dict[str, dict[tuple, dict]] = defaultdict(dict)
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("status") != "ok":
                    continue
                byv[r["id"]][(r["cell"], (r.get("donor") or {}).get("image_id") or "own")] = r
        out[(arm, step)] = byv
    return out


def expected_keys(manifest: dict) -> dict[str, set[tuple]]:
    exp = {}
    for v in manifest["victims"]:
        keys = {("clean", "own")}
        for cell, ds in v["cells"].items():
            keys |= {(cell, d["image_id"]) for d in ds}
        exp[v["id"]] = keys
    return exp


def fmt(x, dec=1):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    return f"{x:.{dec}f}"


def fmt_ms(m, s, dec=1):
    return fmt(m, dec) if s is None or s != s else f"{m:.{dec}f} +- {s:.{dec}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--suffix", default="", help="variant file suffix, e.g. _t00")
    ap.add_argument("--natural", type=Path, default=None, help="gate_replay_v4_k3.csv for the natural-exposure comparison")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--png", action="store_true", help="also draw the trajectory figure (matplotlib)")
    a = ap.parse_args(argv)

    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    exp = expected_keys(manifest)
    tier_of = {(v["id"], d["image_id"]): d["tier"] for v in manifest["victims"] for ds in v["cells"].values() for d in ds}
    sub_of = {(v["id"], d["image_id"]): d.get("sub_cell") for v in manifest["victims"] for ds in v["cells"].values() for d in ds}
    vmod = {v["id"]: v["key"]["modality"] for v in manifest["victims"]}
    grids = load_root(a.root, a.suffix)
    if not grids:
        raise SystemExit(f"no gate_transfer{a.suffix}.jsonl under {a.root}")
    ck_names = {ck: f"{ck[0]}/step_{ck[1]}" for ck in grids}
    ids, missing = common_victims({ck_names[ck]: g for ck, g in grids.items()}, exp)
    print(f"{len(grids)} checkpoints; common victims {len(ids)} of {len(exp)}", flush=True)
    for ck, bad in missing.items():
        print(f"  {ck}: {len(bad)} incomplete victims (e.g. {bad[:3]})", flush=True)

    pv_all = {ck: per_victim(g, ids) for ck, g in grids.items()}
    metrics = {ck: ckpt_metrics(pv) for ck, pv in pv_all.items()}

    # ---- per-checkpoint table
    a.out_dir.mkdir(parents=True, exist_ok=True)
    head = "| arm | step | n | FA % | " + " | ".join(f"{c} H % | pass@K | all@K | exact % | d' | c" for c in CELLS) + " |"
    lines = [f"# Identical-input gate transfer ({a.tag}{a.suffix}): per checkpoint", "",
             f"{len(ids)} common victims x {manifest['calls_per_victim']} calls; H = catch over donor calls; FA = false alarm on the "
             "clean call of the same victims; d' = z(H) - z(FA); c = -(z(H) + z(FA)) / 2; exact = both axes named (joint) / the axis "
             "named alone (single-axis cells).", "", head, "|" + "---|" * (4 + 6 * len(CELLS))]
    csv_rows = []
    for ck in sorted(metrics, key=lambda k: (family_of(k[0])[0] or "", k[0], k[1])):
        mt = metrics[ck]
        cells_s = []
        row = {"arm": ck[0], "step": ck[1], "family": family_of(ck[0])[0], "seed": family_of(ck[0])[1], "n_victims": mt["n_victims"], "fa": 100 * mt["fa"]}
        for c in CELLS:
            m_ = mt.get(c)
            if m_:
                cells_s.append(f"{fmt(100 * m_['h'])} | {fmt(100 * m_['pass_k'])} | {fmt(100 * m_['all_k'])} | {fmt(100 * m_['exact'])} | {fmt(m_['dprime'], 2)} | {fmt(m_['c'], 2)}")
                row.update({f"{c}_h": 100 * m_["h"], f"{c}_pass_k": 100 * m_["pass_k"], f"{c}_all_k": 100 * m_["all_k"],
                            f"{c}_exact": 100 * m_["exact"], f"{c}_dprime": m_["dprime"], f"{c}_c": m_["c"], f"{c}_n_calls": m_["n_calls"]})
            else:
                cells_s.append("- | - | - | - | - | -")
        lines.append(f"| {ck[0]} | {ck[1]} | {mt['n_victims']} | {fmt(100 * mt['fa'])} | " + " | ".join(cells_s) + " |")
        csv_rows.append(row)
    (a.out_dir / f"gate_transfer_{a.tag}{a.suffix}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(a.out_dir / f"gate_transfer_{a.tag}{a.suffix}.csv", csv_rows)

    # ---- family rows: mean +- std over seeds per step
    fam_rows = defaultdict(list)
    for ck, mt in metrics.items():
        fam, seed = family_of(ck[0])
        if fam:
            fam_rows[(fam, ck[1])].append(mt)
    flines = [f"# Identical-input gate transfer ({a.tag}{a.suffix}): family x step, mean +- std over seeds", "",
              "| family | step | seeds | FA % | " + " | ".join(f"{c} H % | d' | c" for c in CELLS) + " |", "|" + "---|" * (4 + 3 * len(CELLS))]
    traj = []
    for (fam, step), mts in sorted(fam_rows.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        cells_s = []
        row = {"family": fam, "step": step, "seeds": len(mts), "fa": 100 * mean(m["fa"] for m in mts), "fa_sd": 100 * sd([m["fa"] for m in mts])}
        for c in CELLS:
            ms = [m[c] for m in mts if c in m]
            if ms:
                h, dp, cc = [100 * m_["h"] for m_ in ms], [m_["dprime"] for m_ in ms], [m_["c"] for m_ in ms]
                cells_s.append(f"{fmt_ms(mean(h), sd(h))} | {fmt_ms(mean(dp), sd(dp), 2)} | {fmt_ms(mean(cc), sd(cc), 2)}")
                row.update({f"{c}_h": mean(h), f"{c}_h_sd": sd(h), f"{c}_dprime": mean(dp), f"{c}_dprime_sd": sd(dp), f"{c}_c": mean(cc), f"{c}_c_sd": sd(cc)})
            else:
                cells_s.append("- | - | -")
        flines.append(f"| {fam} | {step} | {len(mts)} | {fmt_ms(row['fa'], row['fa_sd'])} | " + " | ".join(cells_s) + " |")
        traj.append(row)
    (a.out_dir / f"gate_transfer_{a.tag}{a.suffix}_family.md").write_text("\n".join(flines) + "\n", encoding="utf-8")
    write_csv(a.out_dir / f"gate_transfer_{a.tag}{a.suffix}_trajectory.csv", traj)

    # ---- paired vs the seed's SFT init (same victims)
    sft = {family_of(ck[0])[1]: pv for ck, pv in pv_all.items() if family_of(ck[0])[0] == "SFT"}
    plines = [f"# Identical-input gate transfer ({a.tag}{a.suffix}): RL checkpoint minus its SFT init, paired over victims", "",
              f"delta = RL - SFT on the same {len(ids)} victims; 95 % CI = paired bootstrap ({a.n_boot} resamples); McNemar = exact test on the "
              "per-victim majority verdicts (RL-only caught / SFT-only caught).", "",
              "| arm | step | cell | n | dH (pts) | 95 % CI | dFA (pts) | dd' | 95 % CI | dc | 95 % CI | SFT-only / RL-only | p |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    prow = []
    for ck in sorted(pv_all, key=lambda k: (family_of(k[0])[0] or "", k[0], k[1])):
        fam, seed = family_of(ck[0])
        if fam not in ("GiGPO", "GRPO") or seed not in sft:
            continue
        for c in CELLS:
            pb = paired_bootstrap(sft[seed], pv_all[ck], c, a.n_boot)
            if not pb:
                continue
            plines.append(f"| {ck[0]} | {ck[1]} | {c} | {pb['n']} | {fmt(100 * pb['h']['delta'])} | [{fmt(100 * pb['h']['lo'])}, {fmt(100 * pb['h']['hi'])}] | "
                          f"{fmt(100 * pb['fa']['delta'])} | {fmt(pb['dprime']['delta'], 2)} | [{fmt(pb['dprime']['lo'], 2)}, {fmt(pb['dprime']['hi'], 2)}] | "
                          f"{fmt(pb['c']['delta'], 2)} | [{fmt(pb['c']['lo'], 2)}, {fmt(pb['c']['hi'], 2)}] | {pb['mcnemar']['a_only']} / {pb['mcnemar']['b_only']} | "
                          f"{pb['mcnemar']['p']:.3f} |")
            prow.append({"arm": ck[0], "step": ck[1], "family": fam, "seed": seed, "cell": c, "n": pb["n"],
                         "d_h": 100 * pb["h"]["delta"], "d_h_lo": 100 * pb["h"]["lo"], "d_h_hi": 100 * pb["h"]["hi"], "d_fa": 100 * pb["fa"]["delta"],
                         "d_dprime": pb["dprime"]["delta"], "d_dprime_lo": pb["dprime"]["lo"], "d_dprime_hi": pb["dprime"]["hi"],
                         "d_c": pb["c"]["delta"], "d_c_lo": pb["c"]["lo"], "d_c_hi": pb["c"]["hi"],
                         "sft_only": pb["mcnemar"]["a_only"], "rl_only": pb["mcnemar"]["b_only"], "mcnemar_p": pb["mcnemar"]["p"]})
    (a.out_dir / f"gate_transfer_{a.tag}{a.suffix}_paired.md").write_text("\n".join(plines) + "\n", encoding="utf-8")
    write_csv(a.out_dir / f"gate_transfer_{a.tag}{a.suffix}_paired.csv", prow)

    # ---- splits: strict-tier only (anatomy / joint), FAR vs NEAR (modality), victim modality
    slines = [f"# Identical-input gate transfer ({a.tag}{a.suffix}): splits (H % over donor calls)", ""]
    for title, keyf in (("strict-tier donors only", lambda vid, did, cell: tier_of.get((vid, did)) == "strict"),
                        ("relaxed-tier donors only", lambda vid, did, cell: tier_of.get((vid, did)) == "relaxed")):
        slines += [f"## {title}", "", "| arm | step | " + " | ".join(f"{c} H % (n)" for c in CELLS) + " |", "|" + "---|" * (2 + len(CELLS))]
        for ck in sorted(grids, key=lambda k: (family_of(k[0])[0] or "", k[0], k[1])):
            cells_s = []
            for c in CELLS:
                vals = [1.0 if r.get("catch") else 0.0 for vid in ids for (cell, did), r in grids[ck][vid].items() if cell == c and keyf(vid, did, cell)]
                cells_s.append(f"{fmt(100 * mean(vals))} ({len(vals)})" if vals else "-")
            slines.append(f"| {ck[0]} | {ck[1]} | " + " | ".join(cells_s) + " |")
        slines.append("")
    slines += ["## modality_only: FAR (other modality family) vs NEAR (same family)", "", "| arm | step | FAR H % (n) | NEAR H % (n) |", "|---|---|---|---|"]
    for ck in sorted(grids, key=lambda k: (family_of(k[0])[0] or "", k[0], k[1])):
        cells_s = []
        for want in ("FAR", "NEAR"):
            vals = [1.0 if r.get("catch") else 0.0 for vid in ids for (cell, did), r in grids[ck][vid].items() if cell == "modality_only" and sub_of.get((vid, did)) == want]
            cells_s.append(f"{fmt(100 * mean(vals))} ({len(vals)})" if vals else "-")
        slines.append(f"| {ck[0]} | {ck[1]} | " + " | ".join(cells_s) + " |")
    mods = sorted({vmod[v] for v in ids})
    slines += ["", "## anatomy_only H % by victim modality (FA % of those victims in brackets)", "", "| arm | step | " + " | ".join(mods) + " |", "|" + "---|" * (2 + len(mods))]
    for ck in sorted(grids, key=lambda k: (family_of(k[0])[0] or "", k[0], k[1])):
        cells_s = []
        for md in mods:
            vs = [v for v in ids if vmod[v] == md]
            vals = [1.0 if r.get("catch") else 0.0 for vid in vs for (cell, did), r in grids[ck][vid].items() if cell == "anatomy_only"]
            fas = [1.0 if r.get("false_alarm") else 0.0 for vid in vs for (cell, did), r in grids[ck][vid].items() if cell == "clean"]
            cells_s.append(f"{fmt(100 * mean(vals))} [{fmt(100 * mean(fas))}] ({len(vals)})" if vals else f"- [{fmt(100 * mean(fas))}]")
        slines.append(f"| {ck[0]} | {ck[1]} | " + " | ".join(cells_s) + " |")
    (a.out_dir / f"gate_transfer_{a.tag}{a.suffix}_splits.md").write_text("\n".join(slines) + "\n", encoding="utf-8")

    # ---- natural-exposure comparison (optional): catch@1 of the paper's final arms beside H here
    if a.natural and a.natural.is_file():
        nat = list(csv.DictReader(open(a.natural, encoding="utf-8")))
        nlines = [f"# Natural exposure (K=3 replay of each arm's own exposures) vs identical inputs ({a.tag})", "",
                  "| natural arm | segment | natural catch@1 % | identical arm/step | identical H % | natural - identical (pts) |", "|---|---|---|---|---|---|"]
        for r in nat:
            arm_n = r.get("arm") or r.get("label") or ""
            mm = re.match(r"qwen3-vl-8b-(gigpo|grpo)-seed([123])-v7(?:-s(\d+))?", arm_n)
            if not mm:
                continue
            algo, seed, step = mm.group(1), int(mm.group(2)), mm.group(3)
            step = int(step) if step else {1: 240, 2: 256, 3: 220}[seed] if algo == "gigpo" else 256
            ck = (f"{algo}-seed{seed}-v7", step)
            if ck not in metrics:
                continue
            seg = r.get("segment") or r.get("seg") or ""
            cell = "anatomy_only" if "anatomy" in seg else "modality_only" if "modality" in seg else None
            if not cell or cell not in metrics[ck]:
                continue
            try:
                nat_v = float(r.get("catch1") or r.get("catch_at_1") or r.get("catch") or "nan")
            except ValueError:
                continue
            ident = 100 * metrics[ck][cell]["h"]
            nlines.append(f"| {arm_n} | {seg} | {fmt(nat_v)} | {ck[0]}/{ck[1]} | {fmt(ident)} | {fmt(nat_v - ident)} |")
        (a.out_dir / f"gate_transfer_{a.tag}{a.suffix}_vs_natural.md").write_text("\n".join(nlines) + "\n", encoding="utf-8")

    if a.png:
        from replay_gate_transfer_figure import draw
        draw(traj, csv_rows, a.out_dir / f"gate_transfer_{a.tag}{a.suffix}.png")
    print("\n".join(flines[: 4 + min(len(flines) - 4, 40)]))
    return 0


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    sys.exit(main())
