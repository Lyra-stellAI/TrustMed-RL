"""Aggregate frozen replays, select on development cases and evaluate on held-out cases."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from estimator import PROTOCOL
from replay import sign

MODELS = [f"{arm}-{i}" for arm in ("gigpo", "grpo") for i in (1, 2, 3)]
RATIOS = {
    "non_singleton": ("any_group", "decisions"),
    "cross_rollout": ("cross", "decisions"),
    "clinical_purity": ("purity_sum", "rubric_group"),
    "defining_mismatch": ("mismatch_sum", "rubric_group"),
    "nonzero": ("nz", "decisions"),
    "material": ("material", "decisions"),
    "within_trajectory_only_signal": ("same_roll_only_material", "decisions"),
    "reference_support": ("supported", "decisions"),
    "reference_valid": ("valid", "decisions"),
    "sign_agreement": ("aligned", "valid"),
    "opposite": ("opposed", "valid"),
    "silent": ("actual_zero", "valid"),
    "RAC": ("aligned", "decisions"),
    "combined_agreement": ("combined_aligned", "combined_valid"),
    "combined_opposite": ("combined_opposed", "combined_valid"),
    "baseline_MAE": ("mae_sum", "mae_n"),
    "baseline_LOO_MAE": ("loo_mae_sum", "loo_n"),
    "baseline_LOO_coverage": ("loo_n", "supported"),
    "step_MAE": ("as_mae_sum", "supported"),
    "combined_MAE": ("combined_mae_sum", "supported"),
    "label_coverage": ("labelled", "decisions"),
    "action_alignment": ("label_aligned", "labelled"),
    "benefit": ("beneficial", "labelled"),
    "harm": ("harmful", "labelled"),
    "NCC": ("net", "labelled"),
}


def rates(t, by):
    counts = list(
        dict.fromkeys(
            [v for pair in RATIOS.values() for v in pair if v != "net"]
            + ["positive_labels", "negative_labels", "strict_beneficial", "strict_harmful"]
        )
    )
    x = t.groupby(by, as_index=False, dropna=False)[counts].sum()
    x["net"] = x.beneficial - x.harmful
    x["agreement_if_both_material"] = x.aligned / (x.aligned + x.opposed).replace(0, np.nan)
    return x.assign(**{name: x[num].div(x[den].replace(0, np.nan)) for name, (num, den) in RATIOS.items()})


def sources(t, extra):
    cols = ["split", "phase_name", "key", "gamma", "support"] + extra
    frames = []
    for full in (False, True):
        z = t.assign(phase_name="all") if full else t
        for unit, df in [
            ("pooled", z.assign(policy="pooled")),
            ("arm", z.assign(policy=z.arm)),
            ("seed", z.assign(policy=z.model)),
        ]:
            frames.append(rates(df, ["policy"] + cols).assign(level=unit))
    return pd.concat(frames, ignore_index=True)


def selection(main):
    development = main[
        (main.policy == "pooled")
        & (main.split == "development")
        & (main.gamma == PROTOCOL["primary_gamma"])
        & (main.support == PROTOCOL["primary_support"])
    ]
    rows = []
    for phase, g in development.groupby("phase_name"):
        b = g[g.key == "K3"].iloc[0]
        g = g[(g.key != "K0")].copy()
        g["meets_mismatch"] = g.defining_mismatch <= b.defining_mismatch + 1e-12
        g["meets_purity"] = g.clinical_purity >= b.clinical_purity - 1e-12
        g["meets_sign"] = g.sign_agreement >= b.sign_agreement - 1e-12
        g["meets_label"] = g.NCC.isna() | (g.NCC >= -1e-12)
        g["feasible"] = g[["meets_mismatch", "meets_purity", "meets_sign", "meets_label"]].all(axis=1)
        g["selected"] = False
        ok = g[g.feasible].sort_values(["RAC", "key"], ascending=[False, True])
        if len(ok):
            g.loc[ok.index[0], "selected"] = True
        rows.append(g)
    return pd.concat(rows)


def transitions(data, stem):
    out = []
    for typ in ("step", "combined"):
        a, b = sign(data["K3_" + typ].to_numpy()), sign(data["K4_" + typ].to_numpy())
        r = sign(data["reference_" + typ + "_advantage"].to_numpy())
        valid = (data.reference_rollouts.to_numpy() >= PROTOCOL["primary_support"]) & (r != 0)
        tmp = data[["split", "phase_name", "case", "action_type"]].copy()
        tmp["v8_sign"], tmp["four_sign"] = a, b
        tmp["n"] = 1
        tmp["ref_n"] = valid
        tmp["v8_aligned"] = (a == r) & valid
        tmp["four_aligned"] = (b == r) & valid
        cols = ["n", "ref_n", "v8_aligned", "four_aligned"]
        df = tmp.groupby(["split", "phase_name", "action_type", "v8_sign", "four_sign"], as_index=False)[
            cols
        ].sum()
        out.append(df.assign(kind=typ, model=stem))
    return pd.concat(out, ignore_index=True)


def case_intervals(data, selected):
    base = data[data.split == "holdout"].copy()
    base["net"] = base.beneficial - base.harmful
    stats = [
        "RAC",
        "clinical_purity",
        "defining_mismatch",
        "sign_agreement",
        "baseline_MAE",
        "combined_agreement",
        "NCC",
    ]
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    out = []
    for policy, sub in [
        ("pooled", base),
        ("gigpo", base[base.arm == "gigpo"]),
        ("grpo", base[base.arm == "grpo"]),
    ]:
        for phase in ("history", "workup", "conclude", "all"):
            part = sub if phase == "all" else sub[sub.phase_name == phase]
            ids = sorted(part.case.unique())
            # One clustered draw per article across all its visits, stages, seeds and both sources.
            freq = rng.multinomial(
                len(ids), np.full(len(ids), 1 / len(ids)), size=PROTOCOL["bootstrap_replicates"]
            ).astype(float)
            choices = {"K4"} | set(selected.loc[(selected.phase_name == phase) & selected.selected, "key"])
            sums = part.groupby(["key", "case"]).sum(numeric_only=True)
            for k in sorted(choices - {"K3"}):
                for stat in stats:
                    num, den = RATIOS[stat]
                    a = sums.loc[k, [num, den]].reindex(ids, fill_value=0).to_numpy()
                    b = sums.loc["K3", [num, den]].reindex(ids, fill_value=0).to_numpy()
                    if not min(a[:, 1].sum(), b[:, 1].sum()):
                        continue
                    A, B = freq @ a, freq @ b
                    keep = (A[:, 1] > 0) & (B[:, 1] > 0)
                    delta = A[keep, 0] / A[keep, 1] - B[keep, 0] / B[keep, 1]
                    lo, hi = np.quantile(delta, [0.025, 0.975])
                    point = a[:, 0].sum() / a[:, 1].sum() - b[:, 0].sum() / b[:, 1].sum()
                    out.append(
                        {
                            "policy": policy,
                            "phase": phase,
                            "key": k,
                            "baseline": "K3",
                            "metric": stat,
                            "cases": len(ids),
                            "replicates": int(keep.sum()),
                            "delta": point,
                            "low": lo,
                            "high": hi,
                        }
                    )
    return pd.DataFrame(out)


def distribution(h):
    h = h.copy()
    h["size_bin"] = pd.cut(
        h["size"], [0, 1, 2, 3, 4, 9, 19, np.inf], labels=["1", "2", "3", "4", "5–9", "10–19", "20+"]
    )
    by = ["model", "split", "phase_name", "key"]
    b = h.groupby(by + ["size_bin"], observed=True, as_index=False)[["groups", "decisions"]].sum()
    for field in ("groups", "decisions"):
        b[field + "_share"] = b[field] / b.groupby(by)[field].transform("sum")
    rows = []

    def quant(g, col, weight, q):
        z = g.groupby(col)[weight].sum().sort_index()
        return z.index[np.searchsorted(z.cumsum().values, q * z.sum())]

    for (name, phase, k), g in h[h.split == "holdout"].groupby(["model", "phase_name", "key"]):
        rows.append(
            {
                "model": name,
                "phase": phase,
                "key": k,
                "groups": g.groups.sum(),
                "decisions": g.decisions.sum(),
                "median_group": quant(g, "size", "groups", 0.5),
                "p90_group": quant(g, "size", "groups", 0.9),
                "median_group_seen_by_step": quant(g, "size", "decisions", 0.5),
                "median_rollouts": quant(g, "unique_rollouts", "groups", 0.5),
                "median_rollouts_seen_by_step": quant(g, "unique_rollouts", "decisions", 0.5),
            }
        )
    return b, pd.DataFrame(rows)


def assemble(results, report):
    report.mkdir(exist_ok=True, parents=True)

    def read(file):
        return pd.concat(
            [pd.read_parquet(results / m / file).assign(model=m, arm=m.split("-")[0]) for m in MODELS],
            ignore_index=True,
        )

    main = sources(read("totals.parquet"), [])
    if not (main.valid == main.aligned + main.opposed + main.actual_zero).all():
        raise ValueError("Reference decisions must partition into aligned, opposed and silent signals")
    common = main.groupby(["policy", "phase_name", "split", "gamma", "support"])
    if (common[["decisions", "supported", "valid"]].nunique() != 1).any().any():
        raise ValueError("Candidates do not have identical decision or reference denominators")
    main.to_csv(report / "metrics.csv", index=False)
    chosen = selection(main)
    chosen.to_csv(report / "development_selection.csv", index=False)
    extras = read("slice_totals.parquet")
    slices = sources(extras, ["slice", "value"])
    slices.to_parquet(report / "slice_metrics.parquet", index=False)
    fields = [
        "policy",
        "phase_name",
        "slice",
        "value",
        "key",
        "decisions",
        "nonzero",
        "clinical_purity",
        "defining_mismatch",
        "reference_valid",
        "sign_agreement",
        "RAC",
        "baseline_MAE",
        "combined_agreement",
        "labelled",
        "NCC",
    ]
    slices[(slices.split == "holdout") & slices.key.isin(["K3", "K4"])][fields].to_csv(
        report / "v8_four_slices.csv", index=False
    )
    case = read("case_totals.parquet")
    case_intervals(case, chosen).to_csv(report / "paired_case_intervals.csv", index=False)
    h = pd.concat([pd.read_csv(results / m / "group_sizes.csv").assign(model=m) for m in MODELS])
    h.to_csv(report / "group_sizes_exact.csv", index=False)
    b, q = distribution(
        pd.concat([h, h.assign(model=h.model.str.split("-").str[0]), h.assign(model="pooled")])
    )
    b.to_csv(report / "group_sizes_binned.csv", index=False)
    q.to_csv(report / "group_size_quantiles.csv", index=False)
    flips, examples, cross_reference = [], [], []
    for m in MODELS:
        table = pd.read_parquet(
            results / m / "decisions.parquet",
            columns=[
                "split",
                "phase_name",
                "case",
                "action_type",
                "checkpoint",
                "visit",
                "roll",
                "turn",
                "ordinal",
                "source",
                "byte_offset",
                "action_label",
                "discounted_return",
                "episode_advantage",
                "K3_rollouts",
                "K4_rollouts",
                "reference_rollouts",
                "reference_step_advantage",
                "reference_combined_advantage",
                "K3_step",
                "K4_step",
                "K3_combined",
                "K4_combined",
            ],
        )
        flips.append(transitions(table, m))
        ref_sign = sign(table.reference_step_advantage.to_numpy())
        valid = (table.reference_rollouts >= PROTOCOL["primary_support"]) & (ref_sign != 0)
        for key in ("K3", "K4"):
            aligned = valid & (sign(table[key + "_step"].to_numpy()) == ref_sign)
            audit = table[["split", "phase_name"]].assign(
                decisions=1,
                aligned=aligned,
                aligned_with_cross_rollout=aligned & (table[key + "_rollouts"] >= 2),
            )
            cross_reference.append(
                audit.groupby(["split", "phase_name"], as_index=False).sum().assign(model=m, key=key)
            )
        for kind in ("step", "combined"):
            v8 = sign(table["K3_" + kind].to_numpy())
            four = sign(table["K4_" + kind].to_numpy())
            ref = sign(table["reference_" + kind + "_advantage"].to_numpy())
            relevant = (
                (table.split == "holdout")
                & (table.reference_rollouts >= PROTOCOL["primary_support"])
                & (v8 * four < 0)
                & (ref != 0)
            )
            candidates = table.loc[relevant].assign(
                model=m, kind=kind, reference_favors=np.where(ref[relevant] == v8[relevant], "K3", "K4")
            )
            order = pd.util.hash_pandas_object(candidates[["case", "visit", "roll", "turn"]], index=False)
            # Deterministic examples across action types, independent of the advantage magnitude.
            examples.append(
                candidates.assign(draw=order)
                .sort_values("draw")
                .groupby(["phase_name", "action_type", "reference_favors"], sort=False)
                .head(1)
                .drop(columns="draw")
            )
    pd.concat(flips, ignore_index=True).to_csv(report / "v8_four_sign_transitions.csv", index=False)
    pd.concat(examples, ignore_index=True).to_csv(report / "v8_four_flip_examples.csv", index=False)
    pd.concat(cross_reference, ignore_index=True).to_csv(report / "rac_with_cross_rollout.csv", index=False)
    strict = pd.concat([pd.read_csv(results / m / "exact_order_reference.csv") for m in MODELS])
    strict["RAC"] = strict.aligned / strict.decisions
    strict["sign_agreement"] = strict.aligned / strict.valid.replace(0, np.nan)
    strict.to_csv(report / "exact_order_reference.csv", index=False)
    strict_cases = read("exact_order_case_totals.parquet")
    strict_workup = strict_cases[(strict_cases.split == "holdout") & (strict_cases.phase_name == "workup")]
    patients = strict_workup.groupby(["case", "key"]).agg({"aligned": "sum", "decisions": "sum"}).unstack()
    if not patients["decisions"]["K3"].equals(patients["decisions"]["K4"]):
        raise ValueError("Strict reference must share cases and denominators")
    n = len(patients)
    rng = np.random.default_rng(PROTOCOL["bootstrap_seed"])
    draws = rng.multinomial(n, np.full(n, 1 / n), size=PROTOCOL["bootstrap_replicates"])
    net = (patients["aligned"]["K4"] - patients["aligned"]["K3"]).to_numpy()
    den = patients["decisions"]["K3"].to_numpy()
    lo, hi = np.quantile((draws @ net) / (draws @ den), [0.025, 0.975])
    pd.DataFrame(
        [
            {
                "phase": "workup",
                "cases": n,
                "key": "K4",
                "baseline": "K3",
                "delta": net.sum() / den.sum(),
                "low": lo,
                "high": hi,
            }
        ]
    ).to_csv(report / "exact_order_rac_interval.csv", index=False)
    exposure = pd.concat([pd.read_csv(results / m / "defining_exposure.csv").assign(model=m) for m in MODELS])
    exposure["mismatch_given_exposure"] = exposure.mismatch_mass / exposure.defining_exposed_mass.replace(
        0, np.nan
    )
    exposure.to_csv(report / "defining_exposure.csv", index=False)
    primary = main[(main.gamma == PROTOCOL["primary_gamma"]) & (main.support == PROTOCOL["primary_support"])]
    seed_primary = primary[primary.level == "seed"].rename(columns={"policy": "model"})
    check = exposure.merge(seed_primary, on=["model", "key", "split", "phase_name"], validate="one_to_one")
    if len(check) != len(exposure) or not np.allclose(check.mismatch_mass, check.mismatch_sum, atol=1e-6):
        raise ValueError("Independent defining-pair audit disagrees with the trainer-weighted mismatch")
    here = Path(__file__).parent
    historic = [results.parent / "verification" / f"{m}-historical-parity.csv" for m in MODELS]
    audited = (
        pd.concat([pd.read_csv(p) for p in historic if p.exists()], ignore_index=True)
        if any(p.exists() for p in historic)
        else None
    )
    manifest = {
        "protocol": PROTOCOL,
        "implementation_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [*sorted(here.glob("*.py")), here / "protocol.json"]
        },
        "models": {
            m: {
                "returns": json.loads((results / m / "returns_check.json").read_text()),
                "advantages": json.loads((results / m / "parity.json").read_text()),
            }
            for m in MODELS
        },
        "historical_updates": len(audited) if audited is not None else None,
        "historical_rows": int(audited.rows.sum()) if audited is not None else None,
        "historical_rows_matched": int(audited.matched.sum()) if audited is not None else None,
    }
    (report / "audit.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    cols = [
        "policy",
        "phase_name",
        "key",
        "decisions",
        "nonzero",
        "clinical_purity",
        "defining_mismatch",
        "reference_support",
        "reference_valid",
        "sign_agreement",
        "agreement_if_both_material",
        "RAC",
        "baseline_MAE",
        "baseline_LOO_MAE",
        "combined_agreement",
        "labelled",
        "benefit",
        "harm",
        "NCC",
    ]
    primary[primary.split == "holdout"][cols].to_csv(report / "primary_holdout.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", required=True, type=Path)
    p.add_argument("--report", required=True, type=Path)
    args = p.parse_args()
    assemble(args.results, args.report)
