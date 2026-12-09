"""Bootstrap machinery for all paper tables. Cases are the resampling unit.

`arm_ci`, `paired_bootstrap` and `holm_bonferroni` are the master plan's
reference implementation (docs/plans/2026-08-15-paper-experiments-master-plan.md,
"Reference implementation"), copied verbatim; everything below them is the
harness's own. Seeds are fixed (20260814) so every arm's CI is drawn with the
same random numbers and a re-run reproduces the table to the digit.
"""

from __future__ import annotations

import numpy as np

BOOT_SEED = 20260814
N_BOOT = 10_000


# --- master plan reference implementation (verbatim) ------------------------

def arm_ci(samples: np.ndarray, n_boot: int = 10_000, seed: int = 20260814) -> dict:
    """samples: (n_cases, n_passes[, n_train_seeds] flattened to per-case means
    BEFORE calling, keeping case identity). Cluster bootstrap over cases."""
    rng = np.random.default_rng(seed)
    case_means = samples.mean(axis=tuple(range(1, samples.ndim)))
    n = len(case_means)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = case_means[idx].mean(axis=1)
    return {"mean": float(samples.mean()),
            "ci_lo": float(np.percentile(boots, 2.5)),
            "ci_hi": float(np.percentile(boots, 97.5)),
            "n_cases": n, "n_boot": n_boot}


def paired_bootstrap(ours: np.ndarray, base: np.ndarray,
                     n_boot: int = 10_000, seed: int = 20260814) -> dict:
    """ours/base: per-case means on the SAME cases, same order."""
    assert ours.shape == base.shape
    rng = np.random.default_rng(seed)
    d = ours - base
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return {"delta": float(d.mean()),
            "ci_lo": float(np.percentile(boots, 2.5)),
            "ci_hi": float(np.percentile(boots, 97.5)),
            "p_value": float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean()))),
            "n_cases": len(d), "n_boot": n_boot}


def holm_bonferroni(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    """Return {comparison: significant} after Holm step-down over the family."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, stopped = len(items), {}, False
    for rank, (name, p) in enumerate(items):
        if stopped or p > alpha / (m - rank):
            stopped = True
            out[name] = False
        else:
            out[name] = True
    return out


# --- harness additions -------------------------------------------------------

def case_ci(values, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict | None:
    """`arm_ci` on a 1-D vector of per-case means (NaN entries dropped and
    counted). None when no case has a value."""
    v = np.asarray(list(values), dtype=float)
    ok = v[~np.isnan(v)]
    if ok.size == 0:
        return None
    out = arm_ci(ok, n_boot=n_boot, seed=seed)
    out["n_dropped_nan"] = int(v.size - ok.size)
    return out


def binary_ci(flags, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict | None:
    """Same cluster bootstrap for a rate: 0/1 (or fractional) per-case means."""
    return case_ci(flags, n_boot=n_boot, seed=seed)


def compare(arms: dict[str, tuple[list[str], list[float]]], reference: str,
            n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict[str, dict]:
    """Paired case-level bootstrap of every arm against `reference`.

    arms[arm] = (pmcids, per_case_means), same length. Each arm is aligned to
    the reference on the INTERSECTION of pmcids (reference order) and cases
    where either side is NaN are dropped; `n_cases` reports what was tested.
    The family-level Holm correction is the caller's (`stars`)."""
    if reference not in arms:
        raise KeyError(f"reference arm {reference!r} not among {sorted(arms)}")
    ref_ids, ref_vals = arms[reference]
    ref = dict(zip(ref_ids, ref_vals))
    out: dict[str, dict] = {}
    for arm, (ids, vals) in arms.items():
        if arm == reference:
            continue
        cur = dict(zip(ids, vals))
        common_ids = [p for p in ref_ids if p in cur]
        a = np.asarray([cur[p] for p in common_ids], dtype=float)
        b = np.asarray([ref[p] for p in common_ids], dtype=float)
        keep = ~(np.isnan(a) | np.isnan(b))
        a, b = a[keep], b[keep]
        if a.size == 0:
            out[arm] = {"delta": None, "ci_lo": None, "ci_hi": None,
                        "p_value": None, "n_cases": 0, "n_boot": n_boot}
            continue
        out[arm] = paired_bootstrap(a, b, n_boot=n_boot, seed=seed)
    return out


def stars(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, str]:
    """Holm over the family -> "*" for the survivors, "" otherwise. Entries
    whose p-value is None are excluded from the family and never starred."""
    family = {k: v for k, v in pvals.items() if v is not None}
    sig = holm_bonferroni(family, alpha=alpha) if family else {}
    return {k: ("*" if sig.get(k) else "") for k in pvals}


def kendall_tau(rank_a: list[str], rank_b: list[str]) -> float:
    """Kendall's tau-b between two rankings of the same items (lists of ids,
    best first). O(n^2), fine for a handful of arms; 1 = identical, -1 =
    reversed. Ties are impossible in a strict ranking, so tau-b == tau-a."""
    if sorted(rank_a) != sorted(rank_b):
        raise ValueError("rankings must contain the same items")
    pos_b = {item: i for i, item in enumerate(rank_b)}
    n = len(rank_a)
    if n < 2:
        return 1.0
    conc = disc = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = pos_b[rank_a[i]] - pos_b[rank_a[j]]
            if s < 0:
                conc += 1
            elif s > 0:
                disc += 1
    return (conc - disc) / (n * (n - 1) / 2)
