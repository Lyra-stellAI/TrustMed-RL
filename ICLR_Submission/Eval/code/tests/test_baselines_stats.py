"""baselines/paired_stats.py — closed-form checks on the bootstrap machinery."""

import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import paired_stats as S   # noqa: E402


def test_master_plan_functions_are_verbatim():
    import inspect
    src = inspect.getsource(S)
    plan = (Path(__file__).resolve().parents[4] / "docs" / "plans"
            / "2026-08-15-paper-experiments-master-plan.md")
    if not plan.is_file():
        pytest.skip("master plan not on this machine")
    text = plan.read_text(encoding="utf-8")
    for name in ("def arm_ci(", "def paired_bootstrap(", "def holm_bonferroni("):
        i = text.index(name)
        # a function ends at the next blank line or at the code fence
        ends = [j for j in (text.find("\n\n", i), text.find("\n```", i)) if j > 0]
        body = text[i:min(ends)]
        assert body in src, f"{name} drifted from the master plan"


def test_arm_ci_all_equal_is_degenerate():
    r = S.arm_ci(np.full((50, 3), 0.4))
    assert r["mean"] == pytest.approx(0.4)
    assert r["ci_lo"] == pytest.approx(0.4, abs=1e-9)
    assert r["ci_hi"] == pytest.approx(0.4, abs=1e-9)
    assert r["n_cases"] == 50 and r["n_boot"] == 10_000


def test_arm_ci_1d_and_reproducible():
    rng = np.random.default_rng(1)
    x = rng.random(200)
    a, b = S.arm_ci(x, n_boot=2000), S.arm_ci(x, n_boot=2000)
    assert a == b
    assert a["ci_lo"] < a["mean"] < a["ci_hi"]
    assert S.arm_ci(x, n_boot=2000, seed=7) != a


def test_case_ci_drops_nan_and_binary_ci_bounds():
    r = S.case_ci([1.0, float("nan"), 0.0, 1.0], n_boot=500)
    assert r["n_cases"] == 3 and r["n_dropped_nan"] == 1
    assert r["mean"] == pytest.approx(2 / 3)
    assert S.case_ci([float("nan")], n_boot=10) is None
    b = S.binary_ci([1, 0, 1, 1, 0], n_boot=500)
    assert 0.0 <= b["ci_lo"] <= b["mean"] <= b["ci_hi"] <= 1.0


def test_paired_bootstrap_identity_and_direction():
    x = np.linspace(0, 1, 100)
    same = S.paired_bootstrap(x, x, n_boot=500)
    assert same["delta"] == 0.0 and same["p_value"] == 1.0
    up = S.paired_bootstrap(x + 0.2, x, n_boot=2000)
    assert up["delta"] == pytest.approx(0.2)
    assert up["ci_lo"] == pytest.approx(0.2) and up["p_value"] == pytest.approx(0.0)


def test_holm_step_down():
    # 0.01 <= 0.05/3 keeps a; 0.03 > 0.05/2 stops -> c and b rejected
    assert S.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03}) == \
        {"a": True, "c": False, "b": False}
    assert S.holm_bonferroni({}) == {}
    assert S.stars({"a": 0.001, "b": 0.5, "c": None}) == {"a": "*", "b": "", "c": ""}


def test_compare_aligns_on_intersection_and_drops_nan():
    ids = [f"P{i}" for i in range(10)]
    ref = (ids, [0.5] * 10)
    better = (ids[2:] + ["P99"], [0.9] * 8 + [0.1])
    nan = (ids, [0.5] * 9 + [float("nan")])
    out = S.compare({"ref": ref, "better": better, "nan": nan}, "ref", n_boot=500)
    assert out["better"]["n_cases"] == 8 and out["better"]["delta"] == pytest.approx(0.4)
    assert out["nan"]["n_cases"] == 9 and out["nan"]["delta"] == 0.0
    assert "ref" not in out
    with pytest.raises(KeyError):
        S.compare({"a": ref}, "zzz")
    empty = S.compare({"ref": ref, "none": (["Q1"], [1.0])}, "ref", n_boot=10)
    assert empty["none"]["n_cases"] == 0 and empty["none"]["p_value"] is None


def test_kendall_tau():
    assert S.kendall_tau(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert S.kendall_tau(["a", "b", "c"], ["c", "b", "a"]) == -1.0
    assert S.kendall_tau(["a", "b", "c"], ["a", "c", "b"]) == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        S.kendall_tau(["a"], ["b"])
