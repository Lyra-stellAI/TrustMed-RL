"""build_mismatch_manifest — quotas, stratified selection, determinism."""

import json
import random
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import build_mismatch_manifest as B   # noqa: E402
import common as C                    # noqa: E402


def test_tier_quotas_largest_remainder():
    assert B.tier_quotas({"hard": 1440, "easy": 385, "medium": 300}, 125) == \
        {"hard": 85, "easy": 23, "medium": 17}
    q = B.tier_quotas({"a": 1, "b": 1, "c": 1}, 10)
    assert sum(q.values()) == 10 and max(q.values()) - min(q.values()) <= 1
    assert B.tier_quotas({"a": 5}, 0) == {"a": 0}


def test_inline_arming_matches_sp_consult_recipe():
    for pm in ("PMC1", "PMC2", "PMC3", "PMC44"):
        rng = random.Random(f"corrupt::{pm}::20260814")
        armed, k = rng.random() < 1.0, (1 if rng.random() < 0.7 else 2)
        assert B.inline_arming(pm, "20260814") == (armed, k)


def _cands(n=60):
    rows = []
    for i in range(n):
        rows.append({"pmcid": f"PMC{i:04d}",
                     "difficulty": ["hard", "hard", "hard", "easy", "medium"][i % 5],
                     "primary_specialty": ["neuro", "derm", "cardio", "gi"][i % 4]})
    return pd.DataFrame(rows)


def test_select_stratified_is_deterministic_and_spreads_specialties():
    cands = _cands()
    q = {"hard": 6, "easy": 2, "medium": 2}
    a = B.select_stratified(cands, q, 20260814, "modality")
    b = B.select_stratified(cands, q, 20260814, "modality")
    c = B.select_stratified(cands, q, 20260814, "anatomy")
    assert a == b and len(a) == 10 and len(set(a)) == 10
    assert a != c, "a different axis draws a different subset"
    tiers = cands.set_index("pmcid").loc[a, "difficulty"].value_counts().to_dict()
    assert tiers == q
    hard = cands.set_index("pmcid").loc[a[:6], "primary_specialty"].value_counts()
    assert hard.max() - hard.min() <= 1, "round-robin over specialties"
    with pytest.raises(SystemExit):
        B.select_stratified(cands, {"hard": 1000}, 1, "x")


REAL = (C.SPLIT.is_file() and C.PROFILES.is_file()
        and (C.DEFAULT_BANK_DIR / "training_bank.json").is_file())


@pytest.mark.skipif(not REAL, reason="frozen split / bank not on this machine")
def test_real_build_small_is_reproducible(tmp_path):
    import sp_consult
    out1 = tmp_path / "m1.json"
    rc = B.main(["--n-per-axis", "3", "--out", str(out1)])
    assert rc == 0
    m = C.load_manifest(out1)
    assert m["checks"] == {k: True for k in m["checks"]}, m["checks"]
    assert [len(m["segments"][s]["pmcids"]) for s in C.MM_SEGMENTS] == [3, 3]
    assert m["segments"]["mm_modality"]["gate_bank_dir"]
    assert m["segments"]["mm_anatomy"]["gate_bank_dir"]
    assert "corrupt_channel_weights" not in m["segments"]["mm_modality"]
    # frozen: refuses to overwrite, identical bytes on --force
    assert B.main(["--n-per-axis", "3", "--out", str(out1)]) == 2
    out2 = tmp_path / "m2.json"
    assert B.main(["--n-per-axis", "3", "--out", str(out2)]) == 0
    a, b = json.loads(out1.read_text()), json.loads(out2.read_text())
    a.pop("built"), b.pop("built")
    assert a == b
    assert (out1.with_suffix(".sha256")).read_text().strip()


@pytest.mark.skipif(not REAL, reason="frozen split / bank not on this machine")
def test_every_mismatch_case_carries_a_valid_dimension(tmp_path):
    """Every corruption label in a freshly built manifest names its dimension:
    each mismatch segment is one of the TWO contract-3 axes (image channel,
    human-approved bank) and every case is armed. Guards the builder guarantee
    the reward's ground truth depends on."""
    import sp_consult
    c3 = set(sp_consult.GATE_AXES_C3)
    out = tmp_path / "m.json"
    assert B.main(["--n-per-axis", "3", "--out", str(out)]) == 0
    m = C.load_manifest(out)
    for seg in C.MM_SEGMENTS:
        s = m["segments"][seg]
        axis = s["corrupt_axis"]
        assert axis == C.MM_AXIS[seg], (seg, axis)
        assert axis in c3, f"{seg} axis {axis!r} is not a contract-3 axis {sorted(c3)}"
        assert s["pmcids"], f"{seg} has no cases"
        assert s["gate_bank_dir"], f"{seg} has no bank"
        for c in s["cases"]:
            assert c["armed"] is True, (seg, c["pmcid"], "unarmed")
            assert c["bind_k"] == 1
    # the builder's own completeness gate must hold
    for k in ("all_armed", "quota_met", "disjoint"):
        assert m["checks"][k] is True, (k, m["checks"])
    pmcids = [pm for seg in C.MM_SEGMENTS for pm in m["segments"][seg]["pmcids"]]
    assert len(pmcids) == len(set(pmcids)) == 3 * len(C.MM_SEGMENTS)  # every case, once, with an axis


def test_live_mismatch_manifest_complete_if_present():
    """If the frozen 375-case test-set manifest is built on this machine, assert
    every corruption label is present with a valid contract-3 dimension and the
    per-axis quota is fully met (0 missing)."""
    import sp_consult
    c3 = set(sp_consult.GATE_AXES_C3)
    path = C.SUBMISSION_DIR / "Eval" / "runs" / "baselines" / C.MANIFEST_NAME
    if not path.is_file():
        pytest.skip("no built mismatch manifest on this machine")
    m = C.load_manifest(path)
    n = m["n_per_axis"]
    for seg in C.MM_SEGMENTS:
        s = m["segments"][seg]
        assert s["corrupt_axis"] == C.MM_AXIS[seg] and s["corrupt_axis"] in c3, seg
        assert len(s["pmcids"]) == n, (seg, len(s["pmcids"]), n)
        assert all(c["armed"] for c in s["cases"]), seg
    assert m["checks"] == {k: True for k in m["checks"]}, m["checks"]
    total = sum(len(m["segments"][seg]["pmcids"]) for seg in C.MM_SEGMENTS)
    assert total == n * len(C.MM_SEGMENTS)  # all axes fully populated, no case without a dimension
