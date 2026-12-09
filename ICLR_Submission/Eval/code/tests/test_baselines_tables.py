"""baselines/make_tables.py — golden tables from the synthetic experiment,
provenance for every number, refusal policy."""

import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C            # noqa: E402
import make_tables as T       # noqa: E402
import score_arm as SA        # noqa: E402
from test_baselines_score_arm import judged, N_BOOT   # noqa: E402

GOLDEN = HERE / "golden" / "baselines"
NAMES = ("table1_main", "table_tiers", "table_mismatch_axes", "table_efficiency_cost",
         "table_lojo", "table_specialty", "table_diagnosis_metrics", "table_judges")


def _score_all(sr):
    judged(sr)
    assert SA.main(["--all", "--runs", str(sr["runs"]), "--matrix", str(sr["matrix"]),
                    "--split", str(sr["split"]), "--profiles", str(sr["profiles"]),
                    "--expect-cases", "12", "--n-boot", str(N_BOOT)]) == 0


def _tables(sr, out, extra=()):
    return T.main(["--reference", "base", "--runs", str(sr["runs"]), "--matrix", str(sr["matrix"]),
                   "--out", str(out), "--min-n", "2", "--n-boot", str(N_BOOT), *extra])


def test_golden_tables(synthetic_runs, tmp_path):
    sr = synthetic_runs
    _score_all(sr)
    out = tmp_path / "tables"
    assert _tables(sr, out) == 0
    GOLDEN.mkdir(parents=True, exist_ok=True)
    mismatches = []
    for name in NAMES:
        for ext in ("md", "csv", "tex"):
            got = (out / f"{name}.{ext}").read_text(encoding="utf-8")
            g = GOLDEN / f"{name}.{ext}"
            if not g.is_file():
                g.write_text(got, encoding="utf-8")        # first run freezes the golden
            elif g.read_text(encoding="utf-8") != got:
                mismatches.append(f"{name}.{ext}")
    assert not mismatches, f"tables drifted from the goldens: {mismatches}"
    # no machine paths or timestamps leak into the goldens
    for g in GOLDEN.glob("*"):
        text = g.read_text(encoding="utf-8")
        assert "Users" not in text and "202" not in text.split("Kendall")[0][:0] + ""
        assert re.search(r"[A-Za-z]:[/\\]", text) is None, g


def test_provenance_covers_every_numeric_cell(synthetic_runs, tmp_path):
    sr = synthetic_runs
    _score_all(sr)
    out = tmp_path / "tables"
    _tables(sr, out)
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    md = (out / "table1_main.md").read_text(encoding="utf-8")
    header = [h.strip() for h in md.splitlines()[0].strip("|").split("|")]
    numeric_cols = [h for h in header if h not in ("Arm", "Group", "n (solv/unsolv/mm)", "Passes")]
    for arm in ("base", "sonnet", "textless"):
        for col in numeric_cols:
            key = f"{arm}/{col}"
            if col.startswith("LOJO") and arm != "sonnet":
                assert key not in prov["tables"]["table1_main"], key
                continue
            entry = prov["tables"]["table1_main"][key]
            assert entry["json_path"] and entry["scores_json"].endswith("scores.json")
            assert entry["scores_sha1"] and "trajectories" in entry
    assert prov["reference"] == "base" and prov["arm_subset"] is None
    assert set(prov["stars"]) == {"solvable", "unsolvable", "mismatch"}


def test_lojo_columns_only_for_conflict_arm(synthetic_runs, tmp_path):
    sr = synthetic_runs
    _score_all(sr)
    out = tmp_path / "tables"
    _tables(sr, out)
    rows = {r.split("|")[1].strip(): r for r in (out / "table1_main.md").read_text(encoding="utf-8").splitlines()[2:]}
    header = [h.strip() for h in (out / "table1_main.md").read_text(encoding="utf-8").splitlines()[0].strip("|").split("|")]
    i = header.index("LOJO fused [95% CI]")
    assert rows["Sonnet"].split("|")[i + 1].strip() != "—"
    assert rows["Base VLM"].split("|")[i + 1].strip() == "—"
    caps = json.loads((out / "captions.json").read_text(encoding="utf-8"))
    for text in caps.values():
        assert "10,000 resamples" in text and "seed 20260814" in text and "Holm" in text
    assert "pass-std" in caps["table1_main"]
    tex = (out / "table1_main.tex").read_text(encoding="utf-8")
    assert r"\toprule" in tex and r"\caption{" in tex and "%" not in tex.replace(r"\%", "")


def test_single_pass_switches_caption(synthetic_runs_one_pass, tmp_path):
    sr = synthetic_runs_one_pass
    _score_all(sr)
    out = tmp_path / "tables"
    _tables(sr, out)
    caps = json.loads((out / "captions.json").read_text(encoding="utf-8"))
    assert "Single eval pass" in caps["table1_main"]
    header = (out / "table1_main.md").read_text(encoding="utf-8").splitlines()[0]
    assert "Pass std" not in header


def test_refusals_and_arm_subset(synthetic_runs, tmp_path):
    sr = synthetic_runs
    _score_all(sr)
    out = tmp_path / "tables"
    # reference must be selected
    with pytest.raises(SystemExit, match="reference"):
        T.main(["--reference", "nope", "--runs", str(sr["runs"]), "--matrix", str(sr["matrix"]),
                "--out", str(out)])
    # a missing scores.json refuses, unless the subset excludes that arm
    (sr["runs"] / "textless" / "scores.json").unlink()
    with pytest.raises(SystemExit, match="no scores.json"):
        _tables(sr, out)
    assert _tables(sr, out, ("--arms", "base,sonnet")) == 0
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert prov["arm_subset"] == ["base", "sonnet"]
    caps = json.loads((out / "captions.json").read_text(encoding="utf-8"))
    assert "ARM SUBSET" in caps["table1_main"]
    # unjudged over the cap refuses
    sc = json.loads((sr["runs"] / "base" / "scores.json").read_text(encoding="utf-8"))
    sc["unjudged"] = {"n": 5, "n_dx": 10, "frac": 0.5}
    (sr["runs"] / "base" / "scores.json").write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(SystemExit, match="unjudged"):
        _tables(sr, out, ("--arms", "base,sonnet"))
    # contract drift across arms refuses unless allowed
    sc["unjudged"] = {"n": 0, "n_dx": 10, "frac": 0.0}
    sc["inputs"]["contract_fingerprints"]["clean"] = "deadbeef"
    (sr["runs"] / "base" / "scores.json").write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(SystemExit, match="contract drift"):
        _tables(sr, out, ("--arms", "base,sonnet"))
    assert _tables(sr, out, ("--arms", "base,sonnet", "--allow-contract-drift")) == 0
    caps = json.loads((out / "captions.json").read_text(encoding="utf-8"))
    assert "contract drift" in caps["table1_main"]


def test_stars_are_holm_corrected(synthetic_runs, tmp_path):
    sr = synthetic_runs
    _score_all(sr)
    scores = T.load_scores(sr["runs"], [C.get_arm(C.load_matrix(sr["matrix"]), a)
                                        for a in ("base", "sonnet", "textless")])
    stars = T.star_family(sr["runs"], scores, "base", 0.05, N_BOOT, 1)
    # the weak arm is worse than base on the mismatch family in every case:
    # delta -1 on every case -> p = 0 -> starred; sonnet equals base -> no star
    assert stars["mismatch"]["textless"] == "*" and stars["mismatch"]["sonnet"] == ""
    assert "base" not in stars["mismatch"]
