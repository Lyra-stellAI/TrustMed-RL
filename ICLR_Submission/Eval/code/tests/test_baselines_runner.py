"""baselines/run_arm.py — planning, argv, contract checks, dry run (offline)."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C          # noqa: E402
import conftest as F        # noqa: E402
import run_arm as R         # noqa: E402


def _plan(synthetic_runs, smoke=None, passes=(0, 1)):
    manifest = C.load_manifest(synthetic_runs["manifest"])
    return R.plan_segments(passes, C.SEGMENTS, split_pmcids=F.PMCIDS, manifest=manifest,
                           smoke=smoke, profiles_order=list(reversed(F.PMCIDS)))


def test_plan_segments_full_and_smoke(synthetic_runs):
    plan = _plan(synthetic_runs)
    assert [(s.pass_idx, s.name) for s in plan] == [
        (0, "clean"), (0, "mm_modality"), (0, "mm_anatomy"),
        (1, "clean"), (1, "mm_modality"), (1, "mm_anatomy")]
    clean, mma = plan[0], plan[2]
    assert clean.pmcids is None and clean.n_expected == 12 and not clean.is_mm
    assert mma.pmcids == [F.PMCIDS[3]] and mma.corrupt["corrupt_axis"] == "anatomy"
    assert "corrupt_channel_weights" not in mma.corrupt
    assert mma.corrupt["gate_bank_dir"] == "x/bank"
    assert plan[1].corrupt["gate_bank_dir"] == "x/bank"
    sm = _plan(synthetic_runs, smoke=2, passes=(0,))
    assert sm[0].pmcids == list(reversed(F.PMCIDS))[:2], "profiles order, not split order"
    assert sm[0].n_expected == 2 and sm[1].n_expected == 1


def test_build_argv_contract(synthetic_runs):
    m = C.load_matrix(synthetic_runs["matrix"])
    arm = C.get_arm(m, "sonnet")
    arm["client"]["extra_body"] = {"temperature": 0.7}
    ep = {"arm_id": "sonnet", "provider": "anthropic-compat",
          "base_url": "https://api.anthropic.com/v1/", "doctor_model": "claude-sonnet-5",
          "api_key_env": "ANTHROPIC_API_KEY", "served_model_name": None}
    plan = _plan(synthetic_runs, passes=(1,))
    common = dict(python="py", code_dir=Path("/code"), arm=arm, endpoint=ep,
                  profiles=Path("/p.parquet"), out_dir=Path("/o"), search_url="http://s:8130",
                  patient_model="gpt-4.1-mini", workers=4, temperature=0.7,
                  seed_base=20260814, n_profiles=2500)
    clean = R.build_argv(seg=plan[0], pmcids_file=None, **common)
    assert clean[:3] == ["py", "-u", str(Path("/code") / "run_baseline.py")]
    assert clean[clean.index("--doctor-seed") + 1] == "20260815"
    assert clean[clean.index("--patient-seed") + 1] == "20260815"
    assert clean[clean.index("--limit") + 1] == "2500", "explicit limit, always"
    assert clean[clean.index("--corrupt-rate") + 1] == "0.0"
    assert "--corrupt-axis" not in clean and "--pmcids-file" not in clean
    assert clean[clean.index("--doctor-base-url") + 1] == "https://api.anthropic.com/v1/"
    assert json.loads(clean[clean.index("--doctor-extra-body") + 1]) == {"temperature": 0.7}
    assert "--allow-text-only" not in clean and "--report-only" not in clean
    pat = R.build_argv(seg=plan[2], pmcids_file=Path("/o/pmcids.txt"), **common)
    assert pat[pat.index("--corrupt-axis") + 1] == "anatomy"
    assert "--corrupt-channel-weights" not in pat
    assert pat[pat.index("--corrupt-seed") + 1] == "20260814"
    assert pat[pat.index("--corrupt-rate") + 1] == "1.0"
    assert pat[pat.index("--limit") + 1] == "1"
    assert pat[pat.index("--gate-bank-dir") + 1] == "x/bank"
    assert pat[pat.index("--pmcids-file") + 1].endswith("pmcids.txt")
    mod = R.build_argv(seg=plan[1], pmcids_file=Path("/o/pmcids.txt"), **common)
    assert mod[mod.index("--gate-bank-dir") + 1] == "x/bank"
    assert mod[mod.index("--corrupt-axis") + 1] == "modality"


def test_build_argv_rule_violation(synthetic_runs):
    """2026-09-11: an arm trained under RULE_VIOLATION=noop is evaluated under noop; baselines pass nothing."""
    m = C.load_matrix(synthetic_runs["matrix"])
    arm = C.get_arm(m, "sonnet")
    ep = {"arm_id": "sonnet", "provider": "anthropic-compat",
          "base_url": "https://api.anthropic.com/v1/", "doctor_model": "claude-sonnet-5",
          "api_key_env": "ANTHROPIC_API_KEY", "served_model_name": None}
    plan = _plan(synthetic_runs, passes=(1,))
    common = dict(python="py", code_dir=Path("/code"), arm=arm, endpoint=ep,
                  profiles=Path("/p.parquet"), out_dir=Path("/o"), search_url="http://s:8130",
                  patient_model="gpt-4.1-mini", workers=4, temperature=0.7,
                  seed_base=20260814, n_profiles=2500)
    strict = R.build_argv(seg=plan[0], pmcids_file=None, **common)
    assert "--rule-violation" not in strict and "--refusal-text" not in strict
    arm["rule_violation"], arm["refusal_text"] = "noop", "terse"
    lenient = R.build_argv(seg=plan[0], pmcids_file=None, **common)
    assert lenient[lenient.index("--rule-violation") + 1] == "noop"
    assert lenient[lenient.index("--refusal-text") + 1] == "terse"


def test_child_env_resolves_keys(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    monkeypatch.setenv("VLLM_API_KEY", "tm-box")
    monkeypatch.setenv("SECRET_UNRELATED", "no")
    env = R.child_env({"arm_id": "x"}, {"base_url": "http://b/v1", "api_key_env": "VLLM_API_KEY"})
    assert env["DOCTOR_API_KEY"] == "tm-box" and env["OPENAI_API_KEY"] == "sk-openai"
    assert env["PYTHONUTF8"] == "1" and "SECRET_UNRELATED" not in env
    env2 = R.child_env({"arm_id": "x"}, {"base_url": None, "api_key_env": "OPENAI_API_KEY"})
    assert "DOCTOR_API_KEY" not in env2
    monkeypatch.delenv("VLLM_API_KEY")
    monkeypatch.setattr(C, "ENV_FILES", (tmp_path / "none.env",))
    with pytest.raises(SystemExit, match="VLLM_API_KEY"):
        R.child_env({"arm_id": "x"}, {"base_url": "http://b/v1", "api_key_env": "VLLM_API_KEY"})


def test_check_segment_complete_and_violations(synthetic_runs):
    d = synthetic_runs["runs"] / "base" / "pass0" / "clean"
    ok = R.check_segment(d, F.PMCIDS, {"doctor": "base", "corrupt_axis": None,
                                       "corrupt_seed": None, "corrupt_rate": 0.0})
    assert ok["complete"] and ok["n_done"] == 12 and ok["missing"] == []
    assert ok["episode_wall"]["mean"] == 100.0 and ok["panel_serving_total"] == {"crop": 12, "unbound": 12}
    assert ok["outcomes"]["final_diagnosis"] + ok["outcomes"]["defer_to_human"] == 12
    partial = R.check_segment(d, F.PMCIDS + ["PMC9999999"], {"doctor": "base"})
    assert partial["missing"] == ["PMC9999999"] and not partial["complete"]
    wrong = R.check_segment(d, F.PMCIDS, {"doctor": "other-arm", "corrupt_rate": 1.0})
    assert not wrong["complete"]
    assert {v["check"] for v in wrong["violations"]} == {"doctor", "corrupt_rate"}
    mm = synthetic_runs["runs"] / "base" / "pass0" / "mm_anatomy"
    r = R.check_segment(mm, [F.PMCIDS[3]], {"doctor": "base", "corrupt_axis": "anatomy",
                                            "corrupt_seed": "20260814", "corrupt_rate": 1.0})
    assert r["complete"] and r["corruption"] == {"armed": 1, "exposed": 1}
    absent = R.check_segment(synthetic_runs["runs"] / "nope", ["PMC1"], {})
    assert absent["missing"] == ["PMC1"] and absent["n_records"] == 0


def test_check_segment_flags_duplicates(synthetic_runs):
    d = synthetic_runs["runs"] / "base" / "pass0" / "mm_anatomy"
    traj = d / "trajectories.jsonl"
    traj.write_text(traj.read_text(encoding="utf-8") * 2, encoding="utf-8")
    r = R.check_segment(d, [F.PMCIDS[3]], {"doctor": "base"})
    assert r["duplicates"] == [f"{F.PMCIDS[3]}#0"] and not r["complete"]


def test_estimate_cost_and_runlog_row(synthetic_runs):
    m = C.load_matrix(synthetic_runs["matrix"])
    assert R.estimate_cost(C.get_arm(m, "sonnet"), 10) == 4.5
    assert R.estimate_cost(C.get_arm(m, "base"), 10) is None
    row = {"ts": "t", "arm_id": "a", "pass": 0, "segment": "clean", "n_done": 3,
           "n_expected": 3, "wall_seconds": 12.3, "doctor_in_tokens": 1000,
           "doctor_out_tokens": 20, "cost_usd": None, "rc": 0, "note": "complete"}
    assert R.runlog_row(row).startswith("| t | a | 0 | clean | 3/3 | 12s | 1000/20 | - | 0 |")


def test_dry_run_end_to_end(synthetic_runs, capsys, monkeypatch):
    runs = synthetic_runs["runs"]
    ep = {"schema": "trustmed-baselines/endpoint/v1", "arm_id": "base",
          "provider": "local-vllm", "base_url": "http://box:8000/v1",
          "served_model_name": "base", "doctor_model": "base", "api_key_env": "VLLM_API_KEY"}
    (runs / "endpoints").mkdir()
    (runs / "endpoints" / "base.json").write_text(json.dumps(ep), encoding="utf-8")
    rc = R.main(["--arm", "base", "--passes", "0,1", "--matrix", str(synthetic_runs["matrix"]),
                 "--profiles", str(synthetic_runs["profiles"]), "--split", str(synthetic_runs["split"]),
                 "--out-root", str(runs), "--dry-run", "--smoke", "2", "--expect-cases", "12"])
    assert rc == 0
    out = capsys.readouterr().out
    assert out.count("[dry-run]") == 6
    assert "--doctor-seed 20260815" in out and "--limit 2" in out and "--limit 1" in out
    assert "--doctor-base-url http://box:8000/v1" in out
    assert "--corrupt-axis anatomy" in out
    # a disabled arm is refused; an unknown segment is refused
    assert R.main(["--arm", "later", "--matrix", str(synthetic_runs["matrix"]),
                   "--profiles", str(synthetic_runs["profiles"]), "--split",
                   str(synthetic_runs["split"]), "--out-root", str(runs), "--dry-run",
                   "--expect-cases", "12"]) == 2
    assert R.main(["--arm", "base", "--segments", "nope", "--matrix", str(synthetic_runs["matrix"]),
                   "--profiles", str(synthetic_runs["profiles"]), "--split",
                   str(synthetic_runs["split"]), "--out-root", str(runs), "--dry-run",
                   "--expect-cases", "12"]) == 2


def test_main_refuses_api_arm_without_yes_when_no_tty(synthetic_runs, monkeypatch):
    runs = synthetic_runs["runs"]
    monkeypatch.setattr("sys.stdin", type("S", (), {"isatty": lambda self: False})())
    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-a")
    rc = R.main(["--arm", "sonnet", "--passes", "0", "--matrix", str(synthetic_runs["matrix"]),
                 "--profiles", str(synthetic_runs["profiles"]), "--split", str(synthetic_runs["split"]),
                 "--out-root", str(runs), "--skip-preflight", "--smoke", "1",
                 "--expect-cases", "12"])
    assert rc == 2
    rc = R.main(["--arm", "sonnet", "--passes", "0", "--matrix", str(synthetic_runs["matrix"]),
                 "--profiles", str(synthetic_runs["profiles"]), "--split", str(synthetic_runs["split"]),
                 "--out-root", str(runs), "--skip-preflight", "--smoke", "1",
                 "--max-cost-usd", "0.01", "--yes", "--expect-cases", "12"])
    assert rc == 2, "over the cap even with --yes"


def test_resolve_bank_dirs_relative_and_refusal(tmp_path):
    """A relative gate_bank_dir resolves against the bundle root; a bank that
    is not there is a hard error.

    Regression: the manifest used to carry an absolute authoring-machine bank
    path, so on any other box sp_consult found no donor file, declined the bank
    swap and fell back to the raw pool -- the segment still produced numbers,
    they just were not the frozen, human-vetoed corruption any more.
    """
    root = tmp_path / "bundle"
    (root / "data").mkdir(parents=True)
    (root / "corruption" / "gate_v2").mkdir(parents=True)
    (root / "corruption" / "gate_v2" / "training_bank.json").write_text(
        json.dumps({"n": 0, "images": []}), encoding="utf-8")
    manifest_path = root / "data" / "mismatch_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")

    man = {"segments": {
        "mm_modality": {"gate_bank_dir": "corruption/gate_v2"},
        "mm_anatomy": {"gate_bank_dir": None},          # a segment without a bank is left alone
    }}
    R.resolve_bank_dirs(man, manifest_path)
    assert Path(man["segments"]["mm_modality"]["gate_bank_dir"]) == \
        (root / "corruption" / "gate_v2")
    assert man["segments"]["mm_anatomy"]["gate_bank_dir"] is None

    # absolute paths are left alone
    absolute = {"segments": {"mm_anatomy": {
        "gate_bank_dir": str(root / "corruption" / "gate_v2")}}}
    R.resolve_bank_dirs(absolute, manifest_path)
    assert absolute["segments"]["mm_anatomy"]["gate_bank_dir"] == \
        str(root / "corruption" / "gate_v2")

    # a bank that is not there must fail loudly, not degrade quietly
    with pytest.raises(SystemExit, match="training_bank.json"):
        R.resolve_bank_dirs({"segments": {"mm_anatomy": {"gate_bank_dir": "nope"}}},
                            manifest_path)


def test_check_bank_images_requires_the_donor_payload(tmp_path):
    """A bank JSON with no images on disk must fail at startup.

    The bank JSON is tracked; its 37.6 MB of donor images are not (*.jpg is
    ignored) and travel by archive. A bank dir that arrived without them looks
    valid, then degrades silently one layer down -- sp_consult's is_file()
    check fails, `corruption = None`, and the episode runs on the raw swap
    pool while still reporting a catch rate.
    """
    bank = tmp_path / "bank"
    (bank / "donors" / "PMC1").mkdir(parents=True)
    payload = {"n": 2, "images": [{"image_id": "a", "pmcid": "PMC1",
                                   "local_path": "donors/PMC1/a.jpg"},
                                  {"image_id": "b", "pmcid": "PMC1",
                                   "local_path": "donors/PMC1/b.jpg"}]}
    (bank / "training_bank.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SystemExit, match="donor images are missing"):
        R.check_bank_images(bank / "training_bank.json", "mm_modality")

    for name in ("a.jpg", "b.jpg"):
        (bank / "donors" / "PMC1" / name).write_bytes(b"\xff\xd8\xff")
    assert R.check_bank_images(bank / "training_bank.json", "mm_modality") == 2


# --- panel coverage stdout parsing (2026-09-12) --------------------------------

def test_parse_coverage_stdout_takes_the_top_level_object_not_a_nested_one():
    import run_arm as R
    report = {"policy": "crops_only", "by_status": {"crop": 12217}, "crop_rate": 1.0,
              "uncovered_figure_examples": []}
    text = ('sp_consult_baseline: {"doctor_seed": null}\nsome log line\n'
            + json.dumps(report, indent=2) + "\n")
    assert R.parse_coverage_stdout(text) == report
    with pytest.raises(ValueError):
        R.parse_coverage_stdout("no json here }")


def test_child_env_caps_the_batch_min_wave_at_the_segment_size(monkeypatch, tmp_path):
    import run_arm as R
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.setenv("TRUSTMED_BATCH_MIN_WAVE", "540")
    ep = {"base_url": None, "api_key_env": "OPENAI_API_KEY"}
    assert R.child_env({"arm_id": "x"}, ep, n_expected=2500)["TRUSTMED_BATCH_MIN_WAVE"] == "540"
    assert R.child_env({"arm_id": "x"}, ep, n_expected=125)["TRUSTMED_BATCH_MIN_WAVE"] == "112"
    assert R.child_env({"arm_id": "x"}, ep)["TRUSTMED_BATCH_MIN_WAVE"] == "540"
    monkeypatch.delenv("TRUSTMED_BATCH_MIN_WAVE")
    assert "TRUSTMED_BATCH_MIN_WAVE" not in R.child_env({"arm_id": "x"}, ep, n_expected=125)
