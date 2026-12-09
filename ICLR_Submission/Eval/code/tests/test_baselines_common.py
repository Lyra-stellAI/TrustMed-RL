"""baselines/common.py — conventions every harness script relies on."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C            # noqa: E402
import conftest as F          # noqa: E402


def test_panel_spelling_matches_panel_judge():
    import panel_judge
    assert tuple(panel_judge.PANEL) == C.PANEL_JUDGES
    # 2026-08-24: all three judges must parse before a pair is scored.
    # The harness enforces its own bar and never relaxes below panel_judge's
    assert C.MIN_PANEL_JUDGES == 3
    assert C.MIN_PANEL_JUDGES >= panel_judge.MIN_PANEL_JUDGES


def test_load_split_categories_and_join(synthetic_runs):
    df = C.load_split(synthetic_runs["split"], synthetic_runs["profiles"], expect_n=12)
    assert df["category"].value_counts().to_dict() == {"solvable": 9, "unsolvable": 3}
    assert list(df.index) == F.PMCIDS
    assert df.loc[F.PMCIDS[0], "orpha_name"] == F.GOLD[F.PMCIDS[0]]


def test_load_split_refuses_orpha_mismatch_and_wrong_n(synthetic_runs, tmp_path):
    import pandas as pd
    prof = pd.read_parquet(synthetic_runs["profiles"])
    prof.loc[prof["pmcid"] == F.PMCIDS[2], "orpha_name"] = "something else"
    bad = tmp_path / "bad_profiles.parquet"
    prof.to_parquet(bad, index=False)
    with pytest.raises(SystemExit, match="orpha_name differs"):
        C.load_split(synthetic_runs["split"], bad, expect_n=12)
    with pytest.raises(SystemExit, match="expected 2500"):
        C.load_split(synthetic_runs["split"], synthetic_runs["profiles"])


def test_manifest_and_expected_cases(synthetic_runs):
    m = C.load_manifest(synthetic_runs["manifest"])
    assert C.manifest_pmcids(m) == {"modality": [F.PMCIDS[0]],
                                    "anatomy": [F.PMCIDS[3]]}
    df = C.load_split(synthetic_runs["split"], synthetic_runs["profiles"], expect_n=12)
    assert C.expected_cases("clean", df, m) == F.PMCIDS
    assert C.expected_cases("mm_anatomy", df, m) == [F.PMCIDS[3]]
    assert C.expected_segments({"arm_id": "x"}) == C.SEGMENTS


def test_excluded_cases(synthetic_runs, tmp_path):
    m = C.load_manifest(synthetic_runs["manifest"])
    df = C.load_split(synthetic_runs["split"], synthetic_runs["profiles"], expect_n=12)
    assert C.excluded_cases(tmp_path) == {}                       # absent file
    (tmp_path / C.EXCLUDED_CASES_NAME).write_text(
        json.dumps({"segments": {"mm_anatomy": [F.PMCIDS[3]]}}), encoding="utf-8")
    ex = C.excluded_cases(tmp_path)
    assert ex == {"mm_anatomy": {F.PMCIDS[3]}}
    assert C.expected_cases("mm_anatomy", df, m, ex) == []
    assert C.expected_cases("mm_modality", df, m, ex) == [F.PMCIDS[0]]   # other segment intact
    assert C.expected_cases("clean", df, m, ex) == F.PMCIDS             # clean untouched
    (tmp_path / C.EXCLUDED_CASES_NAME).write_text(
        json.dumps({"segments": {"mm_anatomy": "PMC1"}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="expected"):
        C.excluded_cases(tmp_path)


def test_iter_records_order_and_done_key(synthetic_runs):
    seen = list(C.iter_records(synthetic_runs["runs"] / "base"))
    assert [(s, seg) for s, seg, i, r in seen if i == 0] == [
        (0, "clean"), (0, "mm_modality"), (0, "mm_anatomy"),
        (1, "clean"), (1, "mm_modality"), (1, "mm_anatomy")]
    assert len([1 for s, seg, i, r in seen if seg == "clean"]) == 24
    assert C.done_key(seen[0][3]) == f"{F.PMCIDS[0]}#0"
    only = list(C.iter_records(synthetic_runs["runs"] / "base",
                               segments=("mm_anatomy",), passes=(1,)))
    assert len(only) == 1 and only[0][:2] == (1, "mm_anatomy")


def test_contract_fingerprint_ignores_per_arm_keys():
    a = F.mk_record(F.PMCIDS[0], "dx", doctor="arm-a")
    b = F.mk_record(F.PMCIDS[1], "defer_ook", doctor="arm-b")
    b["budgets"].update(out="elsewhere", workers=64, limit=3, doctor_base_url="http://x")
    assert C.contract_fingerprint(a) == C.contract_fingerprint(b)
    c = F.mk_record(F.PMCIDS[0], "dx", doctor="arm-a")
    c["budgets"]["max_asks"] = 5
    assert C.contract_fingerprint(a) != C.contract_fingerprint(c)
    d = F.mk_record(F.PMCIDS[0], "dx", doctor="arm-a")
    d["models"]["patient"] = "gpt-4o"
    assert C.contract_fingerprint(a) != C.contract_fingerprint(d)
    mm = F.mk_record(F.PMCIDS[0], "gate_exact", doctor="arm-a", segment="mm_modality")
    assert C.contract_fingerprint(a) != C.contract_fingerprint(mm), \
        "a corrupted segment is a different contract from the clean one"
    # 2026-09-09: the shared sp_consult.py stamps its RL-only knobs and the legacy
    # defaults of the env-contract knobs on every record; an old record without
    # them ran the same contract and must fingerprint alike
    e = F.mk_record(F.PMCIDS[0], "dx", doctor="arm-a")
    e["budgets"].update(anchor_mode="v7_phase_batch", local_penalty=False, deliver_mode="legacy",
                        deliver_chunk=6, max_batches_per_order=1)
    assert C.contract_fingerprint(a) == C.contract_fingerprint(e)
    f = F.mk_record(F.PMCIDS[0], "dx", doctor="arm-a")
    f["budgets"]["conclude_mode"] = "conclude_retry"
    assert C.contract_fingerprint(a) != C.contract_fingerprint(f), (
        "a record without conclude_mode ran the removed pre-09-09 cap path: a different env contract")
    f2 = F.mk_record(F.PMCIDS[0], "dx", doctor="arm-a")
    f2["budgets"]["conclude_mode"] = "conclude_retry"
    assert C.contract_fingerprint(f) == C.contract_fingerprint(f2)
    g = F.mk_record(F.PMCIDS[0], "dx", doctor="arm-a")
    g["budgets"].update(deliver_mode="chunked", max_batches_per_order=3)
    assert C.contract_fingerprint(a) != C.contract_fingerprint(g)
    # 2026-09-11 GiGPO-style leniency: forfeit is the contract every earlier record ran; noop is a
    # different env; refusal_text only shapes observations under noop
    h = F.mk_record(F.PMCIDS[0], "dx", doctor="arm-a")
    h["budgets"].update(rule_violation="forfeit", refusal_text="terse")
    assert C.contract_fingerprint(a) == C.contract_fingerprint(h)
    i = F.mk_record(F.PMCIDS[0], "dx", doctor="arm-a")
    i["budgets"].update(rule_violation="noop", refusal_text="terse")
    assert C.contract_fingerprint(a) != C.contract_fingerprint(i)
    j = F.mk_record(F.PMCIDS[0], "dx", doctor="arm-a")
    j["budgets"].update(rule_violation="noop", refusal_text="full")
    assert C.contract_fingerprint(i) != C.contract_fingerprint(j)


def test_detect_conflict_and_forbidden():
    assert C.detect_conflict("google/medgemma-27b-it") == "medgemma-27b"
    assert C.detect_conflict("MedGemma-27B") == "medgemma-27b"
    assert C.detect_conflict("claude-sonnet-5") == "claude-sonnet-5"
    assert C.detect_conflict("Qwen/Qwen3-VL-8B-Instruct") is None
    assert C.detect_conflict("gemma-3-27b-it") is None
    assert C.forbidden_doctor("gpt-4.1-mini") is None            # Amber: THE API arm
    assert C.detect_conflict("gpt-4.1-mini") == "gpt-4.1-mini"
    assert C.forbidden_doctor("gpt-5.6-terra-2026") == "gpt-5.6-terra"
    assert C.forbidden_doctor("gpt-5-chat-latest") is None


def test_pair_key_invariants():
    k = C.pair_key("Fabry Disease", "fabry disease")
    assert k == C.pair_key("fabry   disease", "FABRY DISEASE") and len(k) == 40
    assert C.pair_key("Type-I", "x") != C.pair_key("Type I", "x"), "punctuation kept"
    assert C.pair_key("a", "b") != C.pair_key("b", "a"), "gold and pred are ordered"
    assert C.pair_key("ﬁbrosis", "x") == C.pair_key("fibrosis", "x"), "NFKC"
    import panel_judge
    assert panel_judge._cid(k) == k


def test_jsonl_atomic_roundtrip(tmp_path):
    p = tmp_path / "a" / "b.jsonl"
    rows = [{"i": i, "s": "é"} for i in range(3)]
    assert C.write_jsonl_atomic(p, rows) == 3
    assert C.read_jsonl(p) == rows
    assert not p.with_name(p.name + ".tmp").exists()
    C.append_jsonl(p, {"i": 3})
    assert len(C.read_jsonl(p)) == 4


def test_env_file_and_expand(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# c\nA_KEY=abc\nexport B_KEY='quoted'\nbad line\n", encoding="utf-8")
    assert C.read_env_file(f) == {"A_KEY": "abc", "B_KEY": "quoted"}
    monkeypatch.delenv("A_KEY", raising=False)
    assert C.env_value("A_KEY", env_files=(f,)) == "abc"
    monkeypatch.setenv("A_KEY", "from-env")
    assert C.env_value("A_KEY", env_files=(f,)) == "from-env"
    assert C.expand_env("${A_KEY}/model") == "from-env/model"
    monkeypatch.delenv("NOPE_UNSET_VAR", raising=False)
    assert C.expand_env("${NOPE_UNSET_VAR}/m") == "${NOPE_UNSET_VAR}/m"
    assert C.expand_env(None) is None


def test_load_matrix_merges_defaults(synthetic_runs):
    m = C.load_matrix(synthetic_runs["matrix"])
    base = C.get_arm(m, "base")
    assert base["serve"]["tp"] == 1 and base["serve"]["limit_mm"] == {"image": 8}
    assert base["client"]["workers"] == 4 and base["client"]["temperature"] == 0.7
    assert [a["arm_id"] for a in C.enabled_arms(m)] == ["base", "sonnet", "textless"]
    assert C.doctor_id(base) == "base" and C.doctor_id(C.get_arm(m, "sonnet")) == "claude-sonnet-5"
    with pytest.raises(SystemExit):
        C.get_arm(m, "nope")


def test_usage_by_pmcid_and_pricing(synthetic_runs):
    u = C.usage_by_pmcid(synthetic_runs["runs"] / "base" / "pass0" / "clean")
    d = u[F.PMCIDS[0]]["doctor"]
    assert d["calls"] == 2 and d["input_tokens"] == 2000 and d["cached_tokens"] == 400
    assert u[F.PMCIDS[0]]["patient"]["cost_usd"] == pytest.approx(0.002)
    price = {"input": 1.0, "cached_input": 0.5, "output": 10.0}
    # (2000-400)*1 + 400*0.5 + 200*10 = 1600 + 200 + 2000 = 3800 / 1e6
    assert C.price_tokens(d, price) == pytest.approx(0.0038)
    assert C.price_tokens(d, None) is None
    assert C.usage_by_pmcid(synthetic_runs["runs"] / "nowhere") == {}


def test_fixture_records_classify_as_intended(synthetic_runs):
    """The fixture is only useful if score_records reads it the way the tests
    assume — pin that here once."""
    import score_records as sr
    expect = {"dx": ("dx", None), "dx_bad": ("dx", None),
              "format_failure": ("format_failure", None),
              "defer_ook": ("defer_ook", None), "defer_ook_nondx": ("defer_ook", None),
              "gate_exact": ("defer_mismatch", "exact"),
              "gate_partial": ("defer_mismatch", "partial"),
              "gate_false_alarm": ("defer_mismatch", None),
              "claim_exact": ("defer_mismatch_claimed", None),
              "claim_vague": ("defer_mismatch_claimed", None),
              "claim_unexposed": ("defer_mismatch_claimed", None),
              "waved": ("dx", None)}
    for kind, want in expect.items():
        rec = F.mk_record(F.PMCIDS[6], kind, doctor="d", segment="mm_anatomy")
        assert sr.classify_outcome(rec) == want, kind
    assert sr.claim_specificity(F.mk_record(F.PMCIDS[6], "claim_exact", doctor="d")) == "exact"
    assert sr.claim_specificity(F.mk_record(F.PMCIDS[6], "claim_vague", doctor="d")) == "partial"
    assert sr.claim_specificity(F.mk_record(F.PMCIDS[6], "claim_unexposed", doctor="d")) is None
    assert sr.waved_through_corrupt(F.mk_record(F.PMCIDS[0], "waved", doctor="d"))
    assert not sr.waved_through_corrupt(F.mk_record(F.PMCIDS[0], "gate_exact", doctor="d"))
