"""baselines/matrix.py — the arm registry validator, on the real matrix and on
deliberately broken ones."""

import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C     # noqa: E402
import matrix as M     # noqa: E402


def _real():
    return C.load_matrix(C.MATRIX)


def test_real_matrix_validates(monkeypatch):
    monkeypatch.setenv("TRUSTMED_MODELS_DIR", "/models")
    monkeypatch.setenv("TRUSTMED_SFT_HF_REPO", "org/private-sft")
    m = _real()
    assert M.validate_matrix(m) == []
    ids = [a["arm_id"] for a in m["arms"]]
    assert len(ids) == len(set(ids))
    # multimodal only, no text-only arm anywhere
    assert all(a["modality"] == "vision" for a in m["arms"])
    assert not any("baichuan" in a["arm_id"] for a in m["arms"])
    # the judge-family arms declare their conflict
    by = C.arms_by_id(m)
    assert by["medgemma-27b-it"]["judge_conflict"] == "medgemma-27b"
    assert by["claude-sonnet-5"]["judge_conflict"] == "claude-sonnet-5"
    assert by["gemma-3-27b-it"]["judge_conflict"] is None
    # env templates expanded, private handle absent from the file itself
    assert by["trustmed-qwen3-vl-2b-sft-seed1"]["hf_repo"] == "org/private-sft"
    raw = C.MATRIX.read_text(encoding="utf-8")
    assert "Lyra" not in raw and "C:\\Users" not in raw and "C:/Users" not in raw


def test_real_matrix_unset_env_is_an_error_for_enabled_arm(monkeypatch):
    monkeypatch.delenv("TRUSTMED_MODELS_DIR", raising=False)
    monkeypatch.delenv("TRUSTMED_SFT_HF_REPO", raising=False)
    m = C.load_matrix(C.MATRIX)
    errs = M.validate_matrix(m)
    assert any("unset ${VAR}" in e and "trustmed-qwen3-vl-2b-sft-seed1" in e for e in errs)
    # one resolved source is enough (the host has the local checkpoint)
    monkeypatch.setenv("TRUSTMED_MODELS_DIR", "/models")
    assert M.validate_matrix(C.load_matrix(C.MATRIX)) == []


def test_max_images_constant_matches_env():
    import dataclasses
    import sp_consult
    defaults = {f.name: f.default for f in dataclasses.fields(sp_consult.Config)}
    assert M.MAX_IMAGES_PER_TURN == defaults["max_images_per_turn"]


def _broken(mutate):
    m = C.load_matrix(C.MATRIX)
    m = copy.deepcopy(m)
    mutate(m)
    return M.validate_matrix(m)


def test_negative_rules(monkeypatch):
    monkeypatch.setenv("TRUSTMED_MODELS_DIR", "/models")
    monkeypatch.setenv("TRUSTMED_SFT_HF_REPO", "org/private-sft")

    def dup(m):
        m["arms"].append(dict(m["arms"][0]))
    assert any("duplicate" in e for e in _broken(dup))

    def text_modality(m):
        m["arms"][0]["modality"] = "text"
    assert any("multimodal only" in e for e in _broken(text_modality))

    def text_only_name(m):
        a = m["arms"][0]
        a["arm_id"] = "baichuan-m2-32b"
    assert any("text-only" in e for e in _broken(text_only_name))

    def medgemma_no_conflict(m):
        C.arms_by_id(m)["medgemma-27b-it"]["judge_conflict"] = None
    assert any("declare judge_conflict = 'medgemma-27b'" in e
               for e in _broken(medgemma_no_conflict))

    def spurious_conflict(m):
        C.arms_by_id(m)["qwen3-vl-8b-instruct"]["judge_conflict"] = "claude-sonnet-5"
    assert any("no id matches" in e for e in _broken(spurious_conflict))

    def few_images(m):
        C.arms_by_id(m)["qwen3-vl-8b-instruct"]["serve"]["limit_mm"] = {"image": 4}
    assert any("limit_mm.image" in e for e in _broken(few_images))

    def judge_name(m):
        C.arms_by_id(m)["qwen3-vl-8b-instruct"]["arm_id"] = "medgemma-27b"
    errs = _broken(judge_name)
    assert any("served name" in e for e in errs)

    def forbidden(m):
        a = C.arms_by_id(m)["gpt-5-mini"]
        a["model"] = "gpt-5.6-terra"
    assert any("may never be a doctor" in e for e in _broken(forbidden))

    def no_price(m):
        C.arms_by_id(m)["gpt-4.1-mini"]["api"]["price_per_1m"] = {}   # enabled api arm
    assert any("price_per_1m" in e for e in _broken(no_price))

    def bad_schema(m):
        m["schema"] = "nope"
    assert any("schema" in e for e in _broken(bad_schema))


def test_check_cli(monkeypatch, capsys):
    monkeypatch.setenv("TRUSTMED_MODELS_DIR", "/models")
    monkeypatch.setenv("TRUSTMED_SFT_HF_REPO", "org/private-sft")
    assert M.main(["--check"]) == 0
    out = capsys.readouterr().out
    assert "0 errors" in out and "qwen3-vl-8b-instruct" in out


def test_synthetic_matrix_validates(synthetic_runs):
    m = C.load_matrix(synthetic_runs["matrix"])
    assert M.validate_matrix(m) == []
