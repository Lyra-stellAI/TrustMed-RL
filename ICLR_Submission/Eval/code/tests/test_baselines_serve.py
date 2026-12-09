"""baselines/serve.py — the rendered vLLM command and the endpoint contract
(no GPU, no network)."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C   # noqa: E402
import serve as S    # noqa: E402


@pytest.fixture
def real(monkeypatch):
    monkeypatch.setenv("TRUSTMED_MODELS_DIR", "/models")
    monkeypatch.setenv("TRUSTMED_SFT_HF_REPO", "org/private-sft")
    return C.load_matrix(C.MATRIX)


def test_render_vision_arm(real):
    arm = C.get_arm(real, "qwen3-vl-8b-instruct")
    script = S.render_serve_script(arm, gpus="0")
    assert script.startswith("#!/usr/bin/env bash")
    assert "--served-model-name qwen3-vl-8b-instruct" in script
    assert "--api-key $VLLM_API_KEY" in script and "sk-" not in script
    assert '--limit-mm-per-prompt \'{"image":8}\'' in script
    assert '--mm-processor-kwargs \'{"max_pixels":1003520}\'' in script
    assert "--tensor-parallel-size 1" in script and "--data-parallel-size" not in script
    assert "--enable-prefix-caching" in script and "--max-model-len 32768" in script
    assert 'CUDA_VISIBLE_DEVICES="0"' in script
    assert "Qwen/Qwen3-VL-8B-Instruct" in script


def test_render_tp_dp_and_overrides(real):
    two_b = C.get_arm(real, "trustmed-qwen3-vl-2b-sft-seed1")
    script = S.render_serve_script(two_b)
    assert "--data-parallel-size 2" in script
    assert "vllm serve /models/TrustMed-Qwen3-VL-2B-SFT-seed1" in script, \
        "a resolved local_path wins over the repo"
    assert "vllm serve org/private-sft" in S.render_serve_script(two_b, source="hf")
    big = C.get_arm(real, "qwen3-vl-235b-a22b-instruct-fp8")
    s = S.render_serve_script(big, tp=8)
    assert "--tensor-parallel-size 8" in s and "--quantization fp8" in s


def test_render_docker_and_judge():
    arm = S.judge_arm()
    s = S.render_serve_script(arm, docker=True, gpus="1", served_name=S.JUDGE_SERVED_NAME)
    assert "docker run" in s and "-p 8001:8001" in s and "vllm/vllm-openai:v0.27.1" in s
    assert "--served-model-name MedGemma-27B" in s
    assert "--max-model-len 4096" in s and "--max-num-seqs 256" in s
    assert "--limit-mm-per-prompt" not in s, "a text judge carries no mm flags"
    assert "google/medgemma-27b-text-it" in s


def test_render_default_chat_template_kwargs_when_set(real):
    arm = dict(C.get_arm(real, "qwen3-vl-8b-instruct"))
    arm["serve"] = dict(arm["serve"], default_chat_template_kwargs={"thinking_mode": "off"},
                        reasoning_parser="qwen3")
    s = S.render_serve_script(arm)
    assert '--default-chat-template-kwargs \'{"thinking_mode":"off"}\'' in s
    assert "--reasoning-parser qwen3" in s


def test_model_source_refuses_unresolved_template(real, monkeypatch):
    arm = dict(C.get_arm(real, "qwen3-vl-8b-instruct"))
    arm["hf_repo"], arm["local_path"] = "${NOT_SET_VAR}/x", None
    with pytest.raises(SystemExit):
        S.model_source(arm)


def test_endpoint_contract(real):
    local = S.endpoint_from_matrix(C.get_arm(real, "qwen3-vl-8b-instruct"),
                                   "http://box:8000/v1")
    assert local["schema"] == S.ENDPOINT_SCHEMA
    assert local["served_model_name"] == "qwen3-vl-8b-instruct"
    assert local["doctor_model"] == "qwen3-vl-8b-instruct"
    assert local["api_key_env"] == "VLLM_API_KEY" and local["base_url"] == "http://box:8000/v1"
    api = S.endpoint_from_matrix(C.get_arm(real, "claude-sonnet-5"))
    assert api["base_url"] == "https://api.anthropic.com/v1/"
    assert api["doctor_model"] == "claude-sonnet-5" and api["api_key_env"] == "ANTHROPIC_API_KEY"
    openai = S.endpoint_from_matrix(C.get_arm(real, "gpt-5-mini"))
    assert openai["base_url"] is None and openai["api_key_env"] == "OPENAI_API_KEY"
    with pytest.raises(SystemExit):
        S.endpoint_from_matrix(C.get_arm(real, "qwen3-vl-8b-instruct"))
    assert "sk-" not in json.dumps(local)


def test_root_url():
    assert S.root_url("http://h:8000/v1") == "http://h:8000"
    assert S.root_url("http://h:8000/v1/") == "http://h:8000"
    assert S.root_url("https://api.anthropic.com/v1/") == "https://api.anthropic.com"


def test_render_cli_writes_file(tmp_path, real, monkeypatch):
    out = tmp_path / "s.sh"
    assert S.main(["render", "--arm", "gemma-3-27b-it", "--gpus", "0,1", "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "--tensor-parallel-size 2" in text and "google/gemma-3-27b-it" in text
    assert S.main(["judge", "--render-only", "--out", str(out)]) == 0
    assert "MedGemma-27B" in out.read_text(encoding="utf-8")
