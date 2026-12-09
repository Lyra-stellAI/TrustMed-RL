"""sp_consult_baseline — seed / extra_body reach the request, sp_consult untouched.

    cd code && python -m pytest tests/test_sp_consult_baseline.py -q

No network, no keys: the OpenAI client's `create` is replaced by a stub that
records the kwargs it was called with and returns a usage-bearing reply.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import sp_consult as m                  # noqa: E402
import sp_consult_baseline as sb        # noqa: E402


def _reply(text="ok"):
    return SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3,
                              prompt_tokens_details=None),
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _agent(tmp_path, role, model, captured):
    cfg = m.Config(profiles=Path("x"), out=tmp_path / "run")
    # a base_url makes LLMAgent take the DOCTOR_API_KEY/"EMPTY" branch, so no
    # OPENAI_API_KEY is needed to construct the client
    agent = m.LLMAgent(cfg, role, model, "http://127.0.0.1:1/v1", 0.7,
                       lambda u: None, json_mode=(role == "patient"))

    def create(**kwargs):
        captured.append(kwargs)
        return _reply()

    agent.client.chat.completions.create = create
    return agent


@pytest.fixture(autouse=True)
def _clean():
    sb.uninstall()
    yield
    sb.uninstall()


# --- decorate: the pure request transform ----------------------------------

def test_decorate_doctor_adds_seed_and_merges_extra_body():
    settings = {"doctor_seed": 7, "patient_seed": 9,
                "doctor_extra_body": {"temperature": 0.7, "b": 1}}
    src = {"model": "x", "messages": [], "extra_body": {"a": 0, "b": 0}}
    out = sb.decorate(src, "doctor", settings)
    assert out["seed"] == 7
    assert out["extra_body"] == {"a": 0, "b": 1, "temperature": 0.7}
    assert src == {"model": "x", "messages": [], "extra_body": {"a": 0, "b": 0}}, \
        "decorate must not mutate its input"


def test_decorate_patient_gets_seed_only():
    settings = {"doctor_seed": 7, "patient_seed": 9,
                "doctor_extra_body": {"temperature": 0.7}}
    out = sb.decorate({"model": "x"}, "patient", settings)
    assert out == {"model": "x", "seed": 9}


def test_decorate_unset_settings_is_identity():
    src = {"model": "x", "temperature": 0.7}
    assert sb.decorate(src, "doctor", sb.default_settings()) == src
    assert sb.decorate(src, "patient", sb.default_settings()) == src
    assert sb.decorate(src, "other", {"doctor_seed": 1, "patient_seed": 1,
                                      "doctor_extra_body": {"k": 1}}) == src


def test_parse_extra_body():
    assert sb.parse_extra_body(None) is None
    assert sb.parse_extra_body("") is None
    assert sb.parse_extra_body('{"temperature": 0.7}') == {"temperature": 0.7}
    with pytest.raises(ValueError):
        sb.parse_extra_body("[1, 2]")            # not an object
    with pytest.raises(ValueError):
        sb.parse_extra_body("{not json")


# --- install: the seam in sp_consult.LLMAgent ------------------------------

def test_install_reaches_the_request_for_doctor_only(tmp_path):
    sb.install(doctor_seed=20260814, patient_seed=20260815,
               doctor_extra_body={"temperature": 0.7})
    got_d, got_p = [], []
    doctor = _agent(tmp_path, "doctor", "gpt-5-chat-latest", got_d)
    patient = _agent(tmp_path, "patient", "gpt-4.1-mini", got_p)
    assert doctor.complete([{"role": "user", "content": "hi"}], "PMC1", "history", 1) == "ok"
    assert patient.complete([{"role": "user", "content": "hi"}], "PMC1", "history") == "ok"
    d, p = got_d[0], got_p[0]
    assert d["seed"] == 20260814 and d["extra_body"] == {"temperature": 0.7}
    # sp_consult's own rule stays: the gpt-5 regex skips the top-level kwarg,
    # the temperature the arm wants rides in extra_body instead
    assert "temperature" not in d
    assert d["max_completion_tokens"] == doctor.cfg.max_output_tokens
    assert p["seed"] == 20260815 and "extra_body" not in p
    assert p["response_format"] == {"type": "json_object"}
    assert p["temperature"] == 0.7


def test_install_applies_to_agents_built_before_install(tmp_path):
    got = []
    doctor = _agent(tmp_path, "doctor", "Qwen/Qwen3-VL-8B-Instruct", got)
    sb.install(doctor_seed=1)
    doctor.complete([{"role": "user", "content": "hi"}], "PMC1", "workup", 2)
    assert got[0]["seed"] == 1 and got[0]["temperature"] == 0.7


def test_install_is_idempotent_and_uninstall_restores(tmp_path):
    orig = m.LLMAgent._create
    sb.install(doctor_seed=1)
    patched = m.LLMAgent._create
    sb.install(doctor_seed=2)                 # second install: no double wrap
    assert m.LLMAgent._create is patched
    assert sb.SETTINGS["doctor_seed"] == 2
    sb.uninstall()
    assert m.LLMAgent._create is orig
    got = []
    _agent(tmp_path, "doctor", "x", got).complete(
        [{"role": "user", "content": "hi"}], "PMC1", "workup", 2)
    assert "seed" not in got[0] and "extra_body" not in got[0]


def test_usage_ledger_unchanged_by_the_wrapper(tmp_path):
    rows = []
    cfg = m.Config(profiles=Path("x"), out=tmp_path / "run")
    agent = m.LLMAgent(cfg, "doctor", "gpt-4.1-mini", "http://127.0.0.1:1/v1",
                       0.7, rows.append)
    agent.client.chat.completions.create = lambda **kw: _reply()
    sb.install(doctor_seed=3)
    agent.complete([{"role": "user", "content": "hi"}], "PMC9", "workup", 4)
    assert rows[0]["pmcid"] == "PMC9" and rows[0]["input_tokens"] == 10
    assert rows[0]["agent"] == "doctor" and rows[0]["step"] == 4


# --- main: the standalone CLI splits its flags from sp_consult's -----------

def test_main_splits_flags_and_installs(monkeypatch, tmp_path):
    seen = {}

    def fake_main():
        seen["argv"] = list(sys.argv)
        seen["settings"] = dict(sb.SETTINGS)

    monkeypatch.setattr(m, "main", fake_main)
    rc = sb.main(["--doctor-seed", "5", "--doctor-extra-body", '{"k": 1}',
                  "--profiles", "p.parquet", "--out", str(tmp_path),
                  "--doctor-model", "x"])
    assert rc == 0
    assert seen["argv"] == ["sp_consult.py", "--profiles", "p.parquet",
                            "--out", str(tmp_path), "--doctor-model", "x"]
    assert seen["settings"]["doctor_seed"] == 5
    assert seen["settings"]["doctor_extra_body"] == {"k": 1}


def test_main_refuses_bad_extra_body(monkeypatch):
    monkeypatch.setattr(m, "main", lambda: (_ for _ in ()).throw(
        AssertionError("must not run")))
    assert sb.main(["--doctor-extra-body", "[1]", "--profiles", "p"]) == 2


# --- key pool / prompt_cache_key / price overrides (2026-09-12) ---------------

def test_key_pool_from_env_dedupes_and_ignores_blanks():
    assert sb.key_pool_from_env({"OPENAI_API_KEY_POOL": " k1, k2 ,,k1, k3 "}) == ["k1", "k2", "k3"]
    assert sb.key_pool_from_env({}) == []


def test_key_index_is_sticky_and_spreads():
    assert sb.key_index("PMC123", 4) == sb.key_index("PMC123", 4)
    seen = {sb.key_index(f"PMC{i}", 4) for i in range(200)}
    assert seen == {0, 1, 2, 3}
    with pytest.raises(ValueError):
        sb.key_index("PMC1", 0)


def test_route_is_inert_without_pool_episode_or_openai_endpoint():
    src = {"model": "gpt-5", "messages": []}
    assert sb.route(src, "PMC1", 0, True) == (src, None)
    assert sb.route(src, None, 3, True) == (src, None)
    assert sb.route(src, "PMC1", 3, False) == (src, None)
    out, idx = sb.route(src, "PMC1", 3, True)
    assert idx == sb.key_index("PMC1", 3)
    assert out["extra_body"] == {"prompt_cache_key": "PMC1"}
    assert "extra_body" not in src, "pure: the caller's kwargs are untouched"


def test_pooled_request_uses_the_episode_key_for_doctor_and_patient(tmp_path, monkeypatch):
    made = []

    class FakeClient:
        def __init__(self, api_key=None, timeout=None, max_retries=0, base_url=None):
            self.api_key, self.timeout, self.max_retries = api_key, timeout, max_retries
            self.base_url = base_url or "https://api.openai.com/v1/"
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            made.append((self.api_key, kwargs))
            return _reply()

    monkeypatch.setattr(m, "OpenAI", FakeClient)
    cfg = m.Config(profiles=Path("x"), out=tmp_path / "run")
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    doctor = m.LLMAgent(cfg, "doctor", "gpt-5", None, 0.7, lambda u: None)
    patient = m.LLMAgent(cfg, "patient", "gpt-4.1-mini", None, 0.7, lambda u: None, json_mode=True)
    sb.install(doctor_seed=1, patient_seed=1, doctor_extra_body={"service_tier": "flex"},
               key_pool=["kA", "kB", "kC"])
    assert sb.SETTINGS["key_pool_size"] == 3
    doctor.complete([{"role": "user", "content": "x"}], "PMC77", "text", 1)
    patient.complete([{"role": "user", "content": "x"}], "PMC77", "text")
    want = ["kA", "kB", "kC"][sb.key_index("PMC77", 3)]
    assert [k for k, _ in made] == [want, want], "doctor and patient of one episode share the account"
    dk, pk = made[0][1], made[1][1]
    assert dk["extra_body"] == {"service_tier": "flex", "prompt_cache_key": "PMC77"}
    assert dk["seed"] == 1 and "temperature" not in dk, "gpt-5: no temperature, seed from the pass"
    assert pk["extra_body"] == {"prompt_cache_key": "PMC77"} and pk["seed"] == 1
    assert all(c.max_retries == 0 and c.timeout == cfg.timeout for c in
               [v for v in sb._CLIENTS.values()]), "pool clients keep sp_consult's transport contract"
    # a second episode may land elsewhere, but stays sticky
    doctor.complete([{"role": "user", "content": "x"}], "PMC78", "text", 1)
    doctor.complete([{"role": "user", "content": "x"}], "PMC78", "text", 2)
    assert made[2][0] == made[3][0] == ["kA", "kB", "kC"][sb.key_index("PMC78", 3)]


def test_pool_leaves_a_vllm_endpoint_alone(tmp_path):
    captured = []
    agent = _agent(tmp_path, "doctor", "local-model", captured)      # base_url 127.0.0.1
    sb.install(doctor_seed=5, key_pool=["kA", "kB"])
    agent.complete([{"role": "user", "content": "x"}], "PMC1", "text", 1)
    assert captured and captured[0]["seed"] == 5
    assert "prompt_cache_key" not in (captured[0].get("extra_body") or {})


def test_price_overrides_patch_the_ledger_and_uninstall_restores(tmp_path):
    before = dict(m.PRICE)
    assert "gpt-5" not in before
    sb.install(price_overrides={"gpt-5": (0.625, 0.0625, 5.0), "gpt-4o": (1.0, 1.0, 1.0)})
    assert m.PRICE["gpt-5"] == (0.625, 0.0625, 5.0) and m.PRICE["gpt-4o"] == (1.0, 1.0, 1.0)
    assert sb.SETTINGS["price_overrides"] == {"gpt-5": [0.625, 0.0625, 5.0], "gpt-4o": [1.0, 1.0, 1.0]}
    sb.uninstall()
    assert dict(m.PRICE) == before
    with pytest.raises(ValueError):
        sb.price_overrides_from_env({"TRUSTMED_PRICE_OVERRIDES": "{\"gpt-5\": [1, 2]}"})
    assert sb.price_overrides_from_env({"TRUSTMED_PRICE_OVERRIDES": " "}) is None


# --- the batch gateway seam (2026-09-12) -------------------------------------

def test_doctor_batch_routes_doctor_only_and_keeps_the_patient_live(tmp_path, monkeypatch):
    made = []

    class FakeClient:
        def __init__(self, api_key=None, timeout=None, max_retries=0, base_url=None):
            self.api_key = api_key
            self.base_url = base_url or "https://api.openai.com/v1/"
            self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

        def _create(self, **kwargs):
            made.append(("live", self.api_key, kwargs))
            return _reply()

    class FakeGateway:
        def __init__(self):
            self.calls = []

        def submit(self, key_idx, kwargs):
            self.calls.append((key_idx, kwargs))
            return _reply("from-batch")

        def stop(self):
            pass

    monkeypatch.setattr(m, "OpenAI", FakeClient)
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    cfg = m.Config(profiles=Path("x"), out=tmp_path / "run")
    doctor = m.LLMAgent(cfg, "doctor", "gpt-4o", None, 0.7, lambda u: None)
    patient = m.LLMAgent(cfg, "patient", "gpt-4.1-mini", None, 0.7, lambda u: None, json_mode=True)
    gw = FakeGateway()
    sb.install(doctor_seed=3, patient_seed=3, key_pool=["kA", "kB"], gateway=gw)
    assert sb.SETTINGS["doctor_batch"] is True
    text = doctor.complete([{"role": "user", "content": "x"}], "PMC5", "text", 1)
    patient.complete([{"role": "user", "content": "x"}], "PMC5", "text")
    assert text == "from-batch"
    assert len(gw.calls) == 1 and gw.calls[0][0] == sb.key_index("PMC5", 2)
    assert gw.calls[0][1]["seed"] == 3 and gw.calls[0][1]["extra_body"] == {"prompt_cache_key": "PMC5"}
    assert [k for k, _, _ in made] == ["live"], "the patient never touches the gateway"
    sb.uninstall()
    assert sb.SETTINGS["doctor_batch"] is False


def test_doctor_batch_env_flag_parsing():
    assert sb.doctor_batch_from_env({"TRUSTMED_DOCTOR_BATCH": "1"}) is True
    assert sb.doctor_batch_from_env({"TRUSTMED_DOCTOR_BATCH": "0"}) is False
    assert sb.doctor_batch_from_env({}) is False
