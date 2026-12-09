"""Baseline-experiment entry point — sp_consult plus per-pass decode seeds and a
provider `extra_body` for the doctor, WITHOUT modifying sp_consult.py.

    python sp_consult_baseline.py --doctor-seed 20260814 --patient-seed 20260814 \
        --doctor-extra-body '{"temperature": 0.7}' \
        --profiles ... --out ... --doctor-model ...      # every sp_consult flag

WHY A SEPARATE MODULE. `sp_consult.py` is the frozen environment: every number
in the paper is produced by the bytes that file has today, and it is shared
with the SFT/RL tooling, so the baseline experiment does not edit it. What the
experiment needs on top is small and request-level only:

  * a decode `seed` per eval pass (protocol: pass s uses 20260814+s for the
    doctor and the standardized patient; vLLM and OpenAI honour it, Anthropic's
    OpenAI-compatible layer ignores it — recorded either way);
  * a provider `extra_body` for the doctor — the temperature the gpt-5 regex in
    `LLMAgent.complete` deliberately skips, a `reasoning_effort`, a
    `chat_template_kwargs` — never for the patient.

Both ride through the ONE line every request passes: `LLMAgent._create`, the
seam `collect_sft`'s BatchGateway and the DashScope escalation already use.
`install()` rebinds it to a decorator that merges the settings into the kwargs
by ROLE (`LLMAgent.name` is "doctor" or "patient") and hands them to the
original. The retry loop, the usage ledger, prompts, budgets — all sp_consult's,
byte for byte; the two seeds and the extra_body are provenance the RUNNER
records beside the trajectories (arm.json / run_manifest.json).

Two more request-level facilities, 2026-09-12 (Amber: "use my five api keys ...
to accelerate the parallelism", "batch API + prompt caching"), both OFF unless
their environment variable is set, so every earlier run is reproduced byte for
byte:

  * `OPENAI_API_KEY_POOL` = comma-separated OpenAI keys (several accounts). Every
    request an episode makes to api.openai.com -- doctor AND patient -- goes to
    ONE key chosen by a hash of the pmcid (`key_index`), so an account's prompt
    cache sees the whole conversation of that episode while episodes spread
    evenly over the accounts' rate limits. Requests to any other base_url (a
    vLLM box) are untouched. Pooled requests also carry
    `prompt_cache_key=<pmcid>` (OpenAI's cache-routing hint). The keys never
    enter a file; the runner records only the pool SIZE.
  * `TRUSTMED_PRICE_OVERRIDES` = JSON {model: [input, cached_input, output]} in
    $ per 1M tokens, patched into `sp_consult.PRICE` so the per-call
    `cost_usd` ledger prices a Flex-tier gpt-5 at the Flex rate (the tier itself
    rides in the doctor's extra_body: {"service_tier": "flex"}).
  * `TRUSTMED_DOCTOR_BATCH=1`: doctor requests to api.openai.com go through
    `batch_gateway.BatchGateway` -- every episode in flight posts its next turn,
    the gateway ships the round as Batch-API jobs (one per pooled account, half
    the live price), and wakes the threads with the same ChatCompletion objects
    the live call returns. The patient stays live. Needs `--workers` >= the
    episodes left in the segment, otherwise a round is split into several waves.
    Tuning: TRUSTMED_BATCH_IDLE_S (wave closes this long after the last request),
    TRUSTMED_BATCH_POLL_S, TRUSTMED_BATCH_MAX_MB (input file cap).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:            # so it also works when invoked by path
    sys.path.insert(0, str(HERE))

import sp_consult  # noqa: E402


def default_settings() -> dict[str, Any]:
    return {"doctor_seed": None, "patient_seed": None, "doctor_extra_body": None,
            "key_pool_size": 0, "price_overrides": None, "doctor_batch": False}


SETTINGS: dict[str, Any] = default_settings()
_ORIG_CREATE = None                      # sp_consult.LLMAgent._create before install
_ORIG_COMPLETE = None                    # sp_consult.LLMAgent.complete before install
_ORIG_PRICES: dict[str, tuple | None] = {}   # PRICE entries replaced by an override (uninstall restores)
_POOL: list[str] = []                    # OPENAI_API_KEY_POOL keys, in order
_CLIENTS: dict[tuple, Any] = {}          # (key index, timeout) -> OpenAI client
_CLIENTS_LOCK = threading.Lock()
_TLS = threading.local()                 # .pmcid of the episode the current thread is serving
_GATEWAY = None                          # batch_gateway.BatchGateway when TRUSTMED_DOCTOR_BATCH=1
_DEFAULT_CLIENTS: dict[float, Any] = {}  # timeout -> OpenAI client on the environment's key (no pool)
OPENAI_API_HOST = "https://api.openai.com"


def doctor_batch_from_env(env: dict | None = None) -> bool:
    raw = (env if env is not None else os.environ).get("TRUSTMED_DOCTOR_BATCH", "") or ""
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _batch_tuning(env: dict | None = None) -> dict[str, float]:
    import batch_gateway as bg
    e = env if env is not None else os.environ
    return {"idle_s": float(e.get("TRUSTMED_BATCH_IDLE_S") or bg.WAVE_IDLE_S),
            "poll_s": float(e.get("TRUSTMED_BATCH_POLL_S") or bg.POLL_S),
            "max_bytes": int(float(e.get("TRUSTMED_BATCH_MAX_MB") or bg.MAX_BYTES / 1e6) * 1e6),
            # a round is one wave only if (almost) every live episode has posted: wait for
            # TRUSTMED_BATCH_MIN_WAVE requests, but never longer than TRUSTMED_BATCH_MAX_IDLE_S
            "min_wave": int(e.get("TRUSTMED_BATCH_MIN_WAVE") or 1),
            "max_idle_s": float(e.get("TRUSTMED_BATCH_MAX_IDLE_S")) if e.get("TRUSTMED_BATCH_MAX_IDLE_S") else None}


def key_pool_from_env(env: dict | None = None) -> list[str]:
    """OPENAI_API_KEY_POOL -> the distinct keys, in order ([] when unset)."""
    raw = (env if env is not None else os.environ).get("OPENAI_API_KEY_POOL", "") or ""
    out: list[str] = []
    for k in (x.strip() for x in raw.split(",")):
        if k and k not in out:
            out.append(k)
    return out


def price_overrides_from_env(env: dict | None = None) -> dict[str, tuple] | None:
    """TRUSTMED_PRICE_OVERRIDES -> {model: (input, cached_input, output)} or None."""
    raw = (env if env is not None else os.environ).get("TRUSTMED_PRICE_OVERRIDES", "") or ""
    if not raw.strip():
        return None
    try:
        obj = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"TRUSTMED_PRICE_OVERRIDES is not JSON: {e}") from None
    if not isinstance(obj, dict):
        raise ValueError("TRUSTMED_PRICE_OVERRIDES must be a JSON object {model: [in, cached, out]}")
    out: dict[str, tuple] = {}
    for model, triple in obj.items():
        if not (isinstance(triple, (list, tuple)) and len(triple) == 3):
            raise ValueError(f"TRUSTMED_PRICE_OVERRIDES[{model!r}] must be [input, cached_input, output]")
        out[str(model)] = tuple(float(x) for x in triple)
    return out


def key_index(pmcid: str, n: int) -> int:
    """Sticky, deterministic: the account an episode's requests all go to."""
    if n <= 0:
        raise ValueError("empty key pool")
    return int(hashlib.sha1(str(pmcid).encode("utf-8")).hexdigest(), 16) % n


def is_openai_api(client: Any) -> bool:
    """True for the public OpenAI endpoint (the only place the pool applies)."""
    return str(getattr(client, "base_url", "") or "").startswith(OPENAI_API_HOST)


def _client_for(idx: int, timeout: float) -> Any:
    """A pooled client for idx >= 0; for -1 (no pool) a client on the
    environment's own key, cached per timeout."""
    if idx >= 0:
        return _pool_client(idx, timeout)
    key = float(timeout)
    with _CLIENTS_LOCK:
        client = _DEFAULT_CLIENTS.get(key)
        if client is None:
            client = sp_consult.OpenAI(timeout=key, max_retries=0)
            _DEFAULT_CLIENTS[key] = client
    return client


def _pool_client(idx: int, timeout: float) -> Any:
    """One OpenAI client per (key, timeout); max_retries=0 like sp_consult's own
    client -- the retry loop stays LLMAgent.complete's."""
    key = (idx, float(timeout))
    with _CLIENTS_LOCK:
        client = _CLIENTS.get(key)
        if client is None:
            client = sp_consult.OpenAI(api_key=_POOL[idx], timeout=float(timeout), max_retries=0)
            _CLIENTS[key] = client
    return client


def decorate(kwargs: dict, role: str, settings: dict) -> dict:
    """The request kwargs with this role's seed / extra_body merged in.

    Pure: returns a new dict, never touches `kwargs`. The doctor gets `seed`
    and `extra_body` (merged over whatever extra_body was already there, the
    arm's values winning); the patient gets `seed` only; any other role is
    returned unchanged."""
    out = dict(kwargs)
    if role == "doctor":
        if settings.get("doctor_seed") is not None:
            out["seed"] = int(settings["doctor_seed"])
        extra = settings.get("doctor_extra_body")
        if extra:
            merged = dict(kwargs.get("extra_body") or {})
            merged.update(extra)
            out["extra_body"] = merged
    elif role == "patient":
        if settings.get("patient_seed") is not None:
            out["seed"] = int(settings["patient_seed"])
    return out


def route(kwargs: dict, pmcid: str | None, pool_size: int,
          pooled_endpoint: bool) -> tuple[dict, int | None]:
    """Pure: (request kwargs, key index or None). The pool applies when it is
    non-empty, the request targets api.openai.com and the episode is known;
    a pooled request also carries prompt_cache_key=<pmcid>."""
    if pool_size <= 0 or pmcid is None or not pooled_endpoint:
        return kwargs, None
    out = dict(kwargs)
    extra = dict(out.get("extra_body") or {})
    extra.setdefault("prompt_cache_key", str(pmcid))
    out["extra_body"] = extra
    return out, key_index(pmcid, pool_size)


def _create_decorated(self, kwargs: dict) -> Any:
    out = decorate(kwargs, self.name, SETTINGS)
    out, idx = route(out, getattr(_TLS, "pmcid", None), len(_POOL), is_openai_api(self.client))
    if _GATEWAY is not None and self.name == "doctor" and is_openai_api(self.client):
        return _GATEWAY.submit(-1 if idx is None else idx, out)
    if idx is None:
        return _ORIG_CREATE(self, out)
    return _pool_client(idx, self.cfg.timeout).chat.completions.create(**out)


def _complete_traced(self, messages: list, pmcid: str, phase: str,
                     step: int | None = None) -> str:
    """LLMAgent.complete with the episode id parked on the thread, so the
    request seam (which only sees kwargs) can pick the episode's key."""
    prev = getattr(_TLS, "pmcid", None)
    _TLS.pmcid = pmcid
    try:
        return _ORIG_COMPLETE(self, messages, pmcid, phase, step)
    finally:
        _TLS.pmcid = prev


def install(doctor_seed: int | None = None, patient_seed: int | None = None,
            doctor_extra_body: dict | None = None, key_pool: list[str] | None = None,
            price_overrides: dict[str, tuple] | None = None,
            doctor_batch: bool | None = None, gateway: Any = None) -> None:
    """Route every sp_consult request through `decorate` (+ the key pool and
    the price overrides, read from the environment when not passed). Idempotent:
    a second call only updates the settings. Agents built before the call are
    covered too — `LLMAgent.complete` resolves `self._create` at call time."""
    global _ORIG_CREATE, _ORIG_COMPLETE, _POOL, _GATEWAY
    SETTINGS.update(doctor_seed=doctor_seed, patient_seed=patient_seed,
                    doctor_extra_body=dict(doctor_extra_body) if doctor_extra_body else None)
    _POOL = list(key_pool) if key_pool is not None else key_pool_from_env()
    with _CLIENTS_LOCK:
        _CLIENTS.clear()
    batch = doctor_batch if doctor_batch is not None else doctor_batch_from_env()
    if gateway is not None:
        _GATEWAY = gateway
    elif batch and _GATEWAY is None:
        import batch_gateway as bg
        tuning = _batch_tuning()
        # the Batch API is asynchronous: the per-request timeout only bounds the upload/poll calls
        _GATEWAY = bg.BatchGateway(lambda idx: _client_for(idx, 600.0), **tuning)
    elif not batch and gateway is None and _GATEWAY is not None:
        _GATEWAY.stop()
        _GATEWAY = None
    SETTINGS.update(doctor_batch=_GATEWAY is not None)
    overrides = price_overrides if price_overrides is not None else price_overrides_from_env()
    for model, triple in (overrides or {}).items():
        _ORIG_PRICES.setdefault(model, sp_consult.PRICE.get(model))
        sp_consult.PRICE[model] = tuple(float(x) for x in triple)
    SETTINGS.update(key_pool_size=len(_POOL),
                    price_overrides={k: list(v) for k, v in (overrides or {}).items()} or None)
    if _ORIG_CREATE is None:
        _ORIG_CREATE = sp_consult.LLMAgent._create
        sp_consult.LLMAgent._create = _create_decorated
    if _ORIG_COMPLETE is None:
        _ORIG_COMPLETE = sp_consult.LLMAgent.complete
        sp_consult.LLMAgent.complete = _complete_traced


def uninstall() -> None:
    """Restore sp_consult's own `_create` / `complete` / PRICE and clear the
    settings and the pool (tests)."""
    global _ORIG_CREATE, _ORIG_COMPLETE, _POOL, _GATEWAY
    if _GATEWAY is not None:
        _GATEWAY.stop()
        _GATEWAY = None
    if _ORIG_CREATE is not None:
        sp_consult.LLMAgent._create = _ORIG_CREATE
        _ORIG_CREATE = None
    if _ORIG_COMPLETE is not None:
        sp_consult.LLMAgent.complete = _ORIG_COMPLETE
        _ORIG_COMPLETE = None
    for model, orig in _ORIG_PRICES.items():
        if orig is None:
            sp_consult.PRICE.pop(model, None)
        else:
            sp_consult.PRICE[model] = orig
    _ORIG_PRICES.clear()
    _POOL = []
    with _CLIENTS_LOCK:
        _CLIENTS.clear()
        _DEFAULT_CLIENTS.clear()
    SETTINGS.update(default_settings())


def parse_extra_body(text: str | None) -> dict | None:
    """'{"temperature": 0.7}' -> dict; None/'' -> None; anything else raises."""
    if not text:
        return None
    try:
        body = json.loads(text)
    except ValueError as e:
        raise ValueError(f"--doctor-extra-body is not JSON: {e}") from None
    if not isinstance(body, dict):
        raise ValueError("--doctor-extra-body must be a JSON object")
    return body


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(add_help=False, description=__doc__.splitlines()[0])
    p.add_argument("--doctor-seed", type=int, default=None,
                   help="decode seed for every doctor request (one eval pass = "
                        "one seed)")
    p.add_argument("--patient-seed", type=int, default=None,
                   help="decode seed for every standardized-patient request")
    p.add_argument("--doctor-extra-body", default=None,
                   help="JSON object merged into every doctor request as "
                        "extra_body, e.g. '{\"temperature\": 0.7}'")
    return p


def main(argv: list[str] | None = None) -> int:
    """Split this module's flags off, install them, run sp_consult.main()."""
    args, rest = build_parser().parse_known_args(
        sys.argv[1:] if argv is None else list(argv))
    try:
        extra = parse_extra_body(args.doctor_extra_body)
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    install(doctor_seed=args.doctor_seed, patient_seed=args.patient_seed,
            doctor_extra_body=extra)
    print("sp_consult_baseline:", json.dumps(SETTINGS))
    sys.argv = ["sp_consult.py", *rest]
    sp_consult.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
