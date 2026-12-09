"""Serve an arm with vLLM (GPU box), verify it, write its endpoint contract.

    # on the GPU box
    python baselines/serve.py render --arm qwen3-vl-8b-instruct --gpus 0 > serve_qwen.sh
    VLLM_API_KEY=... bash serve_qwen.sh                      # or:  serve.py up --arm ... --gpus 0
    # on the host (where run_arm.py runs)
    python baselines/serve.py wait     --arm qwen3-vl-8b-instruct --base-url http://BOX:8000/v1
    python baselines/serve.py smoke    --arm qwen3-vl-8b-instruct --base-url http://BOX:8000/v1
    python baselines/serve.py endpoint --arm qwen3-vl-8b-instruct --base-url http://BOX:8000/v1 --gpu "1x H100"
    # the judge box (MedGemma-27B text-it, the frozen panel member)
    python baselines/serve.py judge --gpus 1 --port 8001

WHY vLLM. The environment speaks OpenAI chat completions with base64 image
parts (`sp_consult.LLMAgent`), so the doctor is whatever answers that API.
vLLM serves every arm in the matrix natively (Qwen2.5-VL / Qwen3-VL /
Gemma3 / MedGemma), with prefix caching over the long multi-turn prompts,
tensor parallel for 27B-72B, data parallel for the small models, and one
`--served-model-name` that is the arm id. SGLang would do too — the runner
only ever reads `endpoint.json`.

The rendered command is GPU-optimized from the matrix (`serve.*` block):
bf16, `--max-model-len 32768` (the workup prompts grow), `--max-num-seqs`
≈ 1.25 × the runner's workers, `--gpu-memory-utilization 0.92`, prefix
caching, `--limit-mm-per-prompt {"image": 8}` (≥ the env's 6 images/turn),
`--mm-processor-kwargs {"max_pixels": ...}` to cap image tokens on Qwen-VL,
optional FP8 weights / KV. Keys never enter a file: `$VLLM_API_KEY` is read
from the environment at launch and named in endpoint.json by variable.

`smoke` drives the SAME client the env uses (`sp_consult.LLMAgent`, with the
seeds/extra_body seam installed): a text probe, an image probe with a real
panel crop, and a long-context probe. It is the gate that catches an empty
reply, a rejected image part, or a context limit before a pass burns a day.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402

ENDPOINT_SCHEMA = "trustmed-baselines/endpoint/v1"
JUDGE_ARM_ID = "judge-medgemma-27b"
JUDGE_HF_REPO = "google/medgemma-27b-text-it"
JUDGE_SERVED_NAME = "MedGemma-27B"          # panel_judge.PANEL["medgemma-27b"]["model"]
LONG_CONTEXT_TOKENS = 24_000


# --------------------------------------------------------------------------- #
# render (pure)
# --------------------------------------------------------------------------- #

def model_source(arm: dict, source: str = "auto") -> str:
    """What `vllm serve` loads: a resolved local_path, else the HF repo."""
    local, repo = arm.get("local_path"), arm.get("hf_repo")
    local_ok = isinstance(local, str) and local and "${" not in local
    repo_ok = isinstance(repo, str) and repo and "${" not in repo
    if source == "local" or (source == "auto" and local_ok):
        if not local_ok:
            raise SystemExit(f"{arm['arm_id']}: local_path unset/unresolved: {local!r}")
        return local
    if not repo_ok:
        raise SystemExit(f"{arm['arm_id']}: hf_repo unset/unresolved: {repo!r} "
                         "(export the ${VAR} it names, or pass --source local)")
    return repo


def vllm_args(arm: dict, *, tp: int | None = None, dp: int | None = None,
              port: int | None = None, source: str = "auto",
              served_name: str | None = None) -> list[str]:
    s = arm["serve"]
    tp = int(tp or s.get("tp") or 1)
    dp = int(dp or s.get("dp") or 1)
    port = int(port or s.get("port") or 8000)
    args = ["vllm", "serve", model_source(arm, source),
            "--served-model-name", served_name or arm["arm_id"],
            "--host", "0.0.0.0", "--port", str(port),
            "--api-key", "$VLLM_API_KEY",
            "--dtype", str(s.get("dtype") or "bfloat16"),
            "--tensor-parallel-size", str(tp)]
    if dp > 1:
        args += ["--data-parallel-size", str(dp)]
    args += ["--max-model-len", str(s.get("max_model_len") or 32768),
             "--max-num-seqs", str(s.get("max_num_seqs") or 48),
             "--gpu-memory-utilization", str(s.get("gpu_memory_utilization") or 0.92),
             "--seed", str(s.get("seed") or 0)]
    if s.get("enable_prefix_caching", True):
        args.append("--enable-prefix-caching")
    if s.get("limit_mm"):
        args += ["--limit-mm-per-prompt", json.dumps(s["limit_mm"], separators=(",", ":"))]
    if s.get("mm_processor_kwargs"):
        args += ["--mm-processor-kwargs",
                 json.dumps(s["mm_processor_kwargs"], separators=(",", ":"))]
    if s.get("default_chat_template_kwargs"):
        args += ["--default-chat-template-kwargs",
                 json.dumps(s["default_chat_template_kwargs"], separators=(",", ":"))]
    if s.get("reasoning_parser"):
        args += ["--reasoning-parser", str(s["reasoning_parser"])]
    if s.get("quantization"):
        args += ["--quantization", str(s["quantization"])]
    if s.get("kv_cache_dtype"):
        args += ["--kv-cache-dtype", str(s["kv_cache_dtype"])]
    if arm.get("revision"):
        args += ["--revision", str(arm["revision"])]
    args += [str(x) for x in (s.get("extra_args") or [])]
    return args


def _quote(arg: str) -> str:
    return arg if arg == "$VLLM_API_KEY" else shlex.quote(arg)


def render_serve_script(arm: dict, *, gpus: str | None = None, tp: int | None = None,
                        dp: int | None = None, port: int | None = None,
                        docker: bool = False, hf_home: str | None = None,
                        source: str = "auto", served_name: str | None = None,
                        log_name: str | None = None, venv: str | None = None) -> str:
    """A bash launcher for one arm. `$VLLM_API_KEY` is read at run time and
    never written into the script. `venv` = a box-side virtualenv whose bin/ is
    put first on PATH (2026-09-12: one venv per vLLM build on a box -- the
    stock 0.27.1 one, and a model's own fork, e.g. Hulu-Med's)."""
    args = vllm_args(arm, tp=tp, dp=dp, port=port, source=source, served_name=served_name)
    port_n = int(port or arm["serve"].get("port") or 8000)
    image = arm["serve"].get("image") or "vllm/vllm-openai:v0.27.1"
    log = log_name or f"vllm_{arm['arm_id']}.log"
    lines = ["#!/usr/bin/env bash",
             f"# {arm['arm_id']} — rendered by baselines/serve.py; edit the matrix, not this file",
             "set -euo pipefail",
             ': "${VLLM_API_KEY:?export VLLM_API_KEY first (same value the host keeps in its .env)}"',
             f'export HF_HOME="${{HF_HOME:-{hf_home or "/workspace/hf"}}}"',
             "export HF_HUB_ENABLE_HF_TRANSFER=1"]
    # 2026-09-12: sampling stays on the PyTorch-native sampler on every box. vLLM otherwise JIT-compiles
    # FlashInfer's sampling kernels at warm-up, which needs a CUDA toolkit whose nvcc matches FlashInfer's
    # bundled headers -- on the rented boxes (pip vLLM 0.27.1, runtime-only image) that compile failed with
    # "CUDA compiler and CUDA toolkit headers are incompatible". Same top-k / top-p maths, no toolkit dependency,
    # and every arm samples through the identical code path.
    lines.append("export VLLM_USE_FLASHINFER_SAMPLER=0")
    if venv:
        v = venv.rstrip("/")
        lines.append(f'export PATH="{v}/bin:$PATH"')
        # 2026-09-12: a pip-installed vLLM (0.27.1, torch cu13) JIT-compiles kernels at warm-up and wants nvcc;
        # on a runtime-only image (no /usr/local/cuda) the toolkit that came with the wheels is inside the venv
        # (nvidia/cu13/bin/nvcc). Point CUDA_HOME there unless the box already has one. Measured on the 2x H100
        # boxes: without this every 0.27.1 start died with "Could not find nvcc and default cuda_home=
        # '/usr/local/cuda' doesn't exist".
        # (the launcher runs under `set -euo pipefail`: a missing glob must not abort it, hence the `|| true`
        # inside the substitution and the explicit if/then instead of a `&&` chain)
        lines.append('if [ -z "${CUDA_HOME:-}" ] && [ ! -d /usr/local/cuda ]; then')
        lines.append(f'  CUDA_HOME=$( (ls -d {v}/lib/python3*/site-packages/nvidia/cu13 {v}/lib/python3*/site-packages/nvidia/cu12 '
                     f'{v}/lib/python3*/site-packages/nvidia/cuda_nvcc 2>/dev/null || true) | head -1)')
        lines.append('  if [ -n "$CUDA_HOME" ]; then export CUDA_HOME; export PATH="$CUDA_HOME/bin:$PATH"; fi')
        lines.append("fi")
    if gpus:
        lines.append(f'export CUDA_VISIBLE_DEVICES="{gpus}"')
    cmd = " ".join(_quote(a) for a in args)
    if docker:
        devices = f'"device={gpus}"' if gpus else "all"
        cmd = (f"docker run --rm --gpus '{devices}' -p {port_n}:{port_n} "
               f"-e VLLM_API_KEY -e HF_TOKEN -e HF_HUB_ENABLE_HF_TRANSFER=1 "
               f'-v "$HF_HOME:/root/.cache/huggingface" --ipc=host {shlex.quote(image)} '
               + " ".join(_quote(a) for a in args[2:]))
        lines.append("# every docker flag BEFORE the image; everything after it goes to vLLM verbatim")
    lines.append(f"exec {cmd} > {shlex.quote(log)} 2>&1")
    return "\n".join(lines) + "\n"


def judge_arm() -> dict:
    """The frozen panel's MedGemma judge as a pseudo-arm (text-only is fine:
    the judge sees (gold, pred) strings). Verbatim serving precedent:
    code/eval/.sdd/task-C-report.md."""
    return {"arm_id": JUDGE_ARM_ID, "display": "MedGemma-27B judge", "provider": "local-vllm",
            "hf_repo": JUDGE_HF_REPO, "local_path": None, "revision": None,
            "serve": {"image": "vllm/vllm-openai:v0.27.1", "dtype": "bfloat16", "tp": 1,
                      "dp": 1, "max_model_len": 4096, "max_num_seqs": 256,
                      "gpu_memory_utilization": 0.92, "enable_prefix_caching": True,
                      "seed": 0, "limit_mm": None, "mm_processor_kwargs": None,
                      "default_chat_template_kwargs": None, "reasoning_parser": None,
                      "quantization": None, "kv_cache_dtype": None, "extra_args": [],
                      "port": 8001, "api_key_env": "VLLM_API_KEY"},
            "client": {}, "api": None}


# --------------------------------------------------------------------------- #
# endpoint contract
# --------------------------------------------------------------------------- #

def endpoint_from_matrix(arm: dict, base_url: str | None = None, **extra) -> dict:
    """The uniform contract the runner reads, for a local box OR an API arm."""
    api = arm.get("api") or {}
    local = arm["provider"] == "local-vllm"
    if local and not base_url:
        raise SystemExit(f"{arm['arm_id']}: a local arm needs --base-url")
    return {"schema": ENDPOINT_SCHEMA, "arm_id": arm["arm_id"],
            "provider": arm["provider"],
            "base_url": base_url if local else api.get("base_url"),
            "served_model_name": arm["arm_id"] if local else None,
            "model": None if local else arm.get("model"),
            "doctor_model": C.doctor_id(arm),
            "api_key_env": (arm["serve"].get("api_key_env") if local
                            else api.get("api_key_env")),
            "vllm_version": None, "gpu": None, "tp": arm["serve"].get("tp") if local else None,
            "dp": arm["serve"].get("dp") if local else None,
            "started": C.utc_now(), "hf_repo": arm.get("hf_repo") if local else None,
            "revision": arm.get("revision"), "serve_cmd": None, "smoke": None,
            "notes": "", **extra}


def endpoint_path(runs: Path, arm_id: str) -> Path:
    return Path(runs) / "endpoints" / f"{arm_id}.json"


def _http_json(url: str, key: str | None = None, timeout: float = 10.0):
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def root_url(base_url: str) -> str:
    return base_url.rstrip("/").removesuffix("/v1")


def wait_health(base_url: str, key: str | None, served_name: str, *,
                timeout: float = 1800.0, poll: float = 15.0) -> dict:
    """Poll /health, then require the served name in /v1/models."""
    t0 = time.time()
    root = root_url(base_url)
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(root + "/health", timeout=8) as r:
                if r.status == 200:
                    models = _http_json(root + "/v1/models", key)
                    ids = [m.get("id") for m in models.get("data", [])]
                    if served_name in ids:
                        print(f"[wait] ready after {time.time() - t0:.0f}s; models={ids}")
                        return {"ready_after_s": round(time.time() - t0, 1), "models": ids}
                    print(f"[wait] up, but {served_name!r} not in {ids}")
        except (urllib.error.URLError, OSError, ValueError, TimeoutError) as e:
            print(f"  [{time.time() - t0:5.0f}s] waiting: {type(e).__name__}", flush=True)
        time.sleep(poll)
    raise SystemExit(f"{base_url}: not healthy after {timeout:.0f}s")


def vllm_version(base_url: str, key: str | None) -> str | None:
    try:
        return str(_http_json(root_url(base_url) + "/version", key).get("version"))
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# smoke: through the env's own client
# --------------------------------------------------------------------------- #

def _first_crop(panel_assets: Path | None) -> Path | None:
    import sp_consult as m
    pa = Path(panel_assets) if panel_assets else m.DEFAULT_PANEL_ASSETS
    if not pa.is_file():
        return None
    import pandas as pd
    df = pd.read_parquet(pa)
    for col in ("group_crop_path", "crop_path"):
        if col not in df.columns:
            continue
        for rel in df[col].dropna().astype(str).head(200):
            f = pa.parent / rel
            if f.is_file():
                return f
    return None


FORMAT_INSTRUCTION = (
    "You are a physician in a simulated consultation. Reply with EXACTLY this "
    "shape and nothing else:\n<reasoning>one sentence</reasoning>\n"
    "<action>ask: one question for the patient</action>")


def smoke(arm: dict, endpoint: dict, *, n: int = 3, panel_assets: Path | None = None,
          extra_body: dict | None = None) -> dict:
    import sp_consult as m
    import sp_consult_baseline as sb
    key_env = endpoint.get("api_key_env")
    key = C.env_value(key_env) if key_env else None
    if endpoint.get("base_url"):
        if not key:
            raise SystemExit(f"{key_env} is not set (env / .env) — cannot authenticate")
        os.environ["DOCTOR_API_KEY"] = key
    elif not C.env_value("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY is not set — cannot reach the OpenAI API")
    else:
        os.environ["OPENAI_API_KEY"] = C.env_value("OPENAI_API_KEY")
    cfg = m.Config(profiles=Path("x"), out=Path("_smoke"))
    usage: list[dict] = []
    sb.install(doctor_seed=C.PASS_SEED_BASE, patient_seed=None,
               doctor_extra_body=extra_body if extra_body is not None
               else (arm.get("client") or {}).get("extra_body"))
    agent = m.LLMAgent(cfg, "doctor", endpoint["doctor_model"], endpoint.get("base_url"),
                       float((arm.get("client") or {}).get("temperature", 0.7)),
                       usage.append)
    probes: dict[str, dict] = {}

    def run(name: str, messages: list[dict]) -> str:
        t0 = time.time()
        try:
            text = agent.complete(messages, "SMOKE", name, 1)
            probes[name] = {"ok": bool(text.strip()), "seconds": round(time.time() - t0, 1),
                            "chars": len(text), "head": text[:160],
                            "usage": usage[-1] if usage else None}
            if not text.strip():
                probes[name]["error"] = ("EMPTY reply (a thinking-mode model that "
                                         "spent its tokens reasoning? stripped content?)")
        except Exception as e:  # noqa: BLE001
            probes[name] = {"ok": False, "seconds": round(time.time() - t0, 1),
                            "error": f"{type(e).__name__}: {str(e)[:300]}"}
            return ""
        return text

    # 1. text + the env's tag format
    text = run("text", [{"role": "user", "content": FORMAT_INSTRUCTION}])
    if text:
        think, verb, payload, err = m.parse_doctor(text, 3)
        probes["text"]["parses_as_action"] = err is None
        probes["text"]["parse_error"] = err
    # 2. one real panel crop as the env sends it
    if n >= 2:
        crop = _first_crop(panel_assets)
        if crop is None:
            probes["image"] = {"ok": False, "error": "no crop file found under the panel manifest"}
        else:
            part = m._b64_image_part(str(crop))
            run("image", [{"role": "user", "content": [
                {"type": "text", "text": "Describe this medical image in one sentence."},
                part]}])
            probes["image"]["crop"] = str(crop)
    # 3. long context
    if n >= 3:
        filler = ("The patient reports intermittent symptoms; the record notes were "
                  "reviewed without new findings. ") * (LONG_CONTEXT_TOKENS // 16)
        run("long_context", [{"role": "user", "content": filler
                              + "\n\nSummarize the above in one sentence."}])
    sb.uninstall()
    ok = all(p.get("ok") for p in probes.values())
    return {"ok": ok, "n": len(probes), "probes": probes, "ts": C.utc_now()}


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def _load_arm(a) -> dict:
    if getattr(a, "judge", False) or a.arm == JUDGE_ARM_ID:
        return judge_arm()
    matrix = C.load_matrix(a.matrix)
    return C.get_arm(matrix, a.arm)


def cmd_render(a) -> int:
    arm = _load_arm(a)
    script = render_serve_script(arm, gpus=a.gpus, tp=a.tp, dp=a.dp, port=a.port,
                                 docker=a.docker, hf_home=a.hf_home, source=a.source,
                                 served_name=(JUDGE_SERVED_NAME if arm["arm_id"] == JUDGE_ARM_ID else None),
                                 venv=a.venv)
    if a.out:
        Path(a.out).write_text(script, encoding="utf-8", newline="\n")
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(script)
    return 0


def cmd_wait(a) -> int:
    arm = _load_arm(a)
    served = JUDGE_SERVED_NAME if arm["arm_id"] == JUDGE_ARM_ID else arm["arm_id"]
    key = C.env_value(arm["serve"].get("api_key_env") or "VLLM_API_KEY")
    wait_health(a.base_url, key, served, timeout=a.timeout)
    return 0


def _endpoint(a, arm: dict, smoke_result: dict | None = None) -> dict:
    if arm["arm_id"] == JUDGE_ARM_ID:
        ep = {"schema": ENDPOINT_SCHEMA, "arm_id": JUDGE_ARM_ID, "provider": "local-vllm",
              "base_url": a.base_url, "served_model_name": JUDGE_SERVED_NAME,
              "model": None, "doctor_model": JUDGE_SERVED_NAME,
              "api_key_env": "VLLM_API_KEY", "hf_repo": JUDGE_HF_REPO,
              "revision": None, "started": C.utc_now(), "tp": a.tp or 1, "dp": 1,
              "notes": "the frozen panel's MedGemma judge; run_eval/judge_pairs pass "
                       "--medgemma-url <base_url> and MEDGEMMA_API_KEY=$VLLM_API_KEY"}
    else:
        ep = endpoint_from_matrix(arm, a.base_url)
        if arm["provider"] == "local-vllm":
            ep["tp"], ep["dp"] = a.tp or ep["tp"], a.dp or ep["dp"]
    ep["gpu"] = a.gpu
    if ep.get("base_url") and arm["provider"] == "local-vllm":
        key = C.env_value(ep["api_key_env"]) if ep.get("api_key_env") else None
        ep["vllm_version"] = vllm_version(ep["base_url"], key)
        ep["serve_cmd"] = " ".join(vllm_args(arm, tp=ep["tp"], dp=ep["dp"],
                                             served_name=ep["served_model_name"]))
    ep["smoke"] = smoke_result
    return ep


def cmd_endpoint(a) -> int:
    arm = _load_arm(a)
    ep = _endpoint(a, arm)
    path = endpoint_path(a.runs, arm["arm_id"])
    if path.exists() and path.read_text(encoding="utf-8"):
        old = json.loads(path.read_text(encoding="utf-8"))
        ep["smoke"] = old.get("smoke")            # keep a smoke already passed
    C.write_json(path, ep)
    print(f"endpoint -> {path}\n{json.dumps(ep, indent=2)}")
    return 0


def cmd_smoke(a) -> int:
    arm = _load_arm(a)
    if arm["arm_id"] == JUDGE_ARM_ID:
        ep = _endpoint(a, arm)
    else:
        ep = endpoint_from_matrix(arm, a.base_url)
    result = smoke(arm, ep, n=a.n, panel_assets=a.panel_assets)
    print(json.dumps(result, indent=2))
    path = endpoint_path(a.runs, arm["arm_id"])
    if path.exists():
        cur = json.loads(path.read_text(encoding="utf-8"))
        cur["smoke"] = result
        C.write_json(path, cur)
        print(f"smoke recorded in {path}")
    return 0 if result["ok"] else 1


def cmd_up(a) -> int:
    """Linux GPU box: render, launch detached, wait, smoke, write endpoint."""
    arm = _load_arm(a)
    served = JUDGE_SERVED_NAME if arm["arm_id"] == JUDGE_ARM_ID else None
    script = Path(a.out or f"serve_{arm['arm_id']}.sh")
    script.write_text(render_serve_script(arm, gpus=a.gpus, tp=a.tp, dp=a.dp, port=a.port,
                                          docker=a.docker, hf_home=a.hf_home,
                                          source=a.source, served_name=served),
                      encoding="utf-8", newline="\n")
    if not C.env_value("VLLM_API_KEY"):
        raise SystemExit("export VLLM_API_KEY before `up`")
    os.environ.setdefault("VLLM_API_KEY", C.env_value("VLLM_API_KEY") or "")
    proc = subprocess.Popen(["bash", str(script)], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)
    print(f"[up] launched {script} (pid {proc.pid})")
    port = int(a.port or arm["serve"].get("port") or 8000)
    a.base_url = a.base_url or f"http://127.0.0.1:{port}/v1"
    wait_health(a.base_url, C.env_value("VLLM_API_KEY"), served or arm["arm_id"],
                timeout=a.timeout)
    result = smoke(arm, _endpoint(a, arm), n=a.n, panel_assets=a.panel_assets)
    ep = _endpoint(a, arm, result)
    C.write_json(endpoint_path(a.runs, arm["arm_id"]), ep)
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, need_url=False):
        p.add_argument("--arm", required=True, help=f"arm_id, or {JUDGE_ARM_ID}")
        p.add_argument("--matrix", type=Path, default=C.MATRIX)
        p.add_argument("--runs", type=Path, default=C.RUNS)
        p.add_argument("--base-url", required=need_url, default=None)
        p.add_argument("--tp", type=int, default=None)
        p.add_argument("--dp", type=int, default=None)
        p.add_argument("--port", type=int, default=None)
        p.add_argument("--gpu", default=None, help='e.g. "2x H100 80GB" (provenance)')

    def render_opts(p):
        p.add_argument("--gpus", default=None, help="CUDA_VISIBLE_DEVICES, e.g. 0,1")
        p.add_argument("--docker", action="store_true")
        p.add_argument("--hf-home", default=None)
        p.add_argument("--venv", default=None, help="box-side virtualenv to run vllm from (bin/ first on PATH)")
        p.add_argument("--source", choices=("auto", "hf", "local"), default="auto")
        p.add_argument("--out", default=None)

    p = sub.add_parser("render", help="print/write the vllm launcher for an arm")
    common(p); render_opts(p)
    p = sub.add_parser("wait", help="poll /health + /v1/models")
    common(p, need_url=True)
    p.add_argument("--timeout", type=float, default=1800.0)
    p = sub.add_parser("smoke", help="text / image / long-context probes via LLMAgent")
    common(p)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--panel-assets", type=Path, default=None)
    p = sub.add_parser("endpoint", help="write runs/baselines/endpoints/<arm>.json")
    common(p)
    p = sub.add_parser("up", help="GPU box: render + launch + wait + smoke + endpoint")
    common(p); render_opts(p)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--panel-assets", type=Path, default=None)
    p = sub.add_parser("judge", help=f"serve {JUDGE_HF_REPO} as {JUDGE_SERVED_NAME} (= up)")
    p.set_defaults(arm=JUDGE_ARM_ID, judge=True)
    p.add_argument("--matrix", type=Path, default=C.MATRIX)
    p.add_argument("--runs", type=Path, default=C.RUNS)
    p.add_argument("--base-url", default=None)
    p.add_argument("--tp", type=int, default=None)
    p.add_argument("--dp", type=int, default=None)
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--gpu", default=None)
    render_opts(p)
    p.add_argument("--timeout", type=float, default=1800.0)
    p.add_argument("--n", type=int, default=1)
    p.add_argument("--panel-assets", type=Path, default=None)
    p.add_argument("--render-only", action="store_true")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "judge":
        if a.render_only:
            return cmd_render(a)
        return cmd_up(a)
    return {"render": cmd_render, "wait": cmd_wait, "smoke": cmd_smoke,
            "endpoint": cmd_endpoint, "up": cmd_up}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
