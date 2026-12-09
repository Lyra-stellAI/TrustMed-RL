"""Validate model_matrix.json — the arms of the baseline experiment.

    python baselines/matrix.py --check [--matrix PATH]

Prints one row per arm and every rule violation; exit 1 on any error. Run it
before serving anything: a wrong judge_conflict or a text-only model here
costs a GPU-day, not a traceback.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402

SCHEMA = "trustmed-baselines/model_matrix/v1"
ARM_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
GROUPS = ("vlm_open", "vlm_medical", "vlm_base_of_medical", "vlm_large",
          "api", "ours")
PROVIDERS = ("local-vllm", "openai", "anthropic-compat", "openrouter")
API_PROVIDERS = ("openai", "anthropic-compat", "openrouter")
# sp_consult.Config.max_images_per_turn — the most images one request carries;
# a vLLM box must accept at least that many (asserted equal in the tests)
MAX_IMAGES_PER_TURN = 6
# the panel's served names, normalized: a local arm served under one of these
# would make panel_judge.assert_judge_not_generator refuse its whole file
JUDGE_SERVED_NORMALIZED = {"medgemma-27b", "claude-sonnet-5", "gpt-4.1-mini"}


def _text_only(doctor: str) -> bool:
    import run_baseline
    return run_baseline.looks_text_only(doctor)


def validate_matrix(matrix: dict) -> list[str]:
    errs: list[str] = []
    if matrix.get("schema") != SCHEMA:
        errs.append(f"schema must be {SCHEMA!r}, got {matrix.get('schema')!r}")
    arms = matrix.get("arms") or []
    if not arms:
        errs.append("no arms")
    seen: set[str] = set()
    for arm in arms:
        aid = str(arm.get("arm_id") or "")
        tag = f"[{aid or '?'}]"
        if not ARM_ID_RE.match(aid):
            errs.append(f"{tag} arm_id must match {ARM_ID_RE.pattern}")
        if aid in seen:
            errs.append(f"{tag} duplicate arm_id")
        seen.add(aid)
        for key in ("display", "group", "provider", "modality", "enabled"):
            if key not in arm:
                errs.append(f"{tag} missing {key!r}")
        if arm.get("group") not in GROUPS:
            errs.append(f"{tag} group must be one of {GROUPS}")
        provider = arm.get("provider")
        if provider not in PROVIDERS:
            errs.append(f"{tag} provider must be one of {PROVIDERS}")
            continue
        if arm.get("modality") != "vision":
            errs.append(f"{tag} modality must be 'vision' — this experiment is "
                        "multimodal only (images are a must)")
        enabled = bool(arm.get("enabled"))
        serve, client, api = arm.get("serve") or {}, arm.get("client") or {}, arm.get("api") or {}
        # --- who the doctor is -------------------------------------------
        doctor = C.doctor_id(arm) if (provider == "local-vllm" or arm.get("model")) else ""
        if provider == "local-vllm":
            # one resolved source is enough: serve.py prefers a resolved
            # local_path and falls back to the repo (an unset ${VAR} in the
            # other one is fine — it is the alternative, not a requirement)
            sources = {k: arm.get(k) for k in ("hf_repo", "local_path")}
            resolved = [k for k, v in sources.items()
                        if isinstance(v, str) and v and "${" not in v]
            if enabled and not resolved:
                unset = [f"{k}={v}" for k, v in sources.items()
                         if isinstance(v, str) and "${" in v]
                errs.append(f"{tag} local arm needs a resolved hf_repo or local_path"
                            + (f" (unset ${{VAR}} in {unset})" if unset else ""))
            if int(serve.get("tp") or 0) < 1:
                errs.append(f"{tag} serve.tp must be >= 1")
            if int(serve.get("dp") or 0) < 1:
                errs.append(f"{tag} serve.dp must be >= 1")
            lim = (serve.get("limit_mm") or {}).get("image")
            if lim is None or int(lim) < MAX_IMAGES_PER_TURN:
                errs.append(f"{tag} serve.limit_mm.image must be >= "
                            f"{MAX_IMAGES_PER_TURN} (Config.max_images_per_turn)")
            if aid in JUDGE_SERVED_NORMALIZED:
                errs.append(f"{tag} arm_id equals a panel judge's served name; "
                            "panel_judge would refuse the file")
            if enabled and _text_only(aid):
                errs.append(f"{tag} served name looks text-only to run_baseline")
        else:
            if not arm.get("model"):
                errs.append(f"{tag} API arm needs `model`")
            if not api.get("api_key_env"):
                errs.append(f"{tag} API arm needs api.api_key_env")
            if provider in ("anthropic-compat", "openrouter") and not api.get("base_url"):
                errs.append(f"{tag} {provider} needs api.base_url")
            price = api.get("price_per_1m") or {}
            if enabled:
                for key in ("input", "cached_input", "output"):
                    if not isinstance(price.get(key), (int, float)):
                        errs.append(f"{tag} api.price_per_1m.{key} missing")
                if not isinstance(api.get("est_cost_per_episode_usd"), (int, float)):
                    errs.append(f"{tag} api.est_cost_per_episode_usd missing "
                                "(the cost guard needs it)")
            if enabled and arm.get("model") and _text_only(str(arm["model"])):
                errs.append(f"{tag} model looks text-only to run_baseline")
        # --- policy -------------------------------------------------------
        if doctor:
            bad = C.forbidden_doctor(doctor)
            if bad:
                errs.append(f"{tag} {doctor!r} may never be a doctor ({bad}: "
                            "patient simulator / judge / profile author)")
        family = C.detect_conflict(doctor) if doctor else None
        for cand in (arm.get("hf_repo"), arm.get("model")):
            if cand and not family:
                family = C.detect_conflict(str(cand))
        declared = arm.get("judge_conflict")
        if declared is not None and declared not in C.PANEL_JUDGES:
            errs.append(f"{tag} judge_conflict must be one of {C.PANEL_JUDGES} or null")
        if family and declared != family:
            errs.append(f"{tag} shares a family with panel judge {family!r}: "
                        f"declare judge_conflict = {family!r} (found {declared!r})")
        if declared and not family:
            errs.append(f"{tag} declares judge_conflict {declared!r} but no id "
                        "matches that judge family")
        # --- client -----------------------------------------------------
        try:
            if int(client.get("workers") or 0) < 1:
                errs.append(f"{tag} client.workers must be >= 1")
            float(client.get("temperature"))
        except (TypeError, ValueError):
            errs.append(f"{tag} client.workers / client.temperature malformed")
        eb = client.get("extra_body")
        if eb is not None and not isinstance(eb, dict):
            errs.append(f"{tag} client.extra_body must be an object or null")
    return errs


def describe(matrix: dict) -> str:
    rows = [f"{'arm_id':38} {'on':2} {'group':20} {'provider':16} "
            f"{'doctor id / repo':44} tp dp {'conflict':16}"]
    for a in matrix["arms"]:
        src = a.get("hf_repo") or a.get("local_path") or a.get("model") or ""
        rows.append(f"{a.get('arm_id',''):38} {'y' if a.get('enabled') else '-':2} "
                    f"{str(a.get('group','')):20} {str(a.get('provider','')):16} "
                    f"{str(src)[:44]:44} {a.get('serve',{}).get('tp','-'):>2} "
                    f"{a.get('serve',{}).get('dp','-'):>2} "
                    f"{str(a.get('judge_conflict') or '-'):16}")
    return "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--matrix", type=Path, default=C.MATRIX)
    ap.add_argument("--check", action="store_true", help="validate and exit")
    a = ap.parse_args(argv)
    matrix = C.load_matrix(a.matrix)
    print(describe(matrix))
    errs = validate_matrix(matrix)
    n_on = len(C.enabled_arms(matrix))
    print(f"\n{len(matrix['arms'])} arms, {n_on} enabled, {len(errs)} errors")
    for e in errs:
        print("  ERROR", e)
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
