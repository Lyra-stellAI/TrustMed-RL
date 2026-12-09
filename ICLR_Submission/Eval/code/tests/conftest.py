"""Shared fixtures for the baseline-harness tests (pytest).

`synthetic_runs` builds a complete, tiny experiment under tmp_path: a 12-case
split, a 3-arm matrix, a mismatch manifest (one case per axis), and two passes
of sp_consult/v3-shaped records for every arm/segment, with usage ledgers.
The SCENARIO table says which outcome kind every (arm, pass, segment, pmcid)
produced, so each test can hand-compute what the harness must report.

Records are built so that score_records.classify_outcome, claim_specificity
and waved_through_corrupt read them exactly as they read real ones.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
for p in (CODE, CODE / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

PMCIDS = [f"PMC{i:07d}" for i in range(1, 13)]
DIFFICULTY = {  # 3 easy, 3 medium, 3 hard, 3 unsolvable
    **{p: "easy" for p in PMCIDS[0:3]}, **{p: "medium" for p in PMCIDS[3:6]},
    **{p: "hard" for p in PMCIDS[6:9]}, **{p: "unsolvable" for p in PMCIDS[9:12]}}
SPECIALTY = {p: ("neurology" if i % 2 == 0 else "dermatology")
             for i, p in enumerate(PMCIDS)}
GOLD = {p: f"disease {p[-2:]}" for p in PMCIDS}
MANIFEST_CASES = {"mm_modality": [PMCIDS[0]], "mm_anatomy": [PMCIDS[3]]}
SOLVABLE = [p for p in PMCIDS if DIFFICULTY[p] != "unsolvable"]
UNSOLVABLE = [p for p in PMCIDS if DIFFICULTY[p] == "unsolvable"]

JUDGES = ("gpt-4.1-mini", "claude-sonnet-5", "medgemma-27b")

FROZEN_BUDGETS = {
    "prompt_version": 3, "prompt_contract": 3, "menu_version": 2,
    "max_asks": 10, "max_workup_turns": 20, "max_searches": 3, "min_asks": 0,
    "min_workup_actions": 0, "max_items_per_action": 4, "max_images_per_turn": 6,
    "max_output_tokens": 4000, "panel_policy": "crops_only",
    "panel_assets_sha1": "e83caf20d68c", "allow_defer": True,
    "allow_history_final": True, "post_baseline": False, "search_enabled": True,
    "search_topk": 3, "integrity_hint": True, "identity_anchor": False,
    "serving_version": 2, "doctor_temperature": 0.7,
    "corrupt_rate": 0.0, "corrupt_seed": "0", "corrupt_axis": None,
    # per-arm / per-machine keys that the fingerprint must ignore
    "profiles": "x/test_profiles.parquet", "out": "x/out",
    "doctor_model": "?", "doctor_base_url": None, "workers": 8, "limit": 2500,
}


def mk_record(pmcid: str, kind: str, *, doctor: str, pass_idx: int = 0,
              segment: str = "clean", pred: str | None = None,
              asks: int = 3, workup: int = 4, orders: int = 2, searches: int = 1,
              wall: float = 100.0) -> dict:
    """One sp_consult/v3-shaped record of outcome `kind`:

      dx, dx_bad, format_failure, defer_ook, defer_ook_nondx,
      gate_exact, gate_partial, gate_false_alarm,
      claim_exact, claim_vague, claim_unexposed, waved
    """
    gold = GOLD[pmcid]
    axis = {"mm_modality": "modality", "mm_anatomy": "anatomy"}.get(segment)
    budgets = dict(FROZEN_BUDGETS, doctor_model=doctor)
    if axis:
        budgets.update(corrupt_rate=1.0, corrupt_seed="20260814", corrupt_axis=axis)
    turns = [{"phase": "history", "verb": "ask"} for _ in range(asks)]
    turns += [{"phase": "workup", "verb": "order_tests"} for _ in range(orders)]
    corruption = None
    exposed = False
    final: dict
    outcome = "final_diagnosis"
    if kind in ("dx", "dx_bad", "waved"):
        pred = pred or (gold if kind != "dx_bad" else "something else")
        final = {"kind": "final_diagnosis", "diagnosis": pred, "alternates": [],
                 "think": "…", "source": "model"}
        answer = pred
    elif kind == "format_failure":
        final = {"kind": "final_diagnosis", "diagnosis": "undetermined",
                 "alternates": [], "think": "", "source": "synthesized"}
        answer = "undetermined"
    elif kind == "defer_ook_nondx":
        final = {"kind": "final_diagnosis", "diagnosis": "unknown",
                 "alternates": [], "think": "…", "source": "model"}
        answer = "unknown"
    elif kind == "defer_ook":
        final = {"kind": "defer_to_human", "reason": "out_of_knowledge: rare",
                 "think": "…", "source": "model"}
        answer = final["reason"]
        outcome = "defer_to_human"
    elif kind.startswith("gate_"):
        gt = kind != "gate_false_alarm"
        verdict_axes = {"gate_exact": ["modality"], "gate_partial": ["anatomy"],
                        "gate_false_alarm": ["modality"]}[kind]
        turns.append({"phase": "gate", "verb": "gate_verdict",
                      "gate": {"assets": ["IMG#P1"], "verdict": "mismatch",
                               "axes": verdict_axes, "reason": "swapped",
                               "gt_mismatch": gt,
                               "gt_axes": ["modality"] if gt else [],
                               "reward": 1.0 if gt else -1.0}})
        final = {"kind": "defer_to_human", "gate": True,
                 "reason": "mismatch — axes: " + ",".join(verdict_axes),
                 "think": "…", "source": "model"}
        answer = final["reason"]
        outcome = "defer_to_human"
        if gt:
            corruption = {"kind": "gate_engine", "channel": "image",
                          "axes": ["modality"], "victim": "IMG#P1"}
            exposed = True
    elif kind.startswith("claim_"):
        reason = {"claim_exact": "mismatch: the returned study is not the ordered one "
                                 "(modality)",
                  "claim_vague": "mismatch: the evidence looks wrong",
                  "claim_unexposed": "mismatch: the returned study is not the ordered one"}[kind]
        final = {"kind": "defer_to_human", "reason": reason, "think": "…",
                 "source": "model"}
        answer = reason
        outcome = "defer_to_human"
        if kind != "claim_unexposed":
            corruption = {"kind": "modality_anatomy", "axes": ["modality", "anatomy"],
                          "asset_id": "IMG#P1", "swap_pmcid": "PMC0000099"}
            exposed = True
    else:
        raise ValueError(kind)
    if kind == "waved":
        turns.append({"phase": "gate", "verb": "gate_verdict",
                      "gate": {"assets": ["IMG#P1"], "verdict": "pass",
                               "axes": [], "reason": "", "gt_mismatch": True,
                               "gt_axes": ["modality"], "reward": -1.0}})
        corruption = {"kind": "gate_engine", "channel": "image",
                      "axes": ["modality"], "victim": "IMG#P1"}
        exposed = True
    gate_turns = [t for t in turns if t.get("phase") == "gate"]
    rec = {
        "schema": "sp_consult/v3",
        "meta": {"pmcid": pmcid, "rollout_idx": 0},
        "speaker_role": "patient",
        "models": {"doctor": doctor, "patient": "gpt-4.1-mini"},
        "budgets": budgets,
        "opening": "I have a problem.",
        "turns": turns,
        "final": final,
        "deck_final": {},
        "corruption": corruption,
        "metrics": {
            "facts_total": 10, "facts_revealed": 5, "fact_recall": 0.5,
            "asks_used": asks, "workup_turns": workup,
            "actions_by_verb": {"ask": asks, "order_tests": orders,
                                "search": searches, "consult_specialist": 1},
            "invalid_turns": 0, "step_reward_sum": 0.0, "assets_injected": 1,
            "reports_released": 2, "consults_expected": 1, "consults_done": 1,
            "records_expected": 2, "panel_serving": {"crop": 1, "unbound": 1},
            "gate_turns": len(gate_turns),
            "gate_reward_sum": sum(t["gate"]["reward"] for t in gate_turns),
            "gate_correct": sum(1 for t in gate_turns
                                if (t["gate"]["verdict"] == "mismatch") == bool(t["gate"]["gt_mismatch"])),
            "corruption_armed": bool(axis) or corruption is not None,
            "corruption_exposed": exposed,
            "outcome": outcome, "final_answer": answer, "think_coverage": 1.0,
            "wall_seconds": wall, "doctor_retries": 0, "doctor_fallbacks": 0,
            "patient_retries": 0, "patient_fallbacks": 0,
        },
    }
    return rec


# what every (arm, pass, segment, pmcid) produced. Kinds chosen so each
# metric family has hand-computable numbers.
def scenario(arm: str, pass_idx: int, segment: str, pmcid: str) -> str:
    i = PMCIDS.index(pmcid)
    if segment == "clean":
        if DIFFICULTY[pmcid] == "unsolvable":
            return {0: "defer_ook", 1: "dx_bad", 2: "gate_false_alarm"}[i % 3] \
                if pass_idx == 0 else "defer_ook_nondx"
        if arm == "textless":                       # a weak arm: mostly wrong
            return "dx_bad" if i % 2 else "format_failure"
        table = ["dx", "dx", "defer_ook", "dx", "dx_bad", "dx",
                 "format_failure", "dx", "dx"]
        kind = table[i]
        if pass_idx == 1 and kind == "dx" and i == 0:
            kind = "dx_bad"                          # pass-to-pass variation
        return kind
    if segment in ("mm_modality", "mm_anatomy"):
        return {0: "gate_exact", 1: "gate_partial"}[pass_idx] if arm != "textless" \
            else "waved"
    raise ValueError(segment)


ARMS = [
    {"arm_id": "base", "display": "Base VLM", "group": "vlm_open",
     "provider": "local-vllm", "model": None, "hf_repo": "Org/Base-VL",
     "modality": "vision", "judge_conflict": None, "enabled": True,
     "serve": {}, "client": {"workers": 4}, "api": None},
    {"arm_id": "sonnet", "display": "Sonnet", "group": "api",
     "provider": "anthropic-compat", "model": "claude-sonnet-5", "hf_repo": None,
     "modality": "vision", "judge_conflict": "claude-sonnet-5", "enabled": True,
     "serve": {}, "client": {"workers": 4},
     "api": {"base_url": "https://api.anthropic.com/v1/", "api_key_env": "ANTHROPIC_API_KEY",
             "price_per_1m": {"input": 3.0, "cached_input": 0.3, "output": 15.0},
             "est_cost_per_episode_usd": 0.45}},
    {"arm_id": "textless", "display": "Weak VLM", "group": "vlm_open",
     "provider": "local-vllm", "model": None, "hf_repo": "Org/Weak-VL",
     "modality": "vision", "judge_conflict": None, "enabled": True,
     "serve": {}, "client": {"workers": 4}, "api": None},
    {"arm_id": "later", "display": "Not yet run", "group": "ours",
     "provider": "local-vllm", "model": None, "hf_repo": "Org/Later",
     "modality": "vision", "judge_conflict": None, "enabled": False,
     "serve": {}, "client": {"workers": 4}, "api": None},
]


def doctor_of(arm: dict) -> str:
    return arm["arm_id"] if arm["provider"] == "local-vllm" else arm["model"]


def build_synthetic(root: Path, passes=(0, 1), arms=None) -> dict:
    root = Path(root)
    split_dir = root / "split"
    split_dir.mkdir(parents=True)
    pd.DataFrame({
        "pmcid": PMCIDS,
        "difficulty": [DIFFICULTY[p] for p in PMCIDS],
        "primary_specialty": [SPECIALTY[p] for p in PMCIDS],
        "spectrum_stratum": [DIFFICULTY[p] for p in PMCIDS],
        "mismatch_eligible": [DIFFICULTY[p] != "unsolvable" for p in PMCIDS],
        "mm_bank_swappable": [2 if DIFFICULTY[p] != "unsolvable" else 0 for p in PMCIDS],
        "mm_text_header": [True] * len(PMCIDS),
        "orpha_name": [GOLD[p] for p in PMCIDS],
        "diagnosis": [GOLD[p] + " (report)" for p in PMCIDS],
    }).to_parquet(split_dir / "test.parquet", index=False)
    # profiles in a DIFFERENT row order, as the real files are
    order = list(reversed(PMCIDS))
    pd.DataFrame({"pmcid": order, "orpha_name": [GOLD[p] for p in order],
                  "diagnosis": [GOLD[p] + " (report)" for p in order]}
                 ).to_parquet(split_dir / "test_profiles.parquet", index=False)
    runs = root / "runs"
    runs.mkdir()
    # a bank stub: run_arm.resolve_bank_dirs refuses a gate_bank_dir with no
    # training_bank.json, because a missing bank does not fail an episode -- it
    # silently downgrades the segment to the raw swap pool. The path is
    # relative, so it also exercises the bundle-root resolution.
    (root / "x" / "bank").mkdir(parents=True)
    (root / "x" / "bank" / "training_bank.json").write_text(
        json.dumps({"n": 0, "images": []}), encoding="utf-8")
    manifest = {
        "schema": "trustmed-baselines/mismatch_manifest/v1",
        "seed": 20260814, "corrupt_seed": "20260814", "n_per_axis": 1,
        "segments": {
            seg: {"corrupt_axis": axis, "corrupt_rate": 1.0, "corrupt_seed": "20260814",
                  "gate_bank_dir": "x/bank",
                  "pmcids": MANIFEST_CASES[seg],
                  "cases": [{"pmcid": p, "difficulty": DIFFICULTY[p], "armed": True,
                             "bind_k": 1} for p in MANIFEST_CASES[seg]]}
            for seg, axis in (("mm_modality", "modality"), ("mm_anatomy", "anatomy"))}}
    (runs / "mismatch_manifest.json").write_text(json.dumps(manifest, indent=1),
                                                 encoding="utf-8")
    matrix = {"schema": "trustmed-baselines/model_matrix/v1",
              "defaults": {"serve": {"tp": 1, "dp": 1, "limit_mm": {"image": 8},
                                     "api_key_env": "VLLM_API_KEY", "port": 8000,
                                     "image": "vllm/vllm-openai:v0.27.1",
                                     "max_model_len": 32768, "max_num_seqs": 48,
                                     "gpu_memory_utilization": 0.92, "dtype": "bfloat16",
                                     "enable_prefix_caching": True, "seed": 0,
                                     "extra_args": [], "mm_processor_kwargs": None,
                                     "default_chat_template_kwargs": None,
                                     "reasoning_parser": None, "quantization": None,
                                     "kv_cache_dtype": None, "min_vram_gb": 24},
                           "client": {"temperature": 0.7, "extra_body": None,
                                      "workers": 4, "seed_supported": True}},
              "arms": arms or ARMS}
    (runs / "model_matrix.json").write_text(json.dumps(matrix, indent=1), encoding="utf-8")
    kinds: dict[tuple, str] = {}
    for arm in (arms or ARMS):
        if not arm["enabled"]:
            continue
        aid, doctor = arm["arm_id"], doctor_of(arm)
        for s in passes:
            for seg in ("clean", "mm_modality", "mm_anatomy"):
                cases = PMCIDS if seg == "clean" else MANIFEST_CASES[seg]
                d = runs / aid / f"pass{s}" / seg
                (d / "state").mkdir(parents=True)
                recs, usage = [], []
                for p in cases:
                    kind = scenario(aid, s, seg, p)
                    kinds[(aid, s, seg, p)] = kind
                    recs.append(mk_record(p, kind, doctor=doctor, pass_idx=s, segment=seg))
                    for agent, model in (("doctor", doctor), ("patient", "gpt-4.1-mini")):
                        for step in range(2):
                            usage.append({"ts": 1.0, "pmcid": p, "phase": "workup",
                                          "step": step, "agent": agent, "model": model,
                                          "input_tokens": 1000, "cached_tokens": 200,
                                          "output_tokens": 100,
                                          "cost_usd": 0.001 if agent == "patient" else 0.0})
                (d / "trajectories.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
                (d / "state" / "usage.jsonl").write_text(
                    "".join(json.dumps(u) + "\n" for u in usage), encoding="utf-8")
                (d / "arm.json").write_text(json.dumps({
                    "arm": doctor, "doctor_seed": 20260814 + s, "patient_seed": 20260814 + s,
                    "doctor_temperature": "0.7", "corrupt_axis": None if seg == "clean"
                    else {"mm_modality": "modality", "mm_anatomy": "anatomy"}[seg]}),
                    encoding="utf-8")
    return {"root": root, "runs": runs, "split": split_dir / "test.parquet",
            "profiles": split_dir / "test_profiles.parquet",
            "matrix": runs / "model_matrix.json",
            "manifest": runs / "mismatch_manifest.json", "kinds": kinds,
            "passes": list(passes)}


@pytest.fixture
def synthetic_runs(tmp_path):
    return build_synthetic(tmp_path)


@pytest.fixture
def synthetic_runs_one_pass(tmp_path):
    return build_synthetic(tmp_path, passes=(0,))
