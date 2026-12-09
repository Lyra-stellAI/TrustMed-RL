"""Independent fixed-spend diagnostic evaluation on the two official RL cohorts."""
import json
from pathlib import Path

import torch

from brier_action_hospital import (CATALOG, PROFILES, SUB, DiagnosisScorer, LocalDoctor,
                                 hospital, make_case, read_lines)
from brier_action_supervised import OUT
from brier_action_trial import DIR, TURN_CAP, SetPolicy, compare, rollout, summary, write_trace
from decision_context import digest
from experiment import read_json, write_json
from rlcd_data import parent_path
from rlcd_model import EvidenceEncoder
from rsi_feedback import run_lock


EVAL = DIR / "official"
COHORTS = ("rl_val", "rl_val_extended")


def main():
    torch.set_num_threads(4)
    hospital.install(later_hint=False, order_level="hospital", catalog=CATALOG, max_categories=TURN_CAP, max_tests=1)
    cfg = hospital.S.Config(profiles=PROFILES, out=EVAL, prompt_version=3, prompt_contract=3, menu_version=2,
                            panel_assets=None, corrupt_rate=0.0, post_baseline=False)
    trial = read_json(DIR / "protocol.json")
    splits = {k: sorted({r["pmcid"] for r in read_lines(SUB / f"GRPO/data/{k}.jsonl")}) for k in COHORTS}
    ids = set().union(*splits.values())
    assert len(ids) == sum(map(len, splits.values())) and not (ids & set(trial["train"] + trial["test"]))
    articles = {}
    for r in read_lines(PROFILES):
        if r["pmcid"] in ids:
            articles.setdefault(r["pmcid"], []).append(r)
    if ids != articles.keys():
        raise ValueError("Missing official cases")
    # One observation per source article; resolve multi-patient articles before scoring.
    selected = {i: min(rows, key=lambda r: (int(r.get("patient_index") or 1), r["case_id"])) for i, rows in articles.items()}
    cfg_path = DIR / "action_policy.pt"
    ck = torch.load(cfg_path, weights_only=True, map_location="cpu")
    if ck["next_case"] != len(trial["train"]) or ck["protocol_sha256"] != digest(DIR / "protocol.json"):
        raise ValueError("The training checkpoint is not the completed closed-loop policy")
    sft_path = OUT / "seed41_bce_brier.pt"
    protocol = {"cohorts": {k: [selected[i]["case_id"] for i in v] for k, v in splits.items()},
                "multi_patient_articles": {i: selected[i]["case_id"] for i, v in articles.items() if len(v) > 1},
                "budget_mode": "exact_budget", "protocol_sha256": ck["protocol_sha256"],
                "policy_sha256": digest(cfg_path), "sft_sha256": digest(sft_path), "script_sha256": digest(Path(__file__))}
    pp = EVAL / "protocol.json"
    if pp.exists() and read_json(pp) != protocol:
        raise ValueError("Official cohort or policy changed")
    write_json(pp, protocol)
    cases = {i: make_case(r, None, cfg) for i, r in selected.items()}
    encoder = EvidenceEncoder(torch.load(parent_path(), weights_only=True, map_location="cpu"))
    initial = torch.load(sft_path, weights_only=True, map_location="cpu")
    policies = {a: SetPolicy(initial, encoder.actions) for a in ("supervised", "action_grpo")}
    policies["action_grpo"].net.load_state_dict(ck["weights"])
    for policy in policies.values():
        policy.net.requires_grad_(False)
    doctor, scorer = LocalDoctor(), DiagnosisScorer()
    results = {}
    pooled = {a: [] for a in policies}
    for split, source_ids in splits.items():
        arms = {a: [] for a in policies}
        for off in range(0, len(source_ids), 8):
            batch = [cases[i] for i in source_ids[off:off + 8]]
            for arm, policy in policies.items():
                path = EVAL / f"{split}_{arm}_{off:03}.jsonl"
                if path.exists():
                    rows = list(read_lines(path))
                else:
                    rows, _ = rollout(batch, cfg, doctor, scorer, encoder, policy, None, sample=False, exact=True)
                    write_trace(path, rows)
                if [r["case_id"] for r in rows] != [c.ep.pmcid for c in batch]:
                    raise ValueError("Incorrect official replay cohort")
                arms[arm].extend(rows)
            print(f"Official paired fixed budget {split}: {min(off + 8, len(source_ids))}/{len(source_ids)}", flush=True)
        results[split] = {arm: summary(rows) for arm, rows in arms.items()}
        results[split]["paired"] = compare(arms["supervised"], arms["action_grpo"])
        for arm, rows in arms.items():
            pooled[arm].extend(rows)
        write_json(EVAL / "results.json", results)
    results["combined"] = {arm: summary(rows) for arm, rows in pooled.items()}
    results["combined"]["paired"] = compare(pooled["supervised"], pooled["action_grpo"])
    write_json(EVAL / "results.json", results)
    assert digest(cfg_path) == protocol["policy_sha256"] and digest(sft_path) == protocol["sft_sha256"]


if __name__ == "__main__":
    with run_lock(EVAL):
        main()
