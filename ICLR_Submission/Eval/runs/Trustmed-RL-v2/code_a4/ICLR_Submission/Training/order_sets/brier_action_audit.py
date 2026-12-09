"""Replay saved hospital actions and check frozen policy probabilities, budgets, and scores."""
import collections
import itertools
from pathlib import Path

import numpy as np
import torch

from brier_action_hospital import (CATALOG, PROFILES, RUBRICS, DiagnosisScorer, Workup, hospital,
                                  make_case, read_lines)
from brier_action_supervised import OUT
from brier_action_trial import (BUDGET, DIR, GROUP, ROUNDS, TURN_CAP, SetPolicy, reward)
from decision_context import digest
from experiment import read_json, write_json
from rlcd_data import parent_path
from rlcd_model import EvidenceEncoder
from tool_catalog import PE


def run(mode):
    torch.set_num_threads(2)
    official = mode == "official"
    folder = DIR / "official" if official else DIR
    protocol = read_json(folder / "protocol.json")
    hospital.install(later_hint=False, order_level="hospital", catalog=CATALOG, max_categories=TURN_CAP, max_tests=1)
    cfg = hospital.S.Config(profiles=PROFILES, out=folder, prompt_version=3, prompt_contract=3,
                            menu_version=2, panel_assets=None, corrupt_rate=0.0, post_baseline=False)
    ids = set(itertools.chain.from_iterable(protocol["cohorts"].values())) if official else set(protocol["train"] + protocol["test"])
    refs = {} if official else {r["case_id"]: r for r in read_lines(RUBRICS) if r["case_id"] in ids}
    cases = {r["case_id"]: make_case(r, refs.get(r["case_id"]), cfg) for r in read_lines(PROFILES) if r["case_id"] in ids}
    scorer = DiagnosisScorer()
    encoder = EvidenceEncoder(torch.load(parent_path(), weights_only=True, map_location="cpu"))
    source = torch.load(OUT / "seed41_bce_brier.pt", weights_only=True, map_location="cpu")
    policies = {k: SetPolicy(source, encoder.actions) for k in ("supervised", "action_grpo")}
    final = DIR / "action_policy.pt"
    policies["action_grpo"].net.load_state_dict(torch.load(final, weights_only=True, map_location="cpu")["weights"])
    if digest(final) != read_json(DIR / "results.json")["progress_sha256"]:
        raise ValueError("Final checkpoint checksum mismatch")
    checked = collections.Counter()
    states = collections.defaultdict(list)
    rows_per_arm = collections.defaultdict(list)
    for path in sorted(folder.glob("*.jsonl")):
        training = path.name.startswith("train_")
        arm = "action_grpo" if "_action_grpo_" in path.name else "supervised"
        exact = official or path.name.startswith("exact_budget_")
        for row in read_lines(path):
            e = Workup(cases[row["case_id"]], cfg)
            assert row["history"] == e.case.history and row["baseline_evidence"] == e.measurement()
            assert len(row["decisions"]) == ROUNDS
            for i, step in enumerate(row["decisions"]):
                idx = policies[arm].sets[step["set_id"]]
                assert [encoder.actions[j] for j in idx] == step["categories"]
                remaining = BUDGET - len(e.used)
                assert step["budget_before"] == remaining
                lo = max(0, remaining - TURN_CAP * (ROUNDS - i - 1)) if exact else 0
                hi = min(remaining, TURN_CAP)
                assert lo <= len(idx) <= hi and not e.used.intersection(idx)
                eligible = [j not in e.used for j in range(len(encoder.actions))]
                if not training:
                    states[arm].append((e.state(step["plan"]), eligible, lo, hi, step))
                if step["verb"] == "order_tests":
                    names = [p.removeprefix(c + ": ") for p, c in zip(step["payload"], step["categories"], strict=True)]
                else:
                    names = [None] * len(idx)
                receipt = e.execute(idx, encoder.actions, names)
                assert all(receipt[k] == step[k] for k in receipt), (row["case_id"], step["payload"])
                checked["decision_steps"] += 1
                checked["native_calls"] += bool(idx)
                checked["executed_categories"] += len(idx)
            assert row["orders"] == len(e.used) and row["terminal_evidence"] == e.measurement()
            assert row["reference"] == e.case.aliases
            assert scorer.score(row["generated_diagnosis"], e.case.aliases) == (
                row["scored_diagnosis"], row["correct"], row["matched_by"])
            assert abs(row["training_reward"] - reward(row)) < 1e-10
            checked["episodes"] += 1
            if training:
                checked["training_episodes"] += 1
                checked["training_diagnosis_hits"] += row["correct"]
                checked["training_episodes_gaining_evidence"] += (
                    (row["terminal_evidence"]["coverage"] or 0) > (row["baseline_evidence"]["coverage"] or 0))
            else:
                name = path.stem.rsplit("_", 1)[0]
                rows_per_arm[name].append(row)
    max_error = 0.0
    with torch.no_grad():
        for arm, records in states.items():
            for off in range(0, len(records), 64):
                rec, mask, lo, hi, steps = zip(*records[off:off + 64])
                x = encoder.batch(list(rec))["common"]
                lp, feasible = policies[arm].log_probs(x, torch.tensor(mask), torch.tensor(lo), torch.tensor(hi))
                for j, s in enumerate(steps):
                    assert int(feasible[j].sum()) == s["support_size"] and int(lp[j].argmax()) == s["set_id"]
                    max_error = max(max_error, abs(float(lp[j, s["set_id"]]) - s["log_probability"]))
                    checked["verified_greedy_probabilities"] += 1
    if max_error > 0.00015:
        raise ValueError(f"Unexpected policy probability deviation {max_error}")
    expected = 2 * len(ids) if official else len(protocol["train"]) * GROUP + len(protocol["test"]) * 4
    assert checked["episodes"] == expected
    report = {"native_replay": dict(checked), "max_abs_logprob_error": max_error}
    if not official:
        for mode_name in ("budget_cap", "exact_budget"):
            a = rows_per_arm[mode_name + "_supervised"]
            b = rows_per_arm[mode_name + "_action_grpo"]
            assert [r["case_id"] for r in a] == [r["case_id"] for r in b] == protocol["test"]
            paired = [(x, y) for x, y in zip(a, b) if x["terminal_evidence"]["coverage"] is not None]
            changes = np.array([y["terminal_evidence"]["coverage"] - x["terminal_evidence"]["coverage"] for x, y in paired])
            draw = np.random.default_rng(41).choice(changes, size=(10000, len(changes)))
            report[mode_name] = {"coverage_patients": len(paired), "coverage_delta": float(changes.mean()),
                                 "paired_coverage_95": np.quantile(draw.mean(1), [0.025, 0.975]).tolist()}
            extra = sum(r["orders"] for r in a) - sum(r["orders"] for r in b)
            if extra:
                report[mode_name]["extra_order_break_even_cost_for_logged_policies"] = float(-0.25 * changes.sum() / extra)
    write_json(folder / "verification.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=["primary", "official"])
    run(parser.parse_args().scope)
